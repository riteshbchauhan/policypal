"""Unit, API contract, and end-to-end tests for PolicyPal."""

from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from dotenv import load_dotenv
from fastapi.testclient import TestClient

load_dotenv()

from src.api import app
from src.generator import AskResponse, Citation, PolicyGenerator, REFUSAL_MESSAGE, _post_process_response
from src.ingest import DEFAULT_CORPUS_DIR, _split_long_section, ingest_corpus
from src.memory import ConversationMemory
from src.retriever import PolicyRetriever, RetrievalResult, RetrievedChunk


class _FakeCrossEncoder:
    """Deterministic cross-encoder stand-in for offline unit tests."""

    def __init__(self, scores: list[float] | None = None) -> None:
        self._scores = scores

    def predict(self, pairs: list[tuple[str, str]]) -> list[float]:
        if self._scores is not None:
            return self._scores[: len(pairs)]
        return [0.9 - (i * 0.05) for i in range(len(pairs))]


class _FailIfCalledClient:
    """Stub GenAI client that fails the test if Layer 1 should have skipped the LLM."""

    @property
    def models(self) -> object:
        raise AssertionError("LLM should not be called when Layer 1 retrieval gate refuses.")


class _StubGenAIClient:
    """Stub GenAI client returning a preconfigured AskResponse."""

    def __init__(self, response: AskResponse) -> None:
        self._response = response
        self.models = self

    def generate_content(self, **_: object) -> SimpleNamespace:
        return SimpleNamespace(parsed=self._response, text=self._response.model_dump_json())


def _sample_chunk(
    *,
    doc_id: str = "TR-01",
    section: str = "5. Hotels",
    page: int | None = 1,
    version: str | None = "4.0",
    rerank_score: float = 0.95,
    is_summary: bool = False,
    is_superseded: bool = False,
    text: str = "Room upgrades are not reimbursable.",
) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=f"{doc_id}::chunk_001",
        doc_id=doc_id,
        title="Business Travel Policy",
        section=section,
        page=page,
        version=version,
        date="1 January 2026",
        effective_date_iso="2026-01-01",
        is_summary=is_summary,
        is_superseded=is_superseded,
        superseded_by=None,
        has_table=False,
        text=text,
        context_text=text,
        dense_score=0.8,
        bm25_score=3.0,
        rrf_score=0.03,
        rerank_score=rerank_score,
    )


# ---------------------------------------------------------------------------
# Ingestion & Chunking Tests
# ---------------------------------------------------------------------------


def test_ingest_parses_all_25_files_and_metadata() -> None:
    chunks = ingest_corpus(corpus_dir=DEFAULT_CORPUS_DIR, output_path=None)
    doc_ids = {c.doc_id for c in chunks}

    assert len(doc_ids) == 25
    assert len(chunks) >= 25

    for chunk in chunks:
        assert chunk.doc_id
        assert chunk.title
        assert chunk.section
        assert chunk.date
        assert chunk.text.strip()
        if chunk.file_type == "pdf":
            assert isinstance(chunk.page, int) and chunk.page >= 1
        else:
            assert chunk.page is None


def test_ingest_resolves_hr01_superseded_by_hr02() -> None:
    chunks = ingest_corpus(corpus_dir=DEFAULT_CORPUS_DIR, output_path=None)
    hr01 = [c for c in chunks if c.doc_id == "HR-01"]
    hr02 = [c for c in chunks if c.doc_id == "HR-02"]
    gen01 = [c for c in chunks if c.doc_id == "GEN-01"]

    assert hr01 and hr02 and gen01
    assert all(c.version == "2.0" and c.is_superseded and c.superseded_by == "HR-02" for c in hr01)
    assert all(c.version == "3.0" and not c.is_superseded and c.superseded_by is None for c in hr02)
    assert all(c.is_summary for c in gen01)


def test_ingest_tables_clean_markdown_without_duplication() -> None:
    chunks = ingest_corpus(corpus_dir=DEFAULT_CORPUS_DIR, output_path=None)

    tr01_hotel = next(
        c for c in chunks if c.doc_id == "TR-01" and "5. Hotels" in c.section
    )
    assert tr01_hotel.has_table
    assert "| Grade | Tier 1 city (INR) |" in tr01_hotel.text
    assert "| L3 to L4 | 7,500 |" in tr01_hotel.text
    # Ensure table cell text is not duplicated outside the Markdown table.
    assert tr01_hotel.text.count("L3 to L4") == 1
    assert tr01_hotel.text.count("7,500") == 1

    hr08_table = next(
        c for c in chunks if c.doc_id == "HR-08" and "2. Referral bonus amounts" in c.section
    )
    assert hr08_table.has_table
    assert "| L4 (Lead) | 60,000 |" in hr08_table.text
    assert hr08_table.text.count("L4 (Lead)") == 1


def test_ingest_merges_dependent_sections_and_respects_pages() -> None:
    chunks = ingest_corpus(corpus_dir=DEFAULT_CORPUS_DIR, output_path=None)

    # IT-02 password and MFA rules must be merged into one chunk so both are retrieved together.
    it02_chunks = [c for c in chunks if c.doc_id == "IT-02"]
    assert any("14 characters" in c.text and "MFA" in c.text for c in it02_chunks)

    # PDF page boundaries must stay isolated so every PDF chunk maps to one exact page.
    tr01_chunks = [c for c in chunks if c.doc_id == "TR-01"]
    assert {c.page for c in tr01_chunks} == {1, 2}


def test_split_long_section_keeps_tables_atomic() -> None:
    table = "\n".join(
        [
            "| Col A | Col B |",
            "| --- | --- |",
            "| row1 | value1 |",
            "| row2 | value2 |",
        ]
    )
    text = f"{'Intro paragraph. ' * 20}\n{table}\n{'Trailing note. ' * 20}"
    pieces = _split_long_section(text, max_chars=250)

    table_pieces = [p for p in pieces if "| Col A | Col B |" in p]
    assert len(table_pieces) == 1
    assert "| row2 | value2 |" in table_pieces[0]


# ---------------------------------------------------------------------------
# Retriever & Version Conflict Tests
# ---------------------------------------------------------------------------


def test_retriever_filters_superseded_and_demotes_summary(tmp_path: Path) -> None:
    chunks_data = [
        {
            "chunk_id": "HR-01::chunk_001",
            "doc_id": "HR-01",
            "title": "Leave Policy",
            "section": "3. Earned leave",
            "page": 1,
            "version": "2.0",
            "date": "1 April 2024",
            "effective_date_iso": "2024-04-01",
            "is_summary": False,
            "is_superseded": True,
            "superseded_by": "HR-02",
            "has_table": False,
            "text": "Employees get 18 days earned leave per year.",
            "context_text": "Leave Policy v2.0 18 days earned leave",
        },
        {
            "chunk_id": "GEN-01::chunk_001",
            "doc_id": "GEN-01",
            "title": "Employee FAQ",
            "section": "Leave",
            "page": None,
            "version": None,
            "date": "October 2025",
            "effective_date_iso": "2025-10-01",
            "is_summary": True,
            "is_superseded": False,
            "superseded_by": None,
            "has_table": False,
            "text": "You get 18 days earned leave per year.",
            "context_text": "Employee FAQ 18 days earned leave",
        },
        {
            "chunk_id": "HR-02::chunk_001",
            "doc_id": "HR-02",
            "title": "Leave Policy",
            "section": "3. Earned leave",
            "page": 1,
            "version": "3.0",
            "date": "1 January 2026",
            "effective_date_iso": "2026-01-01",
            "is_summary": False,
            "is_superseded": False,
            "superseded_by": None,
            "has_table": False,
            "text": "Employees accrue 21 days of earned leave per year.",
            "context_text": "Leave Policy v3.0 21 days earned leave",
        },
    ]
    chunks_path = tmp_path / "chunks.json"
    emb_path = tmp_path / "embeddings.npy"
    chunks_path.write_text(__import__("json").dumps(chunks_data), encoding="utf-8")
    np.save(emb_path, np.array([[1.0, 0.0], [0.95, 0.0], [0.9, 0.0]], dtype=np.float32))

    retriever = PolicyRetriever(
        chunks_path=chunks_path,
        embeddings_path=emb_path,
        reranker=_FakeCrossEncoder(scores=[0.95, 0.90]),
        query_embedder=lambda _: np.array([1.0, 0.0], dtype=np.float32),
    )
    res = retriever.retrieve("How many earned leave days?")
    doc_ids = [c.doc_id for c in res.chunks]

    assert "HR-01" not in doc_ids
    assert doc_ids[0] == "HR-02"


# ---------------------------------------------------------------------------
# Refusal Logic & Post-Generation Guard Tests
# ---------------------------------------------------------------------------


def test_layer1_refusal_skips_llm_below_threshold() -> None:
    generator = PolicyGenerator(client=_FailIfCalledClient(), score_threshold=0.015)
    low_retrieval = RetrievalResult(
        chunks=[_sample_chunk(rerank_score=0.005)],
        top_score=0.005,
        candidates_considered=15,
    )
    resp = generator.generate("Are pets allowed in the office?", low_retrieval)

    assert resp.answerable is False
    assert resp.citations == []
    assert resp.answer == REFUSAL_MESSAGE


def test_post_process_enforces_empty_citations_on_refusal_and_filters_hallucinations() -> None:
    chunks = [_sample_chunk(doc_id="TR-01", section="5. Hotels", page=1)]

    # Unanswerable response with stray citation must be stripped to [].
    refusal = _post_process_response(
        AskResponse(
            answer="Not covered.",
            citations=[Citation(doc_id="TR-01", section="5. Hotels", page=1)],
            answerable=False,
        ),
        chunks,
    )
    assert refusal.answerable is False
    assert refusal.citations == []

    # Answerable response citing only a nonexistent doc_id must fall back to refusal.
    hallucinated = _post_process_response(
        AskResponse(
            answer="Made up answer [FAKE-99].",
            citations=[Citation(doc_id="FAKE-99")],
            answerable=True,
        ),
        chunks,
    )
    assert hallucinated.answerable is False
    assert hallucinated.citations == []


# ---------------------------------------------------------------------------
# FastAPI Endpoint Contract & End-to-End Tests
# ---------------------------------------------------------------------------


def test_api_health_and_ask_contract(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LANGSMITH_TRACING_V2", "false")
    class _StubRetriever:
        chunks = [{"chunk_id": "TR-01::chunk_001"}]

        def retrieve(self, question: str) -> RetrievalResult:
            if "dress code" in question.lower():
                return RetrievalResult(
                    chunks=[_sample_chunk(rerank_score=0.0005)],
                    top_score=0.0005,
                    candidates_considered=15,
                )
            return RetrievalResult(
                chunks=[_sample_chunk(doc_id="TR-01", section="5. Hotels", page=1, rerank_score=0.95)],
                top_score=0.95,
                candidates_considered=15,
            )

    stub_answerable = AskResponse(
        answer="No, room upgrades are not reimbursable [TR-01, 5. Hotels, Page 1].",
        citations=[
            Citation(
                doc_id="TR-01",
                section="5. Hotels",
                page=1,
                snippet="Room upgrades are not reimbursable.",
            )
        ],
        answerable=True,
    )
    generator = PolicyGenerator(
        client=_StubGenAIClient(stub_answerable),
        score_threshold=0.015,
    )

    with TestClient(app) as client:
        # Inject deterministic stubs after lifespan startup.
        app.state.retriever = _StubRetriever()
        app.state.generator = generator

        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["status"] == "ok"

        ok_resp = client.post("/ask", json={"question": "Can I expense a hotel room upgrade?"})
        assert ok_resp.status_code == 200
        ok_data = ok_resp.json()
        assert ok_data["answerable"] is True
        assert ok_data["citations"][0]["doc_id"] == "TR-01"
        assert ok_data["citations"][0]["page"] == 1

        refusal_resp = client.post("/ask", json={"question": "What is the office dress code?"})
        assert refusal_resp.status_code == 200
        refusal_data = refusal_resp.json()
        assert refusal_data["answerable"] is False
        assert refusal_data["citations"] == []
        assert "do not cover" in refusal_data["answer"].lower()

        blank_resp = client.post("/ask", json={"question": "   "})
        assert blank_resp.status_code == 422


def test_api_health_503_when_uninitialized() -> None:
    original_retriever = getattr(app.state, "retriever", None)
    original_generator = getattr(app.state, "generator", None)
    try:
        app.state.retriever = None
        app.state.generator = None
        client = TestClient(app)
        resp = client.get("/health")
        assert resp.status_code == 503
    finally:
        app.state.retriever = original_retriever
        app.state.generator = original_generator


@pytest.mark.skipif(
    not (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY"))
    or not Path("data/processed/embeddings.npy").exists(),
    reason="Live end-to-end test requires API key and ingested index.",
)
def test_end_to_end_live_ask() -> None:
    with TestClient(app) as client:
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["chunks_loaded"] >= 25

        ans = client.post("/ask", json={"question": "What is the international hotel limit per night for an L1 employee?"})
        assert ans.status_code == 200
        body = ans.json()
        assert body["answerable"] is True
        assert any(c["doc_id"] == "TR-01" for c in body["citations"])
        assert "150" in body["answer"]

        ref = client.post("/ask", json={"question": "Are pets allowed in the office?"})
        assert ref.status_code == 200
        ref_body = ref.json()
        assert ref_body["answerable"] is False
        assert ref_body["citations"] == []

        # Multi-turn follow-up with session memory.
        sid = "e2e-followup-session"
        t1 = client.post(
            "/ask",
            json={
                "question": "What is the per diem for an L5 employee on domestic travel?",
                "session_id": sid,
            },
        )
        assert t1.status_code == 200
        assert "1,800" in t1.json()["answer"] or "1800" in t1.json()["answer"]

        t2 = client.post(
            "/ask",
            json={"question": "What about international travel?", "session_id": sid},
        )
        assert t2.status_code == 200
        t2_body = t2.json()
        assert t2_body["answerable"] is True
        assert "80" in t2_body["answer"]
        assert any(c["doc_id"] == "TR-02" for c in t2_body["citations"])

        sess = client.get(f"/sessions/{sid}")
        assert sess.status_code == 200
        assert len(sess.json()["turns"]) == 2

        cleared = client.delete(f"/sessions/{sid}")
        assert cleared.status_code == 200
        assert cleared.json()["cleared"] is True


def test_conversation_memory_bounds_and_ttl() -> None:
    memory = ConversationMemory(max_turns=2, max_sessions=2, ttl_seconds=60.0)
    memory.add_turn("s1", "q1", "a1", True, ["TR-01"])
    memory.add_turn("s1", "q2", "a2", True, ["TR-02"])
    memory.add_turn("s1", "q3", "a3", True, ["FN-01"])

    turns = memory.get_history("s1")
    assert [t.question for t in turns] == ["q2", "q3"]

    memory.add_turn("s2", "q4", "a4", True, [])
    memory.add_turn("s3", "q5", "a5", True, [])
    # s1 was least-recently used, so max_sessions=2 evicts s1.
    assert memory.get_history("s1") == []
    assert memory.session_count() == 2
    assert memory.clear_session("s2") is True
    assert memory.clear_session("s2") is False


def test_api_session_memory_rewrites_followup_and_stays_stateless_without_session_id(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LANGSMITH_TRACING_V2", "false")
    seen_queries: list[str] = []

    class _TrackingRetriever:
        chunks = [{"chunk_id": "TR-02::chunk_001"}]

        def retrieve(self, question: str) -> RetrievalResult:
            seen_queries.append(question)
            return RetrievalResult(
                chunks=[_sample_chunk(doc_id="TR-02", section="2. Rates", page=None, rerank_score=0.95)],
                top_score=0.95,
                candidates_considered=15,
            )

    class _DualStubGenAIClient:
        def __init__(self) -> None:
            self.models = self

        def generate_content(self, **kwargs: object) -> SimpleNamespace:
            config = kwargs.get("config")
            if getattr(config, "response_schema", None) is None:
                return SimpleNamespace(text="What is the per diem for an L5 employee on international travel?")
            resp = AskResponse(
                answer="USD 80 per day for grades L5 and L6 [TR-02, 2. Rates].",
                citations=[Citation(doc_id="TR-02", section="2. Rates", page=None, snippet="USD 80 per day")],
                answerable=True,
            )
            return SimpleNamespace(parsed=resp, text=resp.model_dump_json())

    with TestClient(app) as client:
        app.state.retriever = _TrackingRetriever()
        app.state.generator = PolicyGenerator(client=_DualStubGenAIClient(), score_threshold=0.015)
        app.state.memory = ConversationMemory()

        # Turn 1 with session_id saves history.
        r1 = client.post("/ask", json={"question": "What is the domestic per diem for L5?", "session_id": "chat-1"})
        assert r1.status_code == 200
        # Turn 2 follow-up triggers rewrite_with_history before retrieval.
        r2 = client.post("/ask", json={"question": "What about international?", "session_id": "chat-1"})
        assert r2.status_code == 200
        assert seen_queries[0] == "What is the domestic per diem for L5?"
        assert seen_queries[1] == "What is the per diem for an L5 employee on international travel?"

        # Stateless call (no session_id) must neither read nor write session memory.
        r3 = client.post("/ask", json={"question": "What about international?"})
        assert r3.status_code == 200
        assert seen_queries[2] == "What about international?"
        assert len(client.get("/sessions/chat-1").json()["turns"]) == 2

