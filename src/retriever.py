"""Hybrid retrieval (dense + BM25 via RRF), Cross-Encoder reranking, and version resolution.

Loads precomputed chunks and L2-normalized embeddings from ``data/processed/``,
fuses dense cosine similarity and BM25 lexical rankings with Reciprocal Rank
Fusion (RRF) to fetch top 15 candidates, resolves policy version conflicts, and
reranks with ``cross-encoder/ms-marco-MiniLM-L-6-v2`` to select the top 6 chunks.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import torch
from langsmith import traceable
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder

from src.embed import DEFAULT_CHUNKS_PATH, DEFAULT_EMBEDDINGS_PATH, embed_query

DEFAULT_RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
DEFAULT_RRF_K = 60
DEFAULT_CANDIDATE_K = 15
DEFAULT_TOP_K = 6
DEFAULT_SCORE_THRESHOLD = 0.015

_TOKEN_RE = re.compile(r"[a-z0-9]+")


@dataclass
class RetrievedChunk:
    """A retrieved policy chunk annotated with fusion and reranker scores."""

    chunk_id: str
    doc_id: str
    title: str
    section: str
    page: int | None
    version: str | None
    date: str | None
    effective_date_iso: str | None
    is_summary: bool
    is_superseded: bool
    superseded_by: str | None
    has_table: bool
    text: str
    context_text: str
    dense_score: float
    bm25_score: float
    rrf_score: float
    rerank_score: float


@dataclass
class RetrievalResult:
    """Output of the hybrid retrieval + reranking pipeline."""

    chunks: list[RetrievedChunk]
    top_score: float
    candidates_considered: int


_ACRONYM_EXPANSIONS: dict[str, tuple[str, ...]] = {
    "wfh": ("work", "from", "home"),
    "mfa": ("multi", "factor", "authentication"),
}


def tokenize_for_bm25(text: str) -> list[str]:
    """Tokenize text for BM25 while normalizing numeric commas and common acronyms."""
    normalized = text.replace(",", "").lower()
    tokens = _TOKEN_RE.findall(normalized)
    expanded: list[str] = []
    for tok in tokens:
        expanded.append(tok)
        if tok in _ACRONYM_EXPANSIONS:
            expanded.extend(_ACRONYM_EXPANSIONS[tok])
    return expanded


def _version_tuple(version: str | None) -> tuple[int, ...]:
    """Convert dotted version string like '3.0' into a comparable tuple."""
    if not version:
        return ()
    parts: list[int] = []
    for part in version.split("."):
        try:
            parts.append(int(part))
        except ValueError:
            parts.append(0)
    return tuple(parts)


def _recency_key(chunk: dict[str, Any]) -> tuple[tuple[int, ...], str]:
    """Sort key combining parsed version tuple and ISO effective date."""
    return (_version_tuple(chunk.get("version")), chunk.get("effective_date_iso") or "")


def _build_newest_policy_map(chunks: Sequence[dict[str, Any]]) -> dict[str, str]:
    """Map each normalized policy title to its newest non-summary doc_id."""
    latest_by_title: dict[str, tuple[tuple[tuple[int, ...], str], str]] = {}
    for chunk in chunks:
        if chunk.get("is_summary"):
            continue
        title = " ".join((chunk.get("title") or "").lower().split())
        if not title:
            continue
        key = _recency_key(chunk)
        doc_id = chunk["doc_id"]
        if title not in latest_by_title or key > latest_by_title[title][0]:
            latest_by_title[title] = (key, doc_id)
    return {title: doc_id for title, (_, doc_id) in latest_by_title.items()}


class PolicyRetriever:
    """Hybrid dense + BM25 retriever with RRF, Cross-Encoder reranking, and version filtering."""

    def __init__(
        self,
        chunks_path: Path = DEFAULT_CHUNKS_PATH,
        embeddings_path: Path = DEFAULT_EMBEDDINGS_PATH,
        *,
        reranker_model: str = DEFAULT_RERANKER_MODEL,
        reranker: Any | None = None,
        query_embedder: Callable[[str], np.ndarray] | None = None,
        rrf_k: int = DEFAULT_RRF_K,
        candidate_k: int = DEFAULT_CANDIDATE_K,
        top_k: int = DEFAULT_TOP_K,
    ) -> None:
        if not chunks_path.exists():
            raise FileNotFoundError(f"Chunks file not found: {chunks_path}")
        if not embeddings_path.exists():
            raise FileNotFoundError(f"Embeddings file not found: {embeddings_path}")

        self.chunks: list[dict[str, Any]] = json.loads(chunks_path.read_text(encoding="utf-8"))
        self.embeddings: np.ndarray = np.load(embeddings_path).astype(np.float32)
        if len(self.chunks) != self.embeddings.shape[0]:
            raise ValueError(
                f"Chunk count ({len(self.chunks)}) does not match embeddings rows "
                f"({self.embeddings.shape[0]})."
            )

        tokenized_corpus = [
            tokenize_for_bm25(c.get("context_text") or c["text"]) for c in self.chunks
        ]
        self.bm25 = BM25Okapi(tokenized_corpus)
        self.newest_by_title = _build_newest_policy_map(self.chunks)
        self.rrf_k = rrf_k
        self.candidate_k = candidate_k
        self.top_k = top_k
        self._query_embedder = query_embedder or embed_query
        self._reranker_model_name = reranker_model
        self._reranker = reranker

    @property
    def reranker(self) -> CrossEncoder:
        """Lazily load the Cross-Encoder model on first query."""
        if self._reranker is None:
            self._reranker = CrossEncoder(
                self._reranker_model_name,
                activation_fn=torch.nn.Sigmoid(),
            )
        return self._reranker

    def _is_outdated_chunk(self, chunk: dict[str, Any]) -> bool:
        """Check explicit supersession flag or whether a newer version of the same policy exists."""
        if chunk.get("is_superseded"):
            return True
        if chunk.get("is_summary"):
            return False
        norm_title = " ".join((chunk.get("title") or "").lower().split())
        newest_doc_id = self.newest_by_title.get(norm_title)
        return bool(newest_doc_id and newest_doc_id != chunk.get("doc_id"))

    @traceable(
        name="Hybrid RRF + CrossEncoder Retrieval",
        run_type="retriever",
        process_inputs=lambda inputs: {"query": inputs.get("query")},
        process_outputs=lambda res: [
            {
                "page_content": c.text,
                "metadata": {
                    "doc_id": c.doc_id,
                    "section": c.section,
                    "page": c.page,
                    "version": c.version,
                    "rerank_score": round(c.rerank_score, 4),
                    "rrf_score": round(c.rrf_score, 6),
                },
            }
            for c in res.chunks
        ],
    )
    def retrieve(
        self,
        query: str,
        *,
        candidate_k: int | None = None,
        top_k: int | None = None,
    ) -> RetrievalResult:
        """Retrieve top chunks via Dense + BM25 RRF followed by Cross-Encoder reranking."""
        cand_limit = candidate_k or self.candidate_k
        final_limit = top_k or self.top_k

        # 1. Dense cosine similarity search (embeddings are already L2-normalized).
        q_vec = np.asarray(self._query_embedder(query), dtype=np.float32)
        q_norm = float(np.linalg.norm(q_vec))
        if q_norm > 0:
            q_vec = q_vec / q_norm
        dense_scores = self.embeddings @ q_vec
        dense_order = np.argsort(-dense_scores)

        # 2. Keyword search using BM25.
        q_tokens = tokenize_for_bm25(query)
        bm25_scores = (
            self.bm25.get_scores(q_tokens)
            if q_tokens
            else np.zeros(len(self.chunks), dtype=np.float32)
        )
        bm25_nonzero = [int(i) for i in np.argsort(-bm25_scores) if bm25_scores[i] > 0]

        # 3. Reciprocal Rank Fusion (RRF) over active (non-superseded) chunks to pick top 15.
        rrf_scores: dict[int, float] = {}
        for rank, idx in enumerate(dense_order, start=1):
            i = int(idx)
            if self._is_outdated_chunk(self.chunks[i]):
                continue
            rrf_scores[i] = rrf_scores.get(i, 0.0) + 1.0 / (self.rrf_k + rank)

        for rank, idx in enumerate(bm25_nonzero, start=1):
            if self._is_outdated_chunk(self.chunks[idx]):
                continue
            rrf_scores[idx] = rrf_scores.get(idx, 0.0) + 1.0 / (self.rrf_k + rank)

        top_candidate_indices = [
            idx
            for idx, _ in sorted(rrf_scores.items(), key=lambda item: item[1], reverse=True)[
                :cand_limit
            ]
        ]
        if not top_candidate_indices:
            return RetrievalResult(chunks=[], top_score=0.0, candidates_considered=0)

        # 4. Cross-Encoder reranking on the top candidate chunks.
        pairs = [
            (
                query,
                f"{self.chunks[idx]['title']} — {self.chunks[idx]['section']}\n"
                f"{self.chunks[idx]['text']}",
            )
            for idx in top_candidate_indices
        ]
        raw_rerank_scores = self.reranker.predict(pairs)
        rerank_scores = [float(s) for s in raw_rerank_scores]

        # 5. Resolve conflicts & summary priority:
        # Preserve raw rerank_score for Layer 1 gating, while ensuring active full policies
        # outrank older versions or non-authoritative summaries when scores are comparable.
        scored_items: list[tuple[float, RetrievedChunk]] = []
        for idx, r_score in zip(top_candidate_indices, rerank_scores):
            c = self.chunks[idx]
            retrieved = RetrievedChunk(
                chunk_id=c["chunk_id"],
                doc_id=c["doc_id"],
                title=c["title"],
                section=c["section"],
                page=c.get("page"),
                version=c.get("version"),
                date=c.get("date"),
                effective_date_iso=c.get("effective_date_iso"),
                is_summary=bool(c.get("is_summary", False)),
                is_superseded=bool(c.get("is_superseded", False)),
                superseded_by=c.get("superseded_by"),
                has_table=bool(c.get("has_table", False)),
                text=c["text"],
                context_text=c["context_text"],
                dense_score=float(dense_scores[idx]),
                bm25_score=float(bm25_scores[idx]),
                rrf_score=float(rrf_scores[idx]),
                rerank_score=r_score,
            )
            # Softly demote summary/FAQ chunks behind authoritative policy documents.
            effective_rank_score = r_score * (0.75 if retrieved.is_summary else 1.0)
            scored_items.append((effective_rank_score, retrieved))

        scored_items.sort(
            key=lambda item: (
                item[0],
                _version_tuple(item[1].version),
                item[1].effective_date_iso or "",
            ),
            reverse=True,
        )

        selected = [item[1] for item in scored_items[:final_limit]]
        top_score = max((c.rerank_score for c in selected), default=0.0)
        return RetrievalResult(
            chunks=selected,
            top_score=top_score,
            candidates_considered=len(top_candidate_indices),
        )


def get_score_threshold() -> float:
    """Read configurable Layer 1 retrieval gate threshold from environment."""
    raw = os.getenv("RETRIEVAL_SCORE_THRESHOLD", str(DEFAULT_SCORE_THRESHOLD))
    try:
        return float(raw)
    except ValueError:
        return DEFAULT_SCORE_THRESHOLD
