"""Grounded structured-JSON answer generation with two-layer refusal logic.

Uses ``google-genai`` with Pydantic ``response_schema=AskResponse`` to produce
grounded answers with inline and structured citations strictly from retrieved
policy passages, refusing when either the retrieval score gate (Layer 1) or the
LLM grounding gate (Layer 2) determines the corpus does not cover the question.
"""

from __future__ import annotations

import os
import re
import time
from typing import Callable, Optional, Sequence, TypeVar

from google import genai
from google.genai import errors, types
from pydantic import BaseModel, Field

from src.embed import get_genai_client
from src.memory import ConversationTurn, format_history
from src.retriever import DEFAULT_SCORE_THRESHOLD, RetrievalResult, RetrievedChunk, get_score_threshold

DEFAULT_GEN_MODEL = "gemini-3.5-flash-lite"
REFUSAL_MESSAGE = "The provided company policy documents do not cover this topic."
_RETRY_IN_RE = re.compile(r"retry in (\d+(?:\.\d+)?)s", re.IGNORECASE)

SYSTEM_PROMPT = """You are PolicyPal, a strict company policy question-answering assistant.

Rules you MUST follow:
1. Answer ONLY using facts explicitly stated in the provided policy excerpts. Never use outside knowledge or extrapolate unstated policies.
2. Negative / Zero Policy Rules: If retrieved excerpts explicitly prohibit an action or state zero entitlement (for example, "not permitted", "not allowed", "not reimbursable", or "none"), the question IS answerable: set `answerable` to true, clearly state the prohibition or zero allowance (e.g. "None / not permitted"), and include any stated exceptions.
3. Policy Completeness: Provide a complete, self-contained answer that includes all directly relevant conditions, exceptions, reductions, thresholds, timelines, declarations, and coupled prerequisites or related baseline rules (such as eligibility durations or mandatory complementary controls) found in the retrieved excerpts.
4. Every factual claim in `answer` MUST include inline citations in square brackets, such as [DOC_ID, Section] or [DOC_ID, Section, Page N] when a page number is provided. Cite every retrieved document that supports any part of your answer.
5. Populate `citations` with entries matching every retrieved excerpt you relied upon (`doc_id`, `section`, `page`, and a concise verbatim `snippet`).
6. If retrieved excerpts come from different versions of a policy, rely on the newest version / latest effective date. If a summary/FAQ excerpt differs from an official policy excerpt, follow the official policy excerpt.
7. If the retrieved excerpts do not contain enough information to answer the question, or only mention tangentially related topics without answering what was asked, you MUST refuse:
   - Set `answerable` to false
   - Set `citations` to an empty list []
   - Set `answer` to a clear refusal stating that the provided company policy documents do not cover this topic."""


class Citation(BaseModel):
    """Structured source citation aligned with eval/FORMAT.md."""

    doc_id: str = Field(..., description="Document ID such as TR-01 or HR-02.")
    section: Optional[str] = Field(default=None, description="Section heading from the source chunk.")
    page: Optional[int] = Field(default=None, description="1-based PDF page number, or null if not applicable.")
    snippet: Optional[str] = Field(default=None, description="Short verbatim quote supporting the answer.")


class AskResponse(BaseModel):
    """Response payload aligned with eval/FORMAT.md."""

    answer: str
    citations: list[Citation]
    answerable: bool


def _format_context(chunks: list[RetrievedChunk]) -> str:
    """Format retrieved chunks into clearly delimited context blocks for the LLM."""
    blocks: list[str] = []
    for idx, chunk in enumerate(chunks, start=1):
        meta_parts = [
            f"doc_id={chunk.doc_id}",
            f"title={chunk.title}",
            f"section={chunk.section}",
            f"page={chunk.page if chunk.page is not None else 'null'}",
            f"version={chunk.version or 'N/A'}",
            f"effective_date={chunk.date or 'N/A'}",
            f"is_summary={chunk.is_summary}",
        ]
        blocks.append(f"--- Excerpt {idx} ({', '.join(meta_parts)}) ---\n{chunk.text}")
    return "\n\n".join(blocks)


def _post_process_response(
    raw: AskResponse,
    retrieved_chunks: list[RetrievedChunk],
) -> AskResponse:
    """Enforce FORMAT.md invariants and backfill citation metadata from retrieved chunks."""
    if not raw.answerable:
        answer_text = raw.answer.strip() or REFUSAL_MESSAGE
        return AskResponse(answer=answer_text, citations=[], answerable=False)

    by_doc: dict[str, list[RetrievedChunk]] = {}
    for chunk in retrieved_chunks:
        by_doc.setdefault(chunk.doc_id.upper(), []).append(chunk)

    cleaned_citations: list[Citation] = []
    seen_keys: set[tuple[str, str | None, int | None]] = set()

    for cit in raw.citations:
        doc_key = cit.doc_id.strip().upper()
        if doc_key not in by_doc:
            # Drop hallucinated document IDs not present in retrieved context.
            continue

        matched_chunk = by_doc[doc_key][0]
        if cit.section:
            for candidate in by_doc[doc_key]:
                if cit.section.lower() in candidate.section.lower():
                    matched_chunk = candidate
                    break

        section = cit.section or matched_chunk.section
        page = matched_chunk.page if matched_chunk.page is not None else None
        snippet = cit.snippet.strip() if cit.snippet else matched_chunk.text[:200].strip()

        dedup_key = (doc_key, section, page)
        if dedup_key in seen_keys:
            continue
        seen_keys.add(dedup_key)

        cleaned_citations.append(
            Citation(
                doc_id=matched_chunk.doc_id,
                section=section,
                page=page,
                snippet=snippet,
            )
        )

    if not cleaned_citations:
        # Guard against answerable=True without any valid grounded citation.
        return AskResponse(answer=REFUSAL_MESSAGE, citations=[], answerable=False)

    return AskResponse(
        answer=raw.answer.strip(),
        citations=cleaned_citations,
        answerable=True,
    )


_T = TypeVar("_T")

REWRITE_PROMPT = """Rewrite the user's latest follow-up question into a single standalone search query using the conversation history.
Resolve pronouns, missing subjects, and grade/topic references from prior turns (for example, "What about international?" -> "What is the per diem for an L5 employee on international travel?").
If the latest question is already self-contained or switches to a completely new topic, return it unchanged.
Return ONLY the rewritten question text with no explanation or quotes."""


def _run_with_api_retry(fn: Callable[[], _T], max_attempts: int = 4) -> _T:
    """Execute a Gemini API call with retry backoff on 429/500/503 responses."""
    last_exc: Exception | None = None
    for attempt in range(max_attempts):
        try:
            return fn()
        except errors.APIError as exc:
            last_exc = exc
            if exc.code in (429, 500, 503) and attempt + 1 < max_attempts:
                match = _RETRY_IN_RE.search(str(exc))
                delay = float(match.group(1)) + 2.0 if match else min(60.0, 4.0 * (2**attempt))
                time.sleep(delay)
                continue
            raise

    assert last_exc is not None
    raise last_exc


def _generate_with_retry(
    client: genai.Client,
    model: str,
    user_prompt: str,
    max_attempts: int = 4,
) -> AskResponse:
    """Call Gemini structured JSON generation with rate-limit retry handling."""
    config = types.GenerateContentConfig(
        system_instruction=SYSTEM_PROMPT,
        temperature=0.0,
        response_mime_type="application/json",
        response_schema=AskResponse,
    )

    def _call() -> AskResponse:
        response = client.models.generate_content(
            model=model,
            contents=user_prompt,
            config=config,
        )
        if response.parsed is not None and isinstance(response.parsed, AskResponse):
            return response.parsed
        if response.text:
            return AskResponse.model_validate_json(response.text)
        raise RuntimeError("Gemini returned an empty response payload.")

    return _run_with_api_retry(_call, max_attempts=max_attempts)


class PolicyGenerator:
    """Two-layer grounded answer generator using Gemini structured JSON output."""

    def __init__(
        self,
        *,
        client: genai.Client | None = None,
        model: str | None = None,
        score_threshold: float | None = None,
    ) -> None:
        self._client = client
        self.model = model or os.getenv("GEN_MODEL", DEFAULT_GEN_MODEL)
        self.score_threshold = (
            score_threshold if score_threshold is not None else get_score_threshold()
        )

    @property
    def client(self) -> genai.Client:
        if self._client is None:
            self._client = get_genai_client()
        return self._client

    def rewrite_with_history(
        self,
        question: str,
        history: Sequence[ConversationTurn],
    ) -> str:
        """Rewrite a follow-up question into a standalone query when prior turns exist."""
        if not history:
            return question

        history_block = format_history(history)
        prompt = (
            f"Conversation History:\n{history_block}\n\n"
            f"Latest User Question: {question}"
        )
        config = types.GenerateContentConfig(
            system_instruction=REWRITE_PROMPT,
            temperature=0.0,
        )

        def _call() -> str:
            response = self.client.models.generate_content(
                model=self.model,
                contents=prompt,
                config=config,
            )
            return (response.text or "").strip()

        rewritten = _run_with_api_retry(_call)
        return rewritten or question

    def generate(
        self,
        question: str,
        retrieval: RetrievalResult,
        history: Sequence[ConversationTurn] | None = None,
    ) -> AskResponse:
        """Apply Layer 1 retrieval gate, then Layer 2 LLM grounded JSON generation."""
        # Layer 1: Pre-generation retrieval score gate.
        if not retrieval.chunks or retrieval.top_score < self.score_threshold:
            return AskResponse(
                answer=REFUSAL_MESSAGE,
                citations=[],
                answerable=False,
            )

        context_block = _format_context(retrieval.chunks)
        history_section = ""
        if history:
            history_section = (
                "Conversation History (for follow-up context only; answer strictly from "
                f"the Retrieved Policy Excerpts below):\n{format_history(history)}\n\n"
            )
        user_prompt = (
            f"{history_section}"
            f"Question: {question}\n\n"
            f"Retrieved Policy Excerpts:\n{context_block}"
        )

        # Layer 2: Structured JSON grounded generation + post-generation guards.
        raw_response = _generate_with_retry(self.client, self.model, user_prompt)
        return _post_process_response(raw_response, retrieval.chunks)
