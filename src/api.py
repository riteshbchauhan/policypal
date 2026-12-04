"""FastAPI service exposing GET /health, POST /ask, and session memory endpoints."""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import AsyncIterator, Optional

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import RedirectResponse
from pydantic import BaseModel, Field, field_validator

from src.embed import DEFAULT_CHUNKS_PATH, DEFAULT_EMBEDDINGS_PATH
from src.generator import AskResponse, PolicyGenerator
from src.ingest import build_index
from src.memory import ConversationMemory
from src.retriever import PolicyRetriever


class AskRequest(BaseModel):
    """Request body for POST /ask."""

    question: str = Field(..., min_length=1, description="Employee policy question.")
    session_id: Optional[str] = Field(
        default=None,
        description="Optional conversation session ID for multi-turn follow-up memory.",
    )

    @field_validator("question")
    @classmethod
    def _strip_and_validate(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("question must not be blank.")
        return cleaned

    @field_validator("session_id")
    @classmethod
    def _normalize_session_id(cls, value: Optional[str]) -> Optional[str]:
        if value is None:
            return None
        cleaned = value.strip()
        return cleaned or None


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Load processed index, Cross-Encoder reranker, generator, and memory store on startup."""
    if not DEFAULT_CHUNKS_PATH.exists() or not DEFAULT_EMBEDDINGS_PATH.exists():
        build_index(chunks_path=DEFAULT_CHUNKS_PATH, embeddings_path=DEFAULT_EMBEDDINGS_PATH)

    retriever = PolicyRetriever(
        chunks_path=DEFAULT_CHUNKS_PATH,
        embeddings_path=DEFAULT_EMBEDDINGS_PATH,
    )
    # Warm Cross-Encoder weights during startup so the first /ask request stays fast.
    _ = retriever.reranker
    generator = PolicyGenerator()
    memory = ConversationMemory()

    app.state.retriever = retriever
    app.state.generator = generator
    app.state.memory = memory
    yield


app = FastAPI(
    title="PolicyPal",
    description="Grounded company policy Q&A assistant for Brightline Systems.",
    version="1.0.0",
    docs_url="/",
    lifespan=lifespan,
)


@app.get("/docs", include_in_schema=False)
def docs_redirect() -> RedirectResponse:
    """Keep /docs working alongside root Swagger UI at /."""
    return RedirectResponse(url="/")


def _get_memory(request: Request) -> ConversationMemory:
    """Return app-level ConversationMemory, creating it lazily if tests bypass lifespan."""
    memory: ConversationMemory | None = getattr(request.app.state, "memory", None)
    if memory is None:
        memory = ConversationMemory()
        request.app.state.memory = memory
    return memory


@app.get("/health")
def health(request: Request) -> dict[str, object]:
    """Return HTTP 200 once the retrieval index and generator are ready."""
    retriever: PolicyRetriever | None = getattr(request.app.state, "retriever", None)
    generator: PolicyGenerator | None = getattr(request.app.state, "generator", None)
    if retriever is None or generator is None:
        raise HTTPException(status_code=503, detail="Service is still initializing.")
    return {
        "status": "ok",
        "chunks_loaded": len(retriever.chunks),
    }


@app.post("/ask", response_model=AskResponse)
def ask(payload: AskRequest, request: Request) -> AskResponse:
    """Answer an employee policy question strictly from retrieved documents."""
    retriever: PolicyRetriever | None = getattr(request.app.state, "retriever", None)
    generator: PolicyGenerator | None = getattr(request.app.state, "generator", None)
    if retriever is None or generator is None:
        raise HTTPException(status_code=503, detail="Service is not ready.")

    if payload.session_id is None:
        retrieval = retriever.retrieve(payload.question)
        return generator.generate(payload.question, retrieval)

    memory = _get_memory(request)
    history = memory.get_history(payload.session_id)
    search_query = generator.rewrite_with_history(payload.question, history)
    retrieval = retriever.retrieve(search_query)
    response = generator.generate(search_query, retrieval, history=history)
    memory.add_turn(
        payload.session_id,
        payload.question,
        response.answer,
        response.answerable,
        [c.doc_id for c in response.citations],
    )
    return response


@app.get("/sessions/{session_id}")
def get_session(session_id: str, request: Request) -> dict[str, object]:
    """Return stored conversation turns for a session."""
    memory = _get_memory(request)
    turns = [t.to_dict() for t in memory.get_history(session_id)]
    return {"session_id": session_id, "turns": turns}


@app.delete("/sessions/{session_id}")
def clear_session(session_id: str, request: Request) -> dict[str, object]:
    """Clear stored conversation history for a session."""
    memory = _get_memory(request)
    cleared = memory.clear_session(session_id)
    return {"session_id": session_id, "cleared": cleared}
