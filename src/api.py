"""FastAPI service exposing GET /health and POST /ask per eval/FORMAT.md."""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import AsyncIterator

from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field, field_validator

from src.embed import DEFAULT_CHUNKS_PATH, DEFAULT_EMBEDDINGS_PATH
from src.generator import AskResponse, PolicyGenerator
from src.ingest import build_index
from src.retriever import PolicyRetriever


class AskRequest(BaseModel):
    """Request body for POST /ask."""

    question: str = Field(..., min_length=1, description="Employee policy question.")

    @field_validator("question")
    @classmethod
    def _strip_and_validate(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("question must not be blank.")
        return cleaned


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Load processed index, Cross-Encoder reranker, and Gemini generator once on startup."""
    if not DEFAULT_CHUNKS_PATH.exists() or not DEFAULT_EMBEDDINGS_PATH.exists():
        build_index(chunks_path=DEFAULT_CHUNKS_PATH, embeddings_path=DEFAULT_EMBEDDINGS_PATH)

    retriever = PolicyRetriever(
        chunks_path=DEFAULT_CHUNKS_PATH,
        embeddings_path=DEFAULT_EMBEDDINGS_PATH,
    )
    # Warm Cross-Encoder weights during startup so the first /ask request stays fast.
    _ = retriever.reranker
    generator = PolicyGenerator()

    app.state.retriever = retriever
    app.state.generator = generator
    yield


app = FastAPI(
    title="PolicyPal",
    description="Grounded company policy Q&A assistant for Brightline Systems.",
    version="1.0.0",
    lifespan=lifespan,
)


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

    retrieval = retriever.retrieve(payload.question)
    return generator.generate(payload.question, retrieval)
