"""Batch embedding generation and query embedding helpers using Gemini.

Reads processed chunks from ``data/processed/chunks.json``, embeds them in
batches via ``gemini-embedding-001``, L2-normalizes the vectors to ``float32``,
and saves them to ``data/processed/embeddings.npy``.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import time
from pathlib import Path
from typing import Sequence

import numpy as np
from dotenv import load_dotenv
from google import genai
from google.genai import errors, types
from langsmith import traceable
from langsmith.wrappers import wrap_gemini

DEFAULT_CHUNKS_PATH = Path("data/processed/chunks.json")
DEFAULT_EMBEDDINGS_PATH = Path("data/processed/embeddings.npy")
DEFAULT_EMBED_MODEL = "gemini-embedding-001"
DEFAULT_BATCH_SIZE = 50
_RETRY_IN_RE = re.compile(r"retry in (\d+(?:\.\d+)?)s", re.IGNORECASE)


def get_genai_client(api_key: str | None = None) -> genai.Client:
    """Create a Google GenAI client from explicit key or environment variables."""
    load_dotenv()
    resolved_key = api_key or os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not resolved_key:
        raise RuntimeError(
            "Missing API key: set GEMINI_API_KEY or GOOGLE_API_KEY in .env or environment."
        )
    client = genai.Client(api_key=resolved_key)
    tracing_on = (
        os.getenv("LANGSMITH_TRACING_V2", "").lower() == "true"
        or os.getenv("LANGSMITH_TRACING", "").lower() == "true"
    )
    if tracing_on:
        return wrap_gemini(client, chat_name="Gemini")
    return client


def _l2_normalize(vectors: np.ndarray) -> np.ndarray:
    """Normalize rows to unit L2 norm in float32 for fast cosine similarity."""
    arr = np.asarray(vectors, dtype=np.float32)
    if arr.ndim == 1:
        norm = float(np.linalg.norm(arr))
        return arr / max(norm, 1e-12)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    return arr / np.maximum(norms, 1e-12)


def _extract_retry_delay(exc: Exception, attempt: int) -> float:
    """Parse server-suggested retry delay from 429 errors, falling back to exponential backoff."""
    match = _RETRY_IN_RE.search(str(exc))
    if match:
        return float(match.group(1)) + 2.0
    return min(65.0, 5.0 * (2**attempt))


def _embed_batch(
    client: genai.Client,
    texts: Sequence[str],
    model: str,
    task_type: str,
    output_dimensionality: int | None = None,
    max_attempts: int = 5,
) -> list[list[float]]:
    """Embed a single batch of texts, honoring Gemini rate-limit retry delays."""
    config_kwargs: dict[str, object] = {"task_type": task_type}
    if output_dimensionality is not None:
        config_kwargs["output_dimensionality"] = output_dimensionality

    last_exc: Exception | None = None
    for attempt in range(max_attempts):
        try:
            response = client.models.embed_content(
                model=model,
                contents=list(texts),
                config=types.EmbedContentConfig(**config_kwargs),
            )
            if not response.embeddings or len(response.embeddings) != len(texts):
                raise RuntimeError(
                    f"Expected {len(texts)} embeddings from {model}, "
                    f"got {len(response.embeddings or [])}."
                )
            return [list(emb.values) for emb in response.embeddings]
        except errors.APIError as exc:
            last_exc = exc
            if exc.code in (429, 500, 503) and attempt + 1 < max_attempts:
                delay = _extract_retry_delay(exc, attempt)
                print(
                    f"Gemini API {exc.code} during embedding; sleeping {delay:.1f}s "
                    f"(attempt {attempt + 1}/{max_attempts})..."
                )
                time.sleep(delay)
                continue
            raise

    assert last_exc is not None
    raise last_exc


def embed_texts(
    texts: Sequence[str],
    *,
    client: genai.Client | None = None,
    model: str | None = None,
    batch_size: int = DEFAULT_BATCH_SIZE,
    task_type: str = "RETRIEVAL_DOCUMENT",
    output_dimensionality: int | None = None,
) -> np.ndarray:
    """Embed a sequence of texts in batches and return L2-normalized float32 array."""
    if not texts:
        return np.empty((0, 0), dtype=np.float32)

    active_client = client or get_genai_client()
    active_model = model or os.getenv("EMBED_MODEL", DEFAULT_EMBED_MODEL)

    all_vectors: list[list[float]] = []
    total_batches = (len(texts) + batch_size - 1) // batch_size
    for batch_idx, start in enumerate(range(0, len(texts), batch_size), start=1):
        batch = texts[start : start + batch_size]
        if total_batches > 1:
            print(f"Embedding batch {batch_idx}/{total_batches} ({len(batch)} chunks)...")
        all_vectors.extend(
            _embed_batch(
                active_client,
                batch,
                model=active_model,
                task_type=task_type,
                output_dimensionality=output_dimensionality,
            )
        )

    return _l2_normalize(np.array(all_vectors, dtype=np.float32))


@traceable(
    name="Embed Query",
    run_type="embedding",
    process_outputs=lambda vec: {"dim": int(len(vec))},
)
def embed_query(
    query: str,
    *,
    client: genai.Client | None = None,
    model: str | None = None,
    output_dimensionality: int | None = None,
) -> np.ndarray:
    """Embed a single search query using RETRIEVAL_QUERY task type."""
    vectors = embed_texts(
        [query],
        client=client,
        model=model,
        batch_size=1,
        task_type="RETRIEVAL_QUERY",
        output_dimensionality=output_dimensionality,
    )
    return vectors[0]


def embed_chunks(
    chunks_path: Path = DEFAULT_CHUNKS_PATH,
    embeddings_path: Path = DEFAULT_EMBEDDINGS_PATH,
    *,
    client: genai.Client | None = None,
    model: str | None = None,
    batch_size: int = DEFAULT_BATCH_SIZE,
    output_dimensionality: int | None = None,
) -> np.ndarray:
    """Load chunks JSON, generate batch embeddings, and save as a .npy matrix."""
    if not chunks_path.exists():
        raise FileNotFoundError(f"Chunks file not found: {chunks_path}")

    chunks = json.loads(chunks_path.read_text(encoding="utf-8"))
    if not chunks:
        raise ValueError(f"No chunks found in {chunks_path}")

    texts = [chunk.get("context_text") or chunk["text"] for chunk in chunks]
    matrix = embed_texts(
        texts,
        client=client,
        model=model,
        batch_size=batch_size,
        task_type="RETRIEVAL_DOCUMENT",
        output_dimensionality=output_dimensionality,
    )

    embeddings_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(embeddings_path, matrix)
    return matrix


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate embeddings for PolicyPal chunks.")
    parser.add_argument("--chunks", type=Path, default=DEFAULT_CHUNKS_PATH)
    parser.add_argument("--output", type=Path, default=DEFAULT_EMBEDDINGS_PATH)
    parser.add_argument("--model", type=str, default=os.getenv("EMBED_MODEL", DEFAULT_EMBED_MODEL))
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    args = parser.parse_args()

    matrix = embed_chunks(
        chunks_path=args.chunks,
        embeddings_path=args.output,
        model=args.model,
        batch_size=args.batch_size,
    )
    size_kb = args.output.stat().st_size / 1024.0
    print(
        f"Saved embeddings to {args.output} | shape={matrix.shape} "
        f"| dtype={matrix.dtype} | size={size_kb:.1f} KB"
    )


if __name__ == "__main__":
    main()
