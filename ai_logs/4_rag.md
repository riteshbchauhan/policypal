# Session: Retrieval, Conflict Resolution & Grounded Generation
- **Tool / Model:** Google Antigravity 
- **Date:** 2026-12-03

---

## Prompt 1: 
```text
Now move to Step 4: Retrieval, Conflict Resolution, and Grounded Generation.
Implement `src/retriever.py` and `src/generator.py` with the following requirements:

1. Hybrid Retrieval & Cross-Encoder Reranking (`src/retriever.py`):
   - Combine dense vector search with keyword search (`rank_bm25`) using Reciprocal Rank Fusion (RRF) to fetch the top 15 candidate chunks.
   - Rerank those 15 candidates using a local Cross-Encoder (`sentence_transformers.CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2", activation_fn=torch.nn.Sigmoid())`) and select the top 6 chunks so cross-document queries capture all relevant policies.
   - Version Conflict Resolution: Inspect chunk metadata (`version` / `effective_date`). If multiple chunks cover the same policy with different versions, prioritize the newest version (e.g., v3.0 supersedes v2.0).

2. Two-Layer Refusal Logic:
   - Layer 1 (Retrieval Gate): Check the top reranker/similarity score before calling the LLM. If it falls below a configurable threshold (e.g., `0.25`), skip the LLM call and immediately return `answerable: false`, `citations: []`, and `"The provided company policy documents do not cover this topic."`
   - Layer 2 (LLM Grounding Gate): Instruct the LLM to answer strictly from the retrieved passages only. If the context does not contain the answer, it must set `answerable: false` and `citations: []`.

3. Structured JSON Generation (`src/generator.py`):
   - Use the Google GenAI SDK (`google-genai`) with `response_mime_type="application/json"` and `response_schema=AskResponse` enforcing these exact Pydantic models:
     ```python
     class Citation(BaseModel):
         doc_id: str
         section: Optional[str] = None
         page: Optional[int] = None
         snippet: Optional[str] = None

     class AskResponse(BaseModel):
         answer: str
         citations: list[Citation]
         answerable: bool
     ```
   - Include inline citations in `answer` (e.g., `[TR-01, Section 5]`) and populate `citations` from the retrieved chunk metadata.
   - Add a post-generation Python guard: if `answerable` is `False`, force `citations = []` so the output never violates `eval/FORMAT.md`.
   - Keep the system prompt general—do not hardcode any specific document IDs or sample questions.