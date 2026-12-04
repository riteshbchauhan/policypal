# Architecture

## Overview diagram

================================================================================
1. OFFLINE INGESTION PIPELINE (`make ingest`)
================================================================================

  [25 Policy Files: 10 PDF, 7 DOCX, 8 MD]
         │
         ▼
  [src/ingest.py]  ──► Parse text, preserve MD tables, tag superseded docs
         │
         ▼
  [chunks.json]    ──► 152 metadata-enriched chunks
         │
         ▼
  [src/embed.py]   ──► Embed via gemini-embedding-001
         │
         ▼
  [embeddings.npy] ──► Saved vector matrix (152 x 3072)


================================================================================
2. ONLINE REQUEST & GROUNDED GENERATION PIPELINE (`make run`)
================================================================================

  [Streamlit UI / HTTP Client]
         │
         ▼
  [FastAPI: src/api.py]  (/, /health, /ask)
         │
         ├──► (No session_id: stateless) ─────────────────────┐
         │                                                    │
         └──► (If session_id) ──► [ConversationMemory]        │
                                         │                    │
                                         ▼                    │
                                  [Follow-up Rewriter]        │
                                         │                    │
                                         ▼                    ▼
                          ┌────────────────────────────────────────┐
                          │   HYBRID RETRIEVAL (src/retriever.py)  │
                          │                                        │
                          │  [Dense Cosine]      [BM25Okapi]       │
                          │        │                  │            │
                          │        └────────┬─────────┘            │
                          │                 ▼                      │
                          │   RRF Fusion + Superseded Filter (15)  │
                          │                 │                      │
                          │                 ▼                      │
                          │   CrossEncoder + FAQ Demotion (Top 6)  │
                          └─────────────────┬──────────────────────┘
                                            │
                                            ▼
                          ┌────────────────────────────────────────┐
                          │   TWO-LAYER GUARDED GENERATION         │
                          │                                        │
                          │   Layer 1: top_score >= 0.015?         │
                          │     ├── NO  ──► Fast Refusal           │
                          │     │          (skip LLM, citations=[])│
                          │     └── YES ──► Gemini 3.5 Flash-Lite  │
                          │                 (XML + JSON Schema)    │
                          │                      │                 │
                          │                      ▼                 │
                          │                 Post-Guards            │
                          │                 (Verify doc_ids &      │
                          │                  enforce refusal rules)│
                          └─────────────────┬──────────────────────┘
                                            │
                                            ▼
                                     [AskResponse]
                             (answer, citations, answerable)
                                            │
                                            └──► (Save turn if session_id)


================================================================================
3. OBSERVABILITY & EVALUATION
================================================================================

  * LangSmith (`@traceable` + `wrap_gemini`) ◄── Traces FastAPI & LLM calls
  * `eval/run_eval.py` ──────────────────────► Sends `POST /ask` & runs LLM Judge

### End-to-End Flow Summary

1. **Ingestion (`make ingest`)**: `src/ingest.py` parses PDF/DOCX/MD files into section chunks with intact Markdown tables and citation metadata, resolves policy supersession (`HR-01` → `HR-02`, `GEN-01` summary flag), and `src/embed.py` stores L2-normalized `gemini-embedding-001` vectors in `data/processed/embeddings.npy`.
2. **Session & Query Rewrite (`src/api.py`, `src/memory.py`)**: Stateless calls proceed directly; `session_id` calls load recent turns and rewrite elliptical follow-ups into standalone search queries before retrieval.
3. **Hybrid Retrieval & Reranking (`src/retriever.py`)**: Dense cosine similarity and `BM25Okapi` are fused via Reciprocal Rank Fusion (`top 15`), outdated/superseded versions are filtered out, and `ms-marco-MiniLM-L-6-v2` reranks to the `top 6` passages (demoting FAQ summaries behind official policies).
4. **Two-Layer Refusal & Grounded JSON (`src/generator.py`)**: Queries below `top_score = 0.015` refuse immediately without calling Gemini; passing queries enter an XML-isolated prompt (`<conversation_history>`, `<retrieved_context>`, `<user_question>`) with strict Pydantic JSON output and post-generation citation guards, traced end-to-end in LangSmith.

---

## Key decisions

### Decision: Multi-format parsing & non-duplicating table extraction

- **Chosen:** `pdfplumber` with `page.find_tables()` and `page.within_bbox()` band slicing for PDFs, XML body-order traversal (`python-docx`) for DOCX, and heading-based parsing for Markdown (`src/ingest.py`).
- **Alternative considered:** Naive `pypdf` text extraction or concatenating `page.extract_text()` with `page.extract_tables()`.
- **Why this choice:** `page.extract_text()` extracts words inside table cells alongside prose, so naively appending `extract_tables()` duplicates table rows and confuses retrieval/generation. Slicing non-table regions strictly above and below each table bounding box and formatting tables as single-line Markdown (`| col | col |`) yielded zero duplicated cells and `3/3` (`100%`) accuracy on `table` questions (`P03`, `P06`, `P25`).
- **Trade-off accepted:** Assumes PDF tables span column bands without side-by-side multi-column prose flanking the table bounding box (true across Brightline's policy PDFs).

### Decision: Section-aware & table-atomic chunking

- **Chosen:** One chunk per `(section, page)` up to `MAX_CHUNK_CHARS = 1200`, keeping Markdown tables atomic inside `_split_long_section()`, and prepending a structured metadata header (`[Doc | Title | Version | Date | Page | Section]`) in `context_text`.
- **Alternative considered:** Fixed-size character/token sliding windows (e.g., 500 characters with 100-character overlap).
- **Why this choice:** Fixed-size windows frequently split small policy rules from their section heading or break Markdown tables mid-row. Section-aware chunking kept all 25 documents in 152 coherent chunks while preserving exact `doc_id`, `section`, and `page` metadata for citations.
- **Trade-off accepted:** Very short single-sentence sections produce small chunks, though prepending the document/section header in `context_text` keeps embedding and BM25 signals strong.

### Decision: Embedding model

- **Chosen:** Google `gemini-embedding-001` (`3072` dimensions, `float32`, L2-normalized) with `RETRIEVAL_DOCUMENT` for chunks and `RETRIEVAL_QUERY` for queries (`src/embed.py`).
- **Alternative considered:** Local bi-encoder (`all-MiniLM-L6-v2`) or OpenAI `text-embedding-3-small`.
- **Why this choice:** Keeps the stack unified on a single Gemini API key, distinguishes document vs. query asymmetric retrieval via `task_type`, and achieved `1.0000` (`25/25`) retrieval hit rate @6 when fused with BM25.
- **Trade-off accepted:** Requires Gemini API connectivity during ingestion and query embedding, and hits free-tier rate limits (`100` embed requests/minute) during initial 152-chunk ingestion (mitigated via `retryDelay` backoff).

### Decision: Vector store

- **Chosen:** Precomputed L2-normalized `numpy` matrix (`data/processed/embeddings.npy`, `1.78 MB`) paired with `data/processed/chunks.json` and in-memory `BM25Okapi`.
- **Alternative considered:** External or embedded vector databases such as Chroma, Qdrant, or FAISS.
- **Why this choice:** For 152 chunks, exact cosine similarity (`embeddings @ query_vec`) takes `< 1 ms`, installs cleanly with zero native C++ build issues on Python 3.15/Windows, and eliminates external database processes.
- **Trade-off accepted:** Index resides in RAM and performs brute-force `O(N * D)` scan, which requires replacement when scaling to thousands of documents.

### Decision: Hybrid retrieval + Cross-Encoder reranking

- **Chosen:** Dense cosine ranking + `rank_bm25.BM25Okapi` fused via Reciprocal Rank Fusion (`k=60`) to select top 15 candidates, followed by `CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2", activation_fn=Sigmoid())` reranking to top 6 (`src/retriever.py`).
- **Alternative considered:** Dense-only top-k retrieval without lexical search or reranking.
- **Why this choice:** Policy queries mix semantic phrasing with exact tokens (`L3`, `INR 7,500`, `Bengaluru`, `WFH`, `HR-02`). RRF combines both signals into 15 candidates, and the local Cross-Encoder scores query-passage relevance directly in `[0, 1]` while `top_k=6` leaves room for two-document `cross_doc` questions (`4/4` answer correctness).
- **Trade-off accepted:** Adds ~15s startup model load and ~0.5–1.5s CPU rerank latency per query over pure dense search.

### Decision: Prompt & structured JSON generation

- **Chosen:** `gemini-3.5-flash-lite` at `temperature=0.0` with Pydantic `response_schema=AskResponse`, XML-isolated `<conversation_history>`, `<retrieved_context>`, and `<user_question>` blocks, explicit negative/zero-rule & completeness instructions, and post-generation citation validation (`src/generator.py`).
- **Alternative considered:** Unstructured text generation with regex-parsed inline citations.
- **Why this choice:** Native `response_schema` guarantees schema compliance with `eval/FORMAT.md`, while the `v2` completeness & negative-rule prompt additions raised answer correctness from `0.8000` to `0.9000` (`+10.0%`) and citation accuracy from `0.9000` to `0.9333`. Post-generation guards strip hallucinated `doc_id`s and enforce `citations = []` whenever `answerable = False`.
- **Trade-off accepted:** Prompt strictness adds ~150 output tokens on multi-condition answers and can still miss secondary conditions split across distant sections if the model answers too concisely (`P12`, `P02`).

### Decision: Two-layer refusal logic

- **Chosen:** Layer 1 Cross-Encoder cutoff (`RETRIEVAL_SCORE_THRESHOLD = 0.015`) before calling the LLM, backed by Layer 2 LLM grounding refusal + post-generation empty-citation fallback.
- **Alternative considered:** Either a high retrieval threshold alone (`0.25`) or skipping Layer 1 and relying solely on the LLM prompt.
- **Why this choice:** Empirical `v1` evaluation showed a `0.25` threshold prematurely blocked `P27` (`0.0282`), whereas obvious out-of-domain queries scored `<= 0.0108` (`P16`, `P20`, `P26`, `P28`). Lowering Layer 1 to `0.015` unblocked `P27` while Layer 2 still caught borderline out-of-scope query `P11` (`0.2276`), lifting refusal precision from `0.7143` to `0.8333` at `1.0000` recall.
- **Trade-off accepted:** Borderline unanswerable queries scoring above `0.015` incur one LLM call to be rejected at Layer 2 rather than short-circuiting at Layer 1.

### Decision: Handling conflicting and outdated documents

- **Chosen:** Ingestion-time supersession resolution (`resolve_supersession`) combined with retrieval-time exclusion of superseded policy versions and soft score demotion (`0.75x`) of summary/FAQ documents (`GEN-01`).
- **Alternative considered:** Passing all retrieved chunks (including `HR-01` v2.0 and `GEN-01`) to the LLM and relying on prompt instructions alone.
- **Why this choice:** On `P01`, `GEN-01` (FAQ summary listing outdated `18 days`) scored `0.9997` on the raw Cross-Encoder versus `0.9993` for authoritative `HR-02` (`21 days`). Filtering superseded policies (`HR-01`) and demoting `is_summary` chunks in `src/retriever.py` ensures authoritative current policies dominate top-6 context (`2/2` on `conflict` questions).
- **Trade-off accepted:** Assumes newer policy documents either share a normalized policy title or explicitly mention the superseded `doc_id` in their text.

---

## Handling conflicting and outdated documents

Policy validity is enforced in two stages:

1. **Ingestion stage (`src/ingest.py`, `resolve_supersession`)**:
   - Extracts `doc_id`, `title`, `version`, `effective_date_iso`, and `is_summary` (e.g., `GEN-01` FAQ disclaimer `"summary only"`).
   - Marks a document `is_superseded = True` if another document explicitly declares `supersedes ... (document <ID>)` (e.g., `HR-02` superseding `HR-01`), or if multiple non-summary documents share the same normalized title, keeping only the highest `(version_tuple, effective_date_iso)`.
2. **Retrieval & generation stage (`src/retriever.py`, `src/generator.py`)**:
   - `PolicyRetriever._is_outdated_chunk()` excludes superseded chunks before Reciprocal Rank Fusion so `HR-01` cannot occupy top-6 slots.
   - Summary chunks (`is_summary=True`) retain their raw `rerank_score` for Layer 1 gating, but are weighted by `0.75` during final top-6 ordering so full policies rank first.
   - `SYSTEM_PROMPT` instructs the LLM to prefer the newest version/effective date if multiple excerpts ever conflict.

---

## Refusal logic

Refusals operate across three defensive checkpoints:

1. **Layer 1 — Retrieval Gate (`src/retriever.py`, `src/generator.py`)**:
   - Uses `CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2", activation_fn=Sigmoid())` score `top_score` in `[0, 1]`.
   - If `not retrieval.chunks` or `top_score < 0.015`, the LLM is skipped and `AskResponse(answer="The provided company policy documents do not cover this topic.", citations=[], answerable=False)` is returned immediately.
   - **Threshold calibration (`v1` → `v2`)**: In `eval_v1.json`, four unanswerable questions scored `0.0003` (`P16`), `0.0004` (`P28`), `0.0005` (`P26`), and `0.0108` (`P20`), while answerable `P27` scored `0.0282` and unanswerable `P11` scored `0.2276`. Setting the cutoff at `0.015` saves LLM calls on clearly irrelevant queries without blocking `P27`.
2. **Layer 2 — LLM Grounding & Scope Gate (`src/generator.py`)**:
   - `SYSTEM_PROMPT` instructs Gemini to answer strictly from `<retrieved_context>` and return `answerable: false, citations: []` when evidence is missing or out of domain (including prompt-injection attempts).
3. **Post-Generation Guards (`_post_process_response`)**:
   - Forces `citations = []` whenever `answerable` is `False`, drops any `doc_id` not present in the retrieved top-6 chunks, and converts `answerable=True` responses with zero valid remaining citations into a refusal.

---

## Scaling to 10,000 documents

At 10,000 documents (~60,000–100,000 chunks), the current single-file in-memory design would hit bottlenecks in four places:

1. **Ingestion & embedding throughput (breaks first)**:
   - Sequential parsing and synchronous Gemini embedding batches with free-tier `100 req/min` limits would take hours for ~80,000 chunks, and full re-ingestion on every edit would waste quota.
   - **Change:** Add content-hash incremental ingestion (only re-parse/re-embed changed files), parallel worker parsing, and batch/async embedding on a paid tier or dedicated self-hosted embedding service.
2. **In-memory `numpy` + `BM25Okapi` scan**:
   - Storing and brute-force scanning `100,000 x 3072` `float32` vectors (~1.2 GB) and unindexed BM25 token arrays in each FastAPI worker wastes RAM and CPU.
   - **Change:** Move vectors and metadata to a managed hybrid search store (e.g., Qdrant, pgvector + Postgres FTS, or OpenSearch/Elasticsearch) with HNSW ANN indexing, inverted BM25 indexes, and server-side metadata pre-filtering (`is_superseded == false`) before fusion.
3. **Cross-Encoder CPU latency**:
   - Reranking larger candidate pools (`top_k=50`) on CPU adds noticeable latency per request.
   - **Change:** Export the Cross-Encoder to ONNX/INT8 or serve it on a dedicated GPU inference microservice with dynamic batching.
4. **In-memory session store (`src/memory.py`)**:
   - Process-local `OrderedDict` state does not survive restarts or scale across multiple API replicas.
   - **Change:** Back `ConversationMemory` with Redis (keyed by `session_id` with native TTL).

---

## Known limitations

- **Multi-section completeness on single-document questions**: When two distinct facts live in separate chunks of the same policy (e.g., `P12` password length in section 1 and mandatory MFA in section 2 of `IT-02`), the generator can occasionally omit the secondary requirement.
- **False refusal on terse cross-referenced rules**: On `P04` (`"How many WFH days do I get during my notice period?"`), `HR-04` notice-period chunks dominated ranks 1–2 ahead of `HR-03` (`4. Notice period`), leading to a Layer 2 false refusal even though `HR-03` was in top 6.
- **Supersession heuristic scope**: Automatic version conflict detection relies on shared normalized document titles or explicit `supersedes ... (document <ID>)` text; two conflicting policies with completely different titles and no explicit reference would both remain active.
- **Single-process session memory**: `ConversationMemory` resets if the FastAPI server restarts, and `zstandard` is omitted on Windows Python 3.15 without MSVC Build Tools (LangSmith falls back to uncompressed multipart trace uploads).
