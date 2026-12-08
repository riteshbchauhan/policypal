# PolicyPal — Brightline Systems Policy Q&A Assistant

PolicyPal is a grounded Retrieval-Augmented Generation (RAG) assistant that answers employee questions strictly from Brightline Systems' 25 HR, IT, Travel, and Finance policy documents (`corpus/`). It preserves Markdown tables, resolves superseded policy versions in favor of the latest active policy, returns inline and structured citations per [eval/FORMAT.md](eval/FORMAT.md), refuses out-of-scope questions via a two-layer refusal gate, and supports multi-turn follow-up memory, a Streamlit chat UI, and LangSmith tracing.

> **Demo Video:** `https://www.loom.com/share/773a9e44141a40dcbd6c71463503d5b0`

---

## Key Capabilities

- **Multi-Format Ingestion ([src/ingest.py](src/ingest.py))**: Parses PDF (`pdfplumber`), DOCX (`python-docx`), and Markdown files into 75 metadata-rich chunks (`MERGE_MAX_CHARS = 780` coalescing coupled same-page sections such as Passwords + MFA and Rates + Reductions while keeping tables atomic and non-duplicated).
- **Batch Embeddings ([src/embed.py](src/embed.py))**: Embeds chunks with `gemini-embedding-001` (`RETRIEVAL_DOCUMENT` / `RETRIEVAL_QUERY`) with rate-limit `retryDelay` handling and stores L2-normalized `float32` vectors in `data/processed/embeddings.npy`.
- **Hybrid Retrieval & Reranking ([src/retriever.py](src/retriever.py))**: Combines dense cosine similarity and `rank_bm25` (`BM25Okapi`) via Reciprocal Rank Fusion (RRF, top 15), filters superseded policy versions (e.g., `HR-01` v2.0 superseded by `HR-02` v3.0), demotes summary FAQs (`GEN-01`) behind official policies, and reranks with `cross-encoder/ms-marco-MiniLM-L-6-v2` (Sigmoid) to select the top 6 chunks.
- **Grounded Generation & Guardrails ([src/generator.py](src/generator.py))**: Defaults `POST /ask` to `gemini-3.5-flash-lite` (`< 30s` API SLA) while routing interactive Streamlit UI requests to `gemini-3.6-flash` (`thinking_level="MINIMAL"`), using an internal extract-then-answer Pydantic schema (`_GroundedDraft` → `AskResponse`), Layer 1 cutoff (`0.015`), XML-isolated anti-hallucination/prompt-injection guardrails, and post-generation citation guards.
- **FastAPI Service & Session Memory ([src/api.py](src/api.py), [src/memory.py](src/memory.py))**: Exposes `GET /health`, `POST /ask`, Swagger UI at `GET /`, and optional `session_id`-scoped follow-up query rewriting (`GET /sessions/{session_id}`, `DELETE /sessions/{session_id}`).
- **Streamlit Chat UI ([src/ui.py](src/ui.py))**: Clean chat interface with expandable citation cards, multi-conversation sidebar, `＋ New Chat`, and per-chat `🗑` delete icon with confirmation dialog.
- **LangSmith Tracing**: Instruments the API pipeline, query rewriting, embedding, hybrid retrieval, and Gemini calls via `@traceable` and `wrap_gemini` when `LANGSMITH_TRACING_V2=true`.

---

## Setup & Run (5 Commands)

Create a `.env` file in the repository root with your keys (never commit `.env`):

```env
GEMINI_API_KEY=your_gemini_api_key
# Optional: separate key for LLM-as-a-Judge during evaluation
GEMINI_API_KEY2=
# Optional: LangSmith observability
LANGSMITH_TRACING_V2=true
LANGSMITH_ENDPOINT=https://api.smith.langchain.com
LANGSMITH_API_KEY=your_langsmith_key
LANGSMITH_AGENT_ID=your_agent_id
LANGSMITH_AGENT_ENVIRONMENT=local
```

Then run from the repository root:

```bash
# 1. Create and activate a virtual environment
python -m venv .venv && .venv\Scripts\activate   # Linux/macOS: source .venv/bin/activate

# 2. Install dependencies
make setup                                      # or: pip install -r requirements.txt

# 3. Parse corpus/, chunk documents, and build embeddings
make ingest                                     # or: python -m src.ingest

# 4. Start the FastAPI backend (Swagger UI at http://127.0.0.1:8000/)
make run                                        # or: uvicorn src.api:app --host 0.0.0.0 --port 8000

# 5. (Optional) Launch the Streamlit chat UI in a second terminal
make ui                                         # or: streamlit run src/ui.py
```

> **Note for Windows Python 3.15 without MSVC Build Tools:** 
If `langsmith` fails trying to compile `zstandard`, install `langsmith` with `--no-deps` after the wheel dependencies (`pip install --no-deps langsmith==0.16.7`); `langsmith` automatically falls back to uncompressed multipart ingestion.
> On startup, `src/api.py` also checks for `data/processed/chunks.json` and `data/processed/embeddings.npy` and builds them automatically if missing.

---

## API Endpoints

- `GET /` — Swagger UI (interactive API docs; `/docs` redirects here).
- `GET /health` — Returns HTTP `200` (`{"status": "ok", "chunks_loaded": 152}`) once the index, Cross-Encoder, and generator are ready (`503` while initializing).
- `POST /ask` — Accepts `{"question": "..."}` (and optional `"session_id": "..."` for multi-turn memory) and returns:
  ```json
  {
    "answer": "No, hotel room upgrades are never reimbursed [FN-01, 7. Not reimbursable]...",
    "citations": [
      {
        "doc_id": "TR-01",
        "section": "5. Hotels",
        "page": 1,
        "snippet": "Room upgrades, suites, and other premium room categories are not reimbursable."
      }
    ],
    "answerable": true
  }
  ```
- `GET /sessions/{session_id}` / `DELETE /sessions/{session_id}` — Inspect or clear stored turns for a chat session.

---

## Running Tests & Evaluation

### Unit, Contract & End-to-End Tests

```bash
make test    # or: python -m pytest -v
```

Runs [tests/test_app.py](tests/test_app.py) (`12 passed`): ingestion of all 25 documents, `HR-01` → `HR-02` supersession, intact Markdown table extraction, retriever version filtering, Layer 1 & Layer 2 refusal guards, session memory bounds/rewriting, `GET /health` + `POST /ask` contracts, and a live end-to-end check.

### Evaluation Harness

Run against an already-running server on `http://127.0.0.1:8000`:

```bash
make eval
```

Or auto-launch the server and evaluate any JSONL file matching [eval/FORMAT.md](eval/FORMAT.md):

```bash
python -m eval.run_eval --questions eval/questions_public.jsonl --output data/processed/eval_v2.json --start-server
```

---

## Evaluation Results (`eval/questions_public.jsonl`, 30 Questions)

Measured using [eval/run_eval.py](eval/run_eval.py) (`gemini-3.5-flash-lite` as both generator and LLM-as-a-Judge):

| Metric | `v1` Baseline | `v2` Prompt + Cutoff | `v3` Merged Chunks (`75`) | `v4` Extract-Then-Answer |
| --- | --- | --- | --- | --- |
| Retrieval hit rate @6 (all `source_docs`) | `1.0000` (`25/25`) | `1.0000` (`25/25`) | `1.0000` (`25/25`) | `1.0000` (`25/25`) |
| Answer correctness | `0.8000` (`24/30`) | `0.9000` (`27/30`) | `0.9000` (`27/30`) | **`0.9333` (`28/30`)** |
| Citation accuracy (overall) | `0.9000` (`27/30`) | `0.9333` (`28/30`) | **`0.9667` (`29/30`)** | **`0.9667` (`29/30`)** |
| Citation accuracy (answerable) | `0.8800` (`22/25`) | `0.9200` (`23/25`) | **`0.9600` (`24/25`)** | **`0.9600` (`24/25`)** |
| Refusal precision | `0.7143` (`TP=5, FP=2`) | `0.8333` (`TP=5, FP=1`) | **`1.0000` (`TP=5, FP=0`)** | **`1.0000` (`TP=5, FP=0`)** |
| Refusal recall | `1.0000` (`TP=5, FN=0`) | `1.0000` (`TP=5, FN=0`) | `1.0000` (`TP=5, FN=0`) | `1.0000` (`TP=5, FN=0`) |
| Avg latency per question | `4.169 s` | `4.787 s` | `6.705 s` | `6.216 s` |
| Estimated cost per 30-question run | `$0.003934` | `$0.004485` | `$0.004373` | `$0.004729` |

### Breakdown by Question Type (`v4`)

| Type | Count | `v1` Correct | `v2` Correct | `v4` Correct | `v4` Accuracy | `v4` Citation Accuracy |
| --- | --- | --- | --- | --- | --- | --- |
| `single` | 16 | 10 | 13 | **14** | **0.8750** | **1.0000** |
| `cross_doc` | 4 | 4 | 4 | **4** | `1.0000` | `0.7500` |
| `table` | 3 | 3 | 3 | **3** | `1.0000` | `1.0000` |
| `conflict` | 2 | 2 | 2 | **2** | `1.0000` | `1.0000` |
| `unanswerable` | 5 | 5 | 5 | **5** | `1.0000` | `1.0000` |

> See [EVAL_REPORT.md](EVAL_REPORT.md) for iteration details (`v1` → `v4`) and failure-case analysis.

---

## Project Structure

```
PolicyPal/
├── Makefile                   <- setup, ingest, run, ui, test, eval, clean targets
├── requirements.txt           <- pinned Python dependencies
├── ARCHITECTURE.md            <- component diagram, design trade-offs, scaling plan
├── EVAL_REPORT.md             <- v1 -> v2 metrics & failure analysis
├── AI_USAGE.md                <- AI workflow, prompts, and corrections log
├── SUBMISSION_CHECKLIST.md
├── corpus/                    <- 25 policy files (10 PDF, 7 DOCX, 8 MD)
├── data/processed/            <- generated chunks.json, embeddings.npy, eval reports (gitignored)
├── eval/
│   ├── __init__.py
│   ├── FORMAT.md              <- JSONL & API contract specification
│   ├── questions_public.jsonl <- 30 public evaluation questions
│   └── run_eval.py            <- automated evaluation runner
├── src/
│   ├── __init__.py
│   ├── ingest.py              <- PDF/DOCX/MD parser, table extraction, version resolution, chunker
│   ├── embed.py               <- Gemini batch embeddings + query embedder + wrap_gemini
│   ├── retriever.py           <- Dense + BM25 RRF + CrossEncoder reranker + conflict filter
│   ├── generator.py           <- Two-layer refusal, grounded JSON generation, prompt guardrails
│   ├── memory.py              <- Thread-safe bounded/TTL conversation memory
│   ├── api.py                 <- FastAPI service (/health, /ask, /sessions, Swagger UI at /)
│   └── ui.py                  <- Streamlit chat UI with citations and delete confirmation dialog
└── tests/
    └── test_app.py            <- 12 unit, contract, memory, and live E2E tests
```

---

## Assumptions Made

1. **Document authority & versioning**: Every policy file follows `Document ID: <ID> | Version <X.Y> | Effective: <date>` (or `Last updated` for `GEN-01`). When two documents share a normalized policy title or one explicitly states `supersedes ... (document <ID>)`, the newer version/date is treated as active and older versions are filtered at retrieval time. Summary/FAQ documents (`is_summary=True`) are demoted below official policies.
2. **Stateless evaluation default**: `POST /ask` remains strictly stateless when `session_id` is omitted so independent evaluation questions never leak context across calls; multi-turn memory activates only when `session_id` is supplied.
3. **API key naming**: Supports `GEMINI_API_KEY` for ingestion/generation, and optional `GEMINI_API_KEY2` in `eval/run_eval.py` to separate evaluation judge quota from `/ask` quota on free tier.
4. **Local file storage**: At 25 documents (152 chunks, `1.78 MB` embeddings matrix), an in-memory `numpy` + `BM25Okapi` index persisted to `data/processed/` avoids external vector DB infrastructure while keeping retrieval latency sub-second.

---

## Known Limitations

- **Free-tier rate limits**: `gemini-embedding-001` free tier enforces 100 embed requests/minute (so initial `make ingest` across 152 chunks sleeps briefly between batches), and `gemini-3.5-flash-lite` can throttle under rapid burst evaluation without `GEMINI_API_KEY2`.
- **Top-k chunk completeness on multi-section single docs**: Questions whose reference answer combines rules from two non-adjacent sections of the same policy (e.g., `P12` password length + MFA in `IT-02`, or `P02` upgrade prohibition + L5 overage exception in `TR-01`) can still miss secondary details if the generator answers narrowly or if one section dominates retrieval.
- **In-memory session store**: `ConversationMemory` stores chat history in process memory (`max_turns=6`, `max_sessions=500`, `ttl=3600s`), so restarting the FastAPI server clears active chat sessions (while the Streamlit UI keeps messages open in browser `st.session_state`).
- **Windows GNU `make`**: `make` is not bundled by default on Windows; run the underlying `python -m ...` / `uvicorn` / `streamlit` commands shown above if `make` is unavailable.
