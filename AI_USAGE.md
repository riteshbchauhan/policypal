# AI usage log

## Tools and models

| Tool / model | What I used it for |
| --- | --- |
| **Gemini Chat** ([session link](https://share.gemini.google/I3GCQvIQVk5Q)) | Initial problem breakdown, architecture brainstorming, and planning the phased build order |
| **Google AI Studio** (projects `policypal` & `policypal2`) | Provisioning two separate free-tier API keys (`GEMINI_API_KEY` and `GEMINI_API_KEY2`), since Google AI Studio allows one key per project and single-project quota was exhausted during evaluations |
| **Google Antigravity IDE / Agent** (`Gemini 4 Hydrogen (High)`) | Implementing `src/`, `eval/`, `tests/`, `Makefile`, LangSmith instrumentation, running terminal checks, and drafting documentation |
| **Gemini API (`gemini-embedding-001`, `gemini-3.5-flash-lite`)** | Runtime chunk/query embeddings, structured JSON grounded generation, follow-up query rewriting, and LLM-as-a-Judge grading |
| **HuggingFace Cross-Encoder (`cross-encoder/ms-marco-MiniLM-L-6-v2`)** | Local CPU reranking of top-15 RRF candidates down to top 6 chunks |
| **LangSmith (`langsmith==0.16.7`)** | End-to-end trace inspection (`@traceable` + `wrap_gemini`) |

---

## How I worked with AI

I built the project in sequential phases—setup, ingestion, embeddings, hybrid retrieval + generation, FastAPI serving, `v1` baseline evaluation, `v2`–`v4` error-driven optimization, pytest suite, session memory, Streamlit UI, LangSmith tracing, and documentation—and saved the full prompt trail in [ai_logs/](ai_logs/). Before writing code in each phase, I had the agent inspect the real workspace state (for example, checking all 25 PDF/DOCX/MD files in `corpus/` and checking `eval_v1.json` failure modes) rather than guessing schemas. I verified every generated module with live commands, `TestClient`, `AppTest`, or `pytest`, kept secrets and environment config (`.env`) under my own control, and committed each phase cleanly to preserve full Git history.

---

## Most important prompts (8 verbatim)

### Prompt 1: Corpus inspection & non-duplicating table ingestion (`ai_logs/2_ingestion.md`)

```text
Phase 1(Envirnoment setup) is compelted. 

now, first check the 25 files inside corpus and see how their headings, versions (like v2 vs v3), and tables are structured. 

the data contains pdf, .md and docx files. 

then write src/ingest.py using pdfplumber and python-docx to extract the text and keep all tables in clean markdown (`| col | col |`) without duplicating the text. 

make sure the every chunk saves the citation details like doc_id, title, section, page number, version and date. 

and print a quick test so we know the tables and versions parsed properly.
```

- **What I got back:** Corpus structural audit + `src/ingest.py` with `pdfplumber` `within_bbox()` band slicing, `python-docx` XML-order iteration, `resolve_supersession()`, and verification output for all 25 documents (152 chunks).
- **What I kept, changed or rejected, and why:** Kept the entire bounding-box table extraction and supersession logic after verifying `TR-01` and `HR-08` tables rendered without duplicated rows and `HR-01` was flagged `SUPERSEDED by HR-02`.

### Prompt 2: Batch embeddings & ingestion hook (`ai_logs/3_embed.md`)

```text
chunks.json looks great. 

Now write src/embed.py to chunks.json, generate embeddings using the gemini-embedding-001 in batches, and save them as a lightweight numpy file data/processed/embeddings.npy

Also hook it into src/ingest.py so make ingest runs everything together
```

- **What I got back:** `src/embed.py` generating L2-normalized `float32` `(152, 3072)` embeddings (`1.78 MB`) and `build_index()` in `src/ingest.py`.
- **What I kept, changed or rejected, and why:** Rejected the first retry backoff (`max=30s`) after it hit Gemini's free-tier 100-requests/min limit on batch 4; kept the revised `retryDelay` parser + `batch_size=50`.

### Prompt 3: Hybrid retrieval, conflict resolution & two-layer refusal (`ai_logs/4_rag.md`)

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
...
```

- **What I got back:** `PolicyRetriever` (`BM25Okapi` + dense cosine RRF + `CrossEncoder` + superseded filtering + `is_summary` demotion) and `PolicyGenerator` (`AskResponse` JSON schema + post-generation guards).
- **What I kept, changed or rejected, and why:** Kept the architecture; rejected `gemini-2.5-flash` after live testing returned `404 NOT_FOUND` and switched to `gemini-3.5-flash-lite`.

### Prompt 4: Baseline evaluation harness (`ai_logs/6_evals.md`)

```text
Now let's build Step 6: Evaluation Harness & Iterative Optimization (v1 -> v2)

write eval/run_eval.py (and eval/init.py) so eval/questions_public.jsonl hits our local FastAPI `/ask` endpoint and grades all 30 questions.

Use Gemini (gemini-3.5-flash-lite) or you can use any gemini model that are not deprected or you can use gemini model in loop so, free tier can not heat the limit. 

to score answer correctness against reference_answer, and compute retrieval hit rate @6, citation accuracy, refusal precision/recall, average latency, estimated cost, and a breakdown by question type (`single`, `cross_doc`, `table`, `conflict`, `unanswerable`). Save the results to `data/processed/eval_v1.json` and run it now so we can see our baseline scores and any failed cases.
```

- **What I got back:** `eval/run_eval.py` and `data/processed/eval_v1.json` (`0.8000` answer correctness, `1.0000` retrieval hit@6, `0.7143` refusal precision, 7 failed/partial cases).
- **What I kept, changed or rejected, and why:** Fixed a `subprocess.PIPE` deadlock in `--start-server` mode so the 30-question run completed reliably.

### Prompt 5: Error-driven `v2` optimization (`ai_logs/6_evals.md`)

```text
Now implement the `v2` improvements based on our `v1` evaluation analysis (`data/processed/eval_v1.json`):

1. Tune Layer 1 Refusal Threshold (`src/retriever.py` / config):
   - Lower the Layer 1 cross-encoder refusal cutoff from `0.25` to `0.015` so valid policy questions with indirect phrasing (like `P27`) are not prematurely blocked before reaching the LLM, while obvious out-of-domain queries (`<= 0.0108`) still short-circuit without an LLM call.

2. Improve Grounded Completeness & Zero-Rule Handling (`src/generator.py`):
   - Update the system prompt (keeping it completely general—no hardcoded document IDs or specific questions) with two rules:
     a) Negative/Zero Policy Rules: When retrieved policies explicitly prohibit something or state zero allowance (e.g., "not permitted"), mark `answerable: true` and state the rule along with any stated exceptions.
     b) Policy Completeness: Include all directly relevant conditions, exceptions, reductions, and coupled prerequisites found in the retrieved passages, and cite every retrieved document that supports any part of the answer.

3. Dual API Key Support for Evaluation (`eval/run_eval.py` & `.env.example`):
   - Update `eval/run_eval.py` so the LLM-as-a-Judge uses `GEMINI_API_KEY2` (falling back to `GEMINI_API_KEY` if unset) so judge calls do not compete with `/ask` generator rate limits. Add `GEMINI_API_KEY2=` to `.env.example`.

4. Run `v2` Evaluation:
   - Restart the FastAPI server with the `v2` changes and run `eval/run_eval.py` saving results to `data/processed/eval_v2.json`. Print the `v2` metrics table and compare against `v1`.
```

- **What I got back:** Updated threshold, general prompt rules, dual-key judge client, and `data/processed/eval_v2.json` (`0.9000` correctness, `0.9333` citation accuracy, `0.8333` refusal precision).
- **What I kept, changed or rejected, and why:** Kept all code changes; later removed `.env.example` again because I wanted `.env` managed strictly locally.

### Prompt 6: Pytest verification suite (`ai_logs/7_testing.md`)

```text
eval v2 looks great (90% correctness). 

Now let's do Step 7: write tests/test_app.py using pytest and FastAPI TestClient to test our ingestion (25 files parsed, HR-01 superseded by HR-02, intact tables), refusal logic (unanswerable returns answerable=false and empty citations), and GET /health + POST /ask endpoints. Run pytest after creating it to make sure all tests pass.
```

- **What I got back:** `tests/test_app.py` with 10 (later 12) unit, contract, memory, and live end-to-end tests passing under `pytest -v`.
- **What I kept, changed or rejected, and why:** Kept all tests and verified `load_dotenv()` ran at module import so the live end-to-end test executed instead of skipping.

### Prompt 7: Streamlit UI & UX refinement (`ai_logs/9_ui.md` & `ai_logs/10_debugging.md`)

```text
i created src/ui.py file for streamlit ui for user interacation with chatbot. when user throw a query you should give the response with citation. also manage the seassion id, state. you can add new chat button and delete the chat button. 

UI should be professional, clean and user friendly.
```

Followed by:

```text
In UI, Sidebar have seperate button of Delete chat. so, remove it make the chat have delete icon for delete chat(with alert dialog box).
```

- **What I got back:** `src/ui.py` with session-backed multi-chat history, expandable citations, hidden internal `Session & Backend` debug controls, and a per-chat `🗑` icon triggering `@st.dialog("Delete conversation?")`.
- **What I kept, changed or rejected, and why:** Rejected the initial sidebar `Session & Backend` box and top-level `Delete Chat` button because they cluttered the end-user UI; verified the dialog flow via `AppTest`.

### Prompt 8: Hardened anti-hallucination & guardrail prompt (`ai_logs/10_debugging.md`)

```text
System prompt: 
"""
You are PolicyPal, the internal company policy assistant for Brightline Systems. Your sole function is to answer employee questions about company HR, IT, Travel, and Finance policies using ONLY the verified excerpts inside <retrieved_context>.
...
```

- **What I got back:** Replaced the prompt in `src/generator.py` with the XML-tagged `<conversation_history>`, `<retrieved_context>`, and `<user_question>` template and verified prompt-injection refusal.
- **What I kept, changed or rejected, and why:** Kept verbatim, fixing only the closing quote typo from the pasted prompt (`""` → `"""`).

---

## Where the AI was wrong or suboptimal (4 cases)

### Case 1: Embedding retry logic did not survive free-tier 100/min quota (`c5cd3db`)

- **What the AI produced:** `src/embed.py` originally used `tenacity` exponential backoff capped at `30s` with `batch_size=32`, which burned all retries before the Gemini API's 60-second window reset on batch 4/4 (chunks 97–128 out of 152).
- **How I noticed:** `python -m src.ingest` failed with `429 RESOURCE_EXHAUSTED` (`Please retry in 47.741918489s`).
- **What I did:** Had the agent parse the server's `retryDelay` from the `APIError` message (sleeping `delay + 2s`) and switch to `batch_size=50`.
- **Commit(s):** `c5cd3db`

### Case 2: Generated code targeted deprecated `gemini-2.5-flash` (`db41249`)

- **What the AI produced:** Initial `src/generator.py` defaulted `DEFAULT_GEN_MODEL` to `"gemini-2.5-flash"`, which returned `404 NOT_FOUND` for this API key.
- **How I noticed:** The 5-query verification run crashed on the first generation call with `This model models/gemini-2.5-flash is no longer available to new users. Please update your code to use models/gemini-3.5-flash-lite`.
- **What I did:** Updated `DEFAULT_GEN_MODEL` to `"gemini-3.5-flash-lite"` and re-ran all 5 verification queries (`5/5` passed).
- **Commit(s):** `db41249`

### Case 3: Eval subprocess pipe deadlock & overly strict `0.25` retrieval gate (`611c6ba` → `80aa46d`)

- **What the AI produced:** `eval/run_eval.py --start-server` launched `uvicorn` with `stdout=subprocess.PIPE` without draining it (deadlocking mid-run), while `DEFAULT_SCORE_THRESHOLD = 0.25` in `src/retriever.py` rejected valid question `P27` (`top_rerank_score = 0.0282`). Also, single-key usage during evals hit rate/quota pressure.
- **How I noticed:** The first `eval_v1` run hung after model load; after fixing the pipe to `DEVNULL` and inspecting `eval_v1.json`, `P27` showed `ret@6=True` but failed at Layer 1.
- **What I did:** Redirected subprocess output cleanly, calibrated Layer 1 cutoff to `0.015`, added negative-rule & completeness instructions in `src/generator.py`, and provisioned a second Google AI Studio project (`policypal2`) as `GEMINI_API_KEY2` for the judge.
- **Commit(s):** `611c6ba`, `80aa46d`

### Case 4: Cluttered UI defaults, `.env.example` re-creation, and `langsmith` `uuid-utils` incompatibility (`e753211`, `ce51992`, `0feff27`)

- **What the AI produced:** (1) Initial `src/ui.py` exposed raw `Active ID`, `API URL`, and a separate top `Delete Chat` button; (2) during `v2` and LangSmith edits, the agent recreated `.env.example` even though I had intentionally deleted it; (3) installing `langsmith --no-deps` with latest `uuid-utils==1.3.0` caused `TypeError: uuid7() got an unexpected keyword argument 'timestamp'` at runtime.
- **How I noticed:** Reviewed the rendered Streamlit UI screenshot, noticed `.env.example` reappearing in the workspace, and saw the `500 Internal Server Error` traceback during live LangSmith trace testing.
- **What I did:** Instructed the agent to hide the `Session & Backend` panel, move deletion to a per-chat `🗑` icon with an alert dialog, delete `.env.example` permanently, and pin `uuid-utils==0.20.0` (`<1.0,>=0.12.0`).
- **Commit(s):** `e753211`, `ce51992`, `0feff27`

---

## Something I wrote or rewrote myself

- **Multi-project API key setup (`.env`), starter scaffolding, and guardrail prompt design:** I personally created the two Google AI Studio projects (`policypal` and `policypal2`) to work around Gemini's one-key-per-project free-tier limit during evaluation, managed `.env` (including LangSmith agent ID, endpoint, and environment keys) manually so no secrets ever entered AI-generated templates or Git history, created the initial file entrypoints (`Makefile`, `requirements.txt`, `src/ingest.py`, `src/embed.py`, `src/ui.py`), authored the final XML-isolated `SYSTEM_PROMPT` / `USER_PROMPT_TEMPLATE` guardrails, and maintained the chronological prompt logs in [ai_logs/](ai_logs/).
