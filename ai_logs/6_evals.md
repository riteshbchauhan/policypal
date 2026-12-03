# Session: Evaluation Harness & Iterative Optimization (v1 -> v2)
- **Tool / Model:** Google Antigravity 
- **Date:** 2026-12-03

---

## Prompt 1: Evals
```text
Now let's build Step 6: Evaluation Harness & Iterative Optimization (v1 -> v2)

write eval/run_eval.py (and eval/init.py) so eval/questions_public.jsonl hits our local FastAPI `/ask` endpoint and grades all 30 questions.

Use Gemini (gemini-3.5-flash-lite) or you can use any gemini model that are not deprected or you can use gemini model in loop so, free tier can not heat the limit. 

to score answer correctness against reference_answer, and compute retrieval hit rate @6, citation accuracy, refusal precision/recall, average latency, estimated cost, and a breakdown by question type (`single`, `cross_doc`, `table`, `conflict`, `unanswerable`). Save the results to `data/processed/eval_v1.json` and run it now so we can see our baseline scores and any failed cases.

## Prompt 2: Eval V2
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