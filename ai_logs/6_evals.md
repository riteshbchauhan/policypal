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