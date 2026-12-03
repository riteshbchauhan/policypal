# Session: Testing the system
- **Tool / Model:** Google Antigravity 
- **Date:** 2026-12-03

---

## Prompt 1: test
```text
eval v2 looks great (90% correctness). 

Now let's do Step 7: write tests/test_app.py using pytest and FastAPI TestClient to test our ingestion (25 files parsed, HR-01 superseded by HR-02, intact tables), refusal logic (unanswerable returns answerable=false and empty citations), and GET /health + POST /ask endpoints. Run pytest after creating it to make sure all tests pass.