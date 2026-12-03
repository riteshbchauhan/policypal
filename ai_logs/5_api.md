# Session: APIs
- **Tool / Model:** Google Antigravity 
- **Date:** 2026-12-03

---

## Prompt 1: APIs
```text
Step 4 all 5 test cases passed. 

Now let's do Step 5: create src/api.py using FastAPI. 

Load the retriever and generator once at startup (lifespan) so requests stay fast. 

Expose GET /health returning HTTP 200 once the index is loaded, and POST /ask accepting {"question": "..."} and returning the exact JSON schema from eval/FORMAT.md (answer, citations, answerable). 

Then test both endpoints locally to confirm they return 200 OK in under 30 seconds.