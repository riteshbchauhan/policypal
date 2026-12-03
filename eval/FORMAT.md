# Question file format and API contract

## Questions file (`questions_public.jsonl`)

One JSON object per line:

```json
{"id": "P03", "question": "What is the hotel limit per night for an L3 employee travelling to Bengaluru?", "reference_answer": "INR 7,500 per night (excluding taxes). Bengaluru is a Tier 1 city.", "source_docs": ["TR-01"], "answerable": true, "type": "table"}
```

| Field | Meaning |
| --- | --- |
| `id` | Question ID |
| `question` | The employee's question |
| `reference_answer` | A correct answer. Your wording can differ; the facts must match |
| `source_docs` | Document IDs (the prefix of each corpus file name, e.g. `TR-01`) that contain the answer. Empty when the question is unanswerable |
| `answerable` | `false` when the corpus does not contain the answer |
| `type` | `single`, `cross_doc`, `table`, `conflict` or `unanswerable`. A hint for your analysis only; the hidden set uses the same types, and your system receives only `question` |

## Required API

Your service must expose:

```
POST /ask
Content-Type: application/json

{"question": "Can I expense a hotel room upgrade?"}
```

Response (HTTP 200):

```json
{
  "answer": "No. Room upgrades are not reimbursable ... [TR-01, Section 5]",
  "citations": [
    {"doc_id": "TR-01", "section": "5. Hotels", "page": 1, "snippet": "Room upgrades, suites, and other premium room categories are not reimbursable."}
  ],
  "answerable": true
}
```

- `citations[].doc_id` is required and must use the document ID (e.g. `TR-01`). `section`, `page` and `snippet` are optional but valued; use `null` when not applicable.
- For unanswerable questions return `"answerable": false`, an answer that says the policies do not cover it, and an empty `citations` list.
- Also expose `GET /health` returning HTTP 200 when the service is ready.
- Our hidden-set runner calls `http://localhost:8000/ask` by default. Tell us in your README if your port differs.
- Keep the response time under 30 seconds per question.
