# PolicyPal: AIML Intern Take-Home Assignment

**Time allowed:** 48 hours from when you receive this folder. Plan for about 12 to 16 hours of real work.
**AI use:** any LLM or AI coding tool is allowed, and expected.

---

## 1. What we are testing

You have 48 hours to design and build a working document question-answering assistant, using any LLM or AI coding tool you like. We expect you to use AI heavily. We are not testing whether you can write every line by hand.

We are testing two things:

1. **Working with an LLM.** Can you break a problem down, steer the model, catch its mistakes, and end up with something that actually works?
2. **Engineering judgement.** Can you choose and defend an architecture, measure whether it works, and explain every part of what you submit?

A small, well-measured system you fully understand scores higher than a large one you cannot explain.

## 2. The problem

Brightline Systems, a fictional 300-person company, keeps its HR, IT, travel and finance policies in 25 documents. Employees keep asking the same questions in Slack, for example "Can I expense a hotel upgrade?" or "How many WFH days do I get in my notice period?"

Build **PolicyPal**: a service that answers employee questions from these documents only, cites the passage each answer relies on, and says so when the documents do not hold the answer.

## 3. What's in this folder

```
PolicyPal_TakeHome/
├── README.md                    <- this brief
├── SUBMISSION_CHECKLIST.md      <- tick this off before you submit
├── .env.example                 <- template for your API keys (never commit a real .env)
├── corpus/                      <- 25 policy documents: 10 PDF, 7 DOCX, 8 Markdown
├── eval/
│   ├── questions_public.jsonl   <- 30 questions with reference answers
│   └── FORMAT.md                <- question file format and the required API contract
└── templates/                   <- starting skeletons for the documents you must submit
    ├── ARCHITECTURE.md
    ├── AI_USAGE.md
    └── EVAL_REPORT.md
```

The documents are realistic, not clean. Some overlap or summarise each other, some are older than others, a few contain tables, and some questions cannot be answered from them. Working out how to handle this is the main part of the assignment.

We will also run a **hidden set of 40 more questions**, in the same format, against your system.

## 4. Requirements

The core requirements decide whether you pass. Do stretch goals only after the core works and has been measured.

### Core (required)

1. **Ingestion pipeline.** Parse all three file types, chunk them, embed them and store them in a vector store. The chunking strategy is your choice, and you must justify it.
2. **Retrieval.** Return the most relevant chunks for a question. When documents disagree, your system must give the currently valid answer.
3. **Grounded generation.** Answer only from retrieved text. Give inline citations (document ID plus section or page). Refuse clearly when the answer is not in the corpus.
4. **API.** `POST /ask` as specified in `eval/FORMAT.md`. One command runs it: `docker compose up` or `make run`.
5. **Evaluation harness.** One script runs any questions file through the system and reports at least: retrieval hit rate at k, answer correctness, citation accuracy and refusal precision/recall. Use an LLM judge, a heuristic or both, and explain why.
6. **Tests.** Unit tests for chunking and the API contract, and at least one end-to-end test.

### Stretch (optional, pick at most two)

- Hybrid search (BM25 + vectors) or a reranker, with before/after numbers.
- Structured table extraction, with numbers on the table questions.
- A minimal chat UI (Streamlit, Gradio or similar) that shows the cited sources.
- Cost and latency per question, plus one change that reduces either.
- Conversation memory for follow-up questions.

Any LLM, embedding model or vector database is allowed, hosted or local. Free options work fine, for example a local model through Ollama or a provider's free tier. If you use a paid API, state the cost of one full eval run.

## 5. Deliverables

Submit **one Git repository link** (public, or shared with us) within 48 hours. Keep your full commit history and do not squash it. We read the history.

| File / item | What it must contain |
| --- | --- |
| `README.md` | Setup in 5 commands or fewer, how to run the eval, the results table, known limitations, assumptions you made |
| `ARCHITECTURE.md` | A diagram of the components, each key decision with one rejected alternative and the reason (chunking, embeddings, store, prompt, refusal logic, handling of conflicting documents), and what you would change for 10,000 documents |
| `AI_USAGE.md` | Which tools and models you used and for what. Your 5 to 10 most important prompts, verbatim. At least 3 cases where the AI was wrong or suboptimal: how you noticed and what you did. One part you deliberately wrote or rewrote yourself, and why |
| `EVAL_REPORT.md` | Metrics on the public set, at least one iteration with before/after numbers, and an analysis of 5 failure cases |
| `ai_logs/` (optional, valued) | Exported chat logs or agent session logs |
| Demo video | 5 minutes or less (Loom, Google Drive or similar): one answerable, one cross-document and one unanswerable question, then the eval running. Put the link in your README |

Skeletons for the three Markdown documents are in `templates/`. Copy them into your repository and fill them in.

Write `AI_USAGE.md` honestly. We do not deduct marks for heavy AI use. We do deduct them when the log does not match the code or the commit history.

## 6. Rules

- **Allowed:** any LLM, coding assistant, agent, library, framework or documentation.
- **Not allowed:** help from another person, or copying a complete end-to-end RAG template repository. Libraries such as LangChain or LlamaIndex are fine, but you must be able to explain what they do underneath.
- **Do not hardcode** answers or tune prompts to individual public questions. The hidden set will show it.
- **Never commit API keys.** Use `.env.example`.
- **Questions:** email us in the first 24 hours. If something is ambiguous, make an assumption and record it in your README. That counts in your favour.
- **Follow-up:** a 60-minute call where you walk through the code live and make a small change to it. You may use AI during that call, with your screen shared.

## 7. How we assess

Roughly in this order of weight: architecture and design decisions, effective use of the LLM, rigour of your evaluation, how your system does on the hidden set, code quality and tests, and how well you can explain and change your own code in the follow-up call.

Good luck. We are looking forward to seeing how you think.
