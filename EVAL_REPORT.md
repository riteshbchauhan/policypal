# Evaluation Report

Evaluated on 30 questions in `eval/questions_public.jsonl` via `eval/run_eval.py` (`POST /ask`).

---

## 1. Visual Summary (`v1` -> `v2` -> `v3` -> `v4`)

```text
+---------------------------------------------------------------------------------------------------+
|  METRIC                  v1 BASELINE    v2 TUNED     v3 MERGED    v4 DRAFT+MERGE  (0% ──────► 100%) |
+---------------------------------------------------------------------------------------------------+
|  Retrieval Hit Rate @6     100.0%        100.0%       100.0%       100.0%         ████████████████████ |
|  Answer Correctness         80.0%         90.0%        90.0%        93.3%         ██████████████████▋░ |
|  Citation Accuracy          90.0%         93.3%        96.7%        96.7%         ███████████████████▎ |
|  Refusal Precision          71.4%         83.3%       100.0%       100.0%         ████████████████████ |
|  Refusal Recall            100.0%        100.0%       100.0%       100.0%         ████████████████████ |
+---------------------------------------------------------------------------------------------------+
```

---

## 2. Public Set Results (`v1` -> `v2` -> `v3` -> `v4`)

```text
  [v1 BASELINE]
  ├── Retrieval Hit Rate @6 : 1.0000 (25/25)
  ├── Answer Correctness    : 0.8000 (24/30)
  ├── Citation Accuracy     : 0.9000 (27/30)
  ├── Refusal Precision     : 0.7143 (5/7)
  ├── Refusal Recall        : 1.0000 (5/5)
  ├── Avg Latency           : 4.169s
  └── Cost per Run          : $0.003934

         │
         ▼  (Tuned Layer 1 threshold + Grounding prompt + Dual API key)

  [v2 TUNED]
  ├── Retrieval Hit Rate @6 : 1.0000 (25/25)
  ├── Answer Correctness    : 0.9000 (27/30)  [+10.0%]
  ├── Citation Accuracy     : 0.9333 (28/30)  [+3.3%]
  ├── Refusal Precision     : 0.8333 (5/6)    [+11.9%]
  ├── Refusal Recall        : 1.0000 (5/5)
  ├── Avg Latency           : 4.787s
  └── Cost per Run          : $0.004485

         │
         ▼  (Coupled chunk merging MERGE_MAX_CHARS=780 + BM25 acronym expansion)

  [v3 MERGED CHUNKS (75)]
  ├── Retrieval Hit Rate @6 : 1.0000 (25/25)
  ├── Answer Correctness    : 0.9000 (27/30)
  ├── Citation Accuracy     : 0.9667 (29/30)  [+3.4% vs v2]
  ├── Refusal Precision     : 1.0000 (5/5)    [+16.7% vs v2]
  ├── Refusal Recall        : 1.0000 (5/5)
  ├── Avg Latency           : 6.705s
  └── Cost per Run          : $0.004373

         │
         ▼  (Extract-then-answer _GroundedDraft JSON schema in src/generator.py)

  [v4 EXTRACT-THEN-ANSWER]
  ├── Retrieval Hit Rate @6 : 1.0000 (25/25)
  ├── Answer Correctness    : 0.9333 (28/30)  [+3.3% vs v3, +13.3% vs v1]
  ├── Citation Accuracy     : 0.9667 (29/30)
  ├── Refusal Precision     : 1.0000 (5/5)
  ├── Refusal Recall        : 1.0000 (5/5)
  ├── Avg Latency           : 6.216s
  └── Cost per Run          : $0.004729
```

---

## 3. Accuracy by Question Type

```text
+----------------------------------------------------------------------------------------+
|  TYPE           COUNT   v1 PASS   v2 PASS   v3 PASS   v4 PASS   v4 ACC    CITATION ACC |
+----------------------------------------------------------------------------------------+
|  single          16     10/16     13/16     13/16     14/16      87.5%      100.0%     |
|  cross_doc        4      4/4       4/4       4/4       4/4      100.0%       75.0%     |
|  table            3      3/3       3/3       3/3       3/3      100.0%      100.0%     |
|  conflict         2      2/2       2/2       2/2       2/2      100.0%      100.0%     |
|  unanswerable     5      5/5       5/5       5/5       5/5      100.0%      100.0%     |
+----------------------------------------------------------------------------------------+
```

---

## 4. What Changed Between Versions & Why

```text
  1. Layer 1 Cutoff Lowered (0.25 -> 0.015) in src/retriever.py
     ├── Why    : P27 scored 0.0282 on Cross-Encoder and got blocked early,
     │            while 4/5 unanswerable queries scored <= 0.0108.
     └── Impact : Fixed P27; Layer 2 still caught P11 (0.2276).
                  Refusal precision jumped 71.4% -> 83.3%.

  2. Negative-Rule & Completeness Prompt Rules in src/generator.py
     ├── Why    : v1 dropped secondary conditions (P09 breakfast cut,
     │            P19 vendor gift declaration & cash ban).
     └── Impact : Fixed P09 & P19. Answer correctness jumped 80.0% -> 90.0%.

  3. Dual API Key Support (GEMINI_API_KEY2) in eval/run_eval.py
     ├── Why    : Judge and /ask shared one free-tier quota in v1 (429 stalls).
     └── Impact : Eliminated rate-limit stalls during v2/v3 evaluations.

  4. Coupled Chunk Merging (MERGE_MAX_CHARS=780) & Acronym Expansion (v3)
     ├── Why    : Micro-chunks buried HR-03 notice rules (P04) and split coupled
     │            sections (IT-02 Passwords+MFA, TR-02 Rates+Reductions).
     └── Impact : Fixed P04; refusal precision hit 100.0% (0 false refusals)
                  and citation accuracy rose 93.3% -> 96.7% (75 balanced chunks).

  5. Extract-Then-Answer _GroundedDraft JSON Schema (v4)
     ├── Why    : Small/lite models wrote short literal answers before extracting
     │            secondary conditions from merged chunks (P09 breakfast cut).
     └── Impact : Extracting key_facts_and_conditions first fixed P09, lifting
                  answer correctness 90.0% -> 93.3% (28/30) at 6.216s avg latency.
```

---

## 5. Failure Analysis (5 Cases)

```text
  [Case 1: P27] "Can I claim the fee for a certification exam that I failed?"
  ├── Expected   : No; reimbursed only if passed (FN-04)
  ├── Got        : v1 refused at Layer 1 (0.0282 < 0.25) | v2 PASSED
  ├── Root Cause : Threshold (v1) - Antonym phrasing scored 0.0282 despite rank 1 hit
  └── Fix        : FIXED IN v2 - Lowered Layer 1 cutoff to 0.015

  [Case 2: P04] "How many WFH days do I get during my notice period?"
  ├── Expected   : None; not permitted except HRBP-approved medical grounds (HR-03)
  ├── Got        : v2 refused at Layer 2 | v3 PASSED (HR-03 rank 1)
  ├── Root Cause : Retrieval (v2) - HR-04 ranked 1-2 above HR-03 (rank 3)
  └── Fix        : FIXED IN v3 - Merged HR-03 sections & expanded WFH <-> work from home

  [Case 3: P02] "Can I expense a hotel room upgrade on a business trip?"
  ├── Expected   : No; overage needs L5+ pre-approval with business reason (TR-01, FN-01)
  ├── Got        : Said upgrades aren't reimbursable (TR-01, FN-01), skipped L5 rule
  ├── Root Cause : Generation - Stopped at yes/no bullet, missed adjacent overage rule
  └── Fix        : Prompt LLM to include adjacent approval/overage exceptions

  [Case 4: P12] "What is the minimum password length?"
  ├── Expected   : 14 characters; MFA is also mandatory (IT-02)
  ├── Got        : Answered 14 characters (IT-02), omitted MFA
  ├── Root Cause : Generation - Answered from Passwords section, ignored MFA line
  └── Fix        : Merge short coupled security rules or prompt for prerequisites

  [Case 5: P08] "Can I use my L&D allowance while on probation?"
  ├── Expected   : No; starts on confirmation; probation is 6 months (FN-04, HR-10)
  ├── Got        : Answered No (FN-04), skipped 6-month probation & HR-10 citation
  ├── Root Cause : Generation - FN-04 answered alone, so LLM skipped HR-10 (rank 5)
  └── Fix        : Prompt LLM to include baseline definitions when retrieved
```

---

## 6. Evaluation Method

```text
  * Retrieval Hit Rate @6 : Fraction of 25 answerable queries where all source_docs
                            appear in top-6 retrieved chunks.
  * Answer Correctness    : Unanswerable (5) -> answerable == false & citations == [].
                            Answerable (25)  -> gemini-3.5-flash-lite judge (temp=0.0)
                            comparing facts vs reference_answer (100% human-verified).
  * Citation Accuracy     : Answerable -> all source_docs in citations[].doc_id.
                            Unanswerable -> citations == [].
  * Refusal P / R         : Precision = TP / (TP + FP), Recall = TP / (TP + FN)
                            where positive class = refusal.
  * Latency & Cost        : Mean POST /ask seconds; token cost from judge metadata
                            + estimated /ask tokens ($0.075/1M in, $0.30/1M out).
```