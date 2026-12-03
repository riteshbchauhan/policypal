"""Evaluation harness for PolicyPal.

Runs any JSONL file matching ``eval/FORMAT.md`` against the local FastAPI
``POST /ask`` endpoint, computes Retrieval Hit Rate @6, LLM-judged Answer
Correctness, Citation Accuracy, Refusal Precision/Recall, latency, estimated
cost, and per-type breakdowns, and saves the full report to JSON.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import httpx
from dotenv import load_dotenv
from google import genai
from google.genai import errors, types
from pydantic import BaseModel, Field

from src.embed import DEFAULT_CHUNKS_PATH, DEFAULT_EMBEDDINGS_PATH
from src.retriever import PolicyRetriever

DEFAULT_QUESTIONS_PATH = Path("eval/questions_public.jsonl")
DEFAULT_OUTPUT_PATH = Path("data/processed/eval_v1.json")
DEFAULT_API_URL = "http://127.0.0.1:8000"
DEFAULT_JUDGE_MODELS = ["gemini-3.5-flash-lite"]

# Approximate per-1M token USD rates for Flash-Lite tier (used for cost reporting).
INPUT_COST_PER_1M_USD = 0.075
OUTPUT_COST_PER_1M_USD = 0.30
_RETRY_IN_RE = re.compile(r"retry in (\d+(?:\.\d+)?)s", re.IGNORECASE)


class JudgeVerdict(BaseModel):
    """Structured LLM judge decision for answer correctness."""

    correct: bool = Field(..., description="True if predicted answer matches all key facts in reference_answer.")
    reason: str = Field(..., description="Brief 1-sentence justification.")


JUDGE_SYSTEM_PROMPT = """You are a strict grading judge for a company policy Q&A system.
Compare the system's Predicted Answer against the Reference Answer for the given Question.

Mark `correct = true` ONLY if the Predicted Answer states all key facts, numbers, conditions, and conclusions in the Reference Answer without contradicting them.
Wording and formatting (including inline citations like [TR-01, ...]) may differ.
Mark `correct = false` if key numbers, conditions, or conclusions are missing, wrong, or contradicted, or if the system wrongly refused an answerable question."""


def _get_genai_client() -> genai.Client:
    load_dotenv()
    api_key = os.getenv("GEMINI_API_KEY2") or os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise RuntimeError("Missing GEMINI_API_KEY2, GEMINI_API_KEY, or GOOGLE_API_KEY for LLM judge.")
    return genai.Client(api_key=api_key)


def _judge_answer(
    client: genai.Client,
    models: list[str],
    question: str,
    reference_answer: str,
    predicted_answer: str,
    call_index: int,
    max_attempts: int = 5,
) -> tuple[JudgeVerdict, int, int]:
    """Grade predicted answer against reference answer, rotating models and honoring 429 delays."""
    prompt = (
        f"Question: {question}\n\n"
        f"Reference Answer: {reference_answer}\n\n"
        f"Predicted Answer: {predicted_answer}"
    )
    config = types.GenerateContentConfig(
        system_instruction=JUDGE_SYSTEM_PROMPT,
        temperature=0.0,
        response_mime_type="application/json",
        response_schema=JudgeVerdict,
    )

    last_exc: Exception | None = None
    for attempt in range(max_attempts):
        model = models[(call_index + attempt) % len(models)]
        try:
            resp = client.models.generate_content(
                model=model,
                contents=prompt,
                config=config,
            )
            usage = getattr(resp, "usage_metadata", None)
            in_tok = int(getattr(usage, "prompt_token_count", 0) or 0)
            out_tok = int(getattr(usage, "candidates_token_count", 0) or 0)

            if resp.parsed is not None and isinstance(resp.parsed, JudgeVerdict):
                return resp.parsed, in_tok, out_tok
            if resp.text:
                return JudgeVerdict.model_validate_json(resp.text), in_tok, out_tok
            raise RuntimeError("Empty judge response.")
        except errors.APIError as exc:
            last_exc = exc
            if exc.code in (429, 500, 503) and attempt + 1 < max_attempts:
                match = _RETRY_IN_RE.search(str(exc))
                delay = float(match.group(1)) + 2.0 if match else min(60.0, 5.0 * (2**attempt))
                print(f"  [Judge {model} API {exc.code}] sleeping {delay:.1f}s...", flush=True)
                time.sleep(delay)
                continue
            raise

    assert last_exc is not None
    raise last_exc


def _wait_for_health(base_url: str, timeout_s: float = 90.0) -> None:
    deadline = time.perf_counter() + timeout_s
    while time.perf_counter() < deadline:
        try:
            r = httpx.get(f"{base_url}/health", timeout=2.0)
            if r.status_code == 200:
                return
        except Exception:
            pass
        time.sleep(0.5)
    raise RuntimeError(f"API at {base_url} did not become healthy within {timeout_s}s.")


def _load_questions(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if stripped:
            rows.append(json.loads(stripped))
    return rows


def _estimate_ask_tokens(question: str, answer: str, num_context_chunks: int = 6) -> tuple[int, int]:
    """Estimate /ask prompt + completion tokens when API response omits token counts."""
    # ~1700 chars system prompt + ~6 * 700 chars context + question (~4 chars/token)
    est_in = (1700 + num_context_chunks * 700 + len(question)) // 4
    est_out = max(25, (len(answer) + 180) // 4)
    return est_in, est_out


def run_evaluation(
    questions_path: Path = DEFAULT_QUESTIONS_PATH,
    output_path: Path = DEFAULT_OUTPUT_PATH,
    api_url: str = DEFAULT_API_URL,
    judge_models: list[str] | None = None,
    start_server: bool = False,
    top_k: int = 6,
) -> dict[str, Any]:
    """Run all questions against POST /ask and compute all evaluation metrics."""
    questions = _load_questions(questions_path)
    models = judge_models or DEFAULT_JUDGE_MODELS
    judge_client = _get_genai_client()

    retriever: PolicyRetriever | None = None
    if DEFAULT_CHUNKS_PATH.exists() and DEFAULT_EMBEDDINGS_PATH.exists():
        retriever = PolicyRetriever(
            chunks_path=DEFAULT_CHUNKS_PATH,
            embeddings_path=DEFAULT_EMBEDDINGS_PATH,
            top_k=top_k,
        )

    server_proc: subprocess.Popen[str] | None = None
    try:
        if start_server:
            host_port = api_url.replace("http://", "").replace("https://", "").split("/")[0]
            host, _, port_str = host_port.partition(":")
            port = port_str or "8000"
            server_proc = subprocess.Popen(
                [sys.executable, "-m", "uvicorn", "src.api:app", "--host", host, "--port", port],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.STDOUT,
            )

        _wait_for_health(api_url)
        print(
            f"Connected to {api_url} | Evaluating {len(questions)} questions from {questions_path}...",
            flush=True,
        )

        results: list[dict[str, Any]] = []
        total_ask_in_tok = 0
        total_ask_out_tok = 0
        total_judge_in_tok = 0
        total_judge_out_tok = 0

        for idx, item in enumerate(questions):
            qid = item["id"]
            q_text = item["question"]
            ref_ans = item["reference_answer"]
            expected_docs = [d.upper() for d in item.get("source_docs", [])]
            expected_answerable = bool(item["answerable"])
            q_type = item.get("type", "unknown")

            # 1. Measure retrieval hit rate @k directly on top-k retrieved chunks.
            retrieved_docs: list[str] = []
            top_rerank_score: float | None = None
            if retriever is not None:
                ret = retriever.retrieve(q_text, top_k=top_k)
                retrieved_docs = [c.doc_id.upper() for c in ret.chunks]
                top_rerank_score = round(ret.top_score, 4)

            if expected_answerable and expected_docs:
                ret_hit_all = all(doc in retrieved_docs for doc in expected_docs)
                ret_hit_any = any(doc in retrieved_docs for doc in expected_docs)
            else:
                ret_hit_all = None
                ret_hit_any = None

            # 2. Call POST /ask over HTTP.
            t0 = time.perf_counter()
            resp = httpx.post(
                f"{api_url}/ask",
                json={"question": q_text},
                timeout=90.0,
            )
            latency_s = time.perf_counter() - t0
            resp.raise_for_status()
            payload = resp.json()

            pred_answer = payload["answer"]
            pred_citations = payload.get("citations", [])
            pred_answerable = bool(payload["answerable"])
            cited_docs = [str(c["doc_id"]).upper() for c in pred_citations if c.get("doc_id")]

            if pred_answerable:
                est_in, est_out = _estimate_ask_tokens(q_text, pred_answer, num_context_chunks=top_k)
                total_ask_in_tok += est_in
                total_ask_out_tok += est_out

            # 3. Citation accuracy.
            if expected_answerable:
                citation_match = (
                    pred_answerable
                    and len(cited_docs) > 0
                    and all(doc in cited_docs for doc in expected_docs)
                )
            else:
                citation_match = (not pred_answerable) and (len(cited_docs) == 0)

            # 4. Answer correctness via deterministic refusal check + Gemini LLM judge.
            if not expected_answerable:
                if not pred_answerable and len(cited_docs) == 0:
                    correct = True
                    judge_reason = "Correctly refused unanswerable question with empty citations."
                else:
                    correct = False
                    judge_reason = "Failed to refuse unanswerable question or returned citations."
            elif not pred_answerable:
                correct = False
                judge_reason = "False refusal on an answerable question."
            else:
                verdict, j_in, j_out = _judge_answer(
                    judge_client,
                    models,
                    q_text,
                    ref_ans,
                    pred_answer,
                    call_index=idx,
                )
                correct = verdict.correct
                judge_reason = verdict.reason
                total_judge_in_tok += j_in
                total_judge_out_tok += j_out

            status_tag = "PASS" if (correct and citation_match) else "FAIL"
            print(
                f"[{idx + 1:02d}/{len(questions)}] {qid} ({q_type:12s}) | {status_tag} | "
                f"correct={correct} | cite={citation_match} | ret@{top_k}={ret_hit_all} | {latency_s:.2f}s",
                flush=True,
            )

            results.append(
                {
                    "id": qid,
                    "type": q_type,
                    "question": q_text,
                    "expected_answerable": expected_answerable,
                    "expected_docs": expected_docs,
                    "reference_answer": ref_ans,
                    "predicted_answerable": pred_answerable,
                    "predicted_answer": pred_answer,
                    "cited_docs": cited_docs,
                    "citations": pred_citations,
                    "retrieved_docs_top_k": retrieved_docs,
                    "top_rerank_score": top_rerank_score,
                    "retrieval_hit_all": ret_hit_all,
                    "retrieval_hit_any": ret_hit_any,
                    "citation_accurate": citation_match,
                    "answer_correct": correct,
                    "judge_reason": judge_reason,
                    "latency_s": round(latency_s, 3),
                }
            )

        # Aggregate metrics.
        n_total = len(results)
        answerable_rows = [r for r in results if r["expected_answerable"]]
        unanswerable_rows = [r for r in results if not r["expected_answerable"]]

        ret_hits_all = [r["retrieval_hit_all"] for r in answerable_rows if r["retrieval_hit_all"] is not None]
        ret_hits_any = [r["retrieval_hit_any"] for r in answerable_rows if r["retrieval_hit_any"] is not None]

        # Refusal metrics (positive class = unanswerable refused).
        tp = sum(1 for r in unanswerable_rows if not r["predicted_answerable"])
        fn = sum(1 for r in unanswerable_rows if r["predicted_answerable"])
        fp = sum(1 for r in answerable_rows if not r["predicted_answerable"])
        refusal_precision = tp / (tp + fp) if (tp + fp) > 0 else 1.0
        refusal_recall = tp / (tp + fn) if (tp + fn) > 0 else 1.0

        by_type_counts: dict[str, dict[str, Any]] = defaultdict(
            lambda: {"count": 0, "correct": 0, "citation_accurate": 0, "retrieval_hit_all": 0}
        )
        for r in results:
            b = by_type_counts[r["type"]]
            b["count"] += 1
            b["correct"] += int(r["answer_correct"])
            b["citation_accurate"] += int(r["citation_accurate"])
            if r["retrieval_hit_all"]:
                b["retrieval_hit_all"] += 1

        by_type = {
            t: {
                "count": d["count"],
                "correct": d["correct"],
                "accuracy": round(d["correct"] / d["count"], 4),
                "citation_accuracy": round(d["citation_accurate"] / d["count"], 4),
            }
            for t, d in by_type_counts.items()
        }

        ask_cost_usd = (
            (total_ask_in_tok / 1_000_000) * INPUT_COST_PER_1M_USD
            + (total_ask_out_tok / 1_000_000) * OUTPUT_COST_PER_1M_USD
        )
        judge_cost_usd = (
            (total_judge_in_tok / 1_000_000) * INPUT_COST_PER_1M_USD
            + (total_judge_out_tok / 1_000_000) * OUTPUT_COST_PER_1M_USD
        )

        summary = {
            "total_questions": n_total,
            "retrieval_hit_rate_at_6": round(sum(ret_hits_all) / len(ret_hits_all), 4) if ret_hits_all else None,
            "retrieval_any_doc_hit_rate_at_6": round(sum(ret_hits_any) / len(ret_hits_any), 4) if ret_hits_any else None,
            "answer_correctness": round(sum(r["answer_correct"] for r in results) / n_total, 4),
            "citation_accuracy": round(sum(r["citation_accurate"] for r in results) / n_total, 4),
            "answerable_citation_accuracy": round(
                sum(r["citation_accurate"] for r in answerable_rows) / len(answerable_rows), 4
            ) if answerable_rows else None,
            "refusal_precision": round(refusal_precision, 4),
            "refusal_recall": round(refusal_recall, 4),
            "refusal_counts": {"tp": tp, "fp": fp, "fn": fn},
            "avg_latency_s": round(sum(r["latency_s"] for r in results) / n_total, 3),
            "estimated_cost_usd": {
                "ask_estimated_usd": round(ask_cost_usd, 6),
                "judge_actual_tokens_usd": round(judge_cost_usd, 6),
                "total_run_usd": round(ask_cost_usd + judge_cost_usd, 6),
                "ask_estimated_tokens": {"input": total_ask_in_tok, "output": total_ask_out_tok},
                "judge_tokens": {"input": total_judge_in_tok, "output": total_judge_out_tok},
            },
            "by_type": by_type,
        }

        report = {"summary": summary, "results": results}
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

        print("\n=== EVALUATION SUMMARY ===")
        print(json.dumps(summary, indent=2))
        failed = [r for r in results if not (r["answer_correct"] and r["citation_accurate"])]
        print(f"\nFailed / partial cases ({len(failed)}):")
        for r in failed:
            print(
                f"  - {r['id']} ({r['type']}): correct={r['answer_correct']}, "
                f"cite={r['citation_accurate']}, expected={r['expected_docs']}, "
                f"cited={r['cited_docs']}, ret={r['retrieved_docs_top_k']} | {r['judge_reason']}"
            )
        return report
    finally:
        if server_proc is not None:
            server_proc.terminate()
            server_proc.wait(timeout=10)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate PolicyPal against a JSONL question file.")
    parser.add_argument("--questions", type=Path, default=DEFAULT_QUESTIONS_PATH)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--url", type=str, default=DEFAULT_API_URL)
    parser.add_argument(
        "--judge-models",
        type=str,
        default=os.getenv("JUDGE_MODELS", ",".join(DEFAULT_JUDGE_MODELS)),
        help="Comma-separated Gemini model names to rotate across for judging.",
    )
    parser.add_argument(
        "--start-server",
        action="store_true",
        help="Automatically launch uvicorn src.api:app for the duration of the eval run.",
    )
    parser.add_argument("--top-k", type=int, default=6)
    args = parser.parse_args()

    models = [m.strip() for m in args.judge_models.split(",") if m.strip()]
    run_evaluation(
        questions_path=args.questions,
        output_path=args.output,
        api_url=args.url,
        judge_models=models,
        start_server=args.start_server,
        top_k=args.top_k,
    )


if __name__ == "__main__":
    main()
