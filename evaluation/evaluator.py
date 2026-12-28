"""Evaluate LLM answers on the golden dataset with DeepEval GEval metrics.

Run from the project root:
    python -m evaluation.evaluator
"""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path

from deepeval import evaluate
from deepeval.evaluate.configs import AsyncConfig, CacheConfig, DisplayConfig
from deepeval.test_case import LLMTestCase

from .judge import OpenRouterJudge
from .metrics import METRIC_SPECS, build_metric

EVALUATION_DIR = Path(__file__).resolve().parent
SOURCE_FILE = EVALUATION_DIR / "source_text.txt"
DATASET_FILE = EVALUATION_DIR / "golden_dataset.txt"
REPORT_FILE = EVALUATION_DIR / "reports" / "latest.json"

SYSTEM_PROMPT = (
    "Answer the question using only the provided source text. "
    "Be concise and direct. If the source does not contain the answer, say you don't know."
)


def load_golden_dataset(path: Path = DATASET_FILE) -> list[dict[str, str]]:
    if not path.exists():
        raise FileNotFoundError(f"Golden dataset not found: {path}")
    cases: list[dict[str, str]] = []
    blocks = path.read_text(encoding="utf-8").split("\n\n")
    for line_number, block in enumerate(blocks, start=1):
        lines = [line.strip() for line in block.splitlines() if line.strip()]
        if not lines:
            continue
        if (
            len(lines) != 2
            or not lines[0].startswith("Q:")
            or not lines[1].startswith("Expected:")
        ):
            raise ValueError(
                f"Block {line_number} must contain one 'Q:' line and one 'Expected:' line."
            )
        question = lines[0][2:].strip()
        expected = lines[1][len("Expected:"):].strip()
        if not question or not expected:
            raise ValueError(f"Block {line_number} has an empty question or expected answer.")
        cases.append(
            {
                "id": f"q{len(cases) + 1:02d}",
                "question": question,
                "expected_answer": expected,
            }
        )
    if not cases:
        raise ValueError("Golden dataset is empty.")
    return cases


def get_answer(context: str, question: str) -> str:
    from app.rag.core.llm_openrouter import chat_complete

    return chat_complete(
        "main",
        system=SYSTEM_PROMPT,
        user=f"Source text:\n{context}\n\nQuestion: {question}",
        temperature=0.0,
    )


def build_test_cases() -> list[LLMTestCase]:
    if not SOURCE_FILE.exists():
        raise FileNotFoundError(f"Source file not found: {SOURCE_FILE}")
    context = SOURCE_FILE.read_text(encoding="utf-8").strip()
    test_cases: list[LLMTestCase] = []
    for case in load_golden_dataset():
        answer = get_answer(context, case["question"])
        test_cases.append(
            LLMTestCase(
                name=case["id"],
                input=case["question"],
                actual_output=answer,
                expected_output=case["expected_answer"],
                retrieval_context=[context],
            )
        )
    return test_cases


def build_report(
    result,
    judge_model: str,
    duration_seconds: float | None = None,
) -> dict:
    cases = []
    for test_result in result.test_results:
        context = (
            getattr(test_result, "retrieval_context", None)
            or getattr(test_result, "context", None)
            or []
        )
        cases.append(
            {
                "name": test_result.name,
                "question": test_result.input,
                "answer": test_result.actual_output,
                "expected_answer": test_result.expected_output,
                "retrieval_context": context,
                "success": bool(test_result.success),
                "metrics": [
                    {
                        "name": metric.name,
                        "score": metric.score,
                        "threshold": metric.threshold,
                        "success": bool(metric.success),
                        "reason": metric.reason or "",
                        "error": metric.error,
                    }
                    for metric in (test_result.metrics_data or [])
                ],
            }
        )
    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "judge_model": judge_model,
        "dataset_file": DATASET_FILE.name,
        "source_file": SOURCE_FILE.name,
        "cases": cases,
    }
    if duration_seconds is not None:
        report["duration_seconds"] = round(duration_seconds, 2)
    return report


def save_report(report: dict, path: Path = REPORT_FILE) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return path


def run_evaluation():
    started = time.perf_counter()
    judge = OpenRouterJudge()
    metrics = [build_metric(spec, judge) for spec in METRIC_SPECS]
    test_cases = build_test_cases()
    result = evaluate(
        test_cases=test_cases,
        metrics=metrics,
        # One question at a time; all metrics for that question run together.
        async_config=AsyncConfig(run_async=True, max_concurrent=1),
        display_config=DisplayConfig(
            inspect_after_run=False,
            truncate_passing_cases=False,
        ),
        # Avoid DeepEval's local cache/portalocker lock (breaks on Windows without pywin32).
        cache_config=CacheConfig(write_cache=False, use_cache=False),
    )
    report = build_report(
        result,
        judge.get_model_name(),
        duration_seconds=time.perf_counter() - started,
    )
    save_report(report)
    return result


if __name__ == "__main__":
    try:
        run_evaluation()
    except Exception as exc:
        raise SystemExit(f"Evaluation failed: {exc}") from exc
