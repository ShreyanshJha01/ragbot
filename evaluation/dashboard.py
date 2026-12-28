"""Streamlit dashboard for the latest RAGBot evaluation report.

Run from the project root:
    streamlit run evaluation/dashboard.py
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import altair as alt
import pandas as pd
import streamlit as st

EVALUATION_DIR = Path(__file__).resolve().parent
REPORT_FILE = EVALUATION_DIR / "reports" / "latest.json"


def load_report(path: Path = REPORT_FILE) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        st.error(f"Could not read report {path}: {exc}")
        return None
    if not isinstance(data, dict):
        st.error(f"Report {path} is not a JSON object.")
        return None
    return data


def _format_timestamp(value: Any) -> str:
    if not value:
        return "Unknown"
    try:
        timestamp = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        if timestamp.tzinfo is None:
            timestamp = timestamp.replace(tzinfo=timezone.utc)
        return timestamp.astimezone(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    except ValueError:
        return str(value)


def _display_path(path: Path) -> str:
    try:
        return str(path.relative_to(EVALUATION_DIR.parent))
    except ValueError:
        return str(path)


def _case_success(case: dict[str, Any]) -> bool:
    if case.get("success") is not None:
        return bool(case["success"])
    metrics = case.get("metrics", [])
    return bool(metrics) and all(metric.get("success") is True for metric in metrics)


def _overview_dataframe(cases: list[dict[str, Any]]) -> pd.DataFrame:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for case in cases:
        for metric in case.get("metrics", []):
            grouped.setdefault(metric.get("name", "Unknown"), []).append(metric)

    rows = []
    for name, metrics in grouped.items():
        scores = [float(metric["score"]) for metric in metrics if metric.get("score") is not None]
        thresholds = [
            float(metric["threshold"])
            for metric in metrics
            if metric.get("threshold") is not None
        ]
        passed = sum(1 for metric in metrics if metric.get("success") is True)
        total = len(metrics)
        rows.append(
            {
                "Metric": name,
                "Avg Score": round(sum(scores) / len(scores), 4) if scores else None,
                "Threshold": thresholds[0] if thresholds else None,
                "Passed": passed,
                "Failed": total - passed,
                "Pass Rate": f"{(100 * passed / total):.0f}%" if total else "—",
            }
        )
    return pd.DataFrame(
        rows,
        columns=["Metric", "Avg Score", "Threshold", "Passed", "Failed", "Pass Rate"],
    )


def _metric_chart(overview: pd.DataFrame) -> alt.Chart | None:
    chart_df = overview.dropna(subset=["Avg Score"]).copy()
    if chart_df.empty:
        return None
    chart_df["Status"] = [
        "At or above threshold"
        if row["Threshold"] is not None and row["Avg Score"] >= row["Threshold"]
        else "Below threshold"
        for _, row in chart_df.iterrows()
    ]
    order = list(chart_df["Metric"])
    base = alt.Chart(chart_df).encode(
        y=alt.Y("Metric:N", sort=order, title=None),
    )
    bars = base.mark_bar(size=18).encode(
        x=alt.X("Avg Score:Q", scale=alt.Scale(domain=[0, 1]), title="Average score"),
        color=alt.Color(
            "Status:N",
            scale=alt.Scale(
                domain=["At or above threshold", "Below threshold"],
                range=["#16a34a", "#dc2626"],
            ),
            legend=None,
        ),
        tooltip=[
            alt.Tooltip("Metric:N"),
            alt.Tooltip("Avg Score:Q", format=".2f"),
            alt.Tooltip("Threshold:Q", format=".2f"),
            alt.Tooltip("Pass Rate:N"),
        ],
    )
    thresholds = base.mark_tick(color="#111827", thickness=2, size=22).encode(
        x=alt.X("Threshold:Q", title="Average score"),
    )
    return (bars + thresholds).properties(height=max(220, 38 * len(chart_df)))


def _render_sidebar(report: dict[str, Any]) -> None:
    with st.sidebar:
        st.header("Report")
        st.caption(f"`{_display_path(REPORT_FILE)}`")
        if st.button("Refresh"):
            st.rerun()
        st.divider()
        st.markdown("**Generated**")
        st.write(_format_timestamp(report.get("generated_at")))
        st.markdown("**Judge model**")
        st.write(report.get("judge_model") or "Unknown")
        if report.get("duration_seconds") is not None:
            st.markdown("**Run duration**")
            st.write(f"{float(report['duration_seconds']):.1f}s")
        files = " · ".join(
            value
            for value in (report.get("source_file"), report.get("dataset_file"))
            if value
        )
        if files:
            st.markdown("**Files**")
            st.write(files)
        st.divider()
        st.download_button(
            "Download report JSON",
            data=json.dumps(report, indent=2, ensure_ascii=False),
            file_name="evaluation_report.json",
            mime="application/json",
        )


def main() -> None:
    st.set_page_config(
        page_title="RAGBot Evaluation Dashboard",
        page_icon="📊",
        layout="wide",
    )
    st.title("📊 RAGBot Evaluation Dashboard")

    report = load_report()
    if report is None:
        st.info("No evaluation report found yet.")
        st.write("Run an evaluation to create one:")
        st.code("python -m evaluation.evaluator")
        st.write("Then view it with:")
        st.code("streamlit run evaluation/dashboard.py")
        return

    _render_sidebar(report)

    cases = report.get("cases", [])
    if not cases:
        st.warning("The report does not contain any test cases.")
        return

    all_metrics = [metric for case in cases for metric in case.get("metrics", [])]
    cases_passed = sum(1 for case in cases if _case_success(case))
    metrics_passed = sum(1 for metric in all_metrics if metric.get("success") is True)
    scores = [float(metric["score"]) for metric in all_metrics if metric.get("score") is not None]
    case_rate = 100.0 * cases_passed / len(cases)
    metric_rate = (100.0 * metrics_passed / len(all_metrics)) if all_metrics else 0.0
    average_score = (sum(scores) / len(scores)) if scores else None

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Questions", len(cases))
    col2.metric(
        "Question Pass Rate",
        f"{case_rate:.0f}%",
        help="A question passes only when every metric passes.",
    )
    col3.metric(
        "Metric Pass Rate",
        f"{metric_rate:.0f}%",
        help="Share of individual metric checks that passed their threshold.",
    )
    col4.metric(
        "Average Score",
        f"{average_score:.2f}" if average_score is not None else "—",
    )
    st.caption(
        f"{cases_passed}/{len(cases)} questions passed all metrics · "
        f"{metrics_passed}/{len(all_metrics)} metric checks passed · "
        "A question only counts as passed when every metric passes."
    )

    st.subheader("Metric Overview")
    overview = _overview_dataframe(cases)
    st.dataframe(
        overview,
        hide_index=True,
        column_config={
            "Avg Score": st.column_config.ProgressColumn(
                "Avg Score",
                min_value=0.0,
                max_value=1.0,
                format="%.2f",
            ),
            "Threshold": st.column_config.NumberColumn("Threshold", format="%.2f"),
        },
    )
    chart = _metric_chart(overview)
    if chart is not None:
        st.altair_chart(chart)

    st.subheader("Question Results")
    for case in cases:
        metrics = case.get("metrics", [])
        passed = sum(1 for metric in metrics if metric.get("success") is True)
        case_ok = _case_success(case)
        icon = "✅" if case_ok else "❌"
        name = case.get("name") or "Question"
        question = case.get("question") or ""

        with st.container(border=True):
            st.markdown(f"#### {icon} {name} · {question}")
            answer_col, expected_col = st.columns(2)
            with answer_col:
                st.markdown("**Actual answer**")
                st.write(case.get("answer") or "_No answer recorded._")
            with expected_col:
                st.markdown("**Expected answer**")
                st.write(case.get("expected_answer") or "_No expected answer recorded._")

            summary = f"{passed}/{len(metrics)} metrics passed"
            if not case_ok:
                summary += " — question failed"
            st.caption(summary)

            if metrics:
                metric_df = pd.DataFrame(
                    [
                        {
                            "Metric": metric.get("name", "Unknown"),
                            "Score": metric.get("score"),
                            "Threshold": metric.get("threshold"),
                            "Result": "✅ PASS" if metric.get("success") is True else "❌ FAIL",
                        }
                        for metric in metrics
                    ]
                )
                st.dataframe(
                    metric_df,
                    hide_index=True,
                    column_config={
                        "Score": st.column_config.ProgressColumn(
                            "Score",
                            min_value=0.0,
                            max_value=1.0,
                            format="%.2f",
                        ),
                        "Threshold": st.column_config.NumberColumn(
                            "Threshold", format="%.2f"
                        ),
                    },
                )
                for metric in metrics:
                    score = metric.get("score")
                    threshold = metric.get("threshold")
                    score_text = f"{float(score):.2f}" if score is not None else "—"
                    threshold_text = (
                        f"{float(threshold):.2f}" if threshold is not None else "—"
                    )
                    status = "✅" if metric.get("success") is True else "❌"
                    label = (
                        f"{status} {metric.get('name', 'Unknown')} — score {score_text} "
                        f"(threshold {threshold_text})"
                    )
                    with st.expander(label, expanded=metric.get("success") is not True):
                        st.write(metric.get("reason") or "No reason recorded.")
                        if metric.get("error"):
                            st.error(str(metric["error"]))

            context = case.get("retrieval_context") or []
            if context:
                with st.expander("Retrieval context"):
                    for index, chunk in enumerate(context, start=1):
                        if len(context) > 1:
                            st.markdown(f"**Chunk {index}**")
                        st.write(chunk)


if __name__ == "__main__":
    main()
