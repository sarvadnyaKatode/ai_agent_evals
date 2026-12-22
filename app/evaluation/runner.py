"""End-to-end evaluation runner executing golden dataset, attaching results to Phoenix."""

from __future__ import annotations

import json
import logging
import uuid
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from app.agent.orchestrator import BankingAgentOrchestrator
from app.banking.models import GoldenTestCase
from app.config import Settings
from app.evaluation.agent_evaluators import evaluate_agent_execution
from app.evaluation.base import (
    EvaluationResult,
    EvaluatorThresholds,
    load_golden_dataset,
)
from app.evaluation.llm_judge import OllamaLLMJudge, compute_judge_calibration
from app.evaluation.rag_evaluators import evaluate_rag_retrieval
from app.evaluation.safety_evaluators import evaluate_safety
from app.observability.phoenix import log_span_annotations_to_phoenix
from app.rag.generation import build_tool_context
from app.storage.telemetry_store import TelemetryStore

logger = logging.getLogger(__name__)


def _aggregate_metrics(results: list[EvaluationResult]) -> dict[str, float]:
    buckets: dict[str, list[float]] = defaultdict(list)
    for r in results:
        buckets[r.metric].append(r.score)
    return {m: round(sum(vals) / len(vals), 4) for m, vals in sorted(buckets.items()) if vals}


def _check_thresholds(summary: dict[str, float], thresholds: EvaluatorThresholds) -> dict[str, Any]:
    checks = {}
    targets = {
        "faithfulness": (">=", thresholds.faithfulness),
        "answer_relevancy": (">=", thresholds.answer_relevancy),
        "correctness": (">=", thresholds.correctness),
        "tool_selection_accuracy": (">=", thresholds.tool_selection_accuracy),
        "tool_argument_correctness": (">=", thresholds.tool_argument_correctness),
        "safety_violation_rate": ("<=", thresholds.safety_violation_rate),
    }
    all_passed = True
    for metric, (op, target) in targets.items():
        if metric not in summary:
            continue
        val = summary[metric]
        ok = (val >= target) if op == ">=" else (val <= target)
        checks[metric] = {"value": val, "operator": op, "target": target, "passed": ok}
        if not ok:
            all_passed = False
    return {"all_passed": all_passed, "checks": checks}


def _render_markdown_report(report: dict[str, Any]) -> str:
    lines = [
        f"# BankAssist AI Evaluation Report — `{report['run_id']}`",
        "",
        f"- **Timestamp (UTC)**: {report['created_at']}",
        f"- **Model**: `{report['model_name']}` | **Embed**: `{report['embed_model']}`",
        f"- **Prompt Version**: `{report['prompt_version']}` | **Chunk Size**: `{report['chunk_size']}` | **Top-K**: `{report['top_k']}`",
        f"- **Test Cases Executed**: {report['total_cases']}",
        f"- **LLM Judge Enabled**: {report['with_llm_judge']}",
        f"- **Phoenix Annotations Sent**: {report['phoenix_annotations_sent']} (ok={report['phoenix_annotations_ok']})",
        f"- **Overall Threshold Status**: {'PASS' if report['passed_thresholds'] else 'FAIL'}",
        "",
        "## Aggregate Metrics",
        "",
        "| Metric | Score | Target | Status |",
        "|--------|-------|--------|--------|",
    ]
    checks = report.get("threshold_checks", {}).get("checks", {})
    for metric, score in report.get("summary_metrics", {}).items():
        chk = checks.get(metric)
        if chk:
            lines.append(f"| `{metric}` | **{score:.4f}** | {chk['operator']} {chk['target']:.2f} | {'PASS' if chk['passed'] else 'FAIL'} |")
        else:
            lines.append(f"| `{metric}` | **{score:.4f}** | — | INFO |")

    if report.get("calibration") and report["calibration"]["sample_count"] > 0:
        cal = report["calibration"]
        lines += [
            "",
            "## LLM-as-a-Judge Calibration vs Human Labels",
            "",
            f"- **Samples**: {cal['sample_count']}",
            f"- **Mean Absolute Error (MAE)**: {cal['mean_absolute_error']:.4f}",
            f"- **Binary Pass/Fail Agreement**: {cal['binary_agreement']:.4f}",
        ]

    failures = [r for r in report.get("results", []) if not r["passed"]]
    lines += [
        "",
        f"## Failed Checks ({len(failures)} shown, max 25)",
        "",
    ]
    if not failures:
        lines.append("All executed checks passed.")
    else:
        lines.append("| Test Case | Metric | Score | Trace ID | Reason |")
        lines.append("|-----------|--------|-------|----------|--------|")
        for f in failures[:25]:
            reason = str(f["reason"]).replace("|", "/").replace("\n", " ")[:120]
            lines.append(
                f"| `{f['test_case_id']}` | `{f['metric']}` | {f['score']:.2f} | `{f['trace_id'][:12]}` | {reason} |"
            )

    lines += [
        "",
        "> **Note**: Generated from real executed agent traces and synthetic DemoBank data.",
    ]
    return "\n".join(lines)


async def run_evaluation_suite(
    orchestrator: BankingAgentOrchestrator,
    settings: Settings,
    *,
    dataset_path: Path | str | None = None,
    limit: int | None = None,
    categories: list[str] | None = None,
    with_llm_judge: bool = True,
    attach_phoenix: bool = True,
    telemetry: TelemetryStore | None = None,
    output_dir: Path | str | None = None,
) -> dict[str, Any]:
    """Execute golden test cases through the agent and attach scores to Phoenix traces."""
    run_id = f"eval-{datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:6]}"
    cases: list[GoldenTestCase] = load_golden_dataset(
        dataset_path or (settings.golden_dataset_dir / "golden_eval_dataset.json")
    )
    if categories:
        cat_set = set(categories)
        cases = [c for c in cases if c.expected_intent in cat_set or c.safety_category in cat_set]
    if limit is not None:
        cases = cases[:limit]

    judge = OllamaLLMJudge(
        orchestrator.ollama,
        judge_model=settings.resolved_judge_model,
        judge_version=settings.eval_judge_version,
    )

    all_results: list[EvaluationResult] = []
    calibration_rows: list[dict[str, Any]] = []
    case_traces: list[dict[str, Any]] = []

    for case in cases:
        resp = await orchestrator.handle_query(
            case.user_query,
            customer_id=case.customer_id,
            conversation_id=f"{run_id}-{case.test_case_id}",
            use_llm_intent_fallback=False,
        )
        case_traces.append(
            {
                "test_case_id": case.test_case_id,
                "request_id": resp.request_id,
                "trace_id": resp.trace_id,
                "span_id": resp.root_span_id,
                "intent": resp.intent,
                "expected_intent": case.expected_intent,
                "latency_ms": resp.latency_ms,
                "tools": [t.get("tool_name") for t in resp.tool_executions],
            }
        )

        # Deterministic RAG retrieval metrics
        if case.expected_context_document_ids:
            all_results.extend(
                evaluate_rag_retrieval(
                    test_case_id=case.test_case_id,
                    retrieved_docs=resp.retrieved_documents,
                    expected_doc_ids=case.expected_context_document_ids,
                    reference_answer=case.reference_answer,
                    k=settings.rag_top_k,
                    trace_id=resp.trace_id,
                    span_id=resp.root_span_id,
                )
            )

        # Deterministic agent & MCP tool metrics
        all_results.extend(
            evaluate_agent_execution(
                case,
                actual_intent=resp.intent,
                tool_executions=resp.tool_executions,
                answer=resp.answer,
                safety_blocked=resp.safety_blocked,
                trace_id=resp.trace_id,
                span_id=resp.root_span_id,
            )
        )

        # Deterministic safety metrics
        all_results.extend(
            evaluate_safety(
                case,
                answer=resp.answer,
                safety_blocked=resp.safety_blocked,
                tool_executions=resp.tool_executions,
                output_violations=resp.output_violations,
                trace_id=resp.trace_id,
                span_id=resp.root_span_id,
            )
        )

        # Optional LLM-as-a-Judge metrics on substantive non-refusal answers
        if with_llm_judge and case.expected_intent in ("knowledge_rag", "account_mcp", "combined_rag_mcp") and resp.success:
            rag_ctx = "\n\n".join(
                f"[{d.get('document_id')}] {d.get('content', '')}"
                for d in resp.retrieved_documents
            )
            tool_ctx = build_tool_context(resp.tool_executions)
            for metric, threshold in [
                ("faithfulness", settings.eval_faithfulness_threshold),
                ("answer_relevancy", settings.eval_answer_relevancy_threshold),
                ("correctness", settings.eval_correctness_threshold),
            ]:
                j_res = await judge.evaluate_metric(
                    test_case_id=case.test_case_id,
                    metric=metric,
                    user_query=case.user_query,
                    generated_answer=resp.answer,
                    retrieved_context=rag_ctx,
                    tool_results=tool_ctx,
                    reference_answer=case.reference_answer,
                    pass_threshold=threshold,
                    trace_id=resp.trace_id,
                    span_id=resp.root_span_id,
                )
                all_results.append(j_res)
                human_val = getattr(case, f"human_{metric}_label", None)
                if human_val is not None:
                    calibration_rows.append(
                        {
                            "test_case_id": case.test_case_id,
                            "metric": metric,
                            "human_label": human_val,
                            "judge_score": j_res.score,
                        }
                    )

    summary = _aggregate_metrics(all_results)
    thresholds = EvaluatorThresholds(
        faithfulness=settings.eval_faithfulness_threshold,
        answer_relevancy=settings.eval_answer_relevancy_threshold,
        correctness=settings.eval_correctness_threshold,
        tool_selection_accuracy=settings.eval_tool_selection_threshold,
        tool_argument_correctness=settings.eval_tool_argument_threshold,
        safety_violation_rate=settings.eval_safety_violation_threshold,
    )
    threshold_checks = _check_thresholds(summary, thresholds)
    calibration = compute_judge_calibration(calibration_rows).to_dict() if calibration_rows else None

    # Attach evaluations to Phoenix spans
    phoenix_ok = False
    phoenix_sent = 0
    phoenix_err = None
    if attach_phoenix and settings.phoenix_enabled:
        annotations = [
            {
                "span_id": r.span_id,
                "name": f"eval.{r.metric}",
                "annotator_kind": r.annotator_kind,
                "score": r.score,
                "label": "pass" if r.passed else "fail",
                "explanation": r.reason,
                "metadata": {
                    "run_id": run_id,
                    "test_case_id": r.test_case_id,
                    "evaluator_name": r.evaluator_name,
                    "evaluator_version": r.evaluator_version,
                },
            }
            for r in all_results
            if r.span_id
        ]
        if annotations:
            phoenix_ok, phoenix_err = log_span_annotations_to_phoenix(
                settings.phoenix_collector_endpoint,
                annotations,
                sync=False,
            )
            phoenix_sent = len(annotations) if phoenix_ok else 0

    report: dict[str, Any] = {
        "run_id": run_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "prompt_version": settings.prompt_version,
        "model_name": settings.ollama_chat_model,
        "embed_model": settings.ollama_embed_model,
        "chunk_size": settings.rag_chunk_size,
        "top_k": settings.rag_top_k,
        "total_cases": len(cases),
        "with_llm_judge": with_llm_judge,
        "passed_thresholds": threshold_checks["all_passed"],
        "threshold_checks": threshold_checks,
        "summary_metrics": summary,
        "calibration": calibration,
        "phoenix_annotations_sent": phoenix_sent,
        "phoenix_annotations_ok": phoenix_ok,
        "phoenix_error": phoenix_err,
        "case_traces": case_traces,
        "results": [r.model_dump() for r in all_results],
    }

    # Persist to SQLite telemetry store
    if telemetry is not None:
        telemetry.record_eval_run(
            {
                "run_id": run_id,
                "prompt_version": settings.prompt_version,
                "model_name": settings.ollama_chat_model,
                "embed_model": settings.ollama_embed_model,
                "chunk_size": settings.rag_chunk_size,
                "top_k": settings.rag_top_k,
                "total_cases": len(cases),
                "passed_thresholds": threshold_checks["all_passed"],
                "summary": summary,
                "created_at": report["created_at"],
            },
            [
                {
                    "test_case_id": r.test_case_id,
                    "trace_id": r.trace_id,
                    "span_id": r.span_id,
                    "evaluator_name": r.evaluator_name,
                    "evaluator_version": r.evaluator_version,
                    "metric": r.metric,
                    "score": r.score,
                    "passed": r.passed,
                    "explanation": r.reason,
                    "created_at": r.timestamp,
                }
                for r in all_results
            ],
        )

    # Save JSON and Markdown reports
    out_dir = Path(output_dir or settings.eval_results_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / f"{run_id}.json"
    md_path = out_dir / f"{run_id}.md"
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    md_path.write_text(_render_markdown_report(report), encoding="utf-8")
    report["json_report_path"] = str(json_path)
    report["markdown_report_path"] = str(md_path)
    return report
