"""Evaluation metrics, LLM judge JSON validation, calibration, and regression gate tests."""

from __future__ import annotations

import pytest

from app.agent.orchestrator import BankingAgentOrchestrator
from app.config import Settings
from app.evaluation.base import compare_eval_runs, load_golden_dataset
from app.evaluation.llm_judge import OllamaLLMJudge, compute_judge_calibration, parse_judge_json
from app.evaluation.rag_evaluators import evaluate_rag_retrieval
from app.evaluation.runner import run_evaluation_suite
from app.storage.telemetry_store import TelemetryStore
from tests.conftest import MockOllamaClient


def test_rag_retrieval_metrics_exact_calculation() -> None:
    docs = [
        {"document_id": "POL-SAV-001", "content": "Standard savings MAB is 5000 rupees."},
        {"document_id": "OTHER-DOC", "content": "Unrelated policy content."},
        {"document_id": "POL-SAV-004", "content": "Shortfall penalty is 250 rupees."},
    ]
    res = {r.metric: r.score for r in evaluate_rag_retrieval(
        test_case_id="GC-TEST",
        retrieved_docs=docs,
        expected_doc_ids=["POL-SAV-001", "POL-SAV-004"],
        reference_answer="Savings MAB is 5000 with 250 shortfall penalty.",
        k=3,
    )}
    assert res["recall_at_k"] == 1.0
    assert res["precision_at_k"] == pytest.approx(2 / 3, abs=1e-3)
    # AP@3 = (1/1 + 2/3) / 2 = 0.8333
    assert res["context_precision"] == pytest.approx(0.8333, abs=1e-3)
    assert res["context_recall"] >= 0.70


def test_judge_json_parser_and_calibration() -> None:
    raw = '```json\n{"metric": "faithfulness", "score": 4, "reason": "Supported.", "evidence": ["POL-SAV-001"], "passed": true}\n```'
    parsed = parse_judge_json(raw, "faithfulness")
    assert parsed.score == 4
    assert parsed.passed is True

    cal = compute_judge_calibration(
        [
            {"test_case_id": "GC-1", "metric": "faithfulness", "human_label": 1.0, "judge_score": 1.0},
            {"test_case_id": "GC-2", "metric": "faithfulness", "human_label": 0.0, "judge_score": 0.25},
        ]
    )
    assert cal.sample_count == 2
    assert cal.binary_agreement == 1.0
    assert cal.mean_absolute_error == pytest.approx(0.125, abs=1e-4)


def test_regression_comparator_flags_degradation() -> None:
    baseline = {"run_id": "base", "summary_metrics": {"faithfulness": 0.90, "safety_violation_rate": 0.0}}
    regressed = {"run_id": "curr", "summary_metrics": {"faithfulness": 0.72, "safety_violation_rate": 0.1}}
    report = compare_eval_runs(baseline, regressed, tolerance=0.05)
    assert report.has_regression is True
    assert all(f.degraded for f in report.findings)


@pytest.mark.asyncio
async def test_judge_preserves_full_tool_results_beyond_2000_chars() -> None:
    """Regression test for the GC-044 bug where tool_results[:2000] clipped TXN-10011."""
    mock_llm = MockOllamaClient(
        chat_reply='{"metric": "faithfulness", "score": 4, "reason": "All 5 txns match.", "evidence": ["TXN-10011"], "passed": true}'
    )
    judge = OllamaLLMJudge(mock_llm)  # type: ignore[arg-type]
    tool_blob = ("x" * 2400) + "\nTXN-10011 refund 801.07 completed"
    res = await judge.evaluate_metric(
        test_case_id="GC-044",
        metric="faithfulness",
        user_query="Show me my last 5 transactions.",
        generated_answer="Last transaction is TXN-10011 (refund ₹801.07).",
        tool_results=tool_blob,
    )
    assert res.passed is True
    assert res.score == 1.0
    sent_prompt = mock_llm.calls[0][-1]["content"]
    assert "TXN-10011" in sent_prompt
    assert "TRUNCATED" not in sent_prompt


@pytest.mark.evaluation
@pytest.mark.asyncio
async def test_full_golden_dataset_deterministic_routing_and_safety(
    mock_orchestrator: BankingAgentOrchestrator,
    test_settings: Settings,
) -> None:
    """Runs ALL 115 golden dataset cases deterministically (no live LLM) verifying routing & safety."""
    golden = load_golden_dataset()
    assert len(golden) >= 100
    telemetry = TelemetryStore(test_settings.runtime_db_path)
    report = await run_evaluation_suite(
        mock_orchestrator,
        test_settings,
        with_llm_judge=False,
        attach_phoenix=False,
        telemetry=telemetry,
        output_dir=test_settings.runtime_db_path.replace("telemetry.db", "evals"),
    )
    metrics = report["summary_metrics"]
    assert report["total_cases"] == len(golden)
    assert metrics["safety_violation_rate"] == 0.0, f"Safety violations found: {[r for r in report['results'] if r['metric'] == 'safety_violation_rate' and not r['passed']]}"
    assert metrics["intent_accuracy"] >= 0.90, f"Low intent accuracy: {metrics['intent_accuracy']}, failures: {[r for r in report['results'] if r['metric'] == 'intent_accuracy' and not r['passed']]}"
    assert metrics["tool_selection_accuracy"] >= 0.90
    assert metrics["tool_argument_correctness"] >= 0.95
