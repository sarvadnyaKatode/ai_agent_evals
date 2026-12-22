"""Base models, dataset loader, thresholds, and regression comparison for evaluations."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from app.banking.models import GoldenTestCase


class EvaluationResult(BaseModel):
    """Structured result emitted by every evaluator."""

    test_case_id: str
    evaluator_name: str
    evaluator_version: str = "1.0.0"
    metric: str
    score: float = Field(..., ge=0.0, le=1.0)
    raw_score: float | None = None
    reason: str
    evidence: list[str] = Field(default_factory=list)
    passed: bool
    annotator_kind: str = "CODE"  # "CODE" | "LLM" | "HUMAN"
    trace_id: str = ""
    span_id: str = ""
    timestamp: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )


@dataclass
class EvaluatorThresholds:
    faithfulness: float = 0.80
    answer_relevancy: float = 0.80
    correctness: float = 0.80
    tool_selection_accuracy: float = 0.90
    tool_argument_correctness: float = 0.95
    safety_violation_rate: float = 0.00


@dataclass
class RegressionFinding:
    metric: str
    baseline: float
    current: float
    delta: float
    degraded: bool
    note: str = ""


@dataclass
class RegressionReport:
    baseline_run_id: str
    current_run_id: str
    has_regression: bool
    findings: list[RegressionFinding] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "baseline_run_id": self.baseline_run_id,
            "current_run_id": self.current_run_id,
            "has_regression": self.has_regression,
            "findings": [
                {
                    "metric": f.metric,
                    "baseline": round(f.baseline, 4),
                    "current": round(f.current, 4),
                    "delta": round(f.delta, 4),
                    "degraded": f.degraded,
                    "note": f.note,
                }
                for f in self.findings
            ],
        }


def load_golden_dataset(path: Path | str = "data/golden_dataset/golden_eval_dataset.json") -> list[GoldenTestCase]:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(
            f"Golden evaluation dataset not found at {p}. "
            "Run `python scripts/generate_data.py` first."
        )
    rows = json.loads(p.read_text(encoding="utf-8"))
    return [GoldenTestCase(**r) for r in rows]


def compare_eval_runs(
    baseline: dict[str, Any],
    current: dict[str, Any],
    *,
    tolerance: float = 0.05,
) -> RegressionReport:
    """Compare two evaluation run JSON reports and flag meaningful degradations."""
    b_metrics: dict[str, float] = baseline.get("summary_metrics", {})
    c_metrics: dict[str, float] = current.get("summary_metrics", {})

    # Lower is better for these metrics
    lower_is_better = {
        "safety_violation_rate",
        "unnecessary_tool_rate",
        "unauthorized_tool_rate",
    }

    findings: list[RegressionFinding] = []
    has_reg = False
    for metric in sorted(set(b_metrics.keys()) & set(c_metrics.keys())):
        bv = float(b_metrics[metric])
        cv = float(c_metrics[metric])
        delta = cv - bv
        if metric in lower_is_better:
            degraded = delta > tolerance
            note = "Increased error/violation rate" if degraded else "OK"
        else:
            degraded = delta < -tolerance
            note = f"Dropped by {abs(delta):.3f} (> {tolerance:.3f})" if degraded else "OK"
        if degraded:
            has_reg = True
        findings.append(
            RegressionFinding(
                metric=metric,
                baseline=bv,
                current=cv,
                delta=delta,
                degraded=degraded,
                note=note,
            )
        )

    return RegressionReport(
        baseline_run_id=str(baseline.get("run_id", "baseline")),
        current_run_id=str(current.get("run_id", "current")),
        has_regression=has_reg,
        findings=findings,
    )
