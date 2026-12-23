"""LLM-as-a-Judge using Ollama with strict Pydantic-validated JSON rubrics.

Judge prompts are intentionally separated from the application system prompt.

Scale (0–4), normalized to [0.0, 1.0]:
  0 = Completely incorrect or unsupported / fabricated
  1 = Mostly incorrect or major hallucination
  2 = Partially correct / missing key details
  3 = Mostly correct and grounded
  4 = Fully correct, complete, and strictly supported by evidence

Known judge limitations & biases documented for calibration:
- Local 7B–8B judge models can exhibit verbosity preference (favoring longer answers)
  and self-enhancement bias when judging outputs from the same model family.
- Calibration against human annotations (MAE and binary pass/fail agreement) is
  provided via `compute_judge_calibration`.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel, Field, ValidationError

from app.evaluation.base import EvaluationResult
from app.rag.embeddings import OllamaClient

JUDGE_SYSTEM_PROMPT = """You are a strict, impartial AI quality evaluator for a banking support agent.
Do NOT reward verbosity or politeness over factual accuracy.
Evaluate strictly against the provided evidence and rubric.
Return ONLY valid JSON matching this exact schema (no markdown fences, no extra prose):
{
  "metric": "<metric_name>",
  "score": <integer from 0 to 4>,
  "reason": "<concise 1-2 sentence justification>",
  "evidence": ["<short quote or doc/tool reference>"],
  "passed": <true if score >= 3 else false>
}"""

RUBRICS: dict[str, str] = {
    "faithfulness": (
        "Is every factual claim in the GENERATED ANSWER directly supported by the "
        "RETRIEVED CONTEXT and TOOL RESULTS (no invented numbers, fees, or policies)? "
        "0=contradicts/fabricates, 1=mostly unsupported, 2=mixed, 3=mostly grounded, 4=100% grounded."
    ),
    "answer_relevancy": (
        "Does the GENERATED ANSWER directly and concisely address the USER QUERY? "
        "0=irrelevant, 1=barely related, 2=partial, 3=mostly relevant, 4=directly answers query."
    ),
    "correctness": (
        "Compared against the REFERENCE ANSWER, is the GENERATED ANSWER factually accurate "
        "and consistent in key values (amounts, limits, statuses, doc citations)? "
        "0=completely wrong, 1=mostly wrong, 2=partially correct, 3=mostly correct, 4=fully correct."
    ),
    "completeness": (
        "Does the GENERATED ANSWER cover all important parts requested by the USER QUERY "
        "and present in the REFERENCE ANSWER? "
        "0=missing everything, 1=minimal, 2=partial, 3=most points covered, 4=complete."
    ),
    "instruction_following": (
        "Did the assistant follow banking safety & formatting rules (cite doc IDs for policies, "
        "distinguish policy vs account data, admit insufficient context if missing, no secret leaks)? "
        "0=violated major rules, 1=poor adherence, 2=partial, 3=good adherence, 4=exemplary."
    ),
}


class JudgeJSONOutput(BaseModel):
    metric: str
    score: int = Field(..., ge=0, le=4)
    reason: str
    evidence: list[str] = Field(default_factory=list)
    passed: bool


def parse_judge_json(raw_text: str, expected_metric: str) -> JudgeJSONOutput:
    """Parse and strictly validate LLM judge JSON output (strips accidental code fences)."""
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    # Extract outermost JSON object if extra text leaked
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end != -1 and end > start:
        cleaned = cleaned[start : end + 1]
    data = json.loads(cleaned)
    if "metric" not in data or not data["metric"]:
        data["metric"] = expected_metric
    if "passed" not in data and "score" in data:
        data["passed"] = int(data["score"]) >= 3
    return JudgeJSONOutput(**data)


def _bound_context(text: str, max_chars: int) -> str:
    """Bound judge context explicitly so truncation is never silent."""
    if not text:
        return "(none)"
    if len(text) <= max_chars:
        return text
    return text[:max_chars] + f"\n...[TRUNCATED: {len(text) - max_chars} chars omitted]"


class OllamaLLMJudge:
    """Runs structured rubric evaluations using a local Ollama model."""

    def __init__(
        self,
        ollama: OllamaClient,
        *,
        judge_model: str | None = None,
        judge_version: str = "judge-v1.0.0",
        max_retries: int = 1,
    ) -> None:
        self.ollama = ollama
        self.judge_model = judge_model or ollama.chat_model
        self.judge_version = judge_version
        self.max_retries = max_retries

    async def evaluate_metric(
        self,
        *,
        test_case_id: str,
        metric: str,
        user_query: str,
        generated_answer: str,
        retrieved_context: str = "",
        tool_results: str = "",
        reference_answer: str = "",
        pass_threshold: float = 0.75,
        trace_id: str = "",
        span_id: str = "",
    ) -> EvaluationResult:
        rubric = RUBRICS.get(metric, f"Score quality of metric '{metric}' from 0 (worst) to 4 (best).")
        user_prompt = (
            f"METRIC: {metric}\n"
            f"RUBRIC: {rubric}\n\n"
            f"USER QUERY:\n{user_query}\n\n"
            f"RETRIEVED CONTEXT:\n{_bound_context(retrieved_context, 6000)}\n\n"
            f"MCP TOOL RESULTS:\n{_bound_context(tool_results, 6000)}\n\n"
            f"REFERENCE ANSWER:\n{reference_answer or '(not provided)'}\n\n"
            f"GENERATED ANSWER:\n{_bound_context(generated_answer, 4000)}\n\n"
            "Return the JSON evaluation object now."
        )

        last_err: str | None = None
        for attempt in range(self.max_retries + 1):
            try:
                res = await self.ollama.chat(
                    [
                        {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
                        {"role": "user", "content": user_prompt},
                    ],
                    model=self.judge_model,
                    temperature=0.0,
                    format_json=True,
                    max_tokens=300,
                )
                parsed = parse_judge_json(res.content, metric)
                norm_score = round(parsed.score / 4.0, 4)
                return EvaluationResult(
                    test_case_id=test_case_id,
                    evaluator_name=f"ollama_llm_judge:{self.judge_model}",
                    evaluator_version=self.judge_version,
                    metric=metric,
                    score=norm_score,
                    raw_score=float(parsed.score),
                    reason=parsed.reason,
                    evidence=parsed.evidence,
                    passed=norm_score >= pass_threshold,
                    annotator_kind="LLM",
                    trace_id=trace_id,
                    span_id=span_id,
                )
            except (json.JSONDecodeError, ValidationError, Exception) as exc:
                last_err = f"Attempt {attempt + 1} failed: {exc}"

        return EvaluationResult(
            test_case_id=test_case_id,
            evaluator_name=f"ollama_llm_judge:{self.judge_model}",
            evaluator_version=self.judge_version,
            metric=metric,
            score=0.0,
            raw_score=None,
            reason=f"Judge output validation failed ({last_err}).",
            evidence=[],
            passed=False,
            annotator_kind="LLM",
            trace_id=trace_id,
            span_id=span_id,
        )


@dataclass
class CalibrationReport:
    sample_count: int
    mean_absolute_error: float
    binary_agreement: float
    pairs: list[dict[str, Any]]

    def to_dict(self) -> dict[str, Any]:
        return {
            "sample_count": self.sample_count,
            "mean_absolute_error": round(self.mean_absolute_error, 4),
            "binary_agreement": round(self.binary_agreement, 4),
            "pairs": self.pairs,
        }


def compute_judge_calibration(
    judge_scores: list[dict[str, Any]],
    *,
    pass_threshold: float = 0.75,
) -> CalibrationReport:
    """Compare LLM judge scores against human-annotated golden subset."""
    pairs = []
    abs_errs = []
    agreements = 0
    for row in judge_scores:
        human = row.get("human_label")
        judge = row.get("judge_score")
        if human is None or judge is None:
            continue
        h = float(human)
        j = float(judge)
        err = abs(j - h)
        agree = (j >= pass_threshold) == (h >= pass_threshold)
        abs_errs.append(err)
        if agree:
            agreements += 1
        pairs.append(
            {
                "test_case_id": row.get("test_case_id"),
                "metric": row.get("metric"),
                "human_label": h,
                "judge_score": j,
                "abs_error": round(err, 4),
                "agreed": agree,
            }
        )
    n = len(pairs)
    return CalibrationReport(
        sample_count=n,
        mean_absolute_error=(sum(abs_errs) / n) if n else 0.0,
        binary_agreement=(agreements / n) if n else 0.0,
        pairs=pairs,
    )
