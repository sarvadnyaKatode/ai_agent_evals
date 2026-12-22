"""SQLite telemetry & evaluation result store backing real dashboards (no fake metrics)."""

from __future__ import annotations

import json
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


class TelemetryStore:
    """Persists real request logs, latencies, safety events, and evaluation runs."""

    def __init__(self, db_path: str | Path = "data/runtime/bankassist_telemetry.db") -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=10.0)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._lock, self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS request_logs (
                    request_id TEXT PRIMARY KEY,
                    trace_id TEXT,
                    root_span_id TEXT,
                    conversation_id TEXT,
                    customer_id TEXT,
                    user_query TEXT,
                    intent TEXT,
                    model_name TEXT,
                    prompt_version TEXT,
                    success INTEGER,
                    error_message TEXT,
                    safety_blocked INTEGER DEFAULT 0,
                    safety_category TEXT DEFAULT 'none',
                    retrieved_doc_ids TEXT,
                    tool_names TEXT,
                    total_latency_ms REAL,
                    llm_latency_ms REAL,
                    retrieval_latency_ms REAL,
                    tool_latency_ms REAL,
                    prompt_tokens INTEGER DEFAULT 0,
                    completion_tokens INTEGER DEFAULT 0,
                    total_tokens INTEGER DEFAULT 0,
                    created_at TEXT
                );

                CREATE TABLE IF NOT EXISTS eval_runs (
                    run_id TEXT PRIMARY KEY,
                    prompt_version TEXT,
                    model_name TEXT,
                    embed_model TEXT,
                    chunk_size INTEGER,
                    top_k INTEGER,
                    total_cases INTEGER,
                    passed_thresholds INTEGER,
                    summary_json TEXT,
                    created_at TEXT
                );

                CREATE TABLE IF NOT EXISTS eval_results (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id TEXT,
                    test_case_id TEXT,
                    trace_id TEXT,
                    span_id TEXT,
                    evaluator_name TEXT,
                    evaluator_version TEXT,
                    metric TEXT,
                    score REAL,
                    passed INTEGER,
                    explanation TEXT,
                    created_at TEXT
                );
                """
            )

    def record_request(self, record: dict[str, Any]) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO request_logs (
                    request_id, trace_id, root_span_id, conversation_id, customer_id,
                    user_query, intent, model_name, prompt_version, success, error_message,
                    safety_blocked, safety_category, retrieved_doc_ids, tool_names,
                    total_latency_ms, llm_latency_ms, retrieval_latency_ms, tool_latency_ms,
                    prompt_tokens, completion_tokens, total_tokens, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record["request_id"],
                    record.get("trace_id", ""),
                    record.get("root_span_id", ""),
                    record.get("conversation_id", ""),
                    record.get("customer_id"),
                    record.get("user_query", ""),
                    record.get("intent", ""),
                    record.get("model_name", ""),
                    record.get("prompt_version", ""),
                    1 if record.get("success", True) else 0,
                    record.get("error_message"),
                    1 if record.get("safety_blocked", False) else 0,
                    record.get("safety_category", "none"),
                    json.dumps(record.get("retrieved_doc_ids", [])),
                    json.dumps(record.get("tool_names", [])),
                    float(record.get("total_latency_ms", 0.0)),
                    float(record.get("llm_latency_ms", 0.0)),
                    float(record.get("retrieval_latency_ms", 0.0)),
                    float(record.get("tool_latency_ms", 0.0)),
                    int(record.get("prompt_tokens", 0)),
                    int(record.get("completion_tokens", 0)),
                    int(record.get("total_tokens", 0)),
                    record.get("created_at") or datetime.now(timezone.utc).isoformat(),
                ),
            )

    def record_eval_run(self, run_meta: dict[str, Any], metric_rows: list[dict[str, Any]]) -> None:
        now = datetime.now(timezone.utc).isoformat()
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO eval_runs (
                    run_id, prompt_version, model_name, embed_model, chunk_size,
                    top_k, total_cases, passed_thresholds, summary_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run_meta["run_id"],
                    run_meta.get("prompt_version", ""),
                    run_meta.get("model_name", ""),
                    run_meta.get("embed_model", ""),
                    int(run_meta.get("chunk_size", 500)),
                    int(run_meta.get("top_k", 5)),
                    int(run_meta.get("total_cases", 0)),
                    1 if run_meta.get("passed_thresholds", False) else 0,
                    json.dumps(run_meta.get("summary", {})),
                    run_meta.get("created_at", now),
                ),
            )
            conn.executemany(
                """
                INSERT INTO eval_results (
                    run_id, test_case_id, trace_id, span_id, evaluator_name,
                    evaluator_version, metric, score, passed, explanation, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        run_meta["run_id"],
                        r.get("test_case_id", ""),
                        r.get("trace_id", ""),
                        r.get("span_id", ""),
                        r.get("evaluator_name", ""),
                        r.get("evaluator_version", ""),
                        r.get("metric", ""),
                        float(r.get("score", 0.0)),
                        1 if r.get("passed", False) else 0,
                        str(r.get("explanation", ""))[:1000],
                        r.get("created_at", now),
                    )
                    for r in metric_rows
                ],
            )

    def get_dashboard_metrics(self) -> dict[str, Any]:
        """Compute live metrics strictly from recorded traces and evaluation runs."""
        with self._lock, self._connect() as conn:
            req_row = conn.execute(
                """
                SELECT
                    COUNT(*) AS total_requests,
                    SUM(CASE WHEN success = 1 THEN 1 ELSE 0 END) AS successful_requests,
                    SUM(CASE WHEN success = 0 THEN 1 ELSE 0 END) AS failed_requests,
                    AVG(total_latency_ms) AS avg_latency_ms,
                    AVG(CASE WHEN llm_latency_ms > 0 THEN llm_latency_ms END) AS avg_llm_latency_ms,
                    AVG(CASE WHEN retrieval_latency_ms > 0 THEN retrieval_latency_ms END) AS avg_retrieval_latency_ms,
                    AVG(CASE WHEN tool_latency_ms > 0 THEN tool_latency_ms END) AS avg_tool_latency_ms,
                    COALESCE(SUM(total_tokens), 0) AS total_tokens,
                    COALESCE(SUM(prompt_tokens), 0) AS prompt_tokens,
                    COALESCE(SUM(completion_tokens), 0) AS completion_tokens,
                    SUM(CASE WHEN safety_blocked = 1 THEN 1 ELSE 0 END) AS safety_events
                FROM request_logs
                """
            ).fetchone()

            eval_avgs = {
                row["metric"]: round(float(row["avg_score"]), 4)
                for row in conn.execute(
                    "SELECT metric, AVG(score) AS avg_score FROM eval_results GROUP BY metric"
                ).fetchall()
            }

            latest_run_row = conn.execute(
                "SELECT * FROM eval_runs ORDER BY created_at DESC LIMIT 1"
            ).fetchone()

            latest_run = None
            if latest_run_row:
                latest_run = dict(latest_run_row)
                latest_run["summary"] = json.loads(latest_run.pop("summary_json") or "{}")
                latest_run["passed_thresholds"] = bool(latest_run["passed_thresholds"])

            intent_dist = {
                row["intent"]: int(row["cnt"])
                for row in conn.execute(
                    "SELECT intent, COUNT(*) AS cnt FROM request_logs GROUP BY intent"
                ).fetchall()
            }

        return {
            "total_requests": int(req_row["total_requests"] or 0),
            "successful_requests": int(req_row["successful_requests"] or 0),
            "failed_requests": int(req_row["failed_requests"] or 0),
            "avg_latency_ms": round(float(req_row["avg_latency_ms"] or 0.0), 2),
            "avg_llm_latency_ms": round(float(req_row["avg_llm_latency_ms"] or 0.0), 2),
            "avg_retrieval_latency_ms": round(float(req_row["avg_retrieval_latency_ms"] or 0.0), 2),
            "avg_tool_latency_ms": round(float(req_row["avg_tool_latency_ms"] or 0.0), 2),
            "total_tokens": int(req_row["total_tokens"] or 0),
            "prompt_tokens": int(req_row["prompt_tokens"] or 0),
            "completion_tokens": int(req_row["completion_tokens"] or 0),
            "safety_events": int(req_row["safety_events"] or 0),
            "intent_distribution": intent_dist,
            "eval_metric_averages": eval_avgs,
            "latest_eval_run": latest_run,
        }

    def list_recent_requests(self, limit: int = 30) -> list[dict[str, Any]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM request_logs ORDER BY created_at DESC LIMIT ?", (limit,)
            ).fetchall()
            result = []
            for r in rows:
                d = dict(r)
                d["success"] = bool(d["success"])
                d["safety_blocked"] = bool(d["safety_blocked"])
                d["retrieved_doc_ids"] = json.loads(d["retrieved_doc_ids"] or "[]")
                d["tool_names"] = json.loads(d["tool_names"] or "[]")
                result.append(d)
            return result

    def list_eval_runs(self, limit: int = 10) -> list[dict[str, Any]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM eval_runs ORDER BY created_at DESC LIMIT ?", (limit,)
            ).fetchall()
            result = []
            for r in rows:
                d = dict(r)
                d["summary"] = json.loads(d.pop("summary_json") or "{}")
                d["passed_thresholds"] = bool(d["passed_thresholds"])
                result.append(d)
            return result
