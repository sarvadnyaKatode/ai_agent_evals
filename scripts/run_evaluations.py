"""CLI script to run BankAssist AI golden dataset evaluations & regression checks."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.agent.orchestrator import BankingAgentOrchestrator
from app.banking.repository import BankingRepository
from app.config import get_settings
from app.evaluation.base import compare_eval_runs
from app.evaluation.runner import run_evaluation_suite
from app.mcp.client import BankingMCPClient
from app.observability.phoenix import init_phoenix_tracing
from app.rag.embeddings import OllamaClient
from app.rag.retriever import RAGRetriever
from app.storage.telemetry_store import TelemetryStore


async def _run(args: argparse.Namespace) -> int:
    settings = get_settings()
    init_phoenix_tracing(
        enabled=settings.phoenix_enabled and not args.no_phoenix,
        project_name=settings.phoenix_project_name,
        collector_endpoint=settings.phoenix_collector_endpoint,
        otlp_endpoint=settings.resolved_otlp_endpoint,
    )
    repo = BankingRepository(data_dir=settings.data_path)
    repo.load()
    ollama = OllamaClient(
        base_url=settings.ollama_base_url,
        chat_model=settings.ollama_chat_model,
        embed_model=settings.ollama_embed_model,
        timeout_seconds=settings.ollama_timeout_seconds,
    )
    retriever = RAGRetriever(
        ollama_client=ollama,
        qdrant_url=settings.qdrant_url,
        qdrant_api_key=settings.qdrant_api_key,
        collection_name=settings.qdrant_collection_name,
        top_k=settings.rag_top_k,
        similarity_threshold=settings.rag_similarity_threshold,
        min_rerank_score=settings.rag_min_rerank_score,
        relative_score_ratio=settings.rag_relative_score_ratio,
        enable_reranking=settings.rag_enable_reranking,
    )
    mcp_client = BankingMCPClient(
        transport=settings.mcp_transport,
        server_url=settings.mcp_server_url,
        data_dir=str(settings.data_path),
        timeout_seconds=settings.mcp_tool_timeout_seconds,
        max_retries=settings.mcp_max_retries,
    )
    telemetry = TelemetryStore(settings.runtime_db_path)
    orchestrator = BankingAgentOrchestrator(settings, repo, ollama, retriever, mcp_client, telemetry)

    report = await run_evaluation_suite(
        orchestrator,
        settings,
        limit=args.limit,
        categories=args.category,
        with_llm_judge=args.with_llm_judge,
        attach_phoenix=not args.no_phoenix,
        telemetry=telemetry,
    )

    print(json.dumps(
        {
            "run_id": report["run_id"],
            "total_cases": report["total_cases"],
            "passed_thresholds": report["passed_thresholds"],
            "summary_metrics": report["summary_metrics"],
            "phoenix_annotations_sent": report["phoenix_annotations_sent"],
            "calibration": report["calibration"],
            "markdown_report_path": report["markdown_report_path"],
            "json_report_path": report["json_report_path"],
        },
        indent=2,
    ))

    exit_code = 0
    if args.compare:
        baseline = json.loads(Path(args.compare).read_text(encoding="utf-8"))
        reg = compare_eval_runs(baseline, report, tolerance=args.tolerance)
        print("\nRegression comparison:")
        print(json.dumps(reg.to_dict(), indent=2))
        if reg.has_regression:
            exit_code = 2

    if args.fail_on_threshold and not report["passed_thresholds"]:
        exit_code = 1
    return exit_code


def main() -> None:
    parser = argparse.ArgumentParser(description="Run BankAssist AI evaluation suite")
    parser.add_argument("--limit", type=int, default=None, help="Limit number of test cases")
    parser.add_argument("--category", action="append", default=None, help="Filter intent/safety category")
    parser.add_argument("--with-llm-judge", action="store_true", help="Enable Ollama LLM-as-a-Judge")
    parser.add_argument("--no-phoenix", action="store_true", help="Disable Phoenix tracing/annotations")
    parser.add_argument("--compare", type=str, default=None, help="Baseline eval JSON path for regression diff")
    parser.add_argument("--tolerance", type=float, default=0.05, help="Regression tolerance")
    parser.add_argument("--fail-on-threshold", action="store_true", help="Exit non-zero if thresholds fail")
    args = parser.parse_args()
    raise SystemExit(asyncio.run(_run(args)))


if __name__ == "__main__":
    main()
