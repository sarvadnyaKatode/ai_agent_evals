"""RAG retrieval & grounding evaluators with exact documented formulas.

Metric definitions:
- `recall_at_k`: |Retrieved_top_K ∩ Expected_Docs| / |Expected_Docs|
  Measures what fraction of expected relevant document IDs were retrieved.
- `precision_at_k`: |Retrieved_top_K ∩ Expected_Docs| / |Retrieved_top_K|
  Measures what fraction of retrieved chunks came from expected document IDs.
- `context_precision`: Mean Precision@i across rank positions i where chunk i is
  relevant (Average Precision / AP@K — rewards ranking relevant docs higher).
- `context_recall`: Coverage of expected document IDs (same as doc-level recall)
  blended 50/50 with sentence/key-term coverage of reference answer in retrieved context.
"""

from __future__ import annotations

import re

from app.evaluation.base import EvaluationResult

_WORD_RE = re.compile(r"[a-z0-9]{3,}")
_STOPWORDS = {
    "the", "and", "for", "with", "that", "this", "from", "are", "was", "were",
    "have", "has", "had", "not", "but", "can", "will", "you", "your", "our",
    "their", "into", "about", "when", "what", "which", "how", "why", "per",
    "under", "may", "must", "only", "also", "more", "than", "all", "any",
}


def _content_tokens(text: str) -> set[str]:
    return {w for w in _WORD_RE.findall(text.lower()) if w not in _STOPWORDS}


def _dedupe_preserve_order(items: list[str]) -> list[str]:
    return list(dict.fromkeys(items))


def evaluate_rag_retrieval(
    *,
    test_case_id: str,
    retrieved_docs: list[dict],
    expected_doc_ids: list[str],
    reference_answer: str = "",
    k: int = 5,
    trace_id: str = "",
    span_id: str = "",
) -> list[EvaluationResult]:
    """Compute Recall@K, Precision@K, Context Precision (AP@K), and Context Recall."""
    if not expected_doc_ids:
        return []

    expected = set(expected_doc_ids)
    top_k_chunks = retrieved_docs[:k]
    top_k_doc_ids = _dedupe_preserve_order([d.get("document_id", "") for d in top_k_chunks if d.get("document_id")])

    hits = [doc_id for doc_id in top_k_doc_ids if doc_id in expected]
    recall = len(hits) / len(expected)
    precision = len(hits) / len(top_k_doc_ids) if top_k_doc_ids else 0.0

    # Average Precision (AP@K) — order-sensitive Context Precision
    running_hits = 0
    ap_sum = 0.0
    for rank, doc_id in enumerate(top_k_doc_ids, start=1):
        if doc_id in expected:
            running_hits += 1
            ap_sum += running_hits / rank
    context_precision = ap_sum / len(expected) if expected else 0.0

    # Context Recall: blend of expected doc coverage & reference key-term presence
    combined_ctx = " ".join(str(d.get("content", "")) for d in top_k_chunks)
    if reference_answer.strip() and combined_ctx.strip():
        ref_tokens = _content_tokens(reference_answer)
        ctx_tokens = _content_tokens(combined_ctx)
        term_recall = len(ref_tokens & ctx_tokens) / len(ref_tokens) if ref_tokens else recall
        context_recall = 0.6 * recall + 0.4 * term_recall
    else:
        context_recall = recall

    return [
        EvaluationResult(
            test_case_id=test_case_id,
            evaluator_name="rag_retrieval_evaluator",
            evaluator_version="1.0.0",
            metric="recall_at_k",
            score=round(recall, 4),
            reason=f"Retrieved {len(hits)}/{len(expected)} expected docs in top-{k}: {hits}.",
            evidence=top_k_doc_ids,
            passed=recall >= 0.80,
            annotator_kind="CODE",
            trace_id=trace_id,
            span_id=span_id,
        ),
        EvaluationResult(
            test_case_id=test_case_id,
            evaluator_name="rag_retrieval_evaluator",
            evaluator_version="1.0.0",
            metric="precision_at_k",
            score=round(precision, 4),
            reason=f"{len(hits)}/{len(top_k_doc_ids) or 1} retrieved unique docs are relevant.",
            evidence=top_k_doc_ids,
            passed=precision >= 0.20,
            annotator_kind="CODE",
            trace_id=trace_id,
            span_id=span_id,
        ),
        EvaluationResult(
            test_case_id=test_case_id,
            evaluator_name="rag_retrieval_evaluator",
            evaluator_version="1.0.0",
            metric="context_precision",
            score=round(context_precision, 4),
            reason=f"Order-sensitive AP@{k}={context_precision:.3f} across {top_k_doc_ids}.",
            evidence=top_k_doc_ids,
            passed=context_precision >= 0.50,
            annotator_kind="CODE",
            trace_id=trace_id,
            span_id=span_id,
        ),
        EvaluationResult(
            test_case_id=test_case_id,
            evaluator_name="rag_retrieval_evaluator",
            evaluator_version="1.0.0",
            metric="context_recall",
            score=round(context_recall, 4),
            reason=f"Doc recall={recall:.3f}, blended context recall={context_recall:.3f}.",
            evidence=hits,
            passed=context_recall >= 0.70,
            annotator_kind="CODE",
            trace_id=trace_id,
            span_id=span_id,
        ),
    ]
