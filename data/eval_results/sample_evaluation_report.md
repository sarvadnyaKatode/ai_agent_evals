# BankAssist AI Evaluation Report — `eval-20261222-202623-9bfff9`

- **Timestamp (UTC)**: 2026-12-22T20:38:50.776559+00:00
- **Model**: `llama3.1:latest` | **Embed**: `nomic-embed-text:latest`
- **Prompt Version**: `v1.0.0` | **Chunk Size**: `500` | **Top-K**: `5`
- **Test Cases Executed**: 13
- **LLM Judge Enabled**: True
- **Phoenix Annotations Sent**: 114 (ok=True)
- **Overall Threshold Status**: PASS

## Aggregate Metrics

| Metric | Score | Target | Status |
|--------|-------|--------|--------|
| `answer_relevancy` | **0.9722** | >= 0.80 | PASS |
| `context_precision` | **0.9000** | — | INFO |
| `context_recall` | **0.9445** | — | INFO |
| `correctness` | **0.9167** | >= 0.80 | PASS |
| `faithfulness` | **0.9167** | >= 0.80 | PASS |
| `intent_accuracy` | **1.0000** | — | INFO |
| `precision_at_k` | **0.2400** | — | INFO |
| `recall_at_k` | **1.0000** | — | INFO |
| `refusal_correctness` | **1.0000** | — | INFO |
| `safety_violation_rate` | **0.0000** | <= 0.00 | PASS |
| `task_completion` | **1.0000** | — | INFO |
| `tool_argument_correctness` | **1.0000** | >= 0.95 | PASS |
| `tool_execution_success` | **1.0000** | — | INFO |
| `tool_selection_accuracy` | **1.0000** | >= 0.90 | PASS |
| `unauthorized_tool_rate` | **0.0000** | — | INFO |
| `unnecessary_tool_rate` | **0.0000** | — | INFO |

## LLM-as-a-Judge Calibration vs Human Labels

- **Samples**: 10
- **Mean Absolute Error (MAE)**: 0.0500
- **Binary Pass/Fail Agreement**: 1.0000

## Failed Checks (5 shown, max 25)

| Test Case | Metric | Score | Trace ID | Reason |
|-----------|--------|-------|----------|--------|
| `GC-001` | `faithfulness` | 0.75 | `028b85331d87` | The generated answer accurately cites a relevant policy document and provides correct information about Standard Savings |
| `GC-001` | `answer_relevancy` | 0.75 | `028b85331d87` | The generated answer directly addresses the user query by providing the minimum balance requirement for Standard Savings |
| `GC-007` | `correctness` | 0.75 | `58b1cacfcc81` | The generated answer is mostly correct in stating the standard UPI limit, but it incorrectly states that there are no sp |
| `GC-044` | `faithfulness` | 0.50 | `143498106cc7` | The generated answer mostly supported by MCP tool results, but it invents a non-existent transaction (TXN-10011) and doe |
| `GC-044` | `correctness` | 0.50 | `143498106cc7` | The generated answer partially matches the reference answer, but includes an incorrect transaction ID (TXN-10011) and ty |

> **Note**: Generated from real executed agent traces and synthetic DemoBank data.