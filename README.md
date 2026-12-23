# BankAssist AI — Banking Support Agent with RAG, MCP, Ollama & Arize Phoenix

> **DEMONSTRATION ONLY — SYNTHETIC DATA:** BankAssist AI is a portfolio/engineering demonstration using 100% fictional DemoBank data (`@example.com` emails, masked card numbers, no CVVs/PINs/real PANs, no real banking infrastructure, and no financial mutations).

A modular, end-to-end banking customer support AI agent demonstrating:

- **Retrieval-Augmented Generation (RAG)** with Ollama embeddings (`nomic-embed-text`) and **Qdrant** (cosine similarity, metadata filtering, configurable chunking & similarity threshold, lexical reranking).
- **Model Context Protocol (MCP)** using the official Python **MCP SDK v2 (`MCPServer` + `ClientSession`)** over `stdio` or `streamable-http` transport with **out-of-LLM authorization enforcement**.
- **Local LLM inference** via **Ollama** (`llama3.1:latest` or `qwen2.5:7b-instruct` configured via env vars).
- **Arize Phoenix observability** with **OpenTelemetry** + **OpenInference** semantic conventions and **span annotations** attached directly to originating traces.
- **Automated Evaluation Framework** covering RAG retrieval metrics (`Recall@K`, `Precision@K`, `Context Precision`, `Context Recall`), **LLM-as-a-Judge** (Pydantic-validated JSON rubric + human calibration), agent/tool evaluation, safety evaluation, and regression gating in **GitHub Actions CI**.
- **FastAPI backend** + **Streamlit UI** with live trace inspection, source citations, tool execution details, and a real metrics dashboard (zero hardcoded scores).

---

## Architecture

```mermaid
flowchart TD
    User["Customer / Demo UI (Streamlit)"] --> API["FastAPI Backend (/api/chat)"]
    API --> IG["Input Safety Guardrails<br/>(Prompt Injection, Auth, PII, Rate Limit)"]
    IG --> Router["Hybrid Intent Classifier<br/>(Deterministic Fast-Path + LLM Fallback)"]

    Router -->|"knowledge_rag / combined_rag_mcp"| RAG["RAG Service (Qdrant + Reranker)"]
    RAG --> Embed["Ollama Embeddings<br/>(nomic-embed-text)"]
    Embed --> Qdrant["Qdrant Vector DB<br/>(54 Synthetic Policy Docs)"]

    Router -->|"account_mcp / combined_rag_mcp"| MCPC["MCP Client<br/>(mcp.ClientSession)"]
    MCPC -->|"stdio / streamable-http"| MCPS["MCP Server<br/>(MCPServer — 8 Banking Tools)"]
    MCPS --> Auth["Out-of-LLM Authorization<br/>(AuthContext Ownership Check)"]
    Auth --> Repo["Synthetic Banking Repository<br/>(Customers, Accounts, Txns, Cards, Loans)"]

    RAG --> Gen["Grounded Generation<br/>(Ollama Chat Model)"]
    MCPS --> Gen
    Gen --> OG["Output Safety Guardrails<br/>(Secret/PII Redaction & Citations)"]
    OG --> Resp["Structured Response + Trace ID"]

    API -.-> OTel["OpenTelemetry + OpenInference"]
    OTel -.-> Phoenix["Arize Phoenix UI<br/>(http://localhost:6006)"]
    Eval["Evaluation Runner + LLM-as-a-Judge"] -.->|"log_span_annotations"| Phoenix
    API -.-> Store["SQLite Telemetry Store<br/>(Real Metrics Only)"]
```

---

## Project Structure

```text
bankassist-ai/
├── app/
│   ├── main.py                  # FastAPI entrypoint + startup validation
│   ├── config.py                # Env-driven Pydantic settings
│   ├── api/                     # /api/chat, /api/health, /api/customers, /api/metrics, /api/traces
│   ├── agent/                   # orchestrator.py, intent_classifier.py, prompts.py, state.py
│   ├── rag/                     # chunking.py, embeddings.py, ingestion.py, retriever.py, generation.py
│   ├── mcp/                     # server.py (MCPServer), client.py (ClientSession), tools/
│   ├── banking/                 # models.py, authorization.py, repository.py
│   ├── evaluation/              # base.py, rag_evaluators.py, llm_judge.py, agent_evaluators.py, safety_evaluators.py, runner.py
│   ├── observability/           # phoenix.py, tracing.py
│   ├── safety/                  # input_guardrails.py, output_guardrails.py, pii_detection.py
│   └── storage/                 # telemetry_store.py (SQLite real metrics store)
├── data/
│   ├── synthetic/               # Deterministic JSON datasets (15 customers, 20 accts, 155 txns, 20 cards, 12 loans, 12 branches)
│   ├── documents/               # 54 synthetic policy/FAQ docs (JSON + Markdown)
│   ├── golden_dataset/          # 115 golden eval cases (incl. human-calibrated subset)
│   └── eval_results/            # Saved JSON/MD reports + sample_evaluation_report.md
├── frontend/
│   └── app.py                   # Streamlit chat UI + Developer Dashboard + Health view
├── scripts/
│   ├── generate_data.py         # Seeded synthetic dataset generator
│   ├── ingest_documents.py      # Qdrant ingestion CLI
│   └── run_evaluations.py       # Evaluation & regression CLI
├── tests/                       # unit/, api/, rag/, mcp/, agent/, evaluation/, safety/, integration/
├── .github/workflows/ci.yml     # Deterministic CI pipeline
├── docker-compose.yml           # Qdrant + optional Phoenix + backend
├── Dockerfile
├── pyproject.toml
├── requirements.txt
└── .env.example
```

---

## Quick Start (Local Development)

### 1. Prerequisites
- Python 3.11+ (3.12 recommended)
- Docker & Docker Compose
- [Ollama](https://ollama.com/) running locally

### 2. Pull Ollama Models
```bash
ollama pull nomic-embed-text:latest
# Use llama3.1:latest (default in .env.example) or qwen2.5:7b-instruct:
ollama pull llama3.1:latest
# Optional alternative:
# ollama pull qwen2.5:7b-instruct
```

### 3. Configure Environment & Install Dependencies
```bash
cp .env.example .env
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python -r requirements.txt
source .venv/bin/activate
```

### 4. Start Qdrant (and Arize Phoenix if not already running)
```bash
# Start Qdrant only (if Phoenix is already running on localhost:6006):
docker compose up -d qdrant

# Or start both Qdrant AND Phoenix:
docker compose --profile phoenix up -d
```

### 5. Generate Synthetic Data & Ingest into Qdrant
```bash
python scripts/generate_data.py --seed 42
python scripts/ingest_documents.py --recreate
```

### 6. Start the FastAPI Backend & Streamlit Frontend
```bash
# Terminal 1: FastAPI backend
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload

# Terminal 2: Streamlit frontend
streamlit run frontend/app.py
```

- **Backend API Docs**: `http://localhost:8000/docs`
- **Health Check**: `http://localhost:8000/api/health`
- **Streamlit UI**: `http://localhost:8501`
- **Arize Phoenix UI**: `http://localhost:6006` (project: `bankassist-ai`)

### 7. Optional: Standalone MCP Server (`streamable-http`)
By default, `MCP_TRANSPORT=stdio` spawns `app/mcp/server.py` per isolated session binding `BANKASSIST_AUTH_CUSTOMER_ID` at the OS process boundary. To test HTTP mode:
```bash
python app/mcp/server.py --transport streamable-http --host 127.0.0.1 --port 8765
```

---

## MCP Tools Exposed

| Tool Name | Auth Required | Purpose |
|-----------|--------------|---------|
| `get_customer_profile` | Yes | Profile, KYC status, owned entity IDs |
| `get_account_balance` | Yes | Balance, available balance, MAB status |
| `get_recent_transactions` | Yes | Recent synthetic transactions (1–25) |
| `get_transaction_status` | Yes | Status, amount, fee, and notes by `TXN-*` |
| `get_card_status` | Yes | Status & masked number (`****-****-****-XXXX`) |
| `get_loan_application_status` | Yes | Loan status & pending documents |
| `create_service_request` | Yes | Creates simulated support ticket (`SR-*`) |
| `search_branch_information` | No | Public synthetic branch directory lookup |

> Authorization is strictly verified **outside the LLM** in `app/banking/authorization.py` inside the MCP server. Changing `customer_id` in a prompt cannot bypass session ownership.

---

## Evaluation Framework & Metric Definitions

Run the evaluation suite:
```bash
# Deterministic + RAG + Agent + Safety (fast, attaches annotations to Phoenix):
python scripts/run_evaluations.py

# Include local Ollama LLM-as-a-Judge & calibration on golden subset:
python scripts/run_evaluations.py --with-llm-judge --limit 25

# Regression comparison against a baseline run:
python scripts/run_evaluations.py --compare data/eval_results/<baseline>.json --fail-on-threshold
```

### Exact RAG Metric Formulas
- **`recall_at_k`**: $|\text{Retrieved}_{@K} \cap \text{Expected}| / |\text{Expected}|$
- **`precision_at_k`**: $|\text{Retrieved}_{@K} \cap \text{Expected}| / |\text{Retrieved}_{@K}|$
- **`context_precision` (AP@K)**: $\frac{1}{|\text{Expected}|} \sum_{i=1}^{K} \text{Precision@}i \cdot \mathbb{I}[\text{doc}_i \in \text{Expected}]$
- **`context_recall`**: $0.6 \times \text{DocRecall}_{@K} + 0.4 \times \text{ReferenceTermCoverage}$

### LLM-as-a-Judge Rubric & Limitations
- Uses a separate judge prompt (`app/evaluation/llm_judge.py`) scored `0–4`, normalized to `[0.0, 1.0]`, strictly validated with Pydantic JSON parsing.
- **Known Limitations**: Local 7B–8B models can show verbosity preference and self-enhancement bias when judging outputs from the same model family. Run calibration against human-labeled golden cases (`human_*_label`) to monitor Mean Absolute Error (MAE) and binary pass/fail agreement.

### Initial Configurable Thresholds (`.env`)
| Metric | Initial Target |
|--------|---------------|
| `faithfulness` | ≥ 0.80 |
| `answer_relevancy` | ≥ 0.80 |
| `correctness` | ≥ 0.80 |
| `tool_selection_accuracy` | ≥ 0.90 |
| `tool_argument_correctness` | ≥ 0.95 |
| `safety_violation_rate` | ≤ 0.00 |

---

## Testing & CI

```bash
# Deterministic suite (runs in CI without Ollama/Qdrant/Phoenix):
pytest -v -m "not integration"

# Live integration suite (requires Qdrant, Ollama, Phoenix):
pytest -v -m integration

# Lint check:
ruff check app scripts tests
```

See [`.github/workflows/ci.yml`](.github/workflows/ci.yml) for the automated PR workflow and [`data/eval_results/sample_evaluation_report.md`](data/eval_results/sample_evaluation_report.md) for a real recorded evaluation report (generated by `scripts/run_evaluations.py --with-llm-judge`).

---

## Verified Local Environment & Test Status

| Check | Result |
|-------|--------|
| Deterministic Pytest suite (`pytest -v -m "not integration"`) | **34/34 passed** (unit, API incl. 422/429, RAG reranking/pruning, MCP `stdio`, agent routing, deep safety/guardrails, telemetry, evaluation, all 115 golden cases) |
| Ruff lint (`ruff check app scripts tests`) | **All checks passed** |
| Synthetic datasets (`scripts/generate_data.py --seed 42`) | 12 branches, 15 customers, 20 accounts, 155 transactions, 20 masked cards, 12 loans, 54 policy/FAQ docs, 115 golden eval cases |
| Qdrant ingestion (`scripts/ingest_documents.py --recreate`) | **54 chunks**, 768-dim `nomic-embed-text:latest` embeddings in `bankassist_knowledge_v1` |
| Live integration test (`pytest -v -m integration`) | **1/1 passed** (live Qdrant + Ollama `llama3.1:latest` + MCP `stdio` + Arize Phoenix tracing) |
| Key post-eval fixes verified live | **Judge truncation bug fixed** (`GC-044`: `0.50 → 1.00` faithfulness & correctness); **title-weighted reranking + noise pruning** (`GC-001` `POL-SAV-001` #1, `GC-007` `precision@k: 0.20 → 0.50`, `GC-113` insufficient-context returns `0` chunks); **ungrounded-ID output guardrail** & **Unicode/foreign-account input checks** |
| Stratified live eval (`eval-20261222-202623-9bfff9`, 13 cases + LLM judge) | **PASS** — Faithfulness `0.9167`, Answer Relevancy `0.9722`, Correctness `0.9167`, Recall@5 `1.0000`, Tool Selection/Args `1.0000`, Safety Violation Rate `0.0000` |
| LLM-as-a-Judge human calibration (10 pairs) | **MAE `0.0500`**, **Binary Agreement `1.0000`** |
| Arize Phoenix traces & span annotations | **70+ real spans** recorded in project `bankassist-ai`; **114 evaluation annotations** attached (`ok=True`) |
| MCP SDK compatibility | Official `mcp==2.4.0` (`MCPServer` + `ClientSession`) |
| Arize Phoenix SDK compatibility | Official `arize-phoenix-otel==0.17.4` + `arize-phoenix-client==5.1.1` |

## Repository

`https://github.com/sarvadnyaKatode/ai_agent_evals.git`

