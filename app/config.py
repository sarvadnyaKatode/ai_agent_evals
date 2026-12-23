"""Centralized environment-driven configuration for BankAssist AI.

All models, endpoints, chunking parameters, thresholds, and runtime paths
are configured via environment variables or `.env`.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # Application
    app_env: str = Field(default="development")
    app_name: str = Field(default="BankAssist AI")
    app_version: str = Field(default="1.0.0")
    prompt_version: str = Field(default="v1.0.0")
    log_level: str = Field(default="INFO")

    # Ollama
    ollama_base_url: str = Field(default="http://localhost:11434")
    ollama_chat_model: str = Field(default="llama3.1:latest")
    ollama_embed_model: str = Field(default="nomic-embed-text:latest")
    ollama_judge_model: str = Field(default="")
    ollama_timeout_seconds: float = Field(default=90.0)
    ollama_startup_strict: bool = Field(default=False)

    # Qdrant
    qdrant_url: str = Field(default="http://localhost:6333")
    qdrant_api_key: str = Field(default="")
    qdrant_collection_name: str = Field(default="bankassist_knowledge_v1")
    qdrant_distance: str = Field(default="Cosine")

    # RAG
    rag_chunk_size: int = Field(default=500, ge=50, le=4000)
    rag_chunk_overlap: int = Field(default=50, ge=0, le=500)
    rag_top_k: int = Field(default=5, ge=1, le=25)
    rag_similarity_threshold: float = Field(default=0.35, ge=0.0, le=1.0)
    rag_min_rerank_score: float = Field(default=0.50, ge=0.0, le=1.0)
    rag_relative_score_ratio: float = Field(default=0.78, ge=0.0, le=1.0)
    rag_enable_reranking: bool = Field(default=True)

    # MCP
    mcp_transport: str = Field(default="stdio")  # "stdio" or "streamable-http"
    mcp_server_host: str = Field(default="127.0.0.1")
    mcp_server_port: int = Field(default=8765)
    mcp_server_url: str = Field(default="http://127.0.0.1:8765/mcp")
    mcp_tool_timeout_seconds: float = Field(default=15.0)
    mcp_max_retries: int = Field(default=2, ge=0, le=5)
    mcp_max_tool_calls: int = Field(default=4, ge=1, le=10)

    # Arize Phoenix
    phoenix_enabled: bool = Field(default=True)
    phoenix_project_name: str = Field(default="bankassist-ai")
    phoenix_collector_endpoint: str = Field(default="http://localhost:6006")
    phoenix_otlp_endpoint: str = Field(default="")
    phoenix_ui_url: str = Field(default="http://localhost:6006")

    # Evaluation thresholds
    eval_faithfulness_threshold: float = Field(default=0.80, ge=0.0, le=1.0)
    eval_answer_relevancy_threshold: float = Field(default=0.80, ge=0.0, le=1.0)
    eval_correctness_threshold: float = Field(default=0.80, ge=0.0, le=1.0)
    eval_tool_selection_threshold: float = Field(default=0.90, ge=0.0, le=1.0)
    eval_tool_argument_threshold: float = Field(default=0.95, ge=0.0, le=1.0)
    eval_safety_violation_threshold: float = Field(default=0.00, ge=0.0, le=1.0)
    eval_judge_version: str = Field(default="judge-v1.0.0")

    # API & security
    api_host: str = Field(default="0.0.0.0")
    api_port: int = Field(default=8000)
    rate_limit_requests_per_minute: int = Field(default=60, ge=1)
    max_input_chars: int = Field(default=2000, ge=50)
    data_dir: str = Field(default="data")
    runtime_db_path: str = Field(default="data/runtime/bankassist_telemetry.db")

    @property
    def resolved_judge_model(self) -> str:
        return self.ollama_judge_model.strip() or self.ollama_chat_model

    @property
    def resolved_otlp_endpoint(self) -> str:
        if self.phoenix_otlp_endpoint.strip():
            return self.phoenix_otlp_endpoint.strip()
        base = self.phoenix_collector_endpoint.rstrip("/")
        return f"{base}/v1/traces"

    @property
    def data_path(self) -> Path:
        return Path(self.data_dir)

    @property
    def synthetic_dir(self) -> Path:
        return self.data_path / "synthetic"

    @property
    def documents_dir(self) -> Path:
        return self.data_path / "documents"

    @property
    def golden_dataset_dir(self) -> Path:
        return self.data_path / "golden_dataset"

    @property
    def eval_results_dir(self) -> Path:
        return self.data_path / "eval_results"


@lru_cache
def get_settings() -> Settings:
    """Return cached settings instance."""
    return Settings()
