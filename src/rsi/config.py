"""Strongly-typed application settings with strict P-LLM / Q-LLM separation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from rsi.types import SearchLLMPreset
from rsi.workspaces import ProjectCatalog

DEFAULT_REVIEW_TIMEOUT_SECONDS = 240.0
DEFAULT_REVIEW_MAX_TOKENS = 8192


class RSISettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="RSI_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Storage, PDF Parser & Verification
    data_dir: Path = Field(default=Path("data"))
    online_citation_verify: bool = True
    pdf_parser_backend: str = Field(default="auto")  # auto | pymupdf4llm | docling | marker | pypdf

    # Privileged LLM (P-LLM)
    pllm_api_key: str = ""
    pllm_base_url: str = "https://api.deepseek.com/v1"
    pllm_model: str = "deepseek-flash"
    pllm_temperature: float = 0.2
    pllm_enable_thinking: bool = False
    pllm_timeout_seconds: float = Field(default=90.0, gt=0, allow_inf_nan=False)
    pllm_stream_timeout_seconds: float = Field(default=240.0, gt=0, allow_inf_nan=False)
    pllm_structured_max_tokens: int = Field(default=8192, ge=1024, le=65536)
    m2_review_timeout_seconds: float = Field(default=DEFAULT_REVIEW_TIMEOUT_SECONDS, gt=0, allow_inf_nan=False)
    m2_review_max_tokens: int = Field(default=DEFAULT_REVIEW_MAX_TOKENS, ge=256, le=65536)

    # Quarantined LLM (Q-LLM) - strictly tool-free extraction
    qllm_api_key: str = ""
    qllm_base_url: str = "https://api.deepseek.com/v1"
    qllm_model: str = "deepseek-flash"
    qllm_temperature: float = 0.0
    qllm_timeout_seconds: float = Field(default=90.0, gt=0, allow_inf_nan=False)

    # Optional Dense Embedding API (OpenAI-compatible /v1/embeddings; falls back to local vectors if unset)
    embedding_api_key: str = ""
    embedding_base_url: str = ""
    embedding_model: str = "text-embedding-3-small"
    embedding_dim: int = Field(default=256, ge=32, le=4096)
    embedding_timeout_seconds: float = Field(default=90.0, gt=0, allow_inf_nan=False)

    # L4 Deep Research defaults
    l4_default_min_rounds: int = Field(default=2, ge=1, le=100)
    l4_default_max_rounds: int = Field(default=5, ge=1, le=1000)
    l4_max_sources_total: int = Field(default=24, ge=1, le=5000)

    # External Search & Full-Text Providers
    openalex_email: str = ""
    openalex_api_key: str = ""
    unpaywall_email: str = ""
    semantic_scholar_api_key: str = ""
    core_api_key: str = ""
    elsevier_api_key: str = ""
    elsevier_insttoken: str = ""
    springer_api_key: str = ""
    tavily_api_key: str = ""

    # Search-Enabled LLM Native Search Provider (treated as untrusted retrieval source)
    search_llm_enabled: bool = False
    search_llm_preset: SearchLLMPreset = SearchLLMPreset.DEEPSEEK_TOOLS
    search_llm_api_key: str = ""
    search_llm_base_url: str = "https://api.deepseek.com"
    search_llm_model: str = "deepseek-flash"
    search_llm_extra_body_json: str = "{}"
    search_llm_tools_json: str = "[]"
    search_llm_timeout_seconds: float = Field(default=120.0, gt=0, allow_inf_nan=False)

    # Mathematical Anchor Defaults (aligned with V2.0 spec)
    ess_max_single: float = 2.0
    ess_max_total: float = 5.0
    m0_min_uncertainty: float = 0.50
    rmap_default_w_vague: float = 0.30
    time_decay_tau0: float = 2.0
    time_decay_lambda: float = 0.25

    @field_validator("m0_min_uncertainty")
    @classmethod
    def _validate_u_min(cls, v: float) -> float:
        if not (0.50 <= v < 1.0):
            raise ValueError("m0_min_uncertainty must be in [0.50, 1.0) per V2.0 anchor invariant")
        return v

    def parsed_search_llm_extra_body(self) -> Dict[str, Any]:
        raw = json.loads(self.search_llm_extra_body_json or "{}")
        if not isinstance(raw, dict):
            raise ValueError("RSI_SEARCH_LLM_EXTRA_BODY_JSON must be a JSON object")
        return raw

    def parsed_search_llm_tools(self) -> List[Dict[str, Any]]:
        raw = json.loads(self.search_llm_tools_json or "[]")
        if not isinstance(raw, list):
            raise ValueError("RSI_SEARCH_LLM_TOOLS_JSON must be a JSON array")
        return raw

    def effective_qllm_api_key(self) -> str:
        return self.qllm_api_key or self._shared_key_for_endpoint(self.qllm_base_url)

    def effective_search_llm_api_key(self) -> str:
        return self.search_llm_api_key or self._shared_key_for_endpoint(self.search_llm_base_url)

    def effective_embedding_api_key(self) -> str:
        return self.embedding_api_key or self._shared_key_for_endpoint(self.embedding_base_url)

    def _shared_key_for_endpoint(self, endpoint: str) -> str:
        # Only the two official DeepSeek base URL spellings are interchangeable.
        def canonical(url: str) -> str:
            url = url.rstrip("/")
            return "https://api.deepseek.com" if url == "https://api.deepseek.com/v1" else url

        return self.pllm_api_key if canonical(endpoint) == canonical(self.pllm_base_url) else ""

    def project_dir(self, project_id: str) -> Path:
        path = ProjectCatalog(self.data_dir).resolve(project_id)
        path.mkdir(parents=True, exist_ok=True)
        return path

    def register_project(self, project_id: str, workspace_dir: Path | None = None) -> Path:
        return ProjectCatalog(self.data_dir).register(project_id, workspace_dir)

    def project_db_path(self, project_id: str) -> Path:
        return self.project_dir(project_id) / "kb.sqlite3"
