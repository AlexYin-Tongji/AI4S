"""Strongly-typed application settings with strict P-LLM / Q-LLM separation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from rsi.types import SearchLLMPreset


class RSISettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="RSI_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Storage & Verification
    data_dir: Path = Field(default=Path("data"))
    online_citation_verify: bool = False

    # Privileged LLM (P-LLM)
    pllm_api_key: str = ""
    pllm_base_url: str = "https://api.deepseek.com/v1"
    pllm_model: str = "deepseek-chat"
    pllm_temperature: float = 0.2
    pllm_timeout_seconds: float = 90.0

    # Quarantined LLM (Q-LLM) - strictly tool-free extraction
    qllm_api_key: str = ""
    qllm_base_url: str = "https://api.deepseek.com/v1"
    qllm_model: str = "deepseek-chat"
    qllm_temperature: float = 0.0
    qllm_timeout_seconds: float = 90.0

    # External Search Providers
    openalex_email: str = ""
    semantic_scholar_api_key: str = ""
    tavily_api_key: str = ""

    # Search-Enabled LLM Native Search Provider (treated as untrusted retrieval source)
    search_llm_enabled: bool = False
    search_llm_preset: SearchLLMPreset = SearchLLMPreset.DEEPSEEK_TOOLS
    search_llm_api_key: str = ""
    search_llm_base_url: str = "https://api.deepseek.com"
    search_llm_model: str = "deepseek-chat"
    search_llm_extra_body_json: str = "{}"
    search_llm_tools_json: str = "[]"
    search_llm_timeout_seconds: float = 120.0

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
        return self.qllm_api_key or self.pllm_api_key

    def effective_search_llm_api_key(self) -> str:
        return self.search_llm_api_key or self.pllm_api_key

    def project_dir(self, project_id: str) -> Path:
        path = self.data_dir / "projects" / project_id
        path.mkdir(parents=True, exist_ok=True)
        return path

    def project_db_path(self, project_id: str) -> Path:
        return self.project_dir(project_id) / "kb.sqlite3"
