"""DeepSeek-Harness-inspired Provider Pool + Role Routing settings store.

Separates:
1. Provider Pool (base_url, api_protocol, available models, api_key_env / stored credentials)
2. Role Routing (P-LLM, Q-LLM, Search-LLM) with explicit architectural role descriptions
3. Non-sensitive config (data/ui_settings.json) vs credentials (data/.credentials.json)
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field

from rsi.config import RSISettings
from rsi.types import SearchLLMPreset


class ModelProviderConfig(BaseModel):
    provider_id: str
    display_name: str
    api_protocol: str = "openai-completions"
    base_url: str
    api_key_env: str = ""
    has_stored_key: bool = False
    masked_key: str = ""
    models: List[str] = Field(default_factory=list)
    default_thinking: bool = False


class RoleRouteConfig(BaseModel):
    provider_id: str
    model: str
    temperature: float = 0.2
    enable_thinking: bool = False


class SearchLLMRouteConfig(BaseModel):
    enabled: bool = False
    provider_id: str = "deepseek-official"
    model: str = "deepseek-chat"
    preset: SearchLLMPreset = SearchLLMPreset.DEEPSEEK_TOOLS
    extra_body_json: str = "{}"
    tools_json: str = "[]"


class ExternalSearchConfig(BaseModel):
    openalex_email: str = ""
    tavily_api_key_masked: str = ""
    has_tavily_key: bool = False
    online_citation_verify: bool = False


class UISettingsState(BaseModel):
    providers: List[ModelProviderConfig]
    pllm: RoleRouteConfig
    qllm: RoleRouteConfig
    search_llm: SearchLLMRouteConfig
    external_search: ExternalSearchConfig


class ProviderUpsertPayload(BaseModel):
    provider_id: str
    display_name: str
    api_protocol: str = "openai-completions"
    base_url: str
    api_key_env: str = ""
    api_key: Optional[str] = None  # None or "" preserves existing stored key unless clear_key=True
    clear_key: bool = False
    models: List[str] = Field(default_factory=list)
    default_thinking: bool = False


class UISettingsUpdatePayload(BaseModel):
    providers: List[ProviderUpsertPayload]
    pllm: RoleRouteConfig
    qllm: RoleRouteConfig
    search_llm: SearchLLMRouteConfig
    openalex_email: str = ""
    tavily_api_key: Optional[str] = None
    clear_tavily_key: bool = False
    online_citation_verify: bool = False


LLM_ROLE_DESCRIPTIONS: List[Dict[str, Any]] = [
    {
        "role_key": "pllm",
        "title": "① 主推理大脑：P-LLM（Privileged LLM）",
        "badge": "必配 · 核心规划",
        "purpose": "负责高智力科研推理：M0-1 意图解构与歧义槽位识别、M0-2 三轮检索策略规划、M0-3 四层知识库骨架设计、M0-4 STOP 探索报告撰写（以及后续 M1 问题界定 / M2 提出竞争假设 / M3 实证方案设计）。",
        "security_boundary": "不直接读取未清洗的原始脏网页，仅处理系统内部已结构化的受控上下文。",
        "recommendation": "推荐强推理/强指令模型（如 deepseek-chat / deepseek-reasoner、qwen-max、gpt-4o、gemini-2.5-pro）。",
    },
    {
        "role_key": "qllm",
        "title": "② CaMeL 隔离清洗工：Q-LLM（Quarantined LLM）",
        "badge": "必配 · 安全隔离",
        "purpose": "专门读取外部不可信原始文本（论文摘要、行业年报、网页片段），抽取标准化的 QuarantinedEvidenceCard（含样本量、GRADE 等级、三元组与定量占比）。",
        "security_boundary": "遵循 CaMeL 安全契约：底层物理禁用所有工具权限（tools=None），温度锁定低值，彻底阻断网页中隐藏的 Prompt Injection 劫持主大脑或篡改知识库。",
        "recommendation": "推荐速度快、JSON 输出稳定、性价比高的模型（如 deepseek-chat、qwen-plus、gpt-4o-mini）；可直接复用与 P-LLM 相同的 Provider 端点。",
    },
    {
        "role_key": "search_llm",
        "title": "③ 原生联网搜索通道：Search-LLM（可选增强）",
        "badge": "可选 · 联网补全",
        "purpose": "在免费学术源（OpenAlex + arXiv）之外，利用大模型 API 自带的联网搜索能力检索最新中文行业年报、市场调研数据与政策资讯。",
        "security_boundary": "即便来自大模型联网搜索，其返回内容仍按“不可信外部原始文本”处理，必须再次流经 Q-LLM 清洗与确定性 CitationVerifier 核验后才能写入 T3 冷池。",
        "recommendation": "支持 DeepSeek 官方服务端工具（deepseek_web_search）、阿里云 DashScope/通义千问（enable_search）、OpenAI web_search_options 或自定义参数；不开启时默认仅使用免费学术源。",
    },
]


def _mask_secret(secret: str) -> str:
    if not secret:
        return ""
    if len(secret) <= 8:
        return "*" * len(secret)
    return f"{secret[:4]}...{secret[-4:]}"


def _default_providers(env_settings: RSISettings) -> List[Dict[str, Any]]:
    return [
        {
            "provider_id": "deepseek-official",
            "display_name": "DeepSeek 官方 API",
            "api_protocol": "openai-completions",
            "base_url": env_settings.pllm_base_url or "https://api.deepseek.com/v1",
            "api_key_env": "DEEPSEEK_API_KEY",
            "models": ["deepseek-chat", "deepseek-reasoner"],
            "default_thinking": False,
        },
        {
            "provider_id": "dashscope-qwen",
            "display_name": "阿里云 DashScope / 通义千问",
            "api_protocol": "openai-completions",
            "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",
            "api_key_env": "DASHSCOPE_API_KEY",
            "models": ["qwen-max", "qwen-plus", "qwen-turbo"],
            "default_thinking": False,
        },
        {
            "provider_id": "openai-official",
            "display_name": "OpenAI / 兼容中转端点",
            "api_protocol": "openai-completions",
            "base_url": "https://api.openai.com/v1",
            "api_key_env": "OPENAI_API_KEY",
            "models": ["gpt-4o", "gpt-4o-mini"],
            "default_thinking": False,
        },
        {
            "provider_id": "local-ollama",
            "display_name": "本地 Ollama",
            "api_protocol": "openai-completions",
            "base_url": "http://127.0.0.1:11434/v1",
            "api_key_env": "",
            "models": ["qwen2.5:14b", "deepseek-r1:14b"],
            "default_thinking": False,
        },
    ]


class SettingsStore:
    """Persists Provider Pool + Role Routing config and separate local credentials."""

    def __init__(self, data_dir: Path, env_settings: Optional[RSISettings] = None) -> None:
        self.data_dir = data_dir
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.config_path = self.data_dir / "ui_settings.json"
        self.creds_path = self.data_dir / ".credentials.json"
        self.env_settings = env_settings or RSISettings(data_dir=data_dir)

    def _load_creds(self) -> Dict[str, str]:
        if not self.creds_path.exists():
            return {}
        try:
            raw = json.loads(self.creds_path.read_text(encoding="utf-8"))
            return {str(k): str(v) for k, v in raw.items()} if isinstance(raw, dict) else {}
        except Exception:
            return {}

    def _save_creds(self, creds: Dict[str, str]) -> None:
        self.creds_path.write_text(
            json.dumps(creds, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    def _default_raw_config(self) -> Dict[str, Any]:
        env = self.env_settings
        return {
            "providers": _default_providers(env),
            "pllm": {
                "provider_id": "deepseek-official",
                "model": env.pllm_model or "deepseek-chat",
                "temperature": env.pllm_temperature,
                "enable_thinking": False,
            },
            "qllm": {
                "provider_id": "deepseek-official",
                "model": env.qllm_model or "deepseek-chat",
                "temperature": env.qllm_temperature,
                "enable_thinking": False,
            },
            "search_llm": {
                "enabled": env.search_llm_enabled,
                "provider_id": "deepseek-official",
                "model": env.search_llm_model or "deepseek-chat",
                "preset": env.search_llm_preset.value,
                "extra_body_json": env.search_llm_extra_body_json,
                "tools_json": env.search_llm_tools_json,
            },
            "external_search": {
                "openalex_email": env.openalex_email,
                "online_citation_verify": env.online_citation_verify,
            },
        }

    def _load_raw_config(self) -> Dict[str, Any]:
        if not self.config_path.exists():
            return self._default_raw_config()
        try:
            return json.loads(self.config_path.read_text(encoding="utf-8"))
        except Exception:
            return self._default_raw_config()

    def resolve_provider_api_key(self, provider_id: str, api_key_env: str = "") -> str:
        """Resolve key priority: local .credentials.json -> api_key_env -> RSI_PLLM_API_KEY."""
        creds = self._load_creds()
        stored = creds.get(f"provider:{provider_id}", "")
        if stored:
            return stored
        if api_key_env and os.environ.get(api_key_env):
            return os.environ[api_key_env]
        if provider_id == "deepseek-official" and self.env_settings.pllm_api_key:
            return self.env_settings.pllm_api_key
        return ""

    def resolve_tavily_key(self) -> str:
        creds = self._load_creds()
        return creds.get("service:tavily", "") or self.env_settings.tavily_api_key

    def load_state(self) -> UISettingsState:
        raw = self._load_raw_config()
        providers: List[ModelProviderConfig] = []
        for p in raw.get("providers", []):
            pid = p["provider_id"]
            env_name = p.get("api_key_env", "")
            resolved_key = self.resolve_provider_api_key(pid, env_name)
            providers.append(
                ModelProviderConfig(
                    provider_id=pid,
                    display_name=p.get("display_name", pid),
                    api_protocol=p.get("api_protocol", "openai-completions"),
                    base_url=p.get("base_url", ""),
                    api_key_env=env_name,
                    has_stored_key=bool(resolved_key),
                    masked_key=_mask_secret(resolved_key),
                    models=list(p.get("models", [])),
                    default_thinking=bool(p.get("default_thinking", False)),
                )
            )
        tavily_key = self.resolve_tavily_key()
        ext = raw.get("external_search", {})
        return UISettingsState(
            providers=providers,
            pllm=RoleRouteConfig.model_validate(raw["pllm"]),
            qllm=RoleRouteConfig.model_validate(raw["qllm"]),
            search_llm=SearchLLMRouteConfig.model_validate(raw["search_llm"]),
            external_search=ExternalSearchConfig(
                openalex_email=ext.get("openalex_email", ""),
                tavily_api_key_masked=_mask_secret(tavily_key),
                has_tavily_key=bool(tavily_key),
                online_citation_verify=bool(ext.get("online_citation_verify", False)),
            ),
        )

    def save_state(self, payload: UISettingsUpdatePayload) -> UISettingsState:
        creds = self._load_creds()
        stored_providers: List[Dict[str, Any]] = []
        for p in payload.providers:
            cred_key = f"provider:{p.provider_id}"
            if p.clear_key:
                creds.pop(cred_key, None)
            elif p.api_key and p.api_key.strip():
                creds[cred_key] = p.api_key.strip()
            stored_providers.append(
                {
                    "provider_id": p.provider_id,
                    "display_name": p.display_name,
                    "api_protocol": p.api_protocol,
                    "base_url": p.base_url.strip(),
                    "api_key_env": p.api_key_env.strip(),
                    "models": [m.strip() for m in p.models if m.strip()],
                    "default_thinking": p.default_thinking,
                }
            )

        if payload.clear_tavily_key:
            creds.pop("service:tavily", None)
        elif payload.tavily_api_key and payload.tavily_api_key.strip():
            creds["service:tavily"] = payload.tavily_api_key.strip()

        self._save_creds(creds)

        raw = {
            "providers": stored_providers,
            "pllm": payload.pllm.model_dump(mode="json"),
            "qllm": payload.qllm.model_dump(mode="json"),
            "search_llm": payload.search_llm.model_dump(mode="json"),
            "external_search": {
                "openalex_email": payload.openalex_email.strip(),
                "online_citation_verify": payload.online_citation_verify,
            },
        }
        self.config_path.write_text(json.dumps(raw, ensure_ascii=False, indent=2), encoding="utf-8")
        return self.load_state()

    def to_runtime_rsi_settings(self) -> RSISettings:
        """Compile Provider Pool + Role Routing into a concrete RSISettings for pipeline execution."""
        state = self.load_state()
        prov_map = {p.provider_id: p for p in state.providers}

        def _resolve_route(pid: str) -> tuple[str, str]:
            p = prov_map.get(pid)
            if p is None:
                return "", ""
            return p.base_url, self.resolve_provider_api_key(pid, p.api_key_env)

        p_url, p_key = _resolve_route(state.pllm.provider_id)
        q_url, q_key = _resolve_route(state.qllm.provider_id)
        s_url, s_key = _resolve_route(state.search_llm.provider_id)

        return RSISettings(
            data_dir=self.data_dir,
            online_citation_verify=state.external_search.online_citation_verify,
            pllm_api_key=p_key,
            pllm_base_url=p_url or self.env_settings.pllm_base_url,
            pllm_model=state.pllm.model,
            pllm_temperature=state.pllm.temperature,
            qllm_api_key=q_key,
            qllm_base_url=q_url or self.env_settings.qllm_base_url,
            qllm_model=state.qllm.model,
            qllm_temperature=state.qllm.temperature,
            openalex_email=state.external_search.openalex_email,
            tavily_api_key=self.resolve_tavily_key(),
            search_llm_enabled=state.search_llm.enabled,
            search_llm_preset=state.search_llm.preset,
            search_llm_api_key=s_key,
            search_llm_base_url=s_url or self.env_settings.search_llm_base_url,
            search_llm_model=state.search_llm.model,
            search_llm_extra_body_json=state.search_llm.extra_body_json,
            search_llm_tools_json=state.search_llm.tools_json,
        )
