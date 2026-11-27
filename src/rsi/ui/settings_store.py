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
from tempfile import NamedTemporaryFile
from typing import Any, Dict, List, Optional
from urllib.parse import urlsplit

from pydantic import BaseModel, Field

from rsi.config import DEFAULT_REVIEW_MAX_TOKENS, DEFAULT_REVIEW_TIMEOUT_SECONDS, RSISettings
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
    model: str = "deepseek-flash"
    preset: SearchLLMPreset = SearchLLMPreset.DEEPSEEK_TOOLS
    extra_body_json: str = "{}"
    tools_json: str = "[]"


class ExternalSearchConfig(BaseModel):
    openalex_email: str = ""
    tavily_api_key_masked: str = ""
    has_tavily_key: bool = False
    online_citation_verify: bool = True


class CandidateReviewLimits(BaseModel):
    total_seconds: float = Field(default=DEFAULT_REVIEW_TIMEOUT_SECONDS, gt=0, allow_inf_nan=False)
    max_output_tokens: int = Field(default=DEFAULT_REVIEW_MAX_TOKENS, ge=256, le=65536)


class UISettingsState(BaseModel):
    providers: List[ModelProviderConfig]
    pllm: RoleRouteConfig
    qllm: RoleRouteConfig
    search_llm: SearchLLMRouteConfig
    external_search: ExternalSearchConfig
    candidate_review: CandidateReviewLimits = Field(default_factory=CandidateReviewLimits)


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
    online_citation_verify: bool = True
    candidate_review: Optional[CandidateReviewLimits] = None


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


def _write_json(path: Path, data: dict) -> None:
    temp = NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False)
    temp_path = Path(temp.name)
    try:
        with temp:
            json.dump(data, temp, ensure_ascii=False, indent=2)
        temp_path.replace(path)
    finally:
        temp_path.unlink(missing_ok=True)


def _default_providers() -> List[Dict[str, Any]]:
    return [
        {
            "provider_id": "deepseek-official",
            "display_name": "DeepSeek 官方 API",
            "api_protocol": "openai-completions",
            "base_url": "https://api.deepseek.com/v1",
            "api_key_env": "DEEPSEEK_API_KEY",
            "models": ["deepseek-flash", "deepseek-v4-pro"],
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
            if not isinstance(raw, dict):
                raise ValueError("expected object")
            return {str(k): str(v) for k, v in raw.items()}
        except (ValueError, OSError) as exc:
            raise ValueError("无法读取已保存的凭据，请检查凭据文件。") from exc

    def _save_creds(self, creds: Dict[str, str]) -> None:
        _write_json(self.creds_path, creds)

    def _default_raw_config(self) -> Dict[str, Any]:
        env = self.env_settings
        providers = _default_providers()

        def route_id(role: str, url: str, model: str) -> str:
            target = url.rstrip("/")
            if target == "https://api.deepseek.com":
                target += "/v1"
            for provider in providers:
                if provider["base_url"].rstrip("/") == target:
                    if model not in provider["models"]:
                        provider["models"].append(model)
                    return provider["provider_id"]
            provider_id = f"env-{role}"
            providers.append({
                "provider_id": provider_id, "display_name": f"{role.upper()} 模型服务",
                "base_url": url, "api_key_env": "", "models": [model],
            })
            return provider_id

        p_id = route_id("pllm", env.pllm_base_url, env.pllm_model)
        q_id = route_id("qllm", env.qllm_base_url, env.qllm_model)
        s_id = route_id("search_llm", env.search_llm_base_url, env.search_llm_model)
        return {
            "providers": providers,
            "pllm": {
                "provider_id": p_id,
                "model": env.pllm_model,
                "temperature": env.pllm_temperature,
                "enable_thinking": env.pllm_enable_thinking,
            },
            "qllm": {
                "provider_id": q_id,
                "model": env.qllm_model,
                "temperature": env.qllm_temperature,
                "enable_thinking": False,
            },
            "search_llm": {
                "enabled": env.search_llm_enabled,
                "provider_id": s_id,
                "model": env.search_llm_model,
                "preset": env.search_llm_preset.value,
                "extra_body_json": env.search_llm_extra_body_json,
                "tools_json": env.search_llm_tools_json,
            },
            "external_search": {
                "openalex_email": env.openalex_email,
                "online_citation_verify": True,
            },
        }

    def _load_raw_config(self) -> Dict[str, Any]:
        if not self.config_path.exists():
            return self._default_raw_config()
        try:
            return json.loads(self.config_path.read_text(encoding="utf-8"))
        except (ValueError, OSError) as exc:
            raise ValueError("无法读取已保存的模型设置，请检查设置文件。") from exc

    def resolve_provider_api_key(self, provider_id: str, api_key_env: str = "") -> str:
        """Prefer the saved credential over the provider's environment variable."""
        creds = self._load_creds()
        stored = creds.get(f"provider:{provider_id}", "")
        if stored:
            return stored
        if api_key_env and os.environ.get(api_key_env):
            return os.environ[api_key_env]
        return ""

    def _role_env_key(self, role: str, url: str) -> str:
        env_url = getattr(self.env_settings, f"{role}_base_url").rstrip("/")
        selected_url = url.rstrip("/")
        official_endpoints = {"https://api.deepseek.com", "https://api.deepseek.com/v1"}
        if env_url == selected_url or {env_url, selected_url} <= official_endpoints:
            return getattr(self.env_settings, f"{role}_api_key")
        return ""

    def resolve_provider_test_key(self, provider_id: str, base_url: str) -> str:
        raw = self._load_raw_config()
        for p in raw.get("providers", []):
            if p["provider_id"] == provider_id and p["base_url"].rstrip("/") == base_url.rstrip("/"):
                return self._display_key(p, raw)
        return ""

    def _display_key(self, provider: dict, raw: dict) -> str:
        pid = provider["provider_id"]
        key = self.resolve_provider_api_key(pid, provider.get("api_key_env", ""))
        for role in ("pllm", "qllm", "search_llm"):
            if key:
                break
            if raw[role]["provider_id"] == pid:
                key = self._role_env_key(role, provider["base_url"])
        return key

    def resolve_tavily_key(self) -> str:
        creds = self._load_creds()
        return creds.get("service:tavily", "") or self.env_settings.tavily_api_key

    def load_state(self) -> UISettingsState:
        raw = self._load_raw_config()
        providers: List[ModelProviderConfig] = []
        for p in raw.get("providers", []):
            pid = p["provider_id"]
            env_name = p.get("api_key_env", "")
            resolved_key = self._display_key(p, raw)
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
            candidate_review=CandidateReviewLimits.model_validate(raw.get("candidate_review", {
                "total_seconds": self.env_settings.m2_review_timeout_seconds,
                "max_output_tokens": self.env_settings.m2_review_max_tokens,
            })),
            external_search=ExternalSearchConfig(
                openalex_email=ext.get("openalex_email", ""),
                tavily_api_key_masked=_mask_secret(tavily_key),
                has_tavily_key=bool(tavily_key),
                online_citation_verify=True,
            ),
        )

    def save_state(self, payload: UISettingsUpdatePayload) -> UISettingsState:
        provider_ids = {p.provider_id for p in payload.providers}
        if len(provider_ids) != len(payload.providers):
            raise ValueError("模型服务 ID 重复。")
        routes = [payload.pllm, payload.qllm]
        if payload.search_llm.enabled:
            routes.append(payload.search_llm)
        if any(route.provider_id not in provider_ids or not route.model.strip() for route in routes):
            raise ValueError("每条已启用的模型路由都需要选择有效的服务和模型。")
        creds = self._load_creds()
        previous = self._load_raw_config()
        old_urls = {p["provider_id"]: p["base_url"] for p in previous["providers"]}
        stored_providers: List[Dict[str, Any]] = []
        for p in payload.providers:
            address = urlsplit(p.base_url.strip())
            if address.scheme not in {"http", "https"} or not address.hostname or address.username or address.password:
                raise ValueError("模型服务地址需要填写有效的 HTTP(S) 地址。")
            cred_key = f"provider:{p.provider_id}"
            old_address = urlsplit(old_urls.get(p.provider_id, ""))
            if p.clear_key:
                creds.pop(cred_key, None)
            elif p.api_key and p.api_key.strip():
                creds[cred_key] = p.api_key.strip()
            elif creds.get(cred_key) and (old_address.scheme, old_address.netloc) != (address.scheme, address.netloc):
                raise ValueError("模型服务主机已变更，请为新主机填写密钥或清除旧密钥。")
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
                "online_citation_verify": True,
            },
        }
        if payload.candidate_review is not None:
            raw["candidate_review"] = payload.candidate_review.model_dump()
        elif "candidate_review" in previous:
            raw["candidate_review"] = previous["candidate_review"]
        _write_json(self.config_path, raw)
        return self.load_state()

    def to_runtime_rsi_settings(self) -> RSISettings:
        """Compile Provider Pool + Role Routing into a concrete RSISettings for pipeline execution."""
        state = self.load_state()
        prov_map = {p.provider_id: p for p in state.providers}

        def _resolve_route(pid: str, role: str) -> tuple[str, str]:
            p = prov_map.get(pid)
            if p is None:
                return "", ""
            return p.base_url, self.resolve_provider_api_key(pid, p.api_key_env) or self._role_env_key(role, p.base_url)

        p_url, p_key = _resolve_route(state.pllm.provider_id, "pllm")
        q_url, q_key = _resolve_route(state.qllm.provider_id, "qllm")
        s_url, s_key = _resolve_route(state.search_llm.provider_id, "search_llm")
        if not p_url or not q_url or (state.search_llm.enabled and not s_url):
            raise ValueError("已启用的模型路由找不到服务地址，请检查模型设置。")

        changes = dict(
            data_dir=self.data_dir,
            online_citation_verify=state.external_search.online_citation_verify,
            pllm_api_key=p_key,
            pllm_base_url=p_url or self.env_settings.pllm_base_url,
            pllm_model=state.pllm.model,
            pllm_temperature=state.pllm.temperature,
            pllm_enable_thinking=state.pllm.enable_thinking,
            m2_review_timeout_seconds=state.candidate_review.total_seconds,
            m2_review_max_tokens=state.candidate_review.max_output_tokens,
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
        return self.env_settings.model_copy(update=changes)
