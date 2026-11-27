"""LLM Provider abstractions: OpenAI-compatible remote provider & deterministic mock provider."""

from __future__ import annotations

import asyncio
import json
import logging
import re
import time
from abc import ABC, abstractmethod
from typing import Any, Callable, Dict, List, Optional, Sequence
from urllib.parse import urlsplit

from openai import APIConnectionError, APIError, APIStatusError, APITimeoutError, AsyncOpenAI
from pydantic import BaseModel, Field

from rsi.config import DEFAULT_REVIEW_MAX_TOKENS, DEFAULT_REVIEW_TIMEOUT_SECONDS
from rsi.limits import MIN_AGENT_ROUNDS
from rsi.llm.activity import report_model_activity

logger = logging.getLogger(__name__)


class ModelRequestError(RuntimeError):
    """A model request failed before yielding a usable response."""


def operation_name(call_tag: Optional[str]) -> str:
    return {
        "m0_scoper": "研究范围界定", "m0_scope": "研究范围界定", "m0_search_plan": "文献检索规划",
        "m0_bootstrap": "研究资料整理", "m2_adversary": "候选审核", "m2_generator": "候选生成",
        "m2_reviser": "候选修订", "m3_proposer": "实验设计", "m1_framer": "问题界定",
        "m5_explainer": "结果解释", "m5_blind_claim_audit": "结论核验", "m6_mutator": "策略改进",
    }.get(call_tag, "模型请求")


class ModelTimeoutError(ModelRequestError):
    """One model operation timed out. Scientific iteration counters are separate."""

    def __init__(self, call_tag: Optional[str], phase: str, timeout_seconds: float):
        self.call_tag = call_tag
        self.phase = phase
        self.timeout_seconds = timeout_seconds
        phase_text = {
            "connect": "连接模型服务超时",
            "first_output": "等待模型开始输出超时",
            "idle": "模型已开始生成，随后输出停顿超时",
            "total": "达到本次审核总时限（含格式修复）",
            "response": "等待模型完成响应超时",
        }[phase]
        super().__init__(f"{operation_name(call_tag)}：{phase_text}（{timeout_seconds:g} 秒）。")


class InvalidModelOutput(ModelRequestError):
    """The model responded but the result can be repaired with format feedback."""

    def __init__(self, message: str, *, truncated: bool = False) -> None:
        super().__init__(message)
        self.truncated = truncated


STREAMED_STRUCTURED_TAGS = frozenset({
    "m2_adversary",
    "m2_generator",
    "m2_reviser",
    "m3_proposer",
    "m5_explainer",
})


class LLMMessage(BaseModel):
    role: str
    content: str


class LLMResponse(BaseModel):
    content: str
    model: str
    usage: Dict[str, int] = Field(default_factory=dict)
    raw_metadata: Dict[str, Any] = Field(default_factory=dict)


def extract_json_object(text: str) -> str:
    """Extract a JSON object/array from raw LLM text (handles markdown fences cleanly)."""
    stripped = text.strip()
    fence_match = re.search(r"```(?:json)?\s*([\s\S]*?)```", stripped, re.IGNORECASE)
    if fence_match:
        stripped = fence_match.group(1).strip()

    # Try direct parse first
    try:
        json.loads(stripped)
        return stripped
    except json.JSONDecodeError:
        pass

    # Fallback: locate outermost {...} or [...]
    start_obj = stripped.find("{")
    start_arr = stripped.find("[")
    starts = [s for s in (start_obj, start_arr) if s != -1]
    if not starts:
        raise ValueError(f"No JSON object found in LLM response: {text[:240]!r}")
    start = min(starts)
    opener = stripped[start]
    closer = "}" if opener == "{" else "]"
    end = stripped.rfind(closer)
    if end == -1 or end <= start:
        raise ValueError(f"Unclosed JSON structure in LLM response: {text[:240]!r}")
    candidate = stripped[start : end + 1]
    json.loads(candidate)
    return candidate


class LLMProvider(ABC):
    def structured_timeout(self, call_tag: str) -> Optional[float]:
        return None

    @abstractmethod
    async def complete(
        self,
        messages: Sequence[LLMMessage],
        temperature: float = 0.0,
        json_mode: bool = False,
        tools: Optional[List[Dict[str, Any]]] = None,
        extra_body: Optional[Dict[str, Any]] = None,
        call_tag: Optional[str] = None,
    ) -> LLMResponse:
        raise NotImplementedError


class OpenAICompatibleProvider(LLMProvider):
    """Works with DeepSeek, Qwen/DashScope, OpenAI, Gemini OpenAI-compat, Ollama, etc."""

    def __init__(
        self,
        api_key: str,
        base_url: str,
        model: str,
        timeout_seconds: float = 90.0,
        review_timeout_seconds: float = DEFAULT_REVIEW_TIMEOUT_SECONDS,
        review_max_tokens: int = DEFAULT_REVIEW_MAX_TOKENS,
        stream_timeout_seconds: Optional[float] = None,
        structured_max_tokens: int = DEFAULT_REVIEW_MAX_TOKENS,
    ) -> None:
        self.model = model
        self.base_url = base_url
        self.timeout_seconds = timeout_seconds
        self.review_timeout_seconds = review_timeout_seconds
        self.review_max_tokens = review_max_tokens
        self.stream_timeout_seconds = stream_timeout_seconds or review_timeout_seconds
        self.structured_max_tokens = structured_max_tokens
        self._has_key = bool(api_key)
        self._host = urlsplit(base_url).hostname
        self._client = AsyncOpenAI(
            api_key=api_key or "EMPTY",
            base_url=base_url,
            timeout=timeout_seconds,
            max_retries=MIN_AGENT_ROUNDS - 1,
        )

    def structured_timeout(self, call_tag: str) -> Optional[float]:
        if call_tag == "m2_adversary":
            return self.review_timeout_seconds
        if call_tag in STREAMED_STRUCTURED_TAGS:
            return self.stream_timeout_seconds
        return None

    async def _stream_complete(self, client, payload: Dict[str, Any], call_tag: str) -> LLMResponse:
        """Reset the idle timer on actual generated tokens, never on empty keepalives."""
        parts = []
        finish_reason = None
        had_output = False
        had_reasoning = False
        returned_model = self.model
        loop = asyncio.get_running_loop()
        started = last_report = loop.time()
        op_label = operation_name(call_tag)
        try:
            async with asyncio.timeout(self.timeout_seconds) as idle:
                stream = await client.chat.completions.create(**payload, stream=True)
                async with stream:
                    async for chunk in stream:
                        if not chunk.choices:
                            continue
                        returned_model = chunk.model or returned_model
                        choice = chunk.choices[0]
                        content = choice.delta.content
                        # Some reasoning models send separate reasoning tokens before the answer.
                        # They are activity only and never enter the answer, journal or logs.
                        reasoning = getattr(choice.delta, "reasoning_content", None)
                        if reasoning:
                            had_reasoning = True
                        if content or reasoning:
                            had_output = True
                            idle.reschedule(loop.time() + self.timeout_seconds)
                        if content:
                            now = loop.time()
                            if not parts:
                                if call_tag == "m2_adversary":
                                    report_model_activity("已开始接收候选审核报告。")
                                else:
                                    report_model_activity(f"已开始接收{op_label}结果。")
                                last_report = now
                            elif now - last_report >= 30:
                                report_model_activity(f"{op_label}仍在输出，本次请求已用 {int(now - started)} 秒。")
                                last_report = now
                            parts.append(content)
                        if choice.finish_reason:
                            finish_reason = choice.finish_reason
                            break
        except (TimeoutError, APITimeoutError) as exc:
            phase = "idle" if had_output else "first_output"
            if type(exc.__cause__).__name__ == "ConnectTimeout":
                phase = "connect"
            raise ModelTimeoutError(call_tag, phase, self.timeout_seconds) from exc
        if finish_reason is None:
            raise ModelRequestError(f"{op_label}的响应流提前结束，请重试或从已保存的草案继续。")
        content = "".join(parts)
        if finish_reason == "length" or not content.strip():
            reason = (
                f"{op_label}因思考或输出达到 token 上限被截断，正文未完整返回。"
                if (finish_reason == "length" and had_reasoning)
                else f"{op_label}报告被截断或为空，请精简输出并完整返回 JSON。"
            )
            raise InvalidModelOutput(reason, truncated=True)
        logger.info("Received %s in %.1fs", call_tag, loop.time() - started)
        return LLMResponse(content=content, model=returned_model)

    async def complete(
        self,
        messages: Sequence[LLMMessage],
        temperature: float = 0.0,
        json_mode: bool = False,
        tools: Optional[List[Dict[str, Any]]] = None,
        extra_body: Optional[Dict[str, Any]] = None,
        call_tag: Optional[str] = None,
    ) -> LLMResponse:
        payload: Dict[str, Any] = {
            "model": self.model,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            "temperature": temperature,
        }
        if json_mode and not tools:
            payload["response_format"] = {"type": "json_object"}
        if tools:
            payload["tools"] = tools
        extra = dict(extra_body or {})
        if self._host == "api.deepseek.com":
            extra.setdefault("thinking", {"type": "disabled"})
        if extra:
            payload["extra_body"] = extra
        thinking_enabled = isinstance(extra.get("thinking"), dict) and extra["thinking"].get("type") == "enabled"

        label = f"{operation_name(call_tag)} · {self.model} ({self._host})"
        if not self._has_key and self._host not in {"127.0.0.1", "::1", "localhost"}:
            raise ModelRequestError(f"{label} 缺少 API Key，请检查模型设置。")
        started = time.monotonic()
        logger.info("Requesting %s", label)
        use_stream = call_tag in STREAMED_STRUCTURED_TAGS and not tools and hasattr(self._client, "with_options")
        wall_timeout = self.review_timeout_seconds if call_tag == "m2_adversary" else self.stream_timeout_seconds
        try:
            if use_stream:
                # Once accepted, retrying this POST after a timeout can bill twice.
                client = self._client.with_options(max_retries=0)
                token_option = "max_completion_tokens" if self._host == "api.openai.com" else "max_tokens"
                base_tokens = self.review_max_tokens if call_tag == "m2_adversary" else self.structured_max_tokens
                payload[token_option] = max(base_tokens, 8192) if thinking_enabled else base_tokens
                async with asyncio.timeout(wall_timeout):
                    try:
                        return await self._stream_complete(client, payload, call_tag or "pllm_structured")
                    except APIStatusError as exc:
                        # A gateway may explicitly reject SSE before starting inference.
                        detail = exc.body if isinstance(exc.body, dict) else {}
                        detail = detail.get("error", detail)
                        message = str(detail.get("message", "")).casefold() if isinstance(detail, dict) else ""
                        if exc.status_code not in (400, 422) or not (
                            "stream" in message and ("not support" in message or "unsupported" in message)
                        ):
                            raise
                        resp = await client.chat.completions.create(**payload, timeout=wall_timeout)
            else:
                async with asyncio.timeout(self.timeout_seconds):
                    resp = await self._client.chat.completions.create(**payload)
        except (TimeoutError, APITimeoutError) as exc:
            if use_stream:
                raise ModelTimeoutError(call_tag, "total", wall_timeout) from exc
            phase = "connect" if type(exc.__cause__).__name__ == "ConnectTimeout" else "response"
            raise ModelTimeoutError(call_tag, phase, self.timeout_seconds) from exc
        except APIConnectionError as exc:
            raise ModelRequestError(f"{label} 连接失败，请检查服务地址和网络。") from exc
        except APIStatusError as exc:
            explanations = {
                400: "请检查模型、参数和工具配置",
                401: "请检查 API Key",
                402: "请检查服务账户余额",
                403: "请检查密钥权限",
                404: "请检查服务地址和模型名称",
                429: "服务限流或配额不足，请稍后重试",
            }
            detail = explanations.get(exc.status_code, "请检查服务端状态")
            raise ModelRequestError(f"{label} 返回 HTTP {exc.status_code}，{detail}。") from exc
        except APIError as exc:
            raise ModelRequestError(f"{label} 的响应未能完整接收，请检查模型服务状态。") from exc
        if not resp.choices:
            raise InvalidModelOutput(f"{label} 未返回候选响应。")
        choice = resp.choices[0]
        content = choice.message.content or ""
        if not content.strip() or choice.finish_reason == "length":
            reason = "输出被截断" if choice.finish_reason == "length" else "返回内容为空"
            raise InvalidModelOutput(f"{label} {reason}。", truncated=True)
        logger.info("Received %s in %.1fs", label, time.monotonic() - started)
        usage: Dict[str, int] = {}
        if resp.usage is not None:
            usage = {
                "prompt_tokens": int(resp.usage.prompt_tokens or 0),
                "completion_tokens": int(resp.usage.completion_tokens or 0),
                "total_tokens": int(resp.usage.total_tokens or 0),
            }
        raw_meta: Dict[str, Any] = {}
        # Capture provider-specific grounding / citations if returned in model_extra
        msg_extra = getattr(choice.message, "model_extra", None)
        if isinstance(msg_extra, dict) and msg_extra:
            raw_meta["message_extra"] = msg_extra
        resp_extra = getattr(resp, "model_extra", None)
        if isinstance(resp_extra, dict) and resp_extra:
            raw_meta["response_extra"] = resp_extra

        return LLMResponse(
            content=content,
            model=resp.model or self.model,
            usage=usage,
            raw_metadata=raw_meta,
        )


MockHandler = Callable[[Sequence[LLMMessage], Optional[str]], str]


class MockLLMProvider(LLMProvider):
    """Deterministic offline LLM provider for unit/integration tests and demos."""

    def __init__(
        self,
        handlers: Optional[Dict[str, MockHandler]] = None,
        default_handler: Optional[MockHandler] = None,
        model_name: str = "mock-llm-v1",
    ) -> None:
        self.handlers: Dict[str, MockHandler] = handlers or {}
        self.default_handler = default_handler
        self.model_name = model_name
        self.call_history: List[Dict[str, Any]] = []

    async def complete(
        self,
        messages: Sequence[LLMMessage],
        temperature: float = 0.0,
        json_mode: bool = False,
        tools: Optional[List[Dict[str, Any]]] = None,
        extra_body: Optional[Dict[str, Any]] = None,
        call_tag: Optional[str] = None,
    ) -> LLMResponse:
        self.call_history.append(
            {
                "call_tag": call_tag,
                "temperature": temperature,
                "json_mode": json_mode,
                "tools": tools,
                "extra_body": extra_body,
                "messages": [m.model_dump() for m in messages],
            }
        )
        if call_tag and call_tag in self.handlers:
            content = self.handlers[call_tag](messages, call_tag)
        elif self.default_handler is not None:
            content = self.default_handler(messages, call_tag)
        else:
            content = "{}"
        return LLMResponse(content=content, model=self.model_name)
