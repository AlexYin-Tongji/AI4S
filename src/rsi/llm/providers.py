"""LLM Provider abstractions: OpenAI-compatible remote provider & deterministic mock provider."""

from __future__ import annotations

import json
import re
from abc import ABC, abstractmethod
from typing import Any, Callable, Dict, List, Optional, Sequence

from openai import AsyncOpenAI
from pydantic import BaseModel, Field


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
    ) -> None:
        self.model = model
        self.base_url = base_url
        self._client = AsyncOpenAI(
            api_key=api_key or "EMPTY",
            base_url=base_url,
            timeout=timeout_seconds,
        )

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
        if extra_body:
            payload["extra_body"] = extra_body

        resp = await self._client.chat.completions.create(**payload)
        choice = resp.choices[0]
        content = choice.message.content or ""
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
