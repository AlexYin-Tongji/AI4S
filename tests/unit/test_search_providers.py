"""Unit tests for Search Providers including LLMNativeSearchProvider (DeepSeek/DashScope/OpenAI/Custom)."""

from __future__ import annotations

import json

import pytest

from rsi.llm import MockLLMProvider
from rsi.m0.search_providers import (
    CompositeSearchRouter,
    LLMNativeSearchProvider,
    RawSearchHit,
    SearchProvider,
)
from rsi.types import SearchLLMPreset


@pytest.mark.asyncio
async def test_llm_native_search_presets_and_parsing() -> None:
    sample_json = json.dumps(
        [
            {
                "title": "DeepSeek Grounded EV Charging Paper",
                "authors": ["Author A"],
                "pub_year": 2025,
                "venue": "Applied Energy",
                "doi": "10.1016/j.apenergy.2025.00001",
                "url": "https://doi.org/10.1016/j.apenergy.2025.00001",
                "snippet": "Fast charging power and total cost dominate private EV station selection.",
                "is_dataset_candidate": False,
            }
        ],
        ensure_ascii=False,
    )

    # 1. DeepSeek native server tools preset
    mock_ds = MockLLMProvider(default_handler=lambda m, t: sample_json)
    complete = mock_ds.complete
    async def grounded_completion(**kwargs):
        response = await complete(**kwargs)
        response.raw_metadata = {"message_extra": {"server_tool_calls": [{"calls": [{
            "status": "completed",
            "sources": [{
                "url": "https://doi.org/10.1016/j.apenergy.2025.00001", "title": "Retrieved EV Paper",
                "snippet": "Retrieved source excerpt.", "published_at": "2025-02-01",
            }],
        }]}]}}
        return response
    mock_ds.complete = grounded_completion
    ds_search = LLMNativeSearchProvider(mock_ds, preset=SearchLLMPreset.DEEPSEEK_TOOLS)
    hits = await ds_search.search("EV charging selection", limit=3, round_num=1)
    assert len(hits) == 1
    assert hits[0].provider == "llm_native_search:deepseek_tools"
    assert hits[0].doi == "10.1016/j.apenergy.2025.00001"
    assert hits[0].title == "Retrieved EV Paper"
    # Verify exact DeepSeek server tool declaration was sent
    sent_tools = mock_ds.call_history[0]["tools"]
    assert any(t["type"] == "deepseek_web_search" for t in sent_tools)

    # 2. DashScope / Qwen enable_search preset
    mock_qwen = MockLLMProvider(default_handler=lambda m, t: sample_json)
    qwen_search = LLMNativeSearchProvider(mock_qwen, preset=SearchLLMPreset.DASHSCOPE_ENABLE_SEARCH)
    await qwen_search.search("新能源充电桩", limit=2, round_num=2)
    assert mock_qwen.call_history[0]["extra_body"]["enable_search"] is True
    assert mock_qwen.call_history[0]["tools"] is None

    # 3. OpenAI web_search_options preset
    mock_oai = MockLLMProvider(default_handler=lambda m, t: sample_json)
    oai_search = LLMNativeSearchProvider(mock_oai, preset=SearchLLMPreset.OPENAI_WEB_SEARCH)
    await oai_search.search("EV charging", limit=2, round_num=1)
    assert "web_search_options" in mock_oai.call_history[0]["extra_body"]

    # 4. Custom preset
    mock_custom = MockLLMProvider(default_handler=lambda m, t: sample_json)
    custom_search = LLMNativeSearchProvider(
        mock_custom,
        preset=SearchLLMPreset.CUSTOM,
        extra_body={"search_mode": "academic"},
        tools=[{"type": "custom_search"}],
    )
    await custom_search.search("EV charging", limit=2, round_num=1)
    assert mock_custom.call_history[0]["extra_body"] == {"search_mode": "academic"}
    assert mock_custom.call_history[0]["tools"] == [{"type": "custom_search"}]


class _StubProvider(SearchProvider):
    def __init__(self, name: str, hits: list[RawSearchHit]) -> None:
        self.name = name
        self._hits = hits

    async def search(self, query: str, limit: int = 5, round_num: int = 1) -> list[RawSearchHit]:
        return self._hits[:limit]


@pytest.mark.asyncio
async def test_composite_router_deduplicates_across_providers() -> None:
    h1 = RawSearchHit(provider="openalex", title="Paper One", doi="10.1000/xyz")
    h2 = RawSearchHit(provider="llm_native_search", title="Paper One Duplicate", doi="10.1000/XYZ")
    h3 = RawSearchHit(provider="arxiv", title="Paper Two", arxiv_id="2501.00001")

    router = CompositeSearchRouter([_StubProvider("a", [h1]), _StubProvider("b", [h2, h3])])
    merged = await router.search("test", limit_per_provider=5, round_num=1)
    assert len(merged) == 2
    assert {m.title for m in merged} == {"Paper One", "Paper Two"}
