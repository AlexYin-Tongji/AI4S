"""Failure and routing cases exercised by live research projects."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import httpx
import pytest

from rsi.anchor.citation_verifier import CitationVerifier
from rsi.config import RSISettings
from rsi.llm.providers import LLMMessage, ModelRequestError, ModelTimeoutError, OpenAICompatibleProvider
from rsi.llm.gateway import PrivilegedLLM, QuarantinedLLM, model_activity
from rsi.llm.providers import MockLLMProvider
from rsi.m0.schemas import RawSearchHit
from rsi.m0.search_providers import CompositeSearchRouter, SearchProvider, SearchUnavailableError
from rsi.ui.settings_store import CandidateReviewLimits, SettingsStore, UISettingsUpdatePayload
from rsi.types import VerificationStatus


@pytest.mark.asyncio
@pytest.mark.parametrize("quarantined", [True, False])
async def test_structured_model_repairs_a_malformed_response_within_the_original_channel(quarantined):
    replies = iter(['{}'] * 4 + ['{"provider":"catalog","title":"measured data"}'])
    provider = MockLLMProvider(default_handler=lambda messages, tag: next(replies))
    if quarantined:
        envelope = await QuarantinedLLM(provider).extract_structured("measured data", RawSearchHit, "extract")
        assert envelope.quarantine_verified and envelope.data.title == "measured data"
    else:
        assert (await PrivilegedLLM(provider).complete_structured("plan", "extract", RawSearchHit)).provider == "catalog"
    assert len(provider.call_history) == 5
    assert all(call["tools"] is None for call in provider.call_history)
    assert "title (missing)" in provider.call_history[-1]["messages"][-1]["content"]


def test_saved_and_environment_routes_do_not_exchange_credentials(tmp_path, monkeypatch):
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    env = RSISettings(_env_file=None, data_dir=tmp_path, pllm_api_key="planner",
                      qllm_base_url="https://extractor.example/v1", qllm_api_key="extractor",
                      qllm_model="extract", pllm_enable_thinking=True, pllm_timeout_seconds=11,
                      search_llm_base_url="https://search.example/v1", search_llm_api_key="")
    store = SettingsStore(tmp_path, env)
    runtime = store.to_runtime_rsi_settings()
    assert runtime.effective_qllm_api_key() == "extractor"
    assert runtime.qllm_base_url == "https://extractor.example/v1"
    assert runtime.effective_search_llm_api_key() == ""
    assert runtime.pllm_enable_thinking and runtime.pllm_timeout_seconds == 11
    assert store.resolve_provider_test_key("deepseek-official", "https://other.example/v1") == ""


def test_review_settings_survive_old_clients_and_do_not_change_extractor_or_planner_timeout(tmp_path):
    env = RSISettings(_env_file=None, data_dir=tmp_path, m2_review_timeout_seconds=277,
                      m2_review_max_tokens=3100, pllm_timeout_seconds=80, qllm_timeout_seconds=60)
    store = SettingsStore(tmp_path, env)
    state = store.load_state()
    assert state.candidate_review == CandidateReviewLimits(total_seconds=277, max_output_tokens=3100)
    payload = UISettingsUpdatePayload.model_validate(state.model_dump())
    payload.candidate_review = CandidateReviewLimits(total_seconds=198, max_output_tokens=2670)
    store.save_state(payload)
    payload.candidate_review = None
    store.save_state(payload)
    settings = store.to_runtime_rsi_settings()
    assert (settings.m2_review_timeout_seconds, settings.m2_review_max_tokens) == (198, 2670)
    assert (settings.pllm_timeout_seconds, settings.qllm_timeout_seconds) == (80, 60)


@pytest.mark.asyncio
async def test_model_deadline_and_explicit_thinking_setting(monkeypatch):
    monkeypatch.setattr("rsi.llm.providers.AsyncOpenAI", lambda **kwargs: None)
    provider = OpenAICompatibleProvider("key", "https://api.deepseek.com/v1", "deepseek-flash", 0.02)
    async def stall(**kwargs):
        assert kwargs["extra_body"]["thinking"] == {"type": "disabled"}
        await asyncio.sleep(10)
    monkeypatch.setattr(provider, "_client", SimpleNamespace(chat=SimpleNamespace(
        completions=SimpleNamespace(create=stall))))
    with pytest.raises(ModelTimeoutError, match="研究范围界定.*0.02"):
        await provider.complete([LLMMessage(role="user", content="json")], call_tag="m0_scope")


def review_provider(monkeypatch, chunks_per_request, *, idle=.3, total=2, tokens=2345):
    monkeypatch.setattr("rsi.llm.providers.AsyncOpenAI", lambda **kwargs: None)
    provider = OpenAICompatibleProvider("key", "https://api.deepseek.com/v1", "deepseek-flash", idle, total, tokens)
    calls, closed = [], []

    class Stream:
        def __init__(self, chunks):
            self.chunks = chunks

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            closed.append(True)

        async def __aiter__(self):
            for delay, content, stop in self.chunks:
                await asyncio.sleep(delay)
                choice = SimpleNamespace(delta=SimpleNamespace(content=content), finish_reason=stop)
                yield SimpleNamespace(model="deepseek-flash", choices=[choice])

    async def create(**kwargs):
        calls.append(kwargs)
        return Stream(chunks_per_request[len(calls) - 1])

    def with_options(**options):
        assert options == {"max_retries": 0}
        return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))

    provider._client = SimpleNamespace(with_options=with_options)
    return provider, calls, closed


@pytest.mark.asyncio
async def test_streaming_review_can_outlive_ordinary_deadline_and_parses_complete_json(monkeypatch):
    provider, calls, closed = review_provider(monkeypatch, [[
        (.12, '{"provider":', None), (.12, '"catalog",', None),
        (.12, '"title":"measured data"}', "stop"),
    ]])
    activity = []
    with model_activity(activity.append):
        result = await PrivilegedLLM(provider).complete_structured("review", "document", RawSearchHit, "m2_adversary")
    assert result.title == "measured data" and closed == [True]
    assert len(calls) == 1 and calls[0]["stream"] and calls[0]["max_tokens"] == 2345
    assert activity == ["已开始接收候选审核报告。"]


@pytest.mark.asyncio
@pytest.mark.parametrize("phase,chunks", [
    ("first_output", [(.01, "", None)] * 25),
    ("idle", [(0, "{", None), (.5, "}", "stop")]),
])
async def test_stalled_review_preserves_phase_closes_stream_and_does_not_retry(phase, chunks, monkeypatch):
    provider, calls, closed = review_provider(monkeypatch, [chunks], idle=.08)
    with pytest.raises(ModelTimeoutError, match="候选审核") as error:
        await PrivilegedLLM(provider).complete_structured("review", "document", RawSearchHit, "m2_adversary")
    assert error.value.phase == phase and error.value.call_tag == "m2_adversary"
    assert "m2_adversary" not in str(error.value)
    assert len(calls) == 1 and closed == [True]


@pytest.mark.asyncio
async def test_review_json_repairs_share_the_wall_clock_budget(monkeypatch):
    provider, calls, closed = review_provider(monkeypatch, [
        [(.12, '{}', "stop")],
        [(.12, '{"provider":"catalog","title":"data"}', "stop")],
    ], total=.18)
    activity = []
    with model_activity(activity.append), pytest.raises(ModelTimeoutError, match="格式修复") as error:
        await PrivilegedLLM(provider).complete_structured("review", "document", RawSearchHit, "m2_adversary")
    assert error.value.phase == "total" and len(calls) == 2 and closed == [True, True]
    assert len(activity) == 2 and "格式需要修复" in activity[-1]


@pytest.mark.asyncio
async def test_total_search_failure_differs_from_successful_empty_search():
    class FailedSearch(SearchProvider):
        name = "unreachable"

        async def search(self, *args, **kwargs):
            raise RuntimeError("unavailable")

    class EmptySearch(SearchProvider):
        name = "empty"

        async def search(self, *args, **kwargs):
            return []

    with pytest.raises(SearchUnavailableError, match="unreachable"):
        await CompositeSearchRouter([FailedSearch()]).search("query")
    assert await CompositeSearchRouter([FailedSearch(), EmptySearch()]).search("query") == []


@pytest.mark.asyncio
async def test_online_verification_requires_real_year_and_accepts_registered_dataset_url(monkeypatch):
    def response(request):
        if request.url.host == "api.crossref.org":
            return httpx.Response(404)
        assert request.url.host == "api.datacite.org"
        assert request.url.path.endswith("/10.5281/zenodo.1234")
        return httpx.Response(200, json={"data": {"attributes": {
            "titles": [{"title": "Travel survey dataset"}], "publicationYear": 2023,
            "creators": [{"familyName": "Li"}],
        }}})
    client_type = httpx.AsyncClient
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kwargs: client_type(transport=httpx.MockTransport(response)))
    validator = CitationVerifier(online=True)
    verified = await validator.verify("Travel survey dataset", None, url="https://zenodo.org/records/1234")
    assert verified.status == VerificationStatus.VERIFIED
    assert verified.matched_year == 2023 and verified.canonical_doi == "10.5281/zenodo.1234"
    mismatch = await validator.verify("Travel survey dataset", 2022, url="https://zenodo.org/records/1234")
    assert mismatch.status == VerificationStatus.FAILED
    unknown = await validator.verify("Travel survey dataset", 2023, url="https://example.org/survey")
    assert unknown.status == VerificationStatus.FORMAT_VALID_UNCHECKED
