"""Test-only providers for integration tests through the formal Web API."""

from pathlib import Path

import pytest

from rsi.llm.gateway import LLMGateway
from rsi.m0.search_providers import CompositeSearchRouter
from rsi_test_support import build_demo_gateway_and_router


@pytest.fixture
def formal_api(monkeypatch):
    monkeypatch.setenv("RSI_PLLM_API_KEY", "test-credential")
    monkeypatch.setenv("RSI_QLLM_API_KEY", "test-credential")
    from rsi.anchor.citation_verifier import CitationVerifier
    monkeypatch.setattr("rsi.m0.pipeline.CitationVerifier", lambda online: CitationVerifier(online=False))
    gw, router = build_demo_gateway_and_router()
    monkeypatch.setattr(LLMGateway, "from_settings", classmethod(lambda cls, settings: gw))
    monkeypatch.setattr(CompositeSearchRouter, "from_settings", classmethod(lambda cls, settings: router))
    return gw


@pytest.fixture
def choice_csv():
    return (Path(__file__).parent / "fixtures" / "observed_choices.csv").read_bytes()
