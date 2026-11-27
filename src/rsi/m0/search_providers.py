"""Pluggable external search providers for M0-2 (Academic APIs, Web Search, LLM Native Search, Mock)."""

from __future__ import annotations

import asyncio
import json
import logging
import re
import xml.etree.ElementTree as ET
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import unquote, urlsplit

import httpx

from rsi.config import RSISettings
from rsi.llm.providers import LLMMessage, LLMProvider, OpenAICompatibleProvider, extract_json_object
from rsi.m0.schemas import RawSearchHit
from rsi.types import SearchLLMPreset

logger = logging.getLogger(__name__)


class SearchUnavailableError(RuntimeError):
    """No search service could finish the query."""


class SearchProvider(ABC):
    name: str = "base"

    @abstractmethod
    async def search(self, query: str, limit: int = 5, round_num: int = 1) -> List[RawSearchHit]:
        raise NotImplementedError


def _reconstruct_openalex_abstract(inv_index: Optional[Dict[str, List[int]]]) -> str:
    if not inv_index:
        return ""
    pos_map: Dict[int, str] = {}
    for word, positions in inv_index.items():
        for pos in positions:
            pos_map[pos] = word
    return " ".join(pos_map[i] for i in sorted(pos_map.keys()))


class OpenAlexSearchProvider(SearchProvider):
    """Free, keyless academic literature search via OpenAlex API."""

    name = "openalex"

    def __init__(self, mailto: str = "", timeout_seconds: float = 15.0) -> None:
        self.mailto = mailto
        self.timeout_seconds = timeout_seconds

    async def search(self, query: str, limit: int = 5, round_num: int = 1) -> List[RawSearchHit]:
        params: Dict[str, Any] = {"search": query, "per-page": max(1, min(limit, 15))}
        if self.mailto:
            params["mailto"] = self.mailto
        try:
            async with httpx.AsyncClient(timeout=self.timeout_seconds) as client:
                resp = await client.get("https://api.openalex.org/works", params=params)
                resp.raise_for_status()
                data = resp.json()
        except httpx.HTTPError as exc:
            raise RuntimeError(f"OpenAlex 请求失败（{type(exc).__name__}）") from exc

        hits: List[RawSearchHit] = []
        for item in data.get("results", []):
            title = item.get("display_name") or item.get("title") or ""
            if not title:
                continue
            abstract = _reconstruct_openalex_abstract(item.get("abstract_inverted_index"))
            authors = [
                a.get("author", {}).get("display_name", "")
                for a in item.get("authorships", [])[:5]
                if a.get("author", {}).get("display_name")
            ]
            doi = item.get("doi")
            if isinstance(doi, str):
                doi = doi.removeprefix("https://doi.org/").removeprefix("http://doi.org/")
            venue = (
                (item.get("primary_location") or {})
                .get("source", {})
                .get("display_name", "")
                if isinstance((item.get("primary_location") or {}).get("source"), dict)
                else ""
            )
            year = item.get("publication_year")
            oa_url = (item.get("open_access") or {}).get("oa_url") if isinstance(item.get("open_access"), dict) else None
            refs = [r for r in (item.get("referenced_works") or [])[:10] if isinstance(r, str)]
            hits.append(
                RawSearchHit(
                    provider=self.name,
                    title=title,
                    authors=authors,
                    pub_year=year,
                    venue=venue,
                    doi=doi,
                    url=item.get("id"),
                    oa_pdf_url=oa_url,
                    raw_text=f"Title: {title}\nVenue: {venue}\nYear: {year}\nAbstract: {abstract}",
                    citation_count=int(item.get("cited_by_count") or 0),
                    references_ids=refs,
                    is_dataset_candidate=(round_num == 3 or "dataset" in title.lower()),
                    search_round=round_num,
                )
            )
        return hits

    async def fetch_works_by_ids(self, openalex_ids: List[str], round_num: int = 2) -> List[RawSearchHit]:
        """Backward citation snowballing via OpenAlex referenced_works IDs."""
        clean_ids = [oid.rsplit("/", 1)[-1] for oid in openalex_ids if oid]
        if not clean_ids:
            return []
        params: Dict[str, Any] = {
            "filter": f"openalex:{'|'.join(clean_ids[:8])}",
            "per-page": min(8, len(clean_ids)),
        }
        if self.mailto:
            params["mailto"] = self.mailto
        try:
            async with httpx.AsyncClient(timeout=self.timeout_seconds) as client:
                resp = await client.get("https://api.openalex.org/works", params=params)
                resp.raise_for_status()
                data = resp.json()
        except httpx.HTTPError:
            return []
        return self._parse_items(data.get("results", []), round_num=round_num)

    async def fetch_citing_works(self, doi: str, limit: int = 4, round_num: int = 2) -> List[RawSearchHit]:
        """Forward citation snowballing via OpenAlex cites filter."""
        clean_doi = doi.strip().removeprefix("https://doi.org/").removeprefix("http://doi.org/")
        if not clean_doi:
            return []
        params: Dict[str, Any] = {
            "filter": f"cites:https://doi.org/{clean_doi}",
            "sort": "cited_by_count:desc",
            "per-page": max(1, min(limit, 8)),
        }
        if self.mailto:
            params["mailto"] = self.mailto
        try:
            async with httpx.AsyncClient(timeout=self.timeout_seconds) as client:
                resp = await client.get("https://api.openalex.org/works", params=params)
                resp.raise_for_status()
                data = resp.json()
        except httpx.HTTPError:
            return []
        return self._parse_items(data.get("results", []), round_num=round_num)

    def _parse_items(self, items: List[Dict[str, Any]], round_num: int) -> List[RawSearchHit]:
        hits: List[RawSearchHit] = []
        for item in items:
            title = item.get("display_name") or item.get("title") or ""
            if not title:
                continue
            abstract = _reconstruct_openalex_abstract(item.get("abstract_inverted_index"))
            authors = [
                a.get("author", {}).get("display_name", "")
                for a in item.get("authorships", [])[:5]
                if a.get("author", {}).get("display_name")
            ]
            doi = item.get("doi")
            if isinstance(doi, str):
                doi = doi.removeprefix("https://doi.org/").removeprefix("http://doi.org/")
            venue = (
                (item.get("primary_location") or {}).get("source", {}).get("display_name", "")
                if isinstance((item.get("primary_location") or {}).get("source"), dict)
                else ""
            )
            year = item.get("publication_year")
            oa_url = (item.get("open_access") or {}).get("oa_url") if isinstance(item.get("open_access"), dict) else None
            refs = [r for r in (item.get("referenced_works") or [])[:10] if isinstance(r, str)]
            hits.append(
                RawSearchHit(
                    provider=self.name,
                    title=title,
                    authors=authors,
                    pub_year=year,
                    venue=venue,
                    doi=doi,
                    url=item.get("id"),
                    oa_pdf_url=oa_url,
                    raw_text=f"Title: {title}\nVenue: {venue}\nYear: {year}\nAbstract: {abstract}",
                    citation_count=int(item.get("cited_by_count") or 0),
                    references_ids=refs,
                    is_dataset_candidate=(round_num == 3 or "dataset" in title.lower()),
                    search_round=round_num,
                )
            )
        return hits


class SemanticScholarSearchProvider(SearchProvider):
    """Free academic CS literature search via Semantic Scholar Graph API."""

    name = "semantic_scholar"

    def __init__(self, timeout_seconds: float = 12.0) -> None:
        self.timeout_seconds = timeout_seconds

    async def search(self, query: str, limit: int = 5, round_num: int = 1) -> List[RawSearchHit]:
        params = {
            "query": query,
            "limit": max(1, min(limit, 10)),
            "fields": "title,authors,year,venue,abstract,externalIds,url,citationCount,openAccessPdf",
        }
        try:
            async with httpx.AsyncClient(timeout=self.timeout_seconds) as client:
                resp = await client.get("https://api.semanticscholar.org/graph/v1/paper/search", params=params)
                if resp.status_code == 429:
                    return []
                resp.raise_for_status()
                data = resp.json()
        except httpx.HTTPError as exc:
            raise RuntimeError(f"Semantic Scholar 请求失败（{type(exc).__name__}）") from exc

        hits: List[RawSearchHit] = []
        for item in data.get("data", []):
            title = (item.get("title") or "").strip()
            if not title:
                continue
            ext = item.get("externalIds") or {}
            doi = ext.get("DOI")
            arxiv_id = ext.get("ArXiv")
            oa = (item.get("openAccessPdf") or {}).get("url") if isinstance(item.get("openAccessPdf"), dict) else None
            authors = [a.get("name", "") for a in (item.get("authors") or [])[:5] if a.get("name")]
            abstract = item.get("abstract") or ""
            venue = item.get("venue") or ""
            year = item.get("year")
            hits.append(
                RawSearchHit(
                    provider=self.name,
                    title=title,
                    authors=authors,
                    pub_year=year,
                    venue=venue,
                    doi=doi,
                    arxiv_id=arxiv_id,
                    url=item.get("url"),
                    oa_pdf_url=oa,
                    raw_text=f"Title: {title}\nVenue: {venue}\nYear: {year}\nAbstract: {abstract}",
                    citation_count=int(item.get("citationCount") or 0),
                    is_dataset_candidate=(round_num == 3 or "dataset" in title.lower()),
                    search_round=round_num,
                )
            )
        return hits


class ArxivSearchProvider(SearchProvider):
    """Free, keyless arXiv Atom API search."""

    name = "arxiv"

    def __init__(self, timeout_seconds: float = 15.0) -> None:
        self.timeout_seconds = timeout_seconds

    async def search(self, query: str, limit: int = 5, round_num: int = 1) -> List[RawSearchHit]:
        params = {
            "search_query": f"all:{query}",
            "start": 0,
            "max_results": max(1, min(limit, 10)),
        }
        try:
            async with httpx.AsyncClient(timeout=self.timeout_seconds) as client:
                resp = await client.get("https://export.arxiv.org/api/query", params=params)
                resp.raise_for_status()
                xml_text = resp.text
        except httpx.HTTPError as exc:
            raise RuntimeError(f"arXiv 请求失败（{type(exc).__name__}）") from exc

        ns = {"atom": "http://www.w3.org/2005/Atom"}
        try:
            root = ET.fromstring(xml_text)
        except ET.ParseError as exc:
            raise RuntimeError("arXiv 返回的检索结果无法解析") from exc

        hits: List[RawSearchHit] = []
        for entry in root.findall("atom:entry", ns):
            title_el = entry.find("atom:title", ns)
            summary_el = entry.find("atom:summary", ns)
            id_el = entry.find("atom:id", ns)
            pub_el = entry.find("atom:published", ns)
            if title_el is None or not (title_el.text or "").strip():
                continue
            title = re.sub(r"\s+", " ", (title_el.text or "").strip())
            summary = re.sub(r"\s+", " ", (summary_el.text or "").strip()) if summary_el is not None else ""
            url = (id_el.text or "").strip() if id_el is not None else None
            arxiv_id = None
            if url and "/abs/" in url:
                arxiv_id = url.split("/abs/")[-1].strip()
            year = int(pub_el.text[:4]) if pub_el is not None and pub_el.text else None
            authors = [
                (a.find("atom:name", ns).text or "").strip()
                for a in entry.findall("atom:author", ns)[:5]
                if a.find("atom:name", ns) is not None
            ]
            hits.append(
                RawSearchHit(
                    provider=self.name,
                    title=title,
                    authors=authors,
                    pub_year=year,
                    venue="arXiv",
                    arxiv_id=arxiv_id,
                    url=url,
                    raw_text=f"Title: {title}\nVenue: arXiv\nYear: {year}\nSummary: {summary}",
                    is_dataset_candidate=(round_num == 3 or "dataset" in title.lower()),
                    search_round=round_num,
                )
            )
        return hits


class TavilySearchProvider(SearchProvider):
    """Optional web & industry-report search via Tavily API."""

    name = "tavily"

    def __init__(self, api_key: str, timeout_seconds: float = 20.0) -> None:
        self.api_key = api_key
        self.timeout_seconds = timeout_seconds

    async def search(self, query: str, limit: int = 5, round_num: int = 1) -> List[RawSearchHit]:
        if not self.api_key:
            return []
        try:
            async with httpx.AsyncClient(timeout=self.timeout_seconds) as client:
                resp = await client.post(
                    "https://api.tavily.com/search",
                    json={
                        "api_key": self.api_key,
                        "query": query,
                        "max_results": max(1, min(limit, 10)),
                        "search_depth": "advanced",
                    },
                )
                resp.raise_for_status()
                data = resp.json()
        except httpx.HTTPError as exc:
            raise RuntimeError(f"Tavily 请求失败（{type(exc).__name__}）") from exc

        hits: List[RawSearchHit] = []
        for item in data.get("results", []):
            title = item.get("title") or ""
            if not title:
                continue
            content = item.get("content") or ""
            hits.append(
                RawSearchHit(
                    provider=self.name,
                    title=title,
                    pub_year=None,
                    venue="Web/Report",
                    url=item.get("url"),
                    raw_text=f"Title: {title}\nURL: {item.get('url')}\nSnippet: {content}",
                    is_dataset_candidate=(round_num == 3),
                    search_round=round_num,
                )
            )
        return hits


class LLMNativeSearchProvider(SearchProvider):
    """Search provider backed by LLM APIs with native web search capabilities.

    Supports:
    - deepseek_tools         : DeepSeek native server tools (deepseek_web_search)
    - dashscope_enable_search: Alibaba Cloud DashScope / Qwen (extra_body.enable_search=True)
    - openai_web_search      : OpenAI web_search_options
    - custom                 : Arbitrary user-configured tools / extra_body

    CaMeL Safety Note: Outputs are strictly converted into untrusted RawSearchHit items
    and MUST still pass through tool-free Q-LLM quarantine + CitationVerifier before T3 ingest.
    """

    name = "llm_native_search"

    def __init__(
        self,
        provider: LLMProvider,
        preset: SearchLLMPreset = SearchLLMPreset.DEEPSEEK_TOOLS,
        extra_body: Optional[Dict[str, Any]] = None,
        tools: Optional[List[Dict[str, Any]]] = None,
    ) -> None:
        self._provider = provider
        self.preset = preset
        self.custom_extra_body = extra_body or {}
        self.custom_tools = tools or []

    def build_request_kwargs(self) -> tuple[Optional[List[Dict[str, Any]]], Optional[Dict[str, Any]]]:
        """Build provider-specific tools & extra_body according to the selected preset."""
        tools: Optional[List[Dict[str, Any]]] = None
        extra_body: Optional[Dict[str, Any]] = None

        if self.preset == SearchLLMPreset.DEEPSEEK_TOOLS:
            tools = [
                {"type": "deepseek_web_search", "name": "deepseek_web_search"},
                {"type": "deepseek_read_url", "name": "deepseek_read_url"},
            ]
            if self.custom_extra_body:
                extra_body = dict(self.custom_extra_body)
        elif self.preset == SearchLLMPreset.DASHSCOPE_ENABLE_SEARCH:
            extra_body = {"enable_search": True, **self.custom_extra_body}
        elif self.preset == SearchLLMPreset.OPENAI_WEB_SEARCH:
            extra_body = {
                "web_search_options": {"search_context_size": "medium"},
                **self.custom_extra_body,
            }
        elif self.preset == SearchLLMPreset.CUSTOM:
            tools = list(self.custom_tools) if self.custom_tools else None
            extra_body = dict(self.custom_extra_body) if self.custom_extra_body else None

        return tools, extra_body

    async def search(self, query: str, limit: int = 5, round_num: int = 1) -> List[RawSearchHit]:
        tools, extra_body = self.build_request_kwargs()
        messages = [
            LLMMessage(
                role="system",
                content=(
                    "You are a web/academic search retriever. Use your built-in search capability to find "
                    "real, verifiable papers, industry reports, or public datasets for the query. "
                    "Never fabricate DOIs, URLs, or arXiv IDs. Return a JSON array of up to N objects, each with: "
                    '{"title", "authors", "pub_year", "venue", "doi", "arxiv_id", "url", "snippet", "is_dataset_candidate"}.'
                ),
            ),
            LLMMessage(
                role="user",
                content=f"Query: {query}\nMax results N={limit}. Return ONLY a JSON array.",
            ),
        ]
        resp = await self._provider.complete(
            messages=messages,
            temperature=0.0,
            json_mode=False,
            tools=tools,
            extra_body=extra_body,
            call_tag=f"llm_native_search_r{round_num}",
        )
        if self.preset == SearchLLMPreset.DEEPSEEK_TOOLS:
            steps = resp.raw_metadata.get("message_extra", {}).get("server_tool_calls", [])
            # Sources come from the remote retrieval tool, independent of model-written citations.
            calls = [call for step in steps for call in step.get("calls", [])]
            completed = [call for call in calls if call.get("status") == "completed"]
            if not completed:
                raise RuntimeError("DeepSeek 未返回已完成的联网检索记录")
            items = []
            for call in completed:
                for src in call.get("sources") or []:
                    date = re.match(r"(\d{4})", src.get("published_at") or "")
                    if not src.get("url"):
                        continue
                    link = urlsplit(src["url"])
                    items.append({
                        "url": src["url"], "title": src.get("title"), "snippet": src.get("snippet"),
                        "venue": src.get("site_name"), "pub_year": int(date.group(1)) if date else None,
                        "doi": unquote(link.path.lstrip("/")) if link.hostname == "doi.org" else None,
                    })
        else:
            parsed = json.loads(extract_json_object(resp.content))
            if isinstance(parsed, dict):
                items = parsed.get("results") or parsed.get("items") or [parsed]
            elif isinstance(parsed, list):
                items = parsed
            else:
                items = []

        hits: List[RawSearchHit] = []
        for item in items[:limit]:
            if not isinstance(item, dict) or not item.get("title"):
                continue
            title = str(item["title"])
            year_raw = item.get("pub_year")
            try:
                pub_year = int(year_raw)
            except (TypeError, ValueError):
                pub_year = None
            snippet = str(item.get("snippet") or item.get("summary") or "")
            hits.append(
                RawSearchHit(
                    provider=f"{self.name}:{self.preset.value}",
                    title=title,
                    authors=list(item.get("authors") or []),
                    pub_year=pub_year,
                    venue=str(item.get("venue") or "Web/LLM-Search"),
                    doi=item.get("doi"),
                    arxiv_id=item.get("arxiv_id"),
                    url=item.get("url"),
                    raw_text=f"Title: {title}\nVenue: {item.get('venue', '')}\nYear: {pub_year}\nSnippet: {snippet}",
                    is_dataset_candidate=bool(item.get("is_dataset_candidate", round_num == 3)),
                    search_round=round_num,
                )
            )
        return hits


class MockCorpusSearchProvider(SearchProvider):
    """Deterministic local fixture search provider for offline E2E verification."""

    name = "mock_corpus"

    def __init__(self, corpus_items: List[Dict[str, Any]]) -> None:
        self.corpus_items = corpus_items

    @classmethod
    def from_json_file(cls, path: Path) -> "MockCorpusSearchProvider":
        data = json.loads(path.read_text(encoding="utf-8"))
        return cls(data)

    async def search(self, query: str, limit: int = 5, round_num: int = 1) -> List[RawSearchHit]:
        q_lower = query.lower()
        scored: List[tuple[int, Dict[str, Any]]] = []
        for item in self.corpus_items:
            item_round = int(item.get("search_round", 1))
            tags = " ".join(item.get("match_keywords", [])).lower()
            haystack = f"{item.get('title', '')} {item.get('raw_text', '')} {tags}".lower()
            score = 0
            if item_round == round_num:
                score += 3
            for kw in item.get("match_keywords", []):
                if kw.lower() in q_lower:
                    score += 5
            for tok in re.findall(r"[a-z0-9_]{2,}|[\u4e00-\u9fff]{2}", q_lower):
                if tok in haystack:
                    score += 1
            if score > 0:
                scored.append((score, item))

        scored.sort(key=lambda pair: pair[0], reverse=True)
        hits: List[RawSearchHit] = []
        for _, item in scored[:limit]:
            hits.append(
                RawSearchHit(
                    provider=self.name,
                    title=item["title"],
                    authors=item.get("authors", []),
                    pub_year=int(item.get("pub_year", 2025)),
                    venue=item.get("venue", ""),
                    doi=item.get("doi"),
                    arxiv_id=item.get("arxiv_id"),
                    url=item.get("url"),
                    raw_text=item.get("raw_text", ""),
                    is_dataset_candidate=bool(item.get("is_dataset_candidate", False)),
                    search_round=round_num,
                )
            )
        return hits


class CompositeSearchRouter:
    """Fans out queries across enabled providers concurrently and deduplicates results."""

    def __init__(self, providers: List[SearchProvider]) -> None:
        self.providers = providers

    @classmethod
    def from_settings(cls, settings: RSISettings) -> "CompositeSearchRouter":
        providers: List[SearchProvider] = [
            OpenAlexSearchProvider(mailto=settings.openalex_email),
            ArxivSearchProvider(),
            SemanticScholarSearchProvider(),
        ]
        if settings.tavily_api_key:
            providers.append(TavilySearchProvider(api_key=settings.tavily_api_key))
        if settings.search_llm_enabled:
            llm_prov = OpenAICompatibleProvider(
                api_key=settings.effective_search_llm_api_key(),
                base_url=settings.search_llm_base_url,
                model=settings.search_llm_model,
                timeout_seconds=settings.search_llm_timeout_seconds,
            )
            providers.append(
                LLMNativeSearchProvider(
                    provider=llm_prov,
                    preset=settings.search_llm_preset,
                    extra_body=settings.parsed_search_llm_extra_body(),
                    tools=settings.parsed_search_llm_tools(),
                )
            )
        return cls(providers)

    async def search(self, query: str, limit_per_provider: int = 5, round_num: int = 1) -> List[RawSearchHit]:
        tasks = [p.search(query, limit=limit_per_provider, round_num=round_num) for p in self.providers]
        results = await asyncio.gather(*tasks, return_exceptions=True)

        seen_keys: set[str] = set()
        merged: List[RawSearchHit] = []
        failures = []
        for provider, batch in zip(self.providers, results):
            if isinstance(batch, Exception):
                failures.append(f"{provider.name}（{type(batch).__name__}）")
                logger.warning("%s search failed (%s)", provider.name, type(batch).__name__)
                continue
            if isinstance(batch, BaseException):
                raise batch
            for hit in batch:
                dedup_key = (
                    f"doi:{hit.doi.lower()}"
                    if hit.doi
                    else (
                        f"arxiv:{hit.arxiv_id.lower()}"
                        if hit.arxiv_id
                        else f"title:{re.sub(r'[^a-z0-9\u4e00-\u9fff]+', '', hit.title.lower())}"
                    )
                )
                if dedup_key in seen_keys:
                    continue
                seen_keys.add(dedup_key)
                merged.append(hit)
        if len(failures) == len(self.providers):
            raise SearchUnavailableError("文献检索服务均不可用：" + "、".join(failures))
        return merged
