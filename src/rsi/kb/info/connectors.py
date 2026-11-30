"""Cross-disciplinary SearchConnector, CitationGraphConnector, and MultiSourceRouter for L4."""

from __future__ import annotations

import asyncio
import json
import logging
import re
import xml.etree.ElementTree as ET
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Dict, FrozenSet, List, Optional, Sequence
from urllib.parse import unquote, urlsplit

import httpx

from rsi.config import RSISettings
from rsi.kb.info.models import InfoSource, RawSearchHit, SearchFilter
from rsi.llm.providers import LLMMessage, LLMProvider, OpenAICompatibleProvider, extract_json_object
from rsi.types import SearchLLMPreset

logger = logging.getLogger(__name__)


class SearchUnavailableError(RuntimeError):
    """Raised when every enabled connector fails to complete a query."""


class SearchConnector(ABC):
    """Abstract search backend for cross-disciplinary scientific acquisition."""

    name: str = "base"
    supported_kinds: FrozenSet[str] = frozenset({"academic"})

    @abstractmethod
    async def search(
        self,
        query: str,
        limit: int = 5,
        filters: Optional[SearchFilter] = None,
        round_num: int = 1,
    ) -> List[RawSearchHit]:
        raise NotImplementedError


class CitationGraphConnector(ABC):
    """Optional capability interface for connectors that expose citation graph traversal."""

    @abstractmethod
    async def fetch_references(
        self, seed: InfoSource, limit: int = 6, round_num: int = 2
    ) -> List[RawSearchHit]:
        raise NotImplementedError

    @abstractmethod
    async def fetch_citing_works(
        self, seed: InfoSource, limit: int = 6, round_num: int = 2
    ) -> List[RawSearchHit]:
        raise NotImplementedError


def _reconstruct_openalex_abstract(inv_index: Optional[Dict[str, List[int]]]) -> str:
    if not inv_index:
        return ""
    pos_map: Dict[int, str] = {}
    for word, positions in inv_index.items():
        for pos in positions:
            pos_map[pos] = word
    return " ".join(pos_map[i] for i in sorted(pos_map.keys()))


class OpenAlexConnector(SearchConnector, CitationGraphConnector):
    """Keyless, cross-disciplinary catalog (250M+ works) with citation graph snowballing."""

    name = "openalex"
    supported_kinds = frozenset({"academic", "preprint", "dataset"})

    def __init__(self, mailto: str = "", timeout_seconds: float = 15.0) -> None:
        self.mailto = mailto
        self.timeout_seconds = timeout_seconds

    def _parse_items(self, items: Sequence[Dict[str, Any]], round_num: int) -> List[RawSearchHit]:
        hits: List[RawSearchHit] = []
        for item in items:
            title = item.get("display_name") or item.get("title") or ""
            if not title:
                continue
            abstract = _reconstruct_openalex_abstract(item.get("abstract_inverted_index"))
            authors = [
                a.get("author", {}).get("display_name", "")
                for a in (item.get("authorships") or [])[:6]
                if a.get("author", {}).get("display_name")
            ]
            doi = item.get("doi")
            if isinstance(doi, str):
                doi = doi.removeprefix("https://doi.org/").removeprefix("http://doi.org/")
            ids_block = item.get("ids") or {}
            pmcid_raw = ids_block.get("pmcid") if isinstance(ids_block, dict) else None
            pmcid = None
            if isinstance(pmcid_raw, str) and pmcid_raw:
                m = re.search(r"PMC\d+", pmcid_raw, re.IGNORECASE)
                pmcid = m.group(0).upper() if m else None
            primary_loc = item.get("primary_location") or {}
            source_info = primary_loc.get("source") if isinstance(primary_loc, dict) else None
            venue = source_info.get("display_name", "") if isinstance(source_info, dict) else ""
            year = item.get("publication_year")
            oa_block = item.get("open_access") or {}
            oa_url = oa_block.get("oa_url") if isinstance(oa_block, dict) else None
            refs = [r for r in (item.get("referenced_works") or [])[:12] if isinstance(r, str)]
            hits.append(
                RawSearchHit(
                    provider=self.name,
                    title=title,
                    authors=authors,
                    pub_year=year,
                    venue=venue,
                    doi=doi,
                    pmcid=pmcid,
                    url=item.get("id"),
                    oa_pdf_url=oa_url,
                    raw_text=f"Title: {title}\nVenue: {venue}\nYear: {year}\nAbstract: {abstract}",
                    citation_count=int(item.get("cited_by_count") or 0),
                    references_ids=refs,
                    is_dataset_candidate=(
                        item.get("type") == "dataset" or "dataset" in title.lower()
                    ),
                    search_round=round_num,
                )
            )
        return hits

    async def search(
        self,
        query: str,
        limit: int = 5,
        filters: Optional[SearchFilter] = None,
        round_num: int = 1,
    ) -> List[RawSearchHit]:
        params: Dict[str, Any] = {"search": query, "per-page": max(1, min(limit, 15))}
        filter_parts: List[str] = []
        if filters:
            if filters.year_from is not None:
                filter_parts.append(f"from_publication_date:{filters.year_from}-01-01")
            if filters.year_to is not None:
                filter_parts.append(f"to_publication_date:{filters.year_to}-12-31")
            if "dataset" in filters.source_kinds and len(filters.source_kinds) == 1:
                filter_parts.append("type:dataset")
        if filter_parts:
            params["filter"] = ",".join(filter_parts)
        if self.mailto:
            params["mailto"] = self.mailto
        try:
            async with httpx.AsyncClient(timeout=self.timeout_seconds) as client:
                resp = await client.get("https://api.openalex.org/works", params=params)
                resp.raise_for_status()
                data = resp.json()
        except httpx.HTTPError as exc:
            raise RuntimeError(f"OpenAlex 请求失败（{type(exc).__name__}）") from exc
        return self._parse_items(data.get("results", []), round_num=round_num)

    async def fetch_references(
        self, seed: InfoSource, limit: int = 6, round_num: int = 2
    ) -> List[RawSearchHit]:
        clean_ids = [oid.rsplit("/", 1)[-1] for oid in seed.references_ids if oid]
        if not clean_ids:
            return []
        params: Dict[str, Any] = {
            "filter": f"openalex:{'|'.join(clean_ids[: min(limit, 10)])}",
            "per-page": min(limit, 10),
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

    async def fetch_citing_works(
        self, seed: InfoSource, limit: int = 6, round_num: int = 2
    ) -> List[RawSearchHit]:
        if not seed.doi:
            return []
        clean_doi = seed.doi.strip().removeprefix("https://doi.org/").removeprefix("http://doi.org/")
        if not clean_doi:
            return []
        params: Dict[str, Any] = {
            "filter": f"cites:https://doi.org/{clean_doi}",
            "sort": "cited_by_count:desc",
            "per-page": max(1, min(limit, 10)),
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


class ArxivConnector(SearchConnector):
    """Keyless arXiv Atom API (physics, math, CS, q-bio, q-fin, stat, econ)."""

    name = "arxiv"
    supported_kinds = frozenset({"academic", "preprint"})

    def __init__(self, timeout_seconds: float = 15.0) -> None:
        self.timeout_seconds = timeout_seconds

    async def search(
        self,
        query: str,
        limit: int = 5,
        filters: Optional[SearchFilter] = None,
        round_num: int = 1,
    ) -> List[RawSearchHit]:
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
            raise RuntimeError("arXiv 返回结果无法解析") from exc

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
            arxiv_id = url.split("/abs/")[-1].strip() if url and "/abs/" in url else None
            year = int(pub_el.text[:4]) if pub_el is not None and pub_el.text else None
            if filters and year is not None:
                if filters.year_from is not None and year < filters.year_from:
                    continue
                if filters.year_to is not None and year > filters.year_to:
                    continue
            authors = [
                (a.find("atom:name", ns).text or "").strip()
                for a in entry.findall("atom:author", ns)[:6]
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
                    oa_pdf_url=f"https://arxiv.org/pdf/{arxiv_id}.pdf" if arxiv_id else None,
                    raw_text=f"Title: {title}\nVenue: arXiv\nYear: {year}\nAbstract: {summary}",
                    is_dataset_candidate=("dataset" in title.lower()),
                    search_round=round_num,
                )
            )
        return hits


class SemanticScholarConnector(SearchConnector):
    """Cross-disciplinary Semantic Scholar Graph API connector."""

    name = "semantic_scholar"
    supported_kinds = frozenset({"academic", "preprint"})

    def __init__(self, api_key: str = "", timeout_seconds: float = 12.0) -> None:
        self.api_key = api_key
        self.timeout_seconds = timeout_seconds

    async def search(
        self,
        query: str,
        limit: int = 5,
        filters: Optional[SearchFilter] = None,
        round_num: int = 1,
    ) -> List[RawSearchHit]:
        params: Dict[str, Any] = {
            "query": query,
            "limit": max(1, min(limit, 10)),
            "fields": "title,authors,year,venue,abstract,externalIds,url,citationCount,openAccessPdf",
        }
        if filters and (filters.year_from is not None or filters.year_to is not None):
            y1 = filters.year_from or ""
            y2 = filters.year_to or ""
            params["year"] = f"{y1}-{y2}"
        headers = {"x-api-key": self.api_key} if self.api_key else {}
        try:
            async with httpx.AsyncClient(timeout=self.timeout_seconds) as client:
                resp = await client.get(
                    "https://api.semanticscholar.org/graph/v1/paper/search",
                    params=params,
                    headers=headers,
                )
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
            oa = (item.get("openAccessPdf") or {}).get("url") if isinstance(item.get("openAccessPdf"), dict) else None
            authors = [a.get("name", "") for a in (item.get("authors") or [])[:6] if a.get("name")]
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
                    doi=ext.get("DOI"),
                    arxiv_id=ext.get("ArXiv"),
                    pmcid=ext.get("PMCID"),
                    url=item.get("url"),
                    oa_pdf_url=oa,
                    raw_text=f"Title: {title}\nVenue: {venue}\nYear: {year}\nAbstract: {abstract}",
                    citation_count=int(item.get("citationCount") or 0),
                    is_dataset_candidate=("dataset" in title.lower()),
                    search_round=round_num,
                )
            )
        return hits


class EuropePMCConnector(SearchConnector):
    """Free, keyless biomedical & life-sciences literature search (with OA full-text XML access)."""

    name = "europe_pmc"
    supported_kinds = frozenset({"academic", "preprint"})

    def __init__(self, timeout_seconds: float = 15.0) -> None:
        self.timeout_seconds = timeout_seconds

    async def search(
        self,
        query: str,
        limit: int = 5,
        filters: Optional[SearchFilter] = None,
        round_num: int = 1,
    ) -> List[RawSearchHit]:
        q = query
        if filters:
            if filters.year_from is not None and filters.year_to is not None:
                q = f"({query}) AND (PUB_YEAR:[{filters.year_from} TO {filters.year_to}])"
            elif filters.year_from is not None:
                q = f"({query}) AND (PUB_YEAR:[{filters.year_from} TO 2100])"
        params = {
            "query": q,
            "format": "json",
            "resultType": "core",
            "pageSize": max(1, min(limit, 10)),
        }
        try:
            async with httpx.AsyncClient(timeout=self.timeout_seconds) as client:
                resp = await client.get(
                    "https://www.ebi.ac.uk/europepmc/webservices/rest/search",
                    params=params,
                )
                resp.raise_for_status()
                data = resp.json()
        except httpx.HTTPError as exc:
            raise RuntimeError(f"Europe PMC 请求失败（{type(exc).__name__}）") from exc

        hits: List[RawSearchHit] = []
        for item in (data.get("resultList") or {}).get("result", []):
            title = (item.get("title") or "").strip().rstrip(".")
            if not title:
                continue
            authors = [
                a.get("fullName", "")
                for a in ((item.get("authorList") or {}).get("author") or [])[:6]
                if a.get("fullName")
            ]
            pub_year_raw = item.get("pubYear")
            try:
                year = int(pub_year_raw) if pub_year_raw else None
            except ValueError:
                year = None
            pmcid = item.get("pmcid")
            doi = item.get("doi")
            venue = item.get("journalTitle") or item.get("publisher") or ""
            abstract = item.get("abstractText") or ""
            url = (
                f"https://europepmc.org/article/PMC/{pmcid}"
                if pmcid
                else (f"https://doi.org/{doi}" if doi else None)
            )
            hits.append(
                RawSearchHit(
                    provider=self.name,
                    title=title,
                    authors=authors,
                    pub_year=year,
                    venue=venue,
                    doi=doi,
                    pmcid=pmcid,
                    url=url,
                    raw_text=f"Title: {title}\nVenue: {venue}\nYear: {year}\nAbstract: {abstract}",
                    citation_count=int(item.get("citedByCount") or 0),
                    is_dataset_candidate=("dataset" in title.lower()),
                    search_round=round_num,
                )
            )
        return hits


class TavilyConnector(SearchConnector):
    """Optional web, policy & industry-report search via Tavily API."""

    name = "tavily"
    supported_kinds = frozenset({"web", "dataset"})

    def __init__(self, api_key: str, timeout_seconds: float = 20.0) -> None:
        self.api_key = api_key
        self.timeout_seconds = timeout_seconds

    async def search(
        self,
        query: str,
        limit: int = 5,
        filters: Optional[SearchFilter] = None,
        round_num: int = 1,
    ) -> List[RawSearchHit]:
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
                    is_dataset_candidate=("dataset" in title.lower()),
                    search_round=round_num,
                )
            )
        return hits


class LLMNativeSearchConnector(SearchConnector):
    """Optional connector backed by LLM APIs with native web-search tools (still CaMeL-quarantined)."""

    name = "llm_native_search"
    supported_kinds = frozenset({"web", "academic", "dataset"})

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

    async def search(
        self,
        query: str,
        limit: int = 5,
        filters: Optional[SearchFilter] = None,
        round_num: int = 1,
    ) -> List[RawSearchHit]:
        tools, extra_body = self.build_request_kwargs()
        messages = [
            LLMMessage(
                role="system",
                content=(
                    "You are a web/academic search retriever. Find real, verifiable papers, reports, or "
                    "public datasets. Never fabricate DOIs, URLs, or arXiv IDs. Return a JSON array of up "
                    'to N objects with {"title", "authors", "pub_year", "venue", "doi", "arxiv_id", '
                    '"url", "snippet", "is_dataset_candidate"}.'
                ),
            ),
            LLMMessage(role="user", content=f"Query: {query}\nMax results N={limit}. Return ONLY a JSON array."),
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
            calls = [call for step in steps for call in step.get("calls", [])]
            completed = [call for call in calls if call.get("status") == "completed"]
            if not completed:
                raise RuntimeError("DeepSeek 未返回已完成的联网检索记录")
            items: List[Dict[str, Any]] = []
            for call in completed:
                for src in call.get("sources") or []:
                    date = re.match(r"(\d{4})", src.get("published_at") or "")
                    if not src.get("url"):
                        continue
                    link = urlsplit(src["url"])
                    items.append(
                        {
                            "url": src["url"],
                            "title": src.get("title"),
                            "snippet": src.get("snippet"),
                            "venue": src.get("site_name"),
                            "pub_year": int(date.group(1)) if date else None,
                            "doi": unquote(link.path.lstrip("/")) if link.hostname == "doi.org" else None,
                        }
                    )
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
                pub_year = int(year_raw) if year_raw is not None else None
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
                    is_dataset_candidate=bool(item.get("is_dataset_candidate", False)),
                    search_round=round_num,
                )
            )
        return hits


class LocalCorpusConnector(SearchConnector):
    """Ingests user-supplied local scientific documents (.pdf, .md, .markdown, .txt)."""

    name = "local_corpus"
    supported_kinds = frozenset({"local", "academic"})
    SUPPORTED_SUFFIXES = frozenset({".pdf", ".md", ".markdown", ".txt"})

    def __init__(self, paths: Sequence[Path]) -> None:
        self.files: List[Path] = []
        for p in paths:
            p = Path(p)
            if p.is_dir():
                for child in sorted(p.rglob("*")):
                    if child.is_file() and child.suffix.lower() in self.SUPPORTED_SUFFIXES:
                        self.files.append(child)
            elif p.is_file() and p.suffix.lower() in self.SUPPORTED_SUFFIXES:
                self.files.append(p)

    async def search(
        self,
        query: str,
        limit: int = 10,
        filters: Optional[SearchFilter] = None,
        round_num: int = 1,
    ) -> List[RawSearchHit]:
        q_tokens = set(re.findall(r"[a-z0-9_]{2,}|[\u4e00-\u9fff]{2}", query.lower()))
        scored: List[tuple[int, Path, str]] = []
        for path in self.files:
            preview = ""
            if path.suffix.lower() != ".pdf":
                try:
                    preview = path.read_text(encoding="utf-8", errors="ignore")[:2000]
                except OSError:
                    preview = ""
            haystack = f"{path.stem} {preview}".lower()
            score = sum(1 for tok in q_tokens if tok in haystack)
            scored.append((score, path, preview))
        scored.sort(key=lambda pair: pair[0], reverse=True)
        hits: List[RawSearchHit] = []
        for _, path, preview in scored[:limit]:
            hits.append(
                RawSearchHit(
                    provider=self.name,
                    title=path.stem.replace("_", " ").replace("-", " ").strip(),
                    pub_year=None,
                    venue="Local Document",
                    local_path=str(path.resolve()),
                    raw_text=preview[:1200] or f"Local file: {path.name}",
                    search_round=round_num,
                )
            )
        return hits


class MockCorpusConnector(SearchConnector, CitationGraphConnector):
    """Deterministic offline connector supporting keyword search AND citation graph snowballing."""

    name = "mock_corpus"
    supported_kinds = frozenset({"academic", "preprint", "web", "dataset", "local"})

    def __init__(self, corpus_items: Sequence[Dict[str, Any]]) -> None:
        self.corpus_items = list(corpus_items)
        self._by_id: Dict[str, Dict[str, Any]] = {}
        for item in self.corpus_items:
            for key in (item.get("id"), item.get("doi"), item.get("arxiv_id")):
                if key:
                    self._by_id[str(key)] = item

    def _item_to_hit(self, item: Dict[str, Any], round_num: int) -> RawSearchHit:
        return RawSearchHit(
            provider=self.name,
            title=item["title"],
            authors=item.get("authors", []),
            pub_year=int(item.get("pub_year", 2025)),
            venue=item.get("venue", "Mock Journal"),
            doi=item.get("doi"),
            arxiv_id=item.get("arxiv_id"),
            pmcid=item.get("pmcid"),
            url=item.get("url"),
            oa_pdf_url=item.get("oa_pdf_url"),
            raw_text=item.get("raw_text", ""),
            full_text=item.get("full_text", ""),
            citation_count=int(item.get("citation_count", 0)),
            references_ids=list(item.get("references_ids", [])),
            is_dataset_candidate=bool(item.get("is_dataset_candidate", False)),
            search_round=round_num,
        )

    async def search(
        self,
        query: str,
        limit: int = 5,
        filters: Optional[SearchFilter] = None,
        round_num: int = 1,
    ) -> List[RawSearchHit]:
        q_lower = query.lower()
        scored: List[tuple[int, Dict[str, Any]]] = []
        for item in self.corpus_items:
            year = item.get("pub_year")
            if filters and year is not None:
                if filters.year_from is not None and int(year) < filters.year_from:
                    continue
                if filters.year_to is not None and int(year) > filters.year_to:
                    continue
            tags = " ".join(item.get("match_keywords", [])).lower()
            haystack = f"{item.get('title', '')} {item.get('raw_text', '')} {item.get('full_text', '')} {tags}".lower()
            score = 0
            for kw in item.get("match_keywords", []):
                if kw.lower() in q_lower:
                    score += 6
            for tok in re.findall(r"[a-z0-9_]{2,}|[\u4e00-\u9fff]{2}", q_lower):
                if tok in haystack:
                    score += 1
            if score > 0:
                scored.append((score, item))
        scored.sort(key=lambda pair: pair[0], reverse=True)
        return [self._item_to_hit(item, round_num) for _, item in scored[:limit]]

    async def fetch_references(
        self, seed: InfoSource, limit: int = 6, round_num: int = 2
    ) -> List[RawSearchHit]:
        hits: List[RawSearchHit] = []
        for ref_id in seed.references_ids[:limit]:
            item = self._by_id.get(ref_id)
            if item is not None:
                hits.append(self._item_to_hit(item, round_num))
        return hits

    async def fetch_citing_works(
        self, seed: InfoSource, limit: int = 6, round_num: int = 2
    ) -> List[RawSearchHit]:
        seed_keys = {k for k in (seed.doi, seed.arxiv_id, seed.source_id) if k}
        hits: List[RawSearchHit] = []
        for item in self.corpus_items:
            refs = set(item.get("references_ids", []))
            if refs & seed_keys:
                hits.append(self._item_to_hit(item, round_num))
            if len(hits) >= limit:
                break
        return hits


def _hit_dedup_key(hit: RawSearchHit) -> str:
    if hit.doi:
        return f"doi:{hit.doi.strip().lower()}"
    if hit.arxiv_id:
        return f"arxiv:{re.sub(r'v\\d+$', '', hit.arxiv_id.strip().lower())}"
    if hit.pmcid:
        return f"pmcid:{hit.pmcid.strip().upper()}"
    if hit.local_path:
        return f"local:{hit.local_path}"
    return f"title:{re.sub(r'[^a-z0-9\u4e00-\u9fff]+', '', hit.title.lower())}"


class MultiSourceRouter:
    """Fans out cross-disciplinary queries & citation snowballing with deterministic deduplication."""

    def __init__(self, connectors: Sequence[SearchConnector]) -> None:
        self.connectors: List[SearchConnector] = list(connectors)

    @classmethod
    def from_settings(
        cls,
        settings: RSISettings,
        local_paths: Optional[Sequence[Path]] = None,
    ) -> "MultiSourceRouter":
        connectors: List[SearchConnector] = [
            OpenAlexConnector(mailto=settings.openalex_email),
            ArxivConnector(),
            SemanticScholarConnector(api_key=settings.semantic_scholar_api_key),
            EuropePMCConnector(),
        ]
        if local_paths:
            connectors.append(LocalCorpusConnector(local_paths))
        if settings.tavily_api_key:
            connectors.append(TavilyConnector(api_key=settings.tavily_api_key))
        if settings.search_llm_enabled:
            llm_prov = OpenAICompatibleProvider(
                api_key=settings.effective_search_llm_api_key(),
                base_url=settings.search_llm_base_url,
                model=settings.search_llm_model,
                timeout_seconds=settings.search_llm_timeout_seconds,
            )
            connectors.append(
                LLMNativeSearchConnector(
                    provider=llm_prov,
                    preset=settings.search_llm_preset,
                    extra_body=settings.parsed_search_llm_extra_body(),
                    tools=settings.parsed_search_llm_tools(),
                )
            )
        return cls(connectors)

    def _select_connectors(self, filters: Optional[SearchFilter]) -> List[SearchConnector]:
        if not filters or not filters.source_kinds:
            return list(self.connectors)
        wanted = set(filters.source_kinds)
        matched = [c for c in self.connectors if c.supported_kinds & wanted]
        return matched or list(self.connectors)

    async def search(
        self,
        query: str,
        limit_per_connector: int = 5,
        filters: Optional[SearchFilter] = None,
        round_num: int = 1,
    ) -> List[RawSearchHit]:
        active = self._select_connectors(filters)
        if not active:
            raise SearchUnavailableError("未配置任何可用的文献检索连接器")
        tasks = [c.search(query, limit=limit_per_connector, filters=filters, round_num=round_num) for c in active]
        results = await asyncio.gather(*tasks, return_exceptions=True)

        seen: set[str] = set()
        merged: List[RawSearchHit] = []
        failures: List[str] = []
        for conn, batch in zip(active, results):
            if isinstance(batch, Exception):
                failures.append(f"{conn.name}（{type(batch).__name__}）")
                logger.warning("Connector %s failed: %s", conn.name, batch)
                continue
            if isinstance(batch, BaseException):
                raise batch
            for hit in batch:
                key = _hit_dedup_key(hit)
                if key in seen:
                    continue
                seen.add(key)
                merged.append(hit)

        if len(failures) == len(active):
            raise SearchUnavailableError("所有检索源均不可用：" + "、".join(failures))
        return merged

    async def snowball(
        self,
        seed: InfoSource,
        direction: str = "both",
        limit: int = 6,
        round_num: int = 2,
    ) -> List[RawSearchHit]:
        graph_conns = [c for c in self.connectors if isinstance(c, CitationGraphConnector)]
        if not graph_conns:
            return []
        tasks = []
        for conn in graph_conns:
            if direction in ("backward", "both"):
                tasks.append(conn.fetch_references(seed, limit=limit, round_num=round_num))
            if direction in ("forward", "both"):
                tasks.append(conn.fetch_citing_works(seed, limit=limit, round_num=round_num))
        results = await asyncio.gather(*tasks, return_exceptions=True)
        seen: set[str] = set()
        merged: List[RawSearchHit] = []
        for batch in results:
            if isinstance(batch, BaseException):
                continue
            for hit in batch:
                key = _hit_dedup_key(hit)
                if key in seen:
                    continue
                seen.add(key)
                merged.append(hit)
        return merged[: limit * 2]
