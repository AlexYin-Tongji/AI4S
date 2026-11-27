"""Autonomous Literature Search, Full-Text Fetching, Citation Snowballing & Q-LLM Distillation Tool (V3)."""

from __future__ import annotations

import asyncio
import logging
import re
from datetime import datetime, timezone
from html import unescape
from typing import Callable, Dict, List, Literal, Optional, Tuple

import httpx
from pydantic import BaseModel, Field

from rsi.anchor.camel_guard import CaMeLGuard
from rsi.anchor.citation_verifier import CitationVerifier
from rsi.kb.manager import KnowledgeBase
from rsi.kb.models import EvidenceClaimTriple, LiteratureSource, PublicDatasetMeta
from rsi.llm.gateway import LLMGateway
from rsi.m0.schemas import QuarantinedEvidenceCard, RawSearchHit
from rsi.m0.search_providers import CompositeSearchRouter, OpenAlexSearchProvider
from rsi.types import (
    ActionKind,
    CallerContext,
    EvidenceGrade,
    ReadingDepth,
    ResourceKind,
    SourceTier,
    VerificationStatus,
)

logger = logging.getLogger(__name__)


class LiteratureToolAction(BaseModel):
    """Structured tool call chosen autonomously by the Privileged Researcher LLM."""

    action: Literal["search_catalog", "snowball_citations", "finish"]
    queries: List[str] = Field(default_factory=list, max_length=4)
    focus: Literal["breadth", "quantitative_and_counterexample", "datasets_and_benchmarks"] = "breadth"
    seed_paper_ids: List[str] = Field(default_factory=list, max_length=4)
    rationale: str = ""


class LiteratureReviewTrace(BaseModel):
    """Transparent audit summary of what the autonomous Literature Tool searched, fetched, and distilled."""

    rounds_executed: int = 0
    queries_executed: List[str] = Field(default_factory=list)
    papers_inspected: int = 0
    fulltext_fetched_count: int = 0
    abstract_only_count: int = 0
    snowballed_count: int = 0
    ingested_source_ids: List[str] = Field(default_factory=list)
    rejected_count: int = 0


_LIT_AGENT_SYSTEM = """你是科研 RSI 系统的自主文献检索与深读工具调度器（Autonomous Literature Tool Planner，面向泛计算机科研）。
你可以多轮自主决定下一步检索动作（返回 LiteratureToolAction JSON）：
- action="search_catalog"：给出 2-3 条精准学术查询词（中英文专业术语，聚焦机制、系统瓶颈、消融实验或反例/失败案例）；
- action="snowball_citations"：针对已入库的高价值种子论文（填写 seed_paper_ids），顺着参考文献与被引关系滚雪球；
- action="finish"：当已收集到足够支撑多跳机制因果图（含正例、反例/权衡和边界条件）的高质量论文证据卡时结束。
切勿重复已经查过的查询词。"""


def strip_html_to_sections(html_text: str, max_chars: int = 16000) -> str:
    """Extract readable section-structured text from arXiv HTML / OA pages without heavy dependencies."""
    cleaned = re.sub(r"(?is)<(script|style|nav|footer|header)[^>]*>.*?</\1>", " ", html_text)
    cleaned = re.sub(r"(?i)<h[1-4][^>]*>(.*?)</h[1-4]>", r"\n\n### \1\n", cleaned)
    cleaned = re.sub(r"(?i)</(p|div|li|tr|section)>", "\n", cleaned)
    cleaned = re.sub(r"<[^>]+>", " ", cleaned)
    cleaned = unescape(cleaned)
    lines = [re.sub(r"\s+", " ", ln).strip() for ln in cleaned.splitlines()]
    non_empty = [ln for ln in lines if len(ln) >= 3]
    joined = "\n".join(non_empty)
    return joined[:max_chars]


def _classify_source_tier(hit: RawSearchHit, verify_status: VerificationStatus) -> SourceTier:
    venue_low = (hit.venue or "").lower()
    if verify_status == VerificationStatus.GREY_VERIFIED:
        return SourceTier.GREY_LITERATURE
    if hit.provider == "arxiv" or venue_low == "arxiv":
        return SourceTier.PREPRINT
    if hit.doi or any(
        tok in venue_low
        for tok in (
            "neurips", "icml", "iclr", "acl", "emnlp", "cvpr", "osdi", "sosp",
            "sigcomm", "sigmod", "vldb", "ieee", "acm", "nature", "science",
            "transactions", "journal", "proceedings", "conference",
        )
    ):
        return SourceTier.PEER_REVIEWED
    if hit.provider in ("openalex", "semantic_scholar"):
        return SourceTier.PEER_REVIEWED if hit.venue else SourceTier.PREPRINT
    return SourceTier.GREY_LITERATURE


class FullTextPaperFetcher:
    """Downloads structured full text from arXiv HTML or OA pages with strict size/timeout bounds."""

    def __init__(self, enabled: bool = True, timeout_seconds: float = 12.0, max_bytes: int = 2_000_000) -> None:
        self.enabled = enabled
        self.timeout_seconds = timeout_seconds
        self.max_bytes = max_bytes

    async def fetch(self, hit: RawSearchHit) -> Tuple[str, ReadingDepth]:
        """Attempt full-text retrieval; cleanly falls back to ABSTRACT_ONLY when unavailable."""
        if hit.full_text and len(hit.full_text.strip()) >= 600:
            return hit.full_text[:16000], ReadingDepth.FULL_TEXT
        if not self.enabled:
            return hit.raw_text, ReadingDepth.ABSTRACT_ONLY

        candidate_urls: List[str] = []
        if hit.arxiv_id:
            clean_id = hit.arxiv_id.strip().removeprefix("arXiv:").removeprefix("arxiv:")
            candidate_urls.append(f"https://arxiv.org/html/{clean_id}")
        if hit.oa_pdf_url and not hit.oa_pdf_url.lower().endswith(".pdf"):
            candidate_urls.append(hit.oa_pdf_url)

        for url in candidate_urls:
            try:
                async with httpx.AsyncClient(timeout=self.timeout_seconds, follow_redirects=True) as client:
                    resp = await client.get(url, headers={"User-Agent": "Scientific-RSI-Researcher/3.0"})
                    if resp.status_code != 200:
                        continue
                    ctype = (resp.headers.get("content-type") or "").lower()
                    if "html" not in ctype and "text" not in ctype:
                        continue
                    raw = resp.content[: self.max_bytes].decode("utf-8", errors="ignore")
                    extracted = strip_html_to_sections(raw, max_chars=16000)
                    if len(extracted) >= 800:
                        return extracted, ReadingDepth.FULL_TEXT
            except httpx.HTTPError:
                continue
        return hit.raw_text, ReadingDepth.ABSTRACT_ONLY


class AutonomousLiteratureTool:
    """Dedicated agentic tool allowing LLMs to search, snowball, read full-text papers & distill T3 PaperCards."""

    def __init__(
        self,
        llm: LLMGateway,
        search_router: CompositeSearchRouter,
        citation_verifier: CitationVerifier,
        fetcher: Optional[FullTextPaperFetcher] = None,
        max_hits_per_query: int = 4,
    ) -> None:
        self.llm = llm
        self.search_router = search_router
        self.citation_verifier = citation_verifier
        self.fetcher = fetcher or FullTextPaperFetcher(enabled=citation_verifier.online)
        self.max_hits_per_query = max_hits_per_query

    async def distill_and_ingest_hit(
        self,
        ctx: CallerContext,
        kb: KnowledgeBase,
        hit: RawSearchHit,
        extract_instruction: str,
        current_year: int,
    ) -> Tuple[Optional[LiteratureSource], Optional[PublicDatasetMeta], ReadingDepth]:
        verify = await self.citation_verifier.verify(
            title=hit.title,
            pub_year=hit.pub_year,
            doi=hit.doi,
            arxiv_id=hit.arxiv_id,
            url=hit.url,
            current_year=current_year,
            authors=hit.authors,
            retrieved_from=hit.provider,
        )
        admitted_online = verify.status in (VerificationStatus.VERIFIED, VerificationStatus.GREY_VERIFIED)
        if self.citation_verifier.online and not admitted_online:
            raise ValueError(f"Citation verification rejected hit '{hit.title}': {verify.reason}")

        body_text, reading_depth = await self.fetcher.fetch(hit)
        source_tier = _classify_source_tier(hit, verify.status)

        raw_payload = (
            f"Title: {hit.title}\n"
            f"Authors: {', '.join(hit.authors)}\n"
            f"Year: {verify.matched_year or hit.pub_year or 'unknown'}\n"
            f"Venue: {hit.venue}\n"
            f"DOI: {hit.doi or ''}\n"
            f"arXiv: {hit.arxiv_id or ''}\n"
            f"URL: {hit.url or ''}\n"
            f"ReadingDepth: {reading_depth.value}\n"
            f"Content:\n{body_text}"
        )
        env = await self.llm.quarantined.extract_structured(
            raw_text=raw_payload,
            schema_cls=QuarantinedEvidenceCard,
            instruction=extract_instruction,
            call_tag=f"qllm_extract_r{hit.search_round}",
        )
        card = env.data
        if not card.is_topic_relevant or card.domain_match < 0.35:
            return None, None, reading_depth

        effective_grade = card.grade
        tags: List[str] = [
            f"round_{hit.search_round}",
            f"provider:{hit.provider}",
            f"depth:{reading_depth.value}",
            f"tier:{source_tier.value}",
        ]
        if verify.status == VerificationStatus.FAILED:
            effective_grade = EvidenceGrade.MEDIA_OPINION
            tags.append("CITATION_VERIFICATION_FAILED")
        elif verify.status == VerificationStatus.GREY_VERIFIED:
            tags.append("GREY_LITERATURE")

        triples = [
            EvidenceClaimTriple(
                source_id="pending",
                subject=t.subject,
                predicate=t.predicate,
                obj=t.obj,
                claim_type=t.claim_type,
                statement=t.statement or f"{t.subject} {t.predicate} {t.obj}",
                section=t.section,
                evidence_loc=t.evidence_loc,
                effect_direction=t.effect_direction,
                quote=t.quote,
                quantitative_value=t.quantitative_value,
                quantitative_unit=t.quantitative_unit,
                quantitative_summary=t.quantitative_summary,
                boundary_tags=t.boundary_tags,
            )
            for t in card.triples
        ]

        src = LiteratureSource(
            title=hit.title or card.title,
            authors=hit.authors,
            pub_year=verify.matched_year or hit.pub_year or card.pub_year,
            venue=hit.venue or card.venue,
            doi=verify.canonical_doi or hit.doi,
            arxiv_id=verify.canonical_arxiv_id or hit.arxiv_id,
            url=hit.url,
            sample_size=max(0, card.sample_size),
            grade=effective_grade,
            source_tier=source_tier,
            reading_depth=reading_depth,
            domain_match=card.domain_match,
            verification_status=verify.status,
            verification_reason=verify.reason,
            abstract_summary=card.abstract_summary,
            problem_summary=card.problem_summary,
            method_summary=card.method_summary,
            key_results_summary=card.key_results_summary,
            assumptions=card.assumptions,
            limitations=card.limitations,
            citation_count=hit.citation_count,
            references_ids=hit.references_ids[:10],
            quarantine_verified=env.quarantine_verified,
            tags=tags,
            triples=triples,
        )
        ingested_src = kb.t3.ingest_source(ctx, src, current_year=current_year)

        ingested_ds: Optional[PublicDatasetMeta] = None
        source_urls = {
            match.rstrip(".,;:!?。；，") for match in re.findall(r'https?://[^\s<>"\]\)]+', body_text)
        }
        access_url = card.dataset_url if card.dataset_url in source_urls else None
        if access_url == hit.url and hit.provider in {"arxiv", "openalex", "semantic_scholar"}:
            access_url = None
        name = (card.dataset_name or "").strip()
        named_in_source = bool(name and name.casefold() in (hit.title + "\n" + body_text).casefold())
        if card.is_public_dataset and name and (named_in_source or access_url) and verify.status != VerificationStatus.FAILED:
            ds = PublicDatasetMeta(
                name=name,
                url=access_url,
                access_mode="source_link_unverified" if access_url else "metadata_only",
                description=card.dataset_description or card.abstract_summary or hit.title,
                sample_size=card.sample_size if card.sample_size > 0 else None,
                variables=card.dataset_variables,
                source_id=ingested_src.source_id,
            )
            ingested_ds = kb.t3.ingest_public_dataset(ctx, ds)

        return ingested_src, ingested_ds, reading_depth

    async def snowball_from_sources(
        self,
        sources: List[LiteratureSource],
        limit: int = 4,
    ) -> List[RawSearchHit]:
        """Use OpenAlex citation graph to fetch backward references / forward citing works."""
        openalex = next(
            (p for p in self.search_router.providers if isinstance(p, OpenAlexSearchProvider)),
            None,
        )
        if openalex is None:
            return []
        hits: List[RawSearchHit] = []
        for src in sources[:3]:
            if src.references_ids:
                batch = await openalex.fetch_works_by_ids(src.references_ids[:limit], round_num=2)
                hits.extend(batch)
            elif src.doi:
                batch = await openalex.fetch_citing_works(src.doi, limit=limit, round_num=2)
                hits.extend(batch)
        return hits[:limit * 2]

    async def run_autonomous_review(
        self,
        ctx: CallerContext,
        kb: KnowledgeBase,
        research_topic: str,
        extract_instruction: str,
        max_rounds: int = 3,
        target_papers: int = 12,
        current_year: Optional[int] = None,
        on_step: Optional[Callable[[str], None]] = None,
    ) -> Tuple[List[LiteratureSource], List[PublicDatasetMeta], LiteratureReviewTrace]:
        """Let the LLM autonomously drive search -> full-text reading -> citation snowballing -> finish."""
        action_needed = (
            ActionKind.EXECUTE_ANOMALY_SEARCH
            if ctx.role.value == "M1"
            else ActionKind.EXECUTE_SEARCH
        )
        CaMeLGuard.assert_allowed(ctx, ResourceKind.EXTERNAL_SEARCH, action_needed)

        now_year = current_year or datetime.now(timezone.utc).year
        trace = LiteratureReviewTrace()
        all_sources: List[LiteratureSource] = []
        all_datasets: List[PublicDatasetMeta] = []
        seen_titles = {s.title.strip().lower() for s in kb.t3.list_sources(ctx, include_banned=True)}
        tried_queries: List[str] = []

        for r_idx in range(1, max_rounds + 1):
            trace.rounds_executed = r_idx
            existing_brief = "\n".join(
                f"- [{s.source_id}] ({s.pub_year}, {s.reading_depth.value}, claims={len(s.triples)}) {s.title}"
                for s in all_sources[-10:]
            )
            decision = await self.llm.privileged.complete_structured(
                system_prompt=_LIT_AGENT_SYSTEM,
                user_prompt=(
                    f"研究主题：{research_topic}\n"
                    f"当前轮次：{r_idx}/{max_rounds} | 已精读入库：{len(all_sources)}/{target_papers} 篇\n"
                    f"已执行查询：{' | '.join(tried_queries) or '无'}\n"
                    f"已入库论文证据卡摘要：\n{existing_brief or '（暂无）'}\n"
                    "请决定下一步调用 search_catalog、snowball_citations 还是 finish。"
                ),
                schema_cls=LiteratureToolAction,
                call_tag="m0_literature_tool_plan",
            )
            if decision.action == "finish" and all_sources:
                break

            round_hits: List[RawSearchHit] = []
            if decision.action == "snowball_citations" and all_sources:
                if on_step:
                    on_step(f"文献工具第 {r_idx} 轮 · 沿引文图谱滚雪球扩展")
                seed_map = {s.source_id: s for s in all_sources}
                seeds = [seed_map[sid] for sid in decision.seed_paper_ids if sid in seed_map] or all_sources[:2]
                round_hits = await self.snowball_from_sources(seeds, limit=self.max_hits_per_query)
                trace.snowballed_count += len(round_hits)
            else:
                queries = [q.strip() for q in decision.queries if q.strip() and q.strip() not in tried_queries]
                if not queries:
                    queries = [research_topic]
                for q in queries[:3]:
                    tried_queries.append(q)
                    trace.queries_executed.append(q)
                    if on_step:
                        on_step(f"文献工具第 {r_idx} 轮 · 检索：{q[:36]}")
                    batch = await self.search_router.search(q, limit_per_provider=self.max_hits_per_query, round_num=r_idx)
                    round_hits.extend(batch)

            deduped: List[RawSearchHit] = []
            for h in round_hits:
                nt = h.title.strip().lower()
                if nt and nt not in seen_titles:
                    seen_titles.add(nt)
                    deduped.append(h)

            trace.papers_inspected += len(deduped)
            if not deduped:
                continue

            sem = asyncio.Semaphore(4)

            async def _process(hit: RawSearchHit):
                async with sem:
                    return await self.distill_and_ingest_hit(
                        ctx, kb, hit, f"当前研究主题：{research_topic}\n\n{extract_instruction}", now_year
                    )

            results = await asyncio.gather(*(_process(h) for h in deduped), return_exceptions=True)
            for res in results:
                if isinstance(res, Exception):
                    trace.rejected_count += 1
                    logger.warning("Literature tool skipped hit: %s", res)
                    continue
                src, ds, depth = res
                if depth == ReadingDepth.FULL_TEXT:
                    trace.fulltext_fetched_count += 1
                else:
                    trace.abstract_only_count += 1
                if src:
                    all_sources.append(src)
                    trace.ingested_source_ids.append(src.source_id)
                if ds:
                    all_datasets.append(ds)

            if len(all_sources) >= target_papers:
                break

        return all_sources, all_datasets, trace
