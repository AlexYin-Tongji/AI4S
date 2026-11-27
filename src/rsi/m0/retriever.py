"""M0-2 Three-Round Progressive Snowball Retriever + CaMeL Q-LLM Quarantine Pipeline."""

from __future__ import annotations

import asyncio
import logging
import re
from datetime import datetime, timezone
from typing import Callable, List, Optional, Tuple

from rsi.anchor.camel_guard import CaMeLGuard
from rsi.anchor.citation_verifier import CitationVerifier
from rsi.evolve.registry import EvolveBlockRegistry
from rsi.kb.manager import KnowledgeBase
from rsi.kb.models import EvidenceClaimTriple, LiteratureSource, PublicDatasetMeta
from rsi.limits import MIN_AGENT_ROUNDS
from rsi.llm.gateway import LLMGateway
from rsi.llm.providers import ModelRequestError
from rsi.m0.literature_tool import AutonomousLiteratureTool, FullTextPaperFetcher, _classify_source_tier
from rsi.m0.prompts import M0_QLLM_EXTRACT_INSTRUCTION, M0_SEARCH_PLANNER_SYSTEM_PROMPT
from rsi.m0.schemas import (
    IntentDecomposition,
    QuarantinedEvidenceCard,
    RawSearchHit,
    SearchQueryPlan,
)
from rsi.m0.search_providers import CompositeSearchRouter
from rsi.types import (
    ActionKind,
    CallerContext,
    EvidenceGrade,
    ReadingDepth,
    ResourceKind,
    VerificationStatus,
)

logger = logging.getLogger(__name__)


class CitationAdmissionError(ValueError):
    """Bibliographic verification did not establish the identity of a hit."""


class SnowballRetriever:
    """Executes 3-round progressive search (or targeted Delta Search) through Q-LLM quarantine into T3."""

    def __init__(
        self,
        llm: LLMGateway,
        search_router: CompositeSearchRouter,
        citation_verifier: CitationVerifier,
        evolve_registry: EvolveBlockRegistry,
        max_hits_per_query: int = 4,
    ) -> None:
        self.llm = llm
        self.search_router = search_router
        self.citation_verifier = citation_verifier
        self.evolve_registry = evolve_registry
        self.max_hits_per_query = max_hits_per_query
        self.fetcher = FullTextPaperFetcher(enabled=citation_verifier.online)
        self.literature_tool = AutonomousLiteratureTool(
            llm=llm,
            search_router=search_router,
            citation_verifier=citation_verifier,
            fetcher=self.fetcher,
            max_hits_per_query=max_hits_per_query,
        )

    async def plan_queries(
        self,
        ctx: CallerContext,
        intent: IntentDecomposition,
        previous_search: str = "",
    ) -> SearchQueryPlan:
        block = self.evolve_registry.get_latest(ctx, "m0.search_planner.system")
        system_prompt = block.content if block else M0_SEARCH_PLANNER_SYSTEM_PROMPT
        plan = await self.llm.privileged.complete_structured(
            system_prompt=system_prompt,
            user_prompt=(
                f"原始需求：{intent.query_raw}\n"
                f"研究主体：{intent.target_construct.subject}\n"
                f"因变量：{intent.target_construct.outcome_variable}\n"
                f"范式：{intent.research_paradigm.value}\n"
                f"关键词：{', '.join(intent.initial_keywords)}\n后两轮的反例、数据和方法仅围绕上述课题。\n"
                f"{previous_search}"
            ),
            schema_cls=SearchQueryPlan,
            call_tag="m0_search_plan",
        )
        # Fallback if any round came back empty
        base_kw = " ".join(intent.initial_keywords[:3]) or intent.query_raw
        if not plan.round_1_breadth:
            plan.round_1_breadth = [base_kw]
        if not plan.round_2_quantitative_and_counterexample:
            plan.round_2_quantitative_and_counterexample = [f"{base_kw} quantitative heterogeneity meta-analysis"]
        if not plan.round_3_datasets_and_channels:
            plan.round_3_datasets_and_channels = [f"{base_kw} public dataset empirical methods"]
        return plan

    async def _quarantine_and_ingest_hit(
        self,
        ctx: CallerContext,
        kb: KnowledgeBase,
        hit: RawSearchHit,
        extract_instruction: str,
        current_year: int,
    ) -> Tuple[Optional[LiteratureSource], Optional[PublicDatasetMeta]]:
        verify = await self.citation_verifier.verify(
            title=hit.title, pub_year=hit.pub_year, doi=hit.doi, arxiv_id=hit.arxiv_id,
            url=hit.url, current_year=current_year, authors=hit.authors, retrieved_from=hit.provider,
        )
        admitted_online = verify.status in (VerificationStatus.VERIFIED, VerificationStatus.GREY_VERIFIED)
        if self.citation_verifier.online and not admitted_online:
            raise CitationAdmissionError(verify.reason)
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
            logger.info(
                "Filtered off-topic search hit '%s' (relevant=%s, domain_match=%.2f)",
                hit.title, card.is_topic_relevant, card.domain_match,
            )
            return None, None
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
            match.rstrip(".,;:!?。；，") for match in re.findall(r'https?://[^\s<>"\]\)]+', hit.raw_text)
        }
        access_url = card.dataset_url if card.dataset_url in source_urls else None
        if access_url == hit.url and hit.provider in {"arxiv", "openalex"}:
            access_url = None
        name = (card.dataset_name or "").strip()
        named_in_source = bool(name and name.casefold() in (hit.title + "\n" + hit.raw_text).casefold())
        if (card.is_public_dataset and name and (named_in_source or access_url)
                and verify.status != VerificationStatus.FAILED):
            # A publication can identify a dataset without providing an access link.
            # The search round and the publication URL alone do not establish availability.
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

        return ingested_src, ingested_ds

    async def _execute_queries_and_ingest(
        self,
        ctx: CallerContext,
        kb: KnowledgeBase,
        queries_with_rounds: List[Tuple[int, str]],
        current_year: Optional[int] = None,
        on_step: Optional[Callable[[str], None]] = None,
        topic_context: str = "",
    ) -> Tuple[List[LiteratureSource], List[PublicDatasetMeta]]:
        CaMeLGuard.assert_allowed(ctx, ResourceKind.EXTERNAL_SEARCH, ActionKind.EXECUTE_SEARCH)
        now_year = current_year or datetime.now(timezone.utc).year
        block = self.evolve_registry.get_latest(ctx, "m0.qllm_extract.instruction")
        extract_instruction = block.content if block else M0_QLLM_EXTRACT_INSTRUCTION
        if topic_context:
            extract_instruction = f"当前研究主题：{topic_context}\n\n{extract_instruction}"

        existing_titles = {s.title.strip().lower() for s in kb.t3.list_sources(ctx, include_banned=True)}
        all_hits: List[RawSearchHit] = []
        seen_titles = set(existing_titles)

        for i, (round_num, q) in enumerate(queries_with_rounds, 1):
            if on_step:
                on_step(f"第 {round_num} 轮文献检索 · 查询 {i}/{len(queries_with_rounds)}")
            batch = await self.search_router.search(
                q, limit_per_provider=self.max_hits_per_query, round_num=round_num
            )
            for hit in batch:
                norm_title = hit.title.strip().lower()
                if norm_title and norm_title not in seen_titles:
                    seen_titles.add(norm_title)
                    all_hits.append(hit)

        if not all_hits:
            return [], []

        slots = asyncio.Semaphore(4)
        completed = 0
        if on_step:
            on_step(f"核验并提取文献证据 · 0/{len(all_hits)}")

        async def extract(hit: RawSearchHit):
            nonlocal completed
            async with slots:
                try:
                    return await self._quarantine_and_ingest_hit(ctx, kb, hit, extract_instruction, now_year)
                finally:
                    completed += 1
                    if on_step and (completed % 4 == 0 or completed == len(all_hits)):
                        on_step(f"核验并提取文献证据 · {completed}/{len(all_hits)}")

        sources, datasets, failures, rejected = [], [], [], []
        for result in await asyncio.gather(*(extract(hit) for hit in all_hits), return_exceptions=True):
            if isinstance(result, CitationAdmissionError):
                rejected.append(result)
                continue
            if isinstance(result, ModelRequestError):
                failures.append(result)
                continue
            if isinstance(result, BaseException):
                raise result
            source, dataset = result
            if source:
                sources.append(source)
            if dataset:
                datasets.append(dataset)
        if rejected:
            logger.warning("%d/%d references excluded: %s", len(rejected), len(all_hits), rejected[0])
        if failures:
            logger.warning("%d/%d literature extractions failed: %s", len(failures), len(all_hits), failures[0])
            if not sources:
                raise ModelRequestError(
                    f"Q-LLM 未能提取通过核验的 {len(failures)} 条记录。{failures[0]}"
                ) from failures[0]
        if rejected and not sources:
            raise CitationAdmissionError(f"检索到 {len(all_hits)} 条记录，均未通过书目核验。{rejected[0]}")
        if on_step:
            on_step(f"入库 {len(sources)} 条，书目未通过 {len(rejected)} 条，提取失败 {len(failures)} 条")
        return sources, datasets

    async def run_snowball_search(
        self,
        ctx: CallerContext,
        kb: KnowledgeBase,
        intent: IntentDecomposition,
        current_year: Optional[int] = None,
        on_step: Optional[Callable[[str], None]] = None,
    ) -> Tuple[List[LiteratureSource], List[PublicDatasetMeta]]:
        """Run full 3-round progressive search (breadth -> quantitative/counterexamples -> datasets)."""
        tried: dict[str, str] = {}
        last_rejection = None
        feedback = ""
        for attempt in range(1, MIN_AGENT_ROUNDS + 1):
            plan = await self.plan_queries(ctx, intent, previous_search=feedback)
            schedule = []
            for stage, queries in enumerate((plan.round_1_breadth, plan.round_2_quantitative_and_counterexample,
                                             plan.round_3_datasets_and_channels), 1):
                for query in queries:
                    key = " ".join(query.casefold().split())
                    if key and key not in tried:
                        tried[key] = query
                        schedule.append((stage, query))
            if schedule:
                try:
                    sources, datasets = await self._execute_queries_and_ingest(
                        ctx, kb, schedule, current_year=current_year, on_step=on_step,
                        topic_context=f"{intent.query_raw}（研究主体：{intent.target_construct.subject}；因变量：{intent.target_construct.outcome_variable}）",
                    )
                    if sources or datasets:
                        return sources, datasets
                except CitationAdmissionError as exc:
                    last_rejection = exc
            feedback = (
                "前次检索没有找到可核验文献。请换用领域同义词、相关指标名称、中英文术语或数据集名称。"
                f"已查过的查询：{' | '.join(list(tried.values())[-30:])}\n"
                f"核验反馈：{last_rejection or '没有匹配记录'}"
            )
            if on_step:
                on_step(f"第 {attempt}/{MIN_AGENT_ROUNDS} 次检索计划完成，尚未找到可核验文献")
        if last_rejection:
            raise last_rejection
        return [], []

    async def run_delta_search(
        self,
        ctx: CallerContext,
        kb: KnowledgeBase,
        delta_queries: List[str],
        current_year: Optional[int] = None,
    ) -> Tuple[List[LiteratureSource], List[PublicDatasetMeta]]:
        """Targeted incremental search triggered by HAG REVISE feedback."""
        if not delta_queries:
            return [], []
        schedule = [(2, q) for q in delta_queries]
        return await self._execute_queries_and_ingest(ctx, kb, schedule, current_year=current_year)
