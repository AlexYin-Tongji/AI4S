"""M0-2 Three-Round Progressive Snowball Retriever + CaMeL Q-LLM Quarantine Pipeline."""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from typing import List, Optional, Tuple

from rsi.anchor.camel_guard import CaMeLGuard
from rsi.anchor.citation_verifier import CitationVerifier
from rsi.evolve.registry import EvolveBlockRegistry
from rsi.kb.manager import KnowledgeBase
from rsi.kb.models import EvidenceClaimTriple, LiteratureSource, PublicDatasetMeta
from rsi.llm.gateway import LLMGateway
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
    ResourceKind,
    VerificationStatus,
)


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

    async def plan_queries(
        self,
        ctx: CallerContext,
        intent: IntentDecomposition,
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
                f"关键词：{', '.join(intent.initial_keywords)}"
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
            plan.round_3_datasets_and_channels = [f"{base_kw} public dataset survey discrete choice"]
        return plan

    async def _quarantine_and_ingest_hit(
        self,
        ctx: CallerContext,
        kb: KnowledgeBase,
        hit: RawSearchHit,
        extract_instruction: str,
        current_year: int,
    ) -> Tuple[Optional[LiteratureSource], Optional[PublicDatasetMeta]]:
        raw_payload = (
            f"Title: {hit.title}\n"
            f"Authors: {', '.join(hit.authors)}\n"
            f"Year: {hit.pub_year}\n"
            f"Venue: {hit.venue}\n"
            f"DOI: {hit.doi or ''}\n"
            f"arXiv: {hit.arxiv_id or ''}\n"
            f"URL: {hit.url or ''}\n"
            f"Content:\n{hit.raw_text}"
        )
        try:
            env = await self.llm.quarantined.extract_structured(
                raw_text=raw_payload,
                schema_cls=QuarantinedEvidenceCard,
                instruction=extract_instruction,
                call_tag=f"qllm_extract_r{hit.search_round}",
            )
        except Exception:
            return None, None

        card = env.data
        verify = await self.citation_verifier.verify(
            title=hit.title or card.title,
            pub_year=hit.pub_year or card.pub_year,
            doi=hit.doi,
            arxiv_id=hit.arxiv_id,
            url=hit.url,
            current_year=current_year,
        )

        effective_grade = card.grade
        tags: List[str] = [f"round_{hit.search_round}", f"provider:{hit.provider}"]
        if verify.status == VerificationStatus.FAILED:
            # Downgrade unverified / failed bibliographic metadata to lowest GRADE tier
            effective_grade = EvidenceGrade.MEDIA_OPINION
            tags.append("CITATION_VERIFICATION_FAILED")

        triples = [
            EvidenceClaimTriple(
                source_id="pending",
                subject=t.subject,
                predicate=t.predicate,
                obj=t.obj,
                quote=t.quote,
                quantitative_value=t.quantitative_value,
                quantitative_unit=t.quantitative_unit,
                boundary_tags=t.boundary_tags,
            )
            for t in card.triples
        ]

        src = LiteratureSource(
            title=hit.title or card.title,
            authors=hit.authors,
            pub_year=hit.pub_year or card.pub_year,
            venue=hit.venue or card.venue,
            doi=verify.canonical_doi or hit.doi,
            arxiv_id=verify.canonical_arxiv_id or hit.arxiv_id,
            url=hit.url,
            sample_size=max(0, card.sample_size),
            grade=effective_grade,
            domain_match=card.domain_match,
            verification_status=verify.status,
            verification_reason=verify.reason,
            abstract_summary=card.abstract_summary,
            quarantine_verified=env.quarantine_verified,
            tags=tags,
            triples=triples,
        )
        ingested_src = kb.t3.ingest_source(ctx, src, current_year=current_year)

        ingested_ds: Optional[PublicDatasetMeta] = None
        if card.is_public_dataset or hit.is_dataset_candidate:
            ds = PublicDatasetMeta(
                name=card.dataset_name or f"Dataset from: {ingested_src.title[:60]}",
                url=hit.url,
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
    ) -> Tuple[List[LiteratureSource], List[PublicDatasetMeta]]:
        CaMeLGuard.assert_allowed(ctx, ResourceKind.EXTERNAL_SEARCH, ActionKind.EXECUTE_SEARCH)
        now_year = current_year or datetime.now(timezone.utc).year
        block = self.evolve_registry.get_latest(ctx, "m0.qllm_extract.instruction")
        extract_instruction = block.content if block else M0_QLLM_EXTRACT_INSTRUCTION

        existing_titles = {s.title.strip().lower() for s in kb.t3.list_sources(ctx, include_banned=True)}
        all_hits: List[RawSearchHit] = []
        seen_titles = set(existing_titles)

        for round_num, q in queries_with_rounds:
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

        tasks = [
            self._quarantine_and_ingest_hit(ctx, kb, hit, extract_instruction, now_year)
            for hit in all_hits
        ]
        pairs = await asyncio.gather(*tasks)
        sources = [s for s, _ in pairs if s is not None]
        datasets = [d for _, d in pairs if d is not None]
        return sources, datasets

    async def run_snowball_search(
        self,
        ctx: CallerContext,
        kb: KnowledgeBase,
        intent: IntentDecomposition,
        current_year: Optional[int] = None,
    ) -> Tuple[List[LiteratureSource], List[PublicDatasetMeta]]:
        """Run full 3-round progressive search (breadth -> quantitative/counterexamples -> datasets)."""
        plan = await self.plan_queries(ctx, intent)
        schedule: List[Tuple[int, str]] = (
            [(1, q) for q in plan.round_1_breadth]
            + [(2, q) for q in plan.round_2_quantitative_and_counterexample]
            + [(3, q) for q in plan.round_3_datasets_and_channels]
        )
        return await self._execute_queries_and_ingest(ctx, kb, schedule, current_year=current_year)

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
