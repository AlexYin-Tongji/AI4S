"""Unified InformationLayerFacade: clean L4 contract for L2 (World Model), L3 (Hypotheses), and CLI."""

from __future__ import annotations

from pathlib import Path
from typing import Callable, List, Optional, Sequence

from rsi.anchor.citation_verifier import CitationVerifier
from rsi.anchor.ledger import ImmutableEventLedger
from rsi.config import RSISettings
from rsi.kb.info.chunker import DocumentFetcher, StructureAwareChunker
from rsi.kb.info.connectors import MultiSourceRouter
from rsi.kb.info.deep_research import DeepResearchEngine
from rsi.kb.info.distiller import QuarantinedDistiller
from rsi.kb.info.embeddings import EmbeddingProvider, LocalHashedNGramEmbeddingProvider, build_embedding_provider
from rsi.kb.info.models import (
    AtomicClaim,
    ChunkRecallResult,
    CitationNeighborhood,
    ClaimRecallResult,
    DeepResearchBudget,
    DeepResearchReport,
    DeepResearchRoundSummary,
    DocumentChunk,
    InfoSource,
    KnowledgeGap,
    PublicDatasetRecord,
    ResearchWorkingMemory,
    TopicLandscapeView,
    TopicTreeNode,
)
from rsi.kb.info.retriever import HybridRetriever
from rsi.kb.info.store import InformationStore
from rsi.kb.info.topic_tree import TopicTreeBuilder
from rsi.llm.gateway import LLMGateway
from rsi.types import CallerContext, ClaimType, SectionRole


class InformationLayerFacade:
    """Single clean facade exposing L4 deep research, layered storage, hybrid recall, and drill-down reading."""

    def __init__(
        self,
        project_dir: Path,
        db_path: Path,
        ledger: ImmutableEventLedger,
        ess_max_single: float = 2.0,
        ess_max_total: float = 5.0,
        embedder: Optional[EmbeddingProvider] = None,
    ) -> None:
        self.project_dir = project_dir
        self.store = InformationStore(
            project_dir=project_dir,
            db_path=db_path,
            ledger=ledger,
            ess_max_single=ess_max_single,
            ess_max_total=ess_max_total,
        )
        self.embedder: EmbeddingProvider = embedder or LocalHashedNGramEmbeddingProvider(dim=256)
        self.retriever = HybridRetriever(store=self.store, embedder=self.embedder)
        self.chunker = StructureAwareChunker()

    def configure_embedder(self, embedder: EmbeddingProvider) -> None:
        self.embedder = embedder
        self.retriever = HybridRetriever(store=self.store, embedder=embedder)

    def _build_engine(
        self,
        llm: LLMGateway,
        router: MultiSourceRouter,
        verifier: Optional[CitationVerifier] = None,
        fetcher: Optional[DocumentFetcher] = None,
    ) -> DeepResearchEngine:
        eff_verifier = verifier or CitationVerifier(online=True, allow_grey_literature=True)
        eff_fetcher = fetcher or DocumentFetcher(online=eff_verifier.online)
        distiller = QuarantinedDistiller(llm=llm)
        tree_builder = TopicTreeBuilder(store=self.store, embedder=self.embedder, llm=llm)
        return DeepResearchEngine(
            llm=llm,
            router=router,
            verifier=eff_verifier,
            store=self.store,
            fetcher=eff_fetcher,
            chunker=self.chunker,
            distiller=distiller,
            topic_tree_builder=tree_builder,
        )

    # ============================================================
    # 1. Deep Research & Targeted Follow-Up (L4.3)
    # ============================================================
    async def run_deep_research(
        self,
        ctx: CallerContext,
        topic: str,
        llm: LLMGateway,
        router: MultiSourceRouter,
        budget: Optional[DeepResearchBudget] = None,
        verifier: Optional[CitationVerifier] = None,
        fetcher: Optional[DocumentFetcher] = None,
        local_paths: Optional[Sequence[Path]] = None,
        current_year: Optional[int] = None,
        on_progress: Optional[Callable[[str], None]] = None,
    ) -> DeepResearchReport:
        """Run multi-round content-driven deep research and build the RAPTOR topic tree."""
        engine = self._build_engine(llm=llm, router=router, verifier=verifier, fetcher=fetcher)
        return await engine.run(
            ctx=ctx,
            topic=topic,
            budget=budget,
            local_paths=local_paths,
            current_year=current_year,
            on_progress=on_progress,
        )

    async def run_deep_research_from_settings(
        self,
        ctx: CallerContext,
        topic: str,
        settings: RSISettings,
        budget: Optional[DeepResearchBudget] = None,
        local_paths: Optional[Sequence[Path]] = None,
        on_progress: Optional[Callable[[str], None]] = None,
    ) -> DeepResearchReport:
        """Convenience wrapper wiring LLMGateway, MultiSourceRouter, and EmbeddingProvider from RSISettings."""
        self.configure_embedder(build_embedding_provider(settings))
        llm = LLMGateway.from_settings(settings)
        router = MultiSourceRouter.from_settings(settings, local_paths=local_paths)
        verifier = CitationVerifier(online=settings.online_citation_verify, allow_grey_literature=True)
        eff_budget = budget or DeepResearchBudget(
            min_rounds=settings.l4_default_min_rounds,
            max_rounds=settings.l4_default_max_rounds,
            max_sources_total=settings.l4_max_sources_total,
        )
        return await self.run_deep_research(
            ctx=ctx,
            topic=topic,
            llm=llm,
            router=router,
            budget=eff_budget,
            verifier=verifier,
            local_paths=local_paths,
            on_progress=on_progress,
        )

    async def run_targeted_followup(
        self,
        ctx: CallerContext,
        session_id: str,
        gaps: Sequence[KnowledgeGap],
        llm: LLMGateway,
        router: MultiSourceRouter,
        max_rounds: int = 2,
        verifier: Optional[CitationVerifier] = None,
        fetcher: Optional[DocumentFetcher] = None,
        budget: Optional[DeepResearchBudget] = None,
        current_year: Optional[int] = None,
        on_progress: Optional[Callable[[str], None]] = None,
    ) -> DeepResearchReport:
        """Resume an existing deep research session with targeted gaps injected by L2/L3."""
        engine = self._build_engine(llm=llm, router=router, verifier=verifier, fetcher=fetcher)
        return await engine.run_targeted_followup(
            ctx=ctx,
            session_id=session_id,
            new_gaps=gaps,
            max_rounds=max_rounds,
            budget=budget,
            current_year=current_year,
            on_progress=on_progress,
        )

    # ============================================================
    # 2. Macro Landscape & Working Memory (for L2 & L3)
    # ============================================================
    async def rebuild_topic_tree(
        self,
        ctx: CallerContext,
        research_topic: str,
        llm: Optional[LLMGateway] = None,
        session_id: Optional[str] = None,
    ) -> TopicLandscapeView:
        memory = self.store.load_working_memory(ctx, session_id=session_id)
        builder = TopicTreeBuilder(store=self.store, embedder=self.embedder, llm=llm)
        return await builder.build_tree(ctx, research_topic, memory=memory)

    def get_landscape(self, ctx: CallerContext) -> TopicLandscapeView:
        builder = TopicTreeBuilder(store=self.store, embedder=self.embedder, llm=None)
        return builder.get_landscape(ctx)

    def get_working_memory(
        self, ctx: CallerContext, session_id: Optional[str] = None
    ) -> Optional[ResearchWorkingMemory]:
        return self.store.load_working_memory(ctx, session_id=session_id)

    def list_round_summaries(self, ctx: CallerContext, session_id: str) -> List[DeepResearchRoundSummary]:
        return self.store.list_round_summaries(ctx, session_id)

    def list_topic_nodes(self, ctx: CallerContext, level: Optional[int] = None) -> List[TopicTreeNode]:
        return self.store.list_topic_nodes(ctx, level=level)

    # ============================================================
    # 3. Tri-Channel Hybrid Retrieval (L4.1)
    # ============================================================
    async def retrieve_chunks(
        self,
        ctx: CallerContext,
        query: str,
        top_k: int = 8,
        section_roles: Optional[Sequence[SectionRole]] = None,
        source_ids: Optional[Sequence[str]] = None,
    ) -> List[ChunkRecallResult]:
        return await self.retriever.retrieve_chunks(
            ctx=ctx,
            query=query,
            top_k=top_k,
            section_roles=section_roles,
            source_ids=source_ids,
        )

    async def retrieve_claims(
        self,
        ctx: CallerContext,
        query: str,
        top_k: int = 12,
        claim_types: Optional[Sequence[ClaimType]] = None,
        source_ids: Optional[Sequence[str]] = None,
    ) -> List[ClaimRecallResult]:
        return await self.retriever.retrieve_claims(
            ctx=ctx,
            query=query,
            top_k=top_k,
            claim_types=claim_types,
            source_ids=source_ids,
        )

    # ============================================================
    # 4. Agentic Section Drill-Down & Direct Store Access (L4.0)
    # ============================================================
    def read_source_sections(
        self,
        ctx: CallerContext,
        source_id: str,
        section_roles: Optional[Sequence[SectionRole]] = None,
    ) -> List[DocumentChunk]:
        return self.store.list_chunks(ctx, source_id=source_id, section_roles=section_roles)

    def get_chunk(self, ctx: CallerContext, chunk_id: str) -> Optional[DocumentChunk]:
        return self.store.get_chunk(ctx, chunk_id)

    def get_source(self, ctx: CallerContext, source_id: str) -> Optional[InfoSource]:
        return self.store.get_source(ctx, source_id)

    def list_sources(self, ctx: CallerContext, include_banned: bool = False) -> List[InfoSource]:
        return self.store.list_sources(ctx, include_banned=include_banned)

    def list_claims(
        self,
        ctx: CallerContext,
        source_id: Optional[str] = None,
        claim_types: Optional[Sequence[ClaimType]] = None,
    ) -> List[AtomicClaim]:
        return self.store.list_claims(ctx, source_id=source_id, claim_types=claim_types)

    def list_public_datasets(self, ctx: CallerContext) -> List[PublicDatasetRecord]:
        return self.store.list_public_datasets(ctx)

    def get_citation_neighborhood(self, ctx: CallerContext, source_id: str) -> CitationNeighborhood:
        return self.store.get_citation_neighborhood(ctx, source_id)
