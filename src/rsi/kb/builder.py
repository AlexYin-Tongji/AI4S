"""Scheme-B Bottom-Up Four-Tier KB Spiral Builder (L4 -> L2 <-> L3 -> L1 + Merkle Snapshot)."""

from __future__ import annotations

from pathlib import Path
from typing import Callable, List, Optional, Sequence

from pydantic import BaseModel, Field

from rsi.anchor.citation_verifier import CitationVerifier
from rsi.anchor.ledger import SnapshotRecord
from rsi.kb.formal.models import FormalProblemSpec, FormalValidationReport, FormalizationRevisionAlert
from rsi.kb.hypothesis.models import HypothesisEvolutionReport, QuestionMiningReport
from rsi.kb.info.chunker import DocumentFetcher
from rsi.kb.info.connectors import MultiSourceRouter
from rsi.kb.info.models import DeepResearchBudget, DeepResearchReport
from rsi.kb.manager import KnowledgeBase
from rsi.kb.world.models import WorldBuildReport
from rsi.llm.gateway import LLMGateway
from rsi.types import CallerContext, ModuleRole


class SpiralBuildConfig(BaseModel):
    """Configuration for Scheme-B bottom-up four-tier initialization."""

    l4_budget: DeepResearchBudget = Field(default_factory=DeepResearchBudget)
    local_only: bool = False
    enable_l3_l4_followup: bool = True
    max_followup_rounds: int = Field(default=1, ge=1, le=3)
    apply_top_l3_world_patches: bool = True
    max_questions: int = Field(default=6, ge=1, le=15)
    max_questions_to_expand: int = Field(default=3, ge=1, le=8)
    max_bfs_nodes: int = Field(default=12, ge=2, le=30)
    freeze_snapshot: bool = True


class FourTierBuildReport(BaseModel):
    project_id: str
    research_topic: str
    l4_report: DeepResearchReport
    l4_followup_report: Optional[DeepResearchReport] = None
    l2_report: WorldBuildReport
    l3_questions_report: QuestionMiningReport
    l3_hypotheses_report: HypothesisEvolutionReport
    l1_spec: FormalProblemSpec
    l1_validation: FormalValidationReport
    assumption_alerts: List[FormalizationRevisionAlert] = Field(default_factory=list)
    snapshot: Optional[SnapshotRecord] = None


class FourTierKBBuilder:
    """Orchestrates Scheme-B bottom-up KB construction: L4 -> L2 <-> L3 (spiral) -> L1 -> Snapshot."""

    def __init__(
        self,
        kb: KnowledgeBase,
        llm: LLMGateway,
        router: MultiSourceRouter,
        verifier: Optional[CitationVerifier] = None,
        fetcher: Optional[DocumentFetcher] = None,
    ) -> None:
        self.kb = kb
        self.llm = llm
        self.router = router
        self.verifier = verifier or CitationVerifier(online=True, allow_grey_literature=True)
        self.fetcher = fetcher

    async def build(
        self,
        topic: str,
        config: Optional[SpiralBuildConfig] = None,
        local_paths: Optional[Sequence[Path]] = None,
        current_year: Optional[int] = None,
        on_progress: Optional[Callable[[str], None]] = None,
    ) -> FourTierBuildReport:
        cfg = config or SpiralBuildConfig()
        ctx_m0 = CallerContext(role=ModuleRole.M0)
        ctx_anchor = CallerContext(role=ModuleRole.ANCHOR)

        # ---- Stage 1: L4 Multi-Round Deep Research (or Local-Only Direct Ingestion) + Topic Tree ----
        if on_progress:
            if cfg.local_only:
                on_progress("[Stage 1/4 · L4 本地直通入库] 将目录内全部文献与数据直接剖析入库并构建主题树")
            else:
                on_progress("[Stage 1/4 · L4 信息层] 启动多轮深研究、结构分块与 RAPTOR 主题树构建")
        l4_report = await self.kb.info.run_deep_research(
            ctx=ctx_m0,
            topic=topic,
            llm=self.llm,
            router=self.router,
            budget=cfg.l4_budget,
            verifier=self.verifier,
            fetcher=self.fetcher,
            local_paths=local_paths,
            current_year=current_year,
            on_progress=on_progress,
            local_only=cfg.local_only,
            vault=self.kb.vault,
        )

        # ---- Stage 2: L2 Draft Causal World Model (4-Stage Extractor + Meek + Pearl + BOED) ----
        if on_progress:
            on_progress("[Stage 2/4 · L2 因果世界模型] 执行变量归一化、分层 BFS 构图与 Meek 规则传导")
        l2_report = await self.kb.world.build_from_l4(
            ctx=ctx_m0,
            info=self.kb.info,
            llm=self.llm,
            research_topic=topic,
            max_bfs_nodes=cfg.max_bfs_nodes,
        )

        # ---- Stage 3: L3 <-> L2 <-> L4 Scheme-B Spiral Co-Construction ----
        if on_progress:
            on_progress("[Stage 3/4 · L3↔L2 螺旋共建] 精读 L4 局限与 L2 图谱盲区，挖掘深度科学问题")
        q_report = await self.kb.hypothesis.mine_questions(
            ctx=ctx_m0,
            research_topic=topic,
            info=self.kb.info,
            world=self.kb.world,
            llm=self.llm,
            max_questions=cfg.max_questions,
        )

        # Optional spiral feedback into L4 when L3 identifies concrete evidence blind spots
        l4_followup: Optional[DeepResearchReport] = None
        if not cfg.local_only and cfg.enable_l3_l4_followup and q_report.suggested_l4_gaps:
            if on_progress:
                on_progress(
                    f"[Stage 3/4 · 螺旋追搜] L3 发现 {len(q_report.suggested_l4_gaps)} 个深层缺口，回调 L4 增量深研究"
                )
            l4_followup = await self.kb.info.run_targeted_followup(
                ctx=ctx_m0,
                session_id=l4_report.session_id,
                gaps=q_report.suggested_l4_gaps[:4],
                llm=self.llm,
                router=self.router,
                max_rounds=cfg.max_followup_rounds,
                verifier=self.verifier,
                current_year=current_year,
                on_progress=on_progress,
            )

        if on_progress:
            on_progress("[Stage 3/4 · L3 假设演化] 生成竞争假设、语义去重、文献与 Pearl 后门质询及 Elo 辩论")
        hyp_report = await self.kb.hypothesis.generate_and_evolve(
            ctx=ctx_m0,
            info=self.kb.info,
            world=self.kb.world,
            llm=self.llm,
            questions=q_report.questions,
            max_questions_to_expand=cfg.max_questions_to_expand,
        )

        # Spiral feedback into L2: apply structural refinements (e.g. new mediator / regime split) from top hypotheses
        if cfg.apply_top_l3_world_patches and hyp_report.surviving_hypotheses:
            for top_h in hyp_report.surviving_hypotheses[:2]:
                if top_h.proposed_world_patch.patch_type in ("ADD_MECHANISM_NODE", "SPLIT_REGIME"):
                    self.kb.world.apply_patch_proposal(ctx_m0, top_h.proposed_world_patch)
            updated_world, meek_rep = self.kb.world.propagate_orientations(ctx_m0)
            l2_report = l2_report.model_copy(
                update={
                    "state": updated_world,
                    "variables_created": len(updated_world.active_variables()),
                    "edges_created": len(updated_world.active_edges()),
                    "meek_report": meek_rep,
                }
            )

        # ---- Stage 4: L1 Symbol Registry & Formal Problem Specification + Cross-Layer Validation ----
        if on_progress:
            on_progress("[Stage 4/4 · L1 符号与问题形式化] 编译类型化符号表、量纲校核与问题元组 P=(D,X,Y,C,O)")
        l1_spec, l1_val = await self.kb.formal.synthesize_from_kb(
            ctx=ctx_m0,
            query_raw=topic,
            info=self.kb.info,
            world_state=l2_report.state,
            questions=q_report.questions,
            hypotheses=hyp_report.surviving_hypotheses,
            llm=self.llm,
        )
        alerts = self.kb.formal.check_assumption_pressure(
            ctx=ctx_m0,
            world_state=l2_report.state,
            questions=q_report.questions,
        )

        snap: Optional[SnapshotRecord] = None
        if cfg.freeze_snapshot:
            snap = self.kb.freeze_epoch_snapshot(
                anchor_ctx=ctx_anchor,
                label="KB_4TIER_SPIRAL_V1",
                metadata={
                    "topic": topic,
                    "l4_sources": l4_followup.total_sources if l4_followup else l4_report.total_sources,
                    "l2_variables": l2_report.variables_created,
                    "l3_hypotheses": len(hyp_report.surviving_hypotheses),
                    "l1_spec_hash": l1_spec.spec_hash,
                },
            )

        return FourTierBuildReport(
            project_id=self.kb.project_id,
            research_topic=topic,
            l4_report=l4_report,
            l4_followup_report=l4_followup,
            l2_report=l2_report,
            l3_questions_report=q_report,
            l3_hypotheses_report=hyp_report,
            l1_spec=l1_spec,
            l1_validation=l1_val,
            assumption_alerts=alerts,
            snapshot=snap,
        )
