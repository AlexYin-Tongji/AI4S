"""End-to-end M1 Problem Framing Pipeline (Charter Gate -> Scorer -> T3 Awakener -> Framer -> Ledger)."""

from __future__ import annotations

from typing import List, Optional

from rsi.anchor.ledger import canonical_hash
from rsi.config import RSISettings
from rsi.evolve.registry import EvolveBlockRegistry
from rsi.kb.manager import KnowledgeBase
from rsi.kb.models import ResearchProgramCharter
from rsi.llm.gateway import LLMGateway
from rsi.m1.framer import ProblemFramer
from rsi.m1.prompts import seed_m1_evolve_blocks
from rsi.m1.schemas import CandidateSubgraph, InquiryObjective, M1EntryReason, M1RunRequest
from rsi.m1.stagnation import StagnationTracker
from rsi.m1.subgraph_scorer import SubgraphTensionScorer
from rsi.m1.t3_awakener import SparseT3Awakener
from rsi.types import CallerContext, ModuleRole, ResearchParadigm

M1_STREAM = "M1_FRAMING"


class CharterNotLockedError(RuntimeError):
    """Raised when M1 is invoked before M0 HAG APPROVE has frozen T0 ResearchProgramCharter."""


def _derive_allowed_channels(
    charter: ResearchProgramCharter,
    infeasible_channels: List[str],
) -> List[str]:
    """Derive authorized M3-M4 empirical channels from locked T0 Charter minus infeasible ones."""
    infeasible = {c.strip() for c in infeasible_channels if c.strip()}
    candidates: List[str] = []

    if charter.attached_dataset_ids:
        candidates.append("OFFLINE_DATA_QUERY")

    for opd in charter.operational_definitions:
        raw = opd.empirical_channel.upper()
        if "OFFLINE" in raw or "自有" in opd.empirical_channel or "离线" in opd.empirical_channel:
            candidates.append("OFFLINE_DATA_QUERY")
        elif "DCE" in raw or "SURVEY" in raw or "问卷" in opd.empirical_channel:
            candidates.append("SURVEY_DCE_DISPATCH")
        elif "CODE" in raw or "SIM" in raw or "仿真" in opd.empirical_channel:
            candidates.append("CODE_SIM_SANDBOX")
        elif raw and raw != "待人类选择":
            candidates.append(opd.empirical_channel)

    # Paradigm-appropriate fallback channels if not explicitly excluded
    if charter.research_paradigm == ResearchParadigm.EXPERIMENTAL_CAUSAL:
        candidates.append("CODE_SIM_SANDBOX")
    elif charter.research_paradigm in (
        ResearchParadigm.OBSERVATIONAL_ATTRIBUTION,
        ResearchParadigm.HYBRID_EMPIRICAL,
    ):
        candidates.extend(["OFFLINE_DATA_QUERY", "SURVEY_DCE_DISPATCH"])
    elif charter.research_paradigm == ResearchParadigm.QUASI_EXPERIMENTAL:
        candidates.append("OFFLINE_DATA_QUERY")

    deduped: List[str] = []
    for ch in candidates:
        if ch not in deduped and ch not in infeasible:
            deduped.append(ch)
    return deduped


class M1ProblemFramingPipeline:
    """Orchestrates Module 1 (Problem Framing & Local Subgraph Activation) strictly under ModuleRole.M1."""

    def __init__(
        self,
        kb: KnowledgeBase,
        llm: LLMGateway,
        evolve_registry: EvolveBlockRegistry,
        anomaly_alert_threshold: int = 3,
    ) -> None:
        self.kb = kb
        self.llm = llm
        self.evolve_registry = evolve_registry
        self.anomaly_alert_threshold = anomaly_alert_threshold
        seed_m1_evolve_blocks(self.evolve_registry)

        self.tracker = StagnationTracker(self.kb.db_path)
        self.scorer = SubgraphTensionScorer()
        self.awakener = SparseT3Awakener()
        self.framer = ProblemFramer(llm=llm, evolve_registry=evolve_registry)

    @classmethod
    def from_settings(
        cls,
        settings: RSISettings,
        project_id: str,
        llm: Optional[LLMGateway] = None,
    ) -> "M1ProblemFramingPipeline":
        proj_dir = settings.project_dir(project_id)
        kb = KnowledgeBase(
            project_id=project_id,
            project_dir=proj_dir,
            ess_max_single=settings.ess_max_single,
            ess_max_total=settings.ess_max_total,
        )
        evolve_db = settings.data_dir / "meta_evolution.sqlite3"
        return cls(
            kb=kb,
            llm=llm or LLMGateway.from_settings(settings),
            evolve_registry=EvolveBlockRegistry(evolve_db),
        )

    def _require_locked_charter(self, ctx: CallerContext) -> ResearchProgramCharter:
        charter = self.kb.t0.get_charter(ctx)
        if charter is None or not self.kb.t0.is_locked():
            raise CharterNotLockedError(
                f"项目 {self.kb.project_id} 的 T0 ResearchProgramCharter 尚未锁定。"
                "请先在 M0-4 人机校准门控 (HAG) 执行 APPROVE 冻结 KB_v0 后再启动 M1。"
            )
        return charter

    def preview_candidates(
        self,
        entry_reason: M1EntryReason = M1EntryReason.NORMAL_ADVANCE,
    ) -> List[CandidateSubgraph]:
        """Deterministic read-only preview of ranked candidate subgraphs (zero LLM cost)."""
        m1_ctx = CallerContext(role=ModuleRole.M1)
        self._require_locked_charter(m1_ctx)
        return self.scorer.rank_candidates(
            ctx=m1_ctx,
            kb=self.kb,
            tracker=self.tracker,
            entry_reason=entry_reason,
        )

    async def run(self, req: Optional[M1RunRequest] = None) -> InquiryObjective:
        """Execute one full M1 framing cycle and record immutable InquiryObjective."""
        run_req = req or M1RunRequest()
        m1_ctx = CallerContext(role=ModuleRole.M1)

        # 1. Hard Precondition: T0 Charter MUST be locked
        charter = self._require_locked_charter(m1_ctx)

        # 2. Deterministic candidate extraction & cognitive tension ranking
        candidates = self.scorer.rank_candidates(
            ctx=m1_ctx,
            kb=self.kb,
            tracker=self.tracker,
            entry_reason=run_req.entry_reason,
        )
        if not candidates:
            raise RuntimeError("T1 知识图中无可用候选节点或子图，无法执行 M1 问题界定。")

        selected = candidates[0]
        if run_req.force_subgraph_id:
            for c in candidates:
                if c.subgraph_id == run_req.force_subgraph_id:
                    selected = c
                    break

        # 3. Track consecutive paradigm anomalies -> trigger T0 review alert at threshold
        t0_review_alert = False
        t0_review_reason: Optional[str] = None
        if run_req.entry_reason == M1EntryReason.ANOMALY_REENTRY:
            prog = self.tracker.record_anomaly_event(selected.subgraph_id)
            if prog.consecutive_anomalies >= self.anomaly_alert_threshold:
                t0_review_alert = True
                t0_review_reason = (
                    f"子图 {selected.subgraph_id} 已连续 {prog.consecutive_anomalies} 轮触发范式异常 "
                    f"(>= 阈值 {self.anomaly_alert_threshold})，疑似 T0 硬核假设或研究边界存在结构性缺陷，"
                    "建议暂停自动内环并触发人工 / 外环复核 T0。"
                )

        # 4. On-demand sparse T3 awakening (strictly 3-5 items via ModuleRole.M1 READ_RESTRICTED)
        t1_state = self.kb.t1.replay(m1_ctx)
        active_nodes = {n.node_id: n for n in t1_state.active_nodes()}
        awakening = self.awakener.awaken_if_needed(
            ctx=m1_ctx,
            kb=self.kb,
            candidate=selected,
            active_nodes=active_nodes,
            entry_reason=run_req.entry_reason,
            requested_top_k=run_req.t3_top_k,
        )

        # 5. Neuro-symbolic P-LLM framing + deterministic anti-hallucination validation
        allowed_channels = _derive_allowed_channels(charter, run_req.infeasible_channels)
        round_idx = self.tracker.next_round_index()
        objective = await self.framer.frame(
            ctx=m1_ctx,
            project_id=self.kb.project_id,
            round_index=round_idx,
            entry_reason=run_req.entry_reason,
            charter=charter,
            t1_state=t1_state,
            selected=selected,
            all_candidates=candidates,
            t3_awakening=awakening,
            allowed_channels=allowed_channels,
            infeasible_channels=run_req.infeasible_channels,
            t0_review_alert=t0_review_alert,
            t0_review_reason=t0_review_reason,
            notes=run_req.notes,
        )

        # 6. Compute canonical hash & persist to M1 store + immutable event ledger
        hash_material = objective.model_dump(mode="json", exclude={"objective_hash", "created_at"})
        obj_hash = canonical_hash(hash_material)
        finalized = objective.model_copy(update={"objective_hash": obj_hash})

        self.tracker.save_objective(finalized)
        self.kb.ledger.append(
            stream=M1_STREAM,
            actor_role=ModuleRole.M1.value,
            event_type="FRAME_INQUIRY_OBJECTIVE",
            payload={
                "objective_id": finalized.objective_id,
                "round_index": finalized.round_index,
                "entry_reason": finalized.entry_reason.value,
                "selected_subgraph_id": finalized.selected_subgraph_id,
                "priority_score": finalized.tension_breakdown.priority_score,
                "t3_awakened_count": len(finalized.t3_evidence_briefs),
                "t0_review_alert": finalized.t0_review_alert,
                "objective_hash": finalized.objective_hash,
            },
        )
        return finalized
