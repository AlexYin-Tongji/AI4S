"""Inner-Loop Epistemology Orchestrator (M1 -> M2 -> M3 -> M4 -> M5 state machine)."""

from __future__ import annotations

from typing import Dict, List, Optional

from pydantic import BaseModel, Field

from rsi.config import RSISettings
from rsi.evolve.registry import EvolveBlockRegistry
from rsi.kb.manager import KnowledgeBase
from rsi.llm.gateway import LLMGateway
from rsi.m1 import InquiryObjective, M1EntryReason, M1ProblemFramingPipeline, M1RunRequest
from rsi.m2 import M2HypothesisPipeline, M2RunRequest, PreregisteredHypothesisPackage
from rsi.m3 import M3DesignSelectionPipeline, M3RunRequest, SignedEmpiricalProtocol
from rsi.m4 import M4IsolatedExecutionPipeline, M4RunRequest, SignedEmpiricalTelemetry
from rsi.m5 import M5AuditOutcome, M5AuditRefinementPipeline, M5RunRequest, NextRouteAction
from rsi.types import VerdictCode


class InnerLoopIterationRecord(BaseModel):
    iteration: int
    objective_id: str
    hypothesis_set_id: str
    protocol_id: str
    telemetry_id: str
    audit_id: str
    verdict: VerdictCode
    next_route: NextRouteAction
    budget_after: float
    cost_spent: float
    realized_kl_bits: float


class InnerLoopConfig(BaseModel):
    initial_budget: float = Field(default=60.0, gt=0.0)
    max_iterations: int = Field(default=4, ge=1, le=20)
    min_next_cost: float = Field(default=10.0, gt=0.0)
    target_ri_width: float = Field(default=0.12, gt=0.0, lt=1.0)
    inject_paradigm_anomaly_on_iter: Optional[int] = None


class InnerLoopRunSummary(BaseModel):
    project_id: str
    final_verdict: VerdictCode
    final_route: NextRouteAction
    total_iterations: int
    budget_remaining: float
    t0_review_alert: bool = False
    iterations: List[InnerLoopIterationRecord] = Field(default_factory=list)
    latest_objective: Optional[InquiryObjective] = None
    latest_preregistration: Optional[PreregisteredHypothesisPackage] = None
    latest_protocol: Optional[SignedEmpiricalProtocol] = None
    latest_telemetry: Optional[SignedEmpiricalTelemetry] = None
    latest_audit: Optional[M5AuditOutcome] = None


class InnerLoopOrchestrator:
    """Runs the closed M1 -> M2 -> M3 -> M4 -> M5 scientific discovery loop with five-state routing."""

    def __init__(
        self,
        kb: KnowledgeBase,
        llm: LLMGateway,
        evolve_registry: EvolveBlockRegistry,
    ) -> None:
        self.kb = kb
        self.m1 = M1ProblemFramingPipeline(kb=kb, llm=llm, evolve_registry=evolve_registry)
        self.m2 = M2HypothesisPipeline(kb=kb, llm=llm, evolve_registry=evolve_registry)
        self.m3 = M3DesignSelectionPipeline(kb=kb, llm=llm, evolve_registry=evolve_registry)
        self.m4 = M4IsolatedExecutionPipeline(kb=kb)
        self.m5 = M5AuditRefinementPipeline(kb=kb, llm=llm)

    @classmethod
    def from_settings(
        cls,
        settings: RSISettings,
        project_id: str,
        llm: Optional[LLMGateway] = None,
    ) -> "InnerLoopOrchestrator":
        kb = KnowledgeBase(project_id=project_id, project_dir=settings.project_dir(project_id))
        evolve_db = settings.data_dir / "meta_evolution.sqlite3"
        return cls(
            kb=kb,
            llm=llm or LLMGateway.from_settings(settings),
            evolve_registry=EvolveBlockRegistry(evolve_db),
        )

    async def run(self, config: Optional[InnerLoopConfig] = None) -> InnerLoopRunSummary:
        cfg = config or InnerLoopConfig()
        budget = cfg.initial_budget
        iterations: List[InnerLoopIterationRecord] = []

        current_obj: Optional[InquiryObjective] = None
        current_pkg: Optional[PreregisteredHypothesisPackage] = None
        current_proto: Optional[SignedEmpiricalProtocol] = None
        current_tel: Optional[SignedEmpiricalTelemetry] = None
        current_audit: Optional[M5AuditOutcome] = None

        next_stage = "M1"
        m1_entry = M1EntryReason.NORMAL_ADVANCE
        infeasible_channels: List[str] = []
        current_posteriors: Optional[Dict[str, float]] = None

        for idx in range(1, cfg.max_iterations + 1):
            if next_stage == "M1":
                current_obj = await self.m1.run(
                    M1RunRequest(entry_reason=m1_entry, infeasible_channels=infeasible_channels)
                )
                if current_obj.t0_review_alert or current_obj.human_data_request is not None:
                    return InnerLoopRunSummary(
                        project_id=self.kb.project_id,
                        final_verdict=VerdictCode.PARADIGM_ANOMALY
                        if current_obj.t0_review_alert
                        else VerdictCode.BUDGET_EXHAUSTED_PARTIAL,
                        final_route=NextRouteAction.REENTER_M1_ANOMALY
                        if current_obj.t0_review_alert
                        else NextRouteAction.DELIVER_BUDGET_EXHAUSTED,
                        total_iterations=len(iterations),
                        budget_remaining=round(budget, 2),
                        t0_review_alert=current_obj.t0_review_alert,
                        iterations=iterations,
                        latest_objective=current_obj,
                        latest_preregistration=current_pkg,
                        latest_protocol=current_proto,
                        latest_telemetry=current_tel,
                        latest_audit=current_audit,
                    )
                next_stage = "M2"

            if next_stage == "M2":
                assert current_obj is not None
                current_pkg = await self.m2.run(
                    M2RunRequest(objective_id=current_obj.objective_id)
                )
                current_posteriors = None
                next_stage = "M3"

            assert current_obj is not None and current_pkg is not None
            current_proto = await self.m3.run(
                M3RunRequest(
                    hypothesis_set_id=current_pkg.hypothesis_set.hypothesis_set_id,
                    budget_remaining=max(budget, 0.01),
                    prior_weights_override=current_posteriors,
                )
            )

            inject_anom = cfg.inject_paradigm_anomaly_on_iter == idx
            current_tel = self.m4.run(
                M4RunRequest(
                    protocol_id=current_proto.protocol_id,
                    seeds=[42 + idx, 43 + idx, 44 + idx],
                    inject_paradigm_anomaly=inject_anom,
                )
            )
            budget = max(0.0, budget - current_tel.cost_spent)

            current_audit = await self.m5.run(
                M5RunRequest(
                    telemetry_id=current_tel.telemetry_id,
                    budget_remaining=budget,
                    min_next_cost=cfg.min_next_cost,
                    target_ri_width=cfg.target_ri_width,
                    prior_weights_override=current_posteriors,
                )
            )

            iterations.append(
                InnerLoopIterationRecord(
                    iteration=idx,
                    objective_id=current_obj.objective_id,
                    hypothesis_set_id=current_pkg.hypothesis_set.hypothesis_set_id,
                    protocol_id=current_proto.protocol_id,
                    telemetry_id=current_tel.telemetry_id,
                    audit_id=current_audit.audit_id,
                    verdict=current_audit.verdict,
                    next_route=current_audit.next_route,
                    budget_after=round(budget, 2),
                    cost_spent=current_tel.cost_spent,
                    realized_kl_bits=current_audit.realized_kl_bits,
                )
            )

            # Route according to Five-State Verdict Machine
            if current_audit.next_route in (
                NextRouteAction.DELIVER_CONVERGED_SUPPORT,
                NextRouteAction.DELIVER_FALSIFIED_OR_REFRAME,
                NextRouteAction.DELIVER_BUDGET_EXHAUSTED,
            ):
                break
            elif current_audit.next_route == NextRouteAction.CONTINUE_TO_M3:
                current_posteriors = current_audit.posterior_probs
                next_stage = "M3"
            elif current_audit.next_route == NextRouteAction.REENTER_M1_ANOMALY:
                m1_entry = M1EntryReason.ANOMALY_REENTRY
                next_stage = "M1"
            elif current_audit.next_route == NextRouteAction.FALLBACK_M3_INFEASIBLE:
                next_stage = "M3"
            elif current_audit.next_route == NextRouteAction.FALLBACK_M1_CHANNEL:
                infeasible_channels.append(current_proto.selected_design.channel)
                m1_entry = M1EntryReason.CHANNEL_FALLBACK
                next_stage = "M1"

        assert current_audit is not None
        return InnerLoopRunSummary(
            project_id=self.kb.project_id,
            final_verdict=current_audit.verdict,
            final_route=current_audit.next_route,
            total_iterations=len(iterations),
            budget_remaining=round(budget, 2),
            t0_review_alert=bool(current_obj and current_obj.t0_review_alert),
            iterations=iterations,
            latest_objective=current_obj,
            latest_preregistration=current_pkg,
            latest_protocol=current_proto,
            latest_telemetry=current_tel,
            latest_audit=current_audit,
        )
