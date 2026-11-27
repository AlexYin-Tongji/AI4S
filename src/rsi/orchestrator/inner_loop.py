"""Inner-Loop Epistemology Orchestrator (M1 -> M2 -> M3 -> M4 -> M5 state machine)."""

from __future__ import annotations

import json
from decimal import Decimal
from typing import Any, Callable, Dict, List, Optional

from pydantic import BaseModel, Field

from rsi.anchor.ledger import canonical_hash
from rsi.config import RSISettings
from rsi.evolve.registry import EvolveBlockRegistry
from rsi.evolve.trace_store import MetaTraceStore
from rsi.kb.manager import KnowledgeBase
from rsi.llm.gateway import LLMGateway
from rsi.limits import MAX_INNER_ITERATIONS, MIN_AGENT_ROUNDS, MIN_INNER_ITERATIONS
from rsi.m1 import InquiryObjective, M1EntryReason, M1ProblemFramingPipeline, M1RunRequest
from rsi.m1.pipeline import M1_STREAM, _derive_allowed_channels
from rsi.m2 import M2HypothesisPipeline, M2RunRequest, PreregisteredHypothesisPackage
from rsi.m2.schemas import AdversarialCritiqueReport, DedupReport
from rsi.m3 import M3DesignSelectionPipeline, M3RunRequest, NoFeasibleDesignError, SignedEmpiricalProtocol
from rsi.m4 import M4IsolatedExecutionPipeline, M4RunRequest, SignedEmpiricalTelemetry
from rsi.m5 import M5AuditOutcome, M5AuditRefinementPipeline, M5RunRequest, NextRouteAction
from rsi.m3.schemas import RejectedExperimentDesigns
from rsi.m5.pipeline import IN_SILICO_SCORED_MODES, OBSERVED_SOURCES
from rsi.types import CallerContext, ModuleRole, VerdictCode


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
    initial_budget: float = Field(default=60.0, gt=0.0, allow_inf_nan=False)
    max_iterations: int = Field(default=MIN_INNER_ITERATIONS, ge=MIN_INNER_ITERATIONS, le=MAX_INNER_ITERATIONS)
    min_next_cost: float = Field(default=0.0, ge=0.0, allow_inf_nan=False)
    target_ri_width: float = Field(default=0.12, gt=0.0, lt=1.0)
    resume_objective_id: Optional[str] = None
    resume_hypothesis_set_id: Optional[str] = None
    initial_m1_entry: M1EntryReason = M1EntryReason.NORMAL_ADVANCE
    initial_infeasible_channels: List[str] = Field(default_factory=list)


class InnerLoopRunSummary(BaseModel):
    project_id: str
    final_verdict: VerdictCode
    final_route: NextRouteAction
    total_iterations: int
    budget_remaining: float
    stop_reason: str = ""
    design_attempts: int = 0
    data_acquisitions: List[Dict[str, Any]] = Field(default_factory=list)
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
        trace_store: Optional[MetaTraceStore] = None,
    ) -> None:
        self.kb = kb
        self.llm = llm
        self.m1 = M1ProblemFramingPipeline(kb=kb, llm=llm, evolve_registry=evolve_registry)
        self.m2 = M2HypothesisPipeline(kb=kb, llm=llm, evolve_registry=evolve_registry)
        self.m3 = M3DesignSelectionPipeline(kb=kb, llm=llm, evolve_registry=evolve_registry)
        self.m4 = M4IsolatedExecutionPipeline(kb=kb)
        self.m5 = M5AuditRefinementPipeline(kb=kb, llm=llm, trace_store=trace_store)

    @staticmethod
    def _design_feedback(protocol: SignedEmpiricalProtocol, tel: SignedEmpiricalTelemetry, audit: M5AuditOutcome) -> str:
        design = protocol.selected_design
        spec = design.execution_spec
        experiment = spec.get("python_experiment") or spec.get("computational_experiment") or {}
        treatment = {key: experiment[key] for key in (
            "scientific_question", "conditions", "baseline_condition", "hypothesis_links",
            "metric", "data_columns", "steps", "cells"
        ) if key in experiment}
        metrics = {key: tel.metrics[key] for key in (
            "data_source", "measurements", "metric_definition", "interpretation", "per_hypothesis_predictions",
            "max_pairwise_js_bits", "model_scoring", "experiment_directory"
        ) if key in tel.metrics}
        return json.dumps({
            "protocol": protocol.protocol_id, "design": design.title, "design_matrix": design.design_matrix[:12],
            "experiment": json.dumps(treatment, ensure_ascii=False)[:2400],
            "dataset": tel.dataset_id, "telemetry": tel.telemetry_id,
            "measurements": json.dumps(metrics, ensure_ascii=False)[:2600],
            "n_holdout": tel.n_holdout, "observed_log_scores": tel.per_hypothesis_log_likelihoods,
            "status": tel.status, "execution_issue": tel.infeasible_reason,
            "verified_explanation": audit.explanation_markdown[:900],
            "claim_issues": [v.reason for v in audit.blind_audit.verdicts if v.status != "SUPPORTED"][:4],
            "observed_posterior": audit.posterior_probs if audit.blind_audit.all_passed else {},
            "instruction": "请针对尚未区分的候选设计新的干预条件、计算机制或独立观测；说明其可区分的预测。",
        }, ensure_ascii=False)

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
            trace_store=MetaTraceStore(evolve_db, kb.project_dir),
        )

    async def run(self, config: Optional[InnerLoopConfig] = None, *,
                  on_progress: Optional[Callable[[str, int, Optional[BaseModel]], None]] = None,
                  on_detail: Optional[Callable[[str, int, str], None]] = None,
                  ) -> InnerLoopRunSummary:
        cfg = config or InnerLoopConfig()
        budget = cfg.initial_budget
        iterations: List[InnerLoopIterationRecord] = []
        acquired: List[Dict[str, Any]] = []
        searched_subgraphs: set[str] = set()
        recovered_subgraphs: set[str] = set()
        design_attempts = 0
        current_obj: Optional[InquiryObjective] = None
        current_pkg: Optional[PreregisteredHypothesisPackage] = None
        current_proto: Optional[SignedEmpiricalProtocol] = None
        current_tel: Optional[SignedEmpiricalTelemetry] = None
        current_audit: Optional[M5AuditOutcome] = None
        next_stage = "M1"
        m1_entry = cfg.initial_m1_entry
        infeasible_channels = list(cfg.initial_infeasible_channels)
        observed_posterior: Optional[Dict[str, float]] = None
        discoveries: list[str] = []

        def progress(stage: str, iteration: int, artifact: Optional[BaseModel] = None) -> None:
            if on_progress:
                on_progress(stage, iteration, artifact)

        def finish(verdict: VerdictCode, route: NextRouteAction, reason: str) -> InnerLoopRunSummary:
            return InnerLoopRunSummary(
                project_id=self.kb.project_id, final_verdict=verdict, final_route=route, stop_reason=reason,
                total_iterations=len(iterations), budget_remaining=budget, design_attempts=design_attempts,
                data_acquisitions=acquired, t0_review_alert=bool(current_obj and current_obj.t0_review_alert),
                iterations=iterations, latest_objective=current_obj, latest_preregistration=current_pkg,
                latest_protocol=current_proto, latest_telemetry=current_tel, latest_audit=current_audit,
            )

        def budget_stop() -> InnerLoopRunSummary:
            reason = (f"剩余实验预算 {budget:g} 个工作量单位，低于所设启动门槛 {cfg.min_next_cost:g}。"
                      if budget > 0 else "实验预算已用完，签名遥测记录了各轮实际支出。")
            return finish(VerdictCode.BUDGET_EXHAUSTED_PARTIAL, NextRouteAction.DELIVER_BUDGET_EXHAUSTED,
                          reason)

        async def acquire(obj: InquiryObjective, idx: int, requirements: str):
            if obj.selected_subgraph_id in searched_subgraphs:
                return None
            from rsi.m0.public_data import PublicDataAcquirer

            searched_subgraphs.add(obj.selected_subgraph_id)
            existing = self.kb.vault.list_entries(CallerContext(role=ModuleRole.ANCHOR))
            progress("DATA", idx)
            receipt = await PublicDataAcquirer(self.kb, self.llm).acquire(
                obj, seen_dataset_ids=[entry.dataset_id for entry in existing], requirements=requirements
            )
            acquired.append(receipt.model_dump(mode="json"))
            progress("DATA", idx, receipt)
            return receipt

        integrity = self.kb.ledger.verify_chain_integrity()
        if not integrity.ok:
            raise PermissionError(f"研究账本完整性校验失败，事件序号 {integrity.broken_seq}。")
        if cfg.resume_hypothesis_set_id:
            hset, current_obj = self.m3._resolve_hset_and_objective(
                CallerContext(role=ModuleRole.M3), cfg.resume_hypothesis_set_id)
            if cfg.resume_objective_id and current_obj.objective_id != cfg.resume_objective_id:
                raise ValueError("候选集与指定研究问题不匹配。")
            current_pkg = PreregisteredHypothesisPackage(
                project_id=self.kb.project_id, parent_objective_id=current_obj.objective_id,
                parent_objective_hash=current_obj.objective_hash, hypothesis_set=hset,
                sandbox_results=[], dedup_report=DedupReport.model_validate(hset.dedup_summary),
                critique_report=AdversarialCritiqueReport.model_validate(hset.critique_summary),
                model_files={h.hid: h.model_program_ref for h in hset.competing_hypotheses},
            )
            progress("M1", 1, current_obj)
            progress("M2", 1, current_pkg)
            protocols = {p.protocol_id: p for p in self.m3.protocol_store.list_protocols()
                         if p.hypothesis_set_id == hset.hypothesis_set_id}
            for tel in self.m4.telemetry_store.list_telemetry():
                if tel.hypothesis_set_id != hset.hypothesis_set_id:
                    continue
                self.m5.verify_telemetry_signature(tel)
                protocol = protocols.get(tel.protocol_id)
                if (not protocol or canonical_hash(protocol.model_dump(mode="json", exclude={"protocol_hash", "created_at"}))
                        != tel.protocol_hash or protocol.preregistration_hash != hset.preregistration_hash):
                    raise PermissionError("历史实验设计与签名遥测不一致，无法继续该预注册。")
                audit = self.m5.cached_audit(tel)
                if audit is None:
                    if budget <= 0 or budget < cfg.min_next_cost:
                        return budget_stop()
                    # Execution was committed before a previous run was interrupted. Audit the saved result once.
                    progress("M5", 1)
                    audit = await self.m5.run(M5RunRequest(
                        telemetry_id=tel.telemetry_id, budget_remaining=budget, min_next_cost=cfg.min_next_cost,
                        target_ri_width=cfg.target_ri_width, iterations_remaining=cfg.max_iterations))
                    progress("M5", 1, audit)
                    if audit.next_route in (NextRouteAction.DELIVER_CONVERGED_SUPPORT,
                                            NextRouteAction.DELIVER_FALSIFIED_OR_REFRAME):
                        current_proto, current_tel, current_audit = protocol, tel, audit
                        return finish(audit.verdict, audit.next_route, audit.explanation_markdown)
                discoveries.append(self._design_feedback(protocol, tel, audit))
                current_proto, current_tel, current_audit = protocol, tel, audit
                if (
                    (tel.metrics.get("data_source") in OBSERVED_SOURCES
                     or tel.metrics.get("model_scoring") in IN_SILICO_SCORED_MODES)
                    and audit.blind_audit.all_passed and audit.posterior_probs
                ):
                    observed_posterior = audit.posterior_probs
            next_stage = "M3"
        elif cfg.resume_objective_id:
            current_obj = self.m2._resolve_objective(cfg.resume_objective_id)
            digest = canonical_hash(current_obj.model_dump(mode="json", exclude={"objective_hash", "created_at"}))
            if digest != current_obj.objective_hash or not any(
                e.payload.get("objective_id") == current_obj.objective_id and e.payload.get("objective_hash") == digest
                for e in self.kb.ledger.list_events(stream=M1_STREAM)
            ):
                raise PermissionError("已有研究问题与 M1 账本不一致，无法恢复。")
            progress("M1", 1, current_obj)
            next_stage = "M2"

        for idx in range(1, cfg.max_iterations + 1):
            if budget <= 0 or budget < cfg.min_next_cost:
                return budget_stop()
            learning = "\n".join(discoveries[-5:])
            if next_stage == "M1":
                progress("M1", idx)
                current_obj = await self.m1.run(M1RunRequest(
                    entry_reason=m1_entry, infeasible_channels=infeasible_channels, notes=learning))
                progress("M1", idx, current_obj)
                next_stage = "M2"
            assert current_obj is not None
            if current_obj.t0_review_alert:
                return finish(VerdictCode.PARADIGM_ANOMALY, NextRouteAction.REQUEST_HUMAN_REVIEW,
                              current_obj.t0_review_reason or "M1 请求复核研究公理和问题边界。")
            if current_obj.human_data_request:
                request = current_obj.human_data_request
                charter = self.kb.t0.get_charter(CallerContext(role=ModuleRole.M1))
                authorized = _derive_allowed_channels(charter, []) if charter else []
                reason = f"{request.reason} {request.requested_data_description}"
                available = set(authorized) - set(request.exhausted_channels)
                if "OFFLINE_DATA_QUERY" in authorized:
                    receipt = await acquire(current_obj, idx, reason)
                    if receipt:
                        reason += f" {receipt.message}"
                        if receipt.status == "ACQUIRED":
                            available.add("OFFLINE_DATA_QUERY")
                            reason += f" 新数据标识 {receipt.dataset_id}。"
                else:
                    reason += " 章程未授权通过公开观测数据替代本研究通道。"
                if "CODE_SIM_SANDBOX" in authorized:
                    available.add("CODE_SIM_SANDBOX")
                if not available or current_obj.selected_subgraph_id in recovered_subgraphs:
                    return finish(VerdictCode.INCONCLUSIVE_CONTINUE, NextRouteAction.REQUEST_NEW_OBSERVATIONS, reason)
                recovered_subgraphs.add(current_obj.selected_subgraph_id)
                infeasible_channels = [ch for ch in request.exhausted_channels if ch not in available]
                discoveries.append(reason)
                learning = "\n".join(discoveries[-5:])
                progress("M1", idx)
                current_obj = await self.m1.run(M1RunRequest(
                    entry_reason=M1EntryReason.CHANNEL_FALLBACK, infeasible_channels=infeasible_channels,
                    notes=learning))
                progress("M1", idx, current_obj)
                if current_obj.t0_review_alert:
                    return finish(VerdictCode.PARADIGM_ANOMALY, NextRouteAction.REQUEST_HUMAN_REVIEW,
                                  current_obj.t0_review_reason or "重新设计需要复核研究公理。")
                if current_obj.human_data_request:
                    return finish(VerdictCode.INCONCLUSIVE_CONTINUE, NextRouteAction.REQUEST_NEW_OBSERVATIONS,
                                  f"{reason} {current_obj.human_data_request.reason}")
                next_stage = "M2"
            if next_stage == "M2":
                progress("M2", idx)
                m2_req = M2RunRequest(objective_id=current_obj.objective_id, notes=learning)
                if on_detail:
                    current_pkg = await self.m2.run(m2_req, on_step=lambda detail: on_detail("M2", idx, detail))
                else:
                    current_pkg = await self.m2.run(m2_req)
                progress("M2", idx, current_pkg)
                observed_posterior = None
                next_stage = "M3"

            assert current_pkg is not None
            hset_id = current_pkg.hypothesis_set.hypothesis_set_id
            repairs: list[str] = []
            attempt = 0
            while True:
                progress("M3", idx)
                design_attempts += 1
                try:
                    current_proto = await self.m3.run(M3RunRequest(
                        hypothesis_set_id=hset_id, budget_remaining=budget, prior_weights_override=observed_posterior,
                        notes="\n".join([learning, *repairs[-3:]]).strip()))
                    break
                except NoFeasibleDesignError as exc:
                    rejected = exc.designs or RejectedExperimentDesigns(
                        hypothesis_set_id=hset_id, all_scored_candidates=[], reason=str(exc))
                    progress("M3", idx, rejected)
                    reasons = [item.safety_reason for item in rejected.all_scored_candidates if not item.safe]
                    detail = "；".join(dict.fromkeys([str(exc), *reasons]))[:1400]
                    repairs.append(f"前次设计未执行：{detail}。请调整数据、条件或可执行方法后重新设计。")
                    needs_data = (exc.reason_kind == "missing_data" and any(
                        ch in current_obj.allowed_empirical_channels for ch in ("OFFLINE_DATA_QUERY", "CODE_SIM_SANDBOX")
                    )) or (exc.reason_kind == "duplicate" and "OFFLINE_DATA_QUERY" in current_obj.allowed_empirical_channels)
                    if needs_data:
                        receipt = await acquire(current_obj, idx, detail)
                        if receipt is not None:
                            repairs.append(receipt.message)
                            if receipt.status == "ACQUIRED":
                                repairs.append(f"已挂载独立数据 {receipt.dataset_id}，请检查其变量和记录单位。")
                                continue
                        if exc.reason_kind == "missing_data":
                            reason = receipt.message if receipt else detail
                            if "CODE_SIM_SANDBOX" not in current_obj.allowed_empirical_channels:
                                return finish(VerdictCode.INCONCLUSIVE_CONTINUE,
                                              NextRouteAction.REQUEST_NEW_OBSERVATIONS, reason)
                            repairs.append(f"{reason} 请检查能否用章程允许的自包含计算实验辨别候选。")
                    elif exc.reason_kind == "missing_data":
                        return finish(VerdictCode.INCONCLUSIVE_CONTINUE, NextRouteAction.REQUEST_NEW_OBSERVATIONS,
                                      f"{detail} 章程未授权用公开观测替代指定的数据收集通道。")
                    if attempt >= MIN_AGENT_ROUNDS:
                        if exc.reason_kind == "budget":
                            return finish(VerdictCode.BUDGET_EXHAUSTED_PARTIAL,
                                          NextRouteAction.DELIVER_BUDGET_EXHAUSTED,
                                          f"预算 {budget:g} 个工作量单位，修订后的实验仍无法在预算内执行。{detail}")
                        if (exc.reason_kind == "duplicate" and
                                "CODE_SIM_SANDBOX" not in current_obj.allowed_empirical_channels):
                            return finish(VerdictCode.INCONCLUSIVE_CONTINUE, NextRouteAction.REQUEST_NEW_OBSERVATIONS,
                                          f"当前候选已用现有观测数据评估，需要独立样本。{detail}")
                        return finish(VerdictCode.INCONCLUSIVE_CONTINUE, NextRouteAction.DELIVER_DESIGN_EXHAUSTED,
                                      f"经过 {attempt} 次修订，仍没有可执行的新设计。{detail}")
                    attempt += 1

            assert current_proto is not None
            progress("M3", idx, current_proto)
            progress("M4", idx)
            is_comp_sim = bool(
                {"computational_experiment", "python_experiment"} & current_proto.selected_design.execution_spec.keys()
            )
            run_seeds = (
                [42 + idx * 5 + s for s in range(5)]
                if is_comp_sim
                else [42 + idx, 43 + idx, 44 + idx]
            )
            current_tel = self.m4.run(M4RunRequest(protocol_id=current_proto.protocol_id, seeds=run_seeds))
            progress("M4", idx, current_tel)
            if not 0 <= current_tel.cost_spent <= budget:
                raise ValueError("签名遥测中的实验支出超出可用预算。")
            budget = float(Decimal(str(budget)) - Decimal(str(current_tel.cost_spent)))
            progress("M5", idx)
            current_audit = await self.m5.run(M5RunRequest(
                telemetry_id=current_tel.telemetry_id, budget_remaining=budget, min_next_cost=cfg.min_next_cost,
                target_ri_width=cfg.target_ri_width, iterations_remaining=cfg.max_iterations - idx))
            progress("M5", idx, current_audit)
            route = current_audit.next_route
            verdict = current_audit.verdict
            iterations.append(InnerLoopIterationRecord(
                iteration=idx, objective_id=current_obj.objective_id, hypothesis_set_id=hset_id,
                protocol_id=current_proto.protocol_id, telemetry_id=current_tel.telemetry_id,
                audit_id=current_audit.audit_id, verdict=verdict, next_route=route, budget_after=budget,
                cost_spent=current_tel.cost_spent, realized_kl_bits=current_audit.realized_kl_bits))

            if route in (NextRouteAction.DELIVER_CONVERGED_SUPPORT, NextRouteAction.DELIVER_FALSIFIED_OR_REFRAME):
                return finish(verdict, route, current_audit.explanation_markdown)
            if budget <= 0 or budget < cfg.min_next_cost:
                return budget_stop()
            if idx == cfg.max_iterations:
                return finish(VerdictCode.BUDGET_EXHAUSTED_PARTIAL, NextRouteAction.DELIVER_ITERATION_LIMIT,
                              f"已完成配置的 {idx} 轮实验与审计，剩余预算 {budget:g} 个工作量单位。")
            if route == NextRouteAction.REQUEST_HUMAN_REVIEW:
                return finish(verdict, route, current_audit.explanation_markdown)

            design = current_proto.selected_design
            discoveries.append(self._design_feedback(current_proto, current_tel, current_audit))
            if current_audit.posterior_probs and current_audit.blind_audit.all_passed:
                observed_posterior = current_audit.posterior_probs
            next_stage = "M3"
            if route == NextRouteAction.REENTER_M1_ANOMALY:
                m1_entry = M1EntryReason.ANOMALY_REENTRY
                next_stage = "M1"
            elif route == NextRouteAction.FALLBACK_M1_CHANNEL:
                infeasible_channels.append(design.channel)
                m1_entry = M1EntryReason.CHANNEL_FALLBACK
                next_stage = "M1"
            elif route == NextRouteAction.REQUEST_NEW_OBSERVATIONS and "OFFLINE_DATA_QUERY" in current_obj.allowed_empirical_channels:
                receipt = await acquire(current_obj, idx, current_audit.explanation_markdown)
                if receipt is not None:
                    discoveries.append(receipt.message)
        raise RuntimeError("研究循环未产生终止记录。")
