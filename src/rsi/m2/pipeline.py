"""End-to-end M2 Pipeline: Gate -> Generate -> Sandbox -> Dedup -> Adversary -> T2 SHA-256 Preregistration."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional
from uuid import uuid4

from rsi.anchor.camel_guard import AnchorViolationError, CaMeLGuard
from rsi.config import RSISettings
from rsi.evolve.registry import EvolveBlockRegistry
from rsi.kb.manager import KnowledgeBase
from rsi.kb.models import CompetingHypothesis, HypothesisSet
from rsi.llm.gateway import LLMGateway
from rsi.m1.pipeline import CharterNotLockedError
from rsi.m1.schemas import InquiryObjective
from rsi.m1.stagnation import StagnationTracker
from rsi.m2.adversary import AdversarialCritic
from rsi.m2.deduplicator import PriorShiftDeduplicator
from rsi.m2.generator import HypothesisGenerator
from rsi.m2.prior_sandbox import PriorSyntaxSandbox
from rsi.m2.prompts import seed_m2_evolve_blocks
from rsi.m2.schemas import (
    AdversarialCritiqueReport,
    DedupReport,
    M2RunRequest,
    PreregisteredHypothesisPackage,
    SandboxCheckResult,
)
from rsi.types import CallerContext, ModuleRole


class MissingObjectiveError(RuntimeError):
    """Raised when M2 is invoked before M1 has produced an InquiryObjective."""


class DuplicateHypothesisError(AnchorViolationError):
    """Raised when candidate hypotheses fail the prior-shift deduplication gate after revisions."""


class SandboxValidationError(AnchorViolationError):
    """Raised when candidate model programs fail the network-free prior syntax sandbox."""


class M2HypothesisPipeline:
    """Orchestrates Module 2 strictly under ModuleRole.M2 (zero T3 / DataVault direct access)."""

    def __init__(
        self,
        kb: KnowledgeBase,
        llm: LLMGateway,
        evolve_registry: EvolveBlockRegistry,
        sandbox_timeout: float = 5.0,
    ) -> None:
        self.kb = kb
        self.llm = llm
        self.evolve_registry = evolve_registry
        seed_m2_evolve_blocks(self.evolve_registry)

        self.m1_tracker = StagnationTracker(self.kb.db_path)
        self.generator = HypothesisGenerator(llm=llm, evolve_registry=evolve_registry)
        self.sandbox = PriorSyntaxSandbox(timeout_seconds=sandbox_timeout)
        self.critic = AdversarialCritic(llm=llm, evolve_registry=evolve_registry)
        self.models_dir = self.kb.project_dir / "models"
        self.models_dir.mkdir(parents=True, exist_ok=True)

    @classmethod
    def from_settings(
        cls,
        settings: RSISettings,
        project_id: str,
        llm: Optional[LLMGateway] = None,
    ) -> "M2HypothesisPipeline":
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

    def _resolve_objective(self, objective_id: Optional[str]) -> InquiryObjective:
        if objective_id:
            for obj in self.m1_tracker.list_objectives():
                if obj.objective_id == objective_id:
                    return obj
            raise MissingObjectiveError(f"未找到指定的 M1 InquiryObjective: {objective_id}")
        latest = self.m1_tracker.get_latest_objective()
        if latest is None:
            raise MissingObjectiveError(
                f"项目 {self.kb.project_id} 尚未运行 M1 问题界定，无法启动 M2 竞争假设预注册。"
            )
        return latest

    async def run(self, req: Optional[M2RunRequest] = None) -> PreregisteredHypothesisPackage:
        run_req = req or M2RunRequest()
        m2_ctx = CallerContext(role=ModuleRole.M2)

        # 1. Hard Preconditions: T0 Charter locked & M1 InquiryObjective exists
        charter = self.kb.t0.get_charter(m2_ctx)
        if charter is None or not self.kb.t0.is_locked():
            raise CharterNotLockedError("T0 ResearchProgramCharter 尚未锁定，禁止运行 M2。")
        objective = self._resolve_objective(run_req.objective_id)

        active_nodes = self.kb.t1.replay(m2_ctx).active_nodes()
        historical_sets = self.kb.t2.list_hypothesis_sets(m2_ctx)

        # 2. M2-1 Generate initial competing hypothesis set (H0 + >=2 mechanisms)
        draft = await self.generator.generate(
            ctx=m2_ctx,
            charter=charter,
            objective=objective,
            active_nodes=active_nodes,
            historical_sets=historical_sets,
            notes=run_req.notes,
        )

        deduplicator = PriorShiftDeduplicator(tau_sim=run_req.tau_sim, tau_pred=run_req.tau_pred)
        revision_rounds_used = 0
        sandbox_results: List[SandboxCheckResult] = []
        probe_dists: Dict[str, List[float]] = {}
        dedup_report = DedupReport(all_passed=True)
        critique_report = AdversarialCritiqueReport(verdict="PASS", summary="Adversary skipped")

        for attempt in range(run_req.max_revision_rounds + 1):
            # 3. M2-2 Network-free, data-free AST & prior predictive sandbox check
            sandbox_results = []
            probe_dists = {}
            sandbox_errors: List[str] = []
            for h in draft.competing_hypotheses:
                res = self.sandbox.check_model(m2_ctx, hid=h.hid, code=h.model_program_code)
                sandbox_results.append(res)
                if res.passed:
                    probe_dists[h.hid] = res.probe_predictive_dist
                else:
                    sandbox_errors.append(f"[{h.hid}] {res.error}")

            # 4. M2-3 Prior-shift deduplication gate (Cosine < tau_sim OR JS > tau_pred)
            dedup_report = deduplicator.evaluate(
                candidates=draft.competing_hypotheses,
                probe_dists=probe_dists,
                historical_sets=historical_sets,
            )

            # 5. M2-4 Clean-context anonymous adversarial critique
            if run_req.enable_adversary and not sandbox_errors:
                critique_report = await self.critic.critique(
                    ctx=m2_ctx,
                    charter=charter,
                    objective=objective,
                    candidates=draft.competing_hypotheses,
                    probe_dists=probe_dists,
                    dedup_report=dedup_report,
                )
            else:
                critique_report = AdversarialCritiqueReport(
                    verdict="PASS" if not sandbox_errors else "MAJOR_REVISION_REQUIRED",
                    summary="Skipped due to sandbox error" if sandbox_errors else "Adversary disabled",
                )

            needs_revision = (
                bool(sandbox_errors)
                or (not dedup_report.all_passed)
                or critique_report.verdict == "MAJOR_REVISION_REQUIRED"
            )
            if not needs_revision:
                break

            if attempt < run_req.max_revision_rounds:
                feedback_parts: List[str] = []
                if sandbox_errors:
                    feedback_parts.append("沙盒自检报错：\n" + "\n".join(sandbox_errors))
                if not dedup_report.all_passed:
                    dup_msgs = [c.reason for c in dedup_report.candidate_checks if not c.passed]
                    feedback_parts.append("先验偏移去重拦截：\n" + "\n".join(dup_msgs))
                if critique_report.verdict == "MAJOR_REVISION_REQUIRED":
                    crit_msgs = [
                        f"- {f.candidate_alias} ({f.category}/{f.severity}): {f.message} | 建议: {f.suggestion}"
                        for f in critique_report.findings
                    ]
                    feedback_parts.append("匿名反方审查必须修复项：\n" + "\n".join(crit_msgs))
                draft = await self.generator.revise(
                    ctx=m2_ctx,
                    previous_draft=draft,
                    feedback_summary="\n\n".join(feedback_parts),
                )
                revision_rounds_used += 1
            else:
                if sandbox_errors:
                    raise SandboxValidationError("M2 模型代码未通过无网沙盒自检：" + "; ".join(sandbox_errors))
                if not dedup_report.all_passed:
                    dup_msgs = [c.reason for c in dedup_report.candidate_checks if not c.passed]
                    raise DuplicateHypothesisError("M2 候选假设未通过先验偏移去重门控：" + "; ".join(dup_msgs))

        # 6. Persist verified forward model .py files & lock immutable SHA-256 preregistration in T2
        hset_id = f"hset_{uuid4().hex[:8]}"
        sandbox_by_hid = {r.hid: r for r in sandbox_results}
        model_files: Dict[str, str] = {}
        competing_models: List[CompetingHypothesis] = []

        for item in draft.competing_hypotheses:
            rel_ref = f"models/{hset_id}_{item.hid}.py"
            abs_file = self.kb.project_dir / rel_ref
            abs_file.write_text(item.model_program_code.strip() + "\n", encoding="utf-8")
            model_files[item.hid] = rel_ref
            sr = sandbox_by_hid[item.hid]
            competing_models.append(
                CompetingHypothesis(
                    hid=item.hid,
                    role=item.role,
                    summary=item.summary,
                    model_program_ref=rel_ref,
                    prior_weight=item.prior_weight,
                    falsifiable_predictions=item.falsifiable_predictions,
                    auxiliary_assumptions=item.auxiliary_assumptions,
                    baseline_marginals=item.baseline_marginals,
                    program_sha256=sr.program_sha256,
                    probe_predictive_dist=sr.probe_predictive_dist,
                )
            )

        # Auto-link supersedes_id to latest prior set for same objective if not explicitly supplied
        supersedes_id = run_req.supersedes_id
        if supersedes_id is None:
            same_obj = [hs for hs in historical_sets if hs.parent_objective_id == objective.objective_id]
            if same_obj:
                supersedes_id = same_obj[-1].hypothesis_set_id

        # Frozen anchor verifies independent H0, >=2 competing mechanisms, normalized priors, locks SHA-256
        CaMeLGuard.assert_t2_preregistration_invariants(
            [h.model_dump(mode="json") for h in competing_models]
        )
        hset = HypothesisSet(
            hypothesis_set_id=hset_id,
            paradigm=objective.research_paradigm,
            competing_hypotheses=competing_models,
            supersedes_id=supersedes_id,
            parent_objective_id=objective.objective_id,
            parent_objective_hash=objective.objective_hash,
            dedup_summary=dedup_report.model_dump(mode="json"),
            critique_summary=critique_report.model_dump(mode="json"),
        )
        locked_hset = self.kb.t2.preregister_hypothesis_set(m2_ctx, hset)

        return PreregisteredHypothesisPackage(
            project_id=self.kb.project_id,
            parent_objective_id=objective.objective_id,
            parent_objective_hash=objective.objective_hash,
            hypothesis_set=locked_hset,
            sandbox_results=sandbox_results,
            dedup_report=dedup_report,
            critique_report=critique_report,
            revision_rounds_used=revision_rounds_used,
            model_files=model_files,
        )
