"""End-to-end M2 Pipeline: Gate -> Generate -> Sandbox -> Dedup -> Adversary -> T2 SHA-256 Preregistration."""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Dict, List, Optional
from uuid import uuid4

from pydantic import ValidationError

from rsi.anchor.camel_guard import AnchorViolationError, CaMeLGuard
from rsi.config import RSISettings
from rsi.evolve.registry import EvolveBlockRegistry
from rsi.kb.manager import KnowledgeBase
from rsi.kb.models import (
    ClaimRef,
    CompetingHypothesis,
    HypothesisCard,
    HypothesisSet,
    PAGPatchProposal,
    ProvenanceBundle,
)
from rsi.llm.gateway import LLMGateway, model_activity
from rsi.m1.pipeline import CharterNotLockedError
from rsi.m1.schemas import InquiryObjective
from rsi.m1.stagnation import StagnationTracker
from rsi.m2.adversary import AdversarialCritic, accepted_review
from rsi.m2.deduplicator import PriorShiftDeduplicator
from rsi.m2.generator import HypothesisGenerator, format_objective_context
from rsi.m2.prior_sandbox import PriorSyntaxSandbox, read_preregistered_program
from rsi.m2.prompts import seed_m2_evolve_blocks
from rsi.m2.review_scope import ReviewedDraft
from rsi.m2.schemas import (
    AdversarialCritiqueReport,
    DedupReport,
    HypothesisDraftItem,
    HypothesisSetDraft,
    M2RunRequest,
    ParameterSpec,
    PreregisteredHypothesisPackage,
    SandboxCheckResult,
    SharedParameterSpace,
)
from rsi.types import CallerContext, HypothesisRole, ModuleRole


class MissingObjectiveError(RuntimeError):
    """Raised when M2 is invoked before M1 has produced an InquiryObjective."""


class DuplicateHypothesisError(AnchorViolationError):
    """Raised when candidate hypotheses fail the prior-shift deduplication gate after revisions."""


class SandboxValidationError(AnchorViolationError):
    """Raised when candidate model programs fail the network-free prior syntax sandbox."""


class ReviewRequiredError(AnchorViolationError):
    """The last available revision still requires changes before preregistration."""


DRAFT_STREAM = "M2_DRAFTS"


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

    def _pending_draft(
        self, objective_id: str, history: List[HypothesisSet]
    ) -> tuple[Optional[HypothesisSetDraft], str, Optional[ReviewedDraft]]:
        """Recover manuscript and reviewer comments without modifying the historical registry."""
        events = [
            e for e in self.kb.ledger.list_events(stream=DRAFT_STREAM)
            if e.payload.get("objective_id") == objective_id
        ]
        last_registration = next((i for i in reversed(range(len(events))) if events[i].event_type == "PREREGISTERED"), -1)
        if events and last_registration == len(events) - 1:
            return None, "", None
        events = events[last_registration + 1:]
        if events:
            last = events[-1]
            def submission(event):
                return event.payload["attempt_id"], event.payload["revision"]
            proposals = {submission(e): e for e in events if e.event_type == "CANDIDATE_DRAFT"}
            proposal = proposals.get(submission(last))
            if proposal:
                try:
                    latest = HypothesisSetDraft.model_validate(proposal.payload["draft"])
                except ValidationError:
                    # Legacy oversized drafts (e.g. >12 probe rows from pre-V3 runs) are retired cleanly
                    # so M2 starts a compact V3 draft instead of crashing or looping.
                    return None, "", None
                previous = None
                for event in reversed(events):
                    if event.event_type == "REVISION_REQUIRED" and event.payload.get("critique") and not event.payload.get("host_issues"):
                        reviewed = proposals.get(submission(event))
                        if not reviewed:
                            continue
                        try:
                            reviewed_draft = HypothesisSetDraft.model_validate(reviewed.payload["draft"])
                            report = AdversarialCritiqueReport.model_validate(event.payload["critique"])
                        except ValidationError:
                            continue
                        if report.alias_map:
                            previous = ReviewedDraft(reviewed_draft, report, event.payload.get("stalled_rounds", 0))
                            break
                # A timeout after saving a candidate needs a review of that candidate, not another revision.
                feedback = last.payload.get("feedback", "") if last.event_type == "REVISION_REQUIRED" else ""
                if previous and last.event_type == "REVISION_REQUIRED" and (last.payload.get("critique") or {}).get("alias_map"):
                    # Older records serialized a whole scientific report as the feedback, including optional notes.
                    if last.payload.get("host_issues") == [] or feedback.startswith('{"verdict":'):
                        feedback = previous.repair_instructions() or feedback
                return latest, feedback, previous
        latest = next((h for h in reversed(history) if h.parent_objective_id == objective_id), None)
        if latest is None or accepted_review(latest):
            return None, "", None

        items = []
        for h in latest.competing_hypotheses:
            code = read_preregistered_program(self.kb.project_dir, h)
            items.append(HypothesisDraftItem(**h.model_dump(), model_program_code=code))
        if latest.critique_summary.get("verdict") == "MAJOR_REVISION_REQUIRED":
            feedback = AdversarialCritiqueReport.model_validate(latest.critique_summary).model_dump_json()
        else:
            feedback = "历史记录缺少覆盖全部候选的匿名审查。请核对当前研究范围和可区分的数值探针，重新送审。"
        checks = [e for e in self.kb.ledger.list_events(stream="M2_PROBE_EXPERIMENTS")
                  if e.payload.get("preregistration_hash") == latest.preregistration_hash]
        if checks:
            feedback += "\n同组候选的补充先验自检（仅供设计对照）：" + checks[-1].model_dump_json(include={"payload"})
        return HypothesisSetDraft(competing_hypotheses=items, probe=latest.dedup_summary.get("probe")), feedback, None

    async def run(self, req: Optional[M2RunRequest] = None, *,
                  on_step: Callable[[str], None] | None = None) -> PreregisteredHypothesisPackage:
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
        step = on_step or (lambda _message: None)
        draft, prior_feedback, reviewed = self._pending_draft(objective.objective_id, historical_sets)
        research_context = format_objective_context(
            charter, objective, active_nodes, historical_sets, notes=run_req.notes,
        )
        async def revise(current, feedback, number):
            if reviewed and current.probe and reviewed.supports_followup(current) and not reviewed.needs_group_revision:
                step(f"第 {number}/{run_req.max_revision_rounds} 次修订 · 正在修补 {len(reviewed.targeted_hids)} 个候选，"
                     f"待核问题 {len(reviewed.blockers)} 项")
                return await self.generator.revise_blockers(m2_ctx, current, reviewed, research_context,
                                                            execution_feedback=feedback if feedback != reviewed.repair_instructions() else "")
            step(f"第 {number}/{run_req.max_revision_rounds} 次修订 · 正在修正共同约束或执行问题")
            return await self.generator.revise(m2_ctx, current, feedback, research_context)

        if draft is None:
            step("正在起草基线与竞争假设")
            draft = await self.generator.generate(
                ctx=m2_ctx, charter=charter, objective=objective, active_nodes=active_nodes,
                historical_sets=historical_sets, notes=run_req.notes,
            )
        elif prior_feedback:
            draft = await revise(draft, prior_feedback, 1)
        else:
            step("已取回待审草案，继续上次中断的核验")

        accepted_history = [h for h in historical_sets if accepted_review(h)]
        attempt_id = f"draft_{uuid4().hex[:12]}"

        def record(event_type: str, revision: int, **details: object) -> None:
            self.kb.ledger.append(
                stream=DRAFT_STREAM, actor_role=m2_ctx.role.value, event_type=event_type,
                payload={"objective_id": objective.objective_id, "attempt_id": attempt_id,
                         "revision": revision, **details},
            )

        deduplicator = PriorShiftDeduplicator(tau_sim=run_req.tau_sim, tau_pred=run_req.tau_pred)
        revision_rounds_used = int(bool(prior_feedback))
        critique_revisions_used = 0
        sandbox_results: List[SandboxCheckResult] = []
        probe_dists: Dict[str, List[float]] = {}
        dedup_report = DedupReport(all_passed=True)
        critique_report = AdversarialCritiqueReport(verdict="PASS", summary="Adversary skipped")

        for attempt in range(revision_rounds_used, run_req.max_revision_rounds + 1):
            record("CANDIDATE_DRAFT", attempt, draft=draft.model_dump(mode="json"))
            step(f"正在运行 {len(draft.competing_hypotheses)} 个候选的数值自检 · "
                 f"{len(draft.probe.rows) if draft.probe else 0} 个锚定对照")
            # 3. M2-2 Network-free, data-free AST & prior predictive sandbox check
            sandbox_results = []
            probe_dists = {}
            sandbox_errors: List[str] = []
            if draft.probe is None:
                sandbox_errors.append("请为当前研究提供轻量锚定 probe（4-8 行，最多 12 行）。")
            else:
                for h in draft.competing_hypotheses:
                    res = self.sandbox.check_model(
                        m2_ctx, hid=h.hid, code=h.model_program_code, probe_design=draft.probe.rows,
                        response_mode=draft.probe.response_mode,
                    )
                    sandbox_results.append(res)
                    if res.passed:
                        probe_dists[h.hid] = res.probe_predictive_dist
                    else:
                        sandbox_errors.append(f"[{h.hid}] {res.error}")

            # 4. M2-3 Prior-shift deduplication gate (Cosine < tau_sim OR JS > tau_pred)
            dedup_report = deduplicator.evaluate(
                candidates=draft.competing_hypotheses,
                probe_dists=probe_dists,
                historical_sets=accepted_history, probe=draft.probe,
            )

            issues = list(sandbox_errors)
            try:
                CaMeLGuard.assert_t2_preregistration_invariants(
                    [h.model_dump(mode="json") for h in draft.competing_hypotheses]
                )
            except AnchorViolationError as exc:
                issues.append(str(exc))
            if not sandbox_errors and len(probe_dists) >= 2:
                distinct_vectors = {tuple(round(v, 4) for v in dist) for dist in probe_dists.values()}
                if len(distinct_vectors) < 2:
                    issues.append("所有候选假设在锚定探针上输出了完全相同的预测向量，缺乏可区分性。")
            issues.extend(c.reason for c in dedup_report.candidate_checks if not c.passed)
            if issues:
                feedback = "\n".join(issues)
                critique_report = AdversarialCritiqueReport(verdict="MAJOR_REVISION_REQUIRED", summary=issues[0])
            else:
                followup = reviewed if reviewed and reviewed.supports_followup(draft) else None
                if followup and not followup.changed_hids(draft) and not followup.shared_change(draft):
                    step("候选与共用探针没有实质变化，沿用上次审查意见")
                    critique_report = followup.report
                else:
                    phase = "独立复核 · 核验高杠杆硬伤是否已修复" if followup else "独立初审 · 核对假设是否可证伪"
                    step(f"{phase}（本次已修订 {revision_rounds_used}/{run_req.max_revision_rounds} 次）")
                    with model_activity(on_step):
                        critique_report = await self.critic.critique(
                            ctx=m2_ctx, charter=charter, objective=objective, candidates=draft.competing_hypotheses,
                            probe_dists=probe_dists, dedup_report=dedup_report, previous=followup,
                        )
                if critique_report.verdict != "MAJOR_REVISION_REQUIRED":
                    break
                # V3 bounded review policy: after the allowed scientific revision pass has materially
                # updated the draft and all deterministic checks pass, record remaining notes as
                # MINOR_NOTES and hand off to M3 instead of looping forever.
                if followup and critique_revisions_used >= run_req.max_critique_revisions and (
                    followup.changed_hids(draft) or followup.shared_change(draft)
                ):
                    advisory = [f.model_copy(update={"severity": "MEDIUM"}) for f in critique_report.findings]
                    critique_report = critique_report.model_copy(
                        update={
                            "verdict": "MINOR_NOTES",
                            "findings": advisory,
                            "summary": (critique_report.summary or "已完成有界修订并交由 M3 实证检验。")
                            + "（已达 M2 单轮质询上限，剩余建议记录为补充说明交由 M3 检验。）",
                        }
                    )
                    break
                latest = ReviewedDraft(draft, critique_report)
                if followup and followup.blockers.keys() <= latest.blockers.keys():
                    latest.stalled = followup.stalled + 1
                reviewed = latest
                feedback = latest.repair_instructions()
            record("REVISION_REQUIRED", attempt, feedback=feedback, host_issues=issues,
                   stalled_rounds=reviewed.stalled if reviewed else 0,
                   critique=critique_report.model_dump(mode="json"))
            if not issues and reviewed and reviewed.stalled >= 2:
                raise ReviewRequiredError(f"连续 {reviewed.stalled} 次修订未关闭现有的 {len(reviewed.blockers)} 项核心问题。"
                                          f"已保存草案与验收条件，可从此处继续。{critique_report.summary}")
            if attempt < run_req.max_revision_rounds:
                if not issues:
                    critique_revisions_used += 1
                draft = await revise(draft, feedback, attempt + 1)
                revision_rounds_used += 1
            else:
                if sandbox_errors:
                    raise SandboxValidationError("M2 模型代码未通过无网沙盒自检：" + "; ".join(sandbox_errors))
                if not dedup_report.all_passed:
                    dup_msgs = [c.reason for c in dedup_report.candidate_checks if not c.passed]
                    raise DuplicateHypothesisError("M2 候选假设未通过先验偏移去重门控：" + "; ".join(dup_msgs))
                raise ReviewRequiredError(
                    f"M2 候选仍需修订，已保存草案和意见。{critique_report.summary or feedback}"
                )

        # 6. Persist verified forward model .py files & lock immutable SHA-256 preregistration in T2
        hset_id = f"hset_{uuid4().hex[:8]}"
        sandbox_by_hid = {r.hid: r for r in sandbox_results}
        model_files: Dict[str, str] = {}
        competing_models: List[CompetingHypothesis] = []

        # Derive SharedParameterSpace if generator omitted it so M3/M4 always have explicit bounds
        param_space = draft.parameter_space
        if param_space is None and draft.probe is not None:
            specs: List[ParameterSpec] = []
            for j, col in enumerate(draft.probe.columns):
                vals = [float(row[j]) for row in draft.probe.rows]
                lo, hi = min(vals), max(vals)
                if hi <= lo:
                    lo, hi = lo - 1.0, hi + 1.0
                label = draft.probe.column_labels[j] if j < len(draft.probe.column_labels) else col
                safe_name = col if (col.isascii() and col.isidentifier()) else f"param_{j}"
                specs.append(ParameterSpec(name=safe_name, label=label, low=lo, high=hi, default=round(0.5 * (lo + hi), 6)))
            param_space = SharedParameterSpace(parameters=specs)
        dedup_payload = dedup_report.model_dump(mode="json")
        if param_space is not None:
            dedup_payload["parameter_space"] = param_space.model_dump(mode="json")

        # Build fine-grained spatial provenance bundle linking M2 hypotheses -> T1 PAG edges & T3 claims
        t1_snapshot = self.kb.t1.replay(m2_ctx)
        grounded_claim_refs: List[ClaimRef] = []
        seen_c: set[tuple[str, str]] = set()
        for eid in objective.minimal_sufficient_edge_ids:
            edge = t1_snapshot.edges.get(eid)
            if edge:
                for cref in edge.claim_refs:
                    if (cref.paper_id, cref.claim_id) not in seen_c:
                        seen_c.add((cref.paper_id, cref.claim_id))
                        grounded_claim_refs.append(cref)
        for brief in objective.t3_evidence_briefs:
            if not any(c.paper_id == brief.source_id for c in grounded_claim_refs):
                grounded_claim_refs.append(
                    ClaimRef(
                        paper_id=brief.source_id,
                        claim_id=f"brief_{brief.source_id}",
                        quote="; ".join(brief.matched_triples[:2]),
                    )
                )
        open_issues = self.kb.t2.list_issues(m2_ctx)
        matching_issue = next(
            (
                iss
                for iss in open_issues
                if any(eid in iss.target_edge_ids for eid in objective.minimal_sufficient_edge_ids)
            ),
            open_issues[0] if open_issues else None,
        )
        base_provenance = ProvenanceBundle(
            pag_edge_ids=list(objective.minimal_sufficient_edge_ids),
            pag_node_ids=list(objective.minimal_sufficient_node_ids),
            claim_refs=grounded_claim_refs[:8],
            issue_ids=[matching_issue.issue_id] if matching_issue else [],
        )
        primary_edge_id = objective.minimal_sufficient_edge_ids[0] if objective.minimal_sufficient_edge_ids else None
        null_summary = next(
            (x.summary for x in draft.competing_hypotheses if x.role == HypothesisRole.NULL_BASELINE),
            "Baseline control model",
        )

        for item in draft.competing_hypotheses:
            rel_ref = f"models/{hset_id}_{item.hid}.py"
            abs_file = self.kb.project_dir / rel_ref
            abs_file.write_text(item.model_program_code.strip() + "\n", encoding="utf-8")
            model_files[item.hid] = rel_ref
            sr = sandbox_by_hid[item.hid]
            patch = PAGPatchProposal(
                patch_type="REFUTE_EDGE" if item.role == HypothesisRole.NULL_BASELINE else "CONFIRM_EDGE",
                target_edge_id=primary_edge_id,
                target_node_ids=list(objective.minimal_sufficient_node_ids),
                summary=item.summary[:160],
            )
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
                    grounded_in=base_provenance,
                    proposed_pag_patch=patch,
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
            target_issue_id=matching_issue.issue_id if matching_issue else None,
            dedup_summary=dedup_payload,
            critique_summary=critique_report.model_dump(mode="json"),
        )
        locked_hset = self.kb.t2.preregister_hypothesis_set(m2_ctx, hset)

        # Synchronize V3 graph-anchored HypothesisCards into simplified T2 ledger
        for ch in locked_hset.competing_hypotheses:
            if ch.role == HypothesisRole.NULL_BASELINE:
                continue
            criteria = "; ".join(
                f"{fp.metric}: {fp.severe_falsification_rule}" for fp in ch.falsifiable_predictions
            ) or f"显著优于基线 ({null_summary[:80]}) 且通过后验预测检验"
            card = HypothesisCard(
                hypothesis_id=f"hyp_{locked_hset.hypothesis_set_id}_{ch.hid}",
                competing_group_id=locked_hset.hypothesis_set_id,
                target_issue_id=matching_issue.issue_id if matching_issue else None,
                title=f"{ch.hid}: {ch.summary[:64]}",
                mechanism_statement=ch.summary,
                baseline_ref=null_summary[:180],
                falsifiable_criteria=criteria,
                proposed_pag_patch=ch.proposed_pag_patch or PAGPatchProposal(
                    patch_type="CONFIRM_EDGE",
                    target_edge_id=primary_edge_id,
                    target_node_ids=list(objective.minimal_sufficient_node_ids),
                    summary=ch.summary[:160],
                ),
                grounded_in=ch.grounded_in,
                linked_hypothesis_set_id=locked_hset.hypothesis_set_id,
            )
            try:
                self.kb.t2.preregister_hypothesis_card(m2_ctx, card)
            except Exception:
                pass

        record("PREREGISTERED", revision_rounds_used, hypothesis_set_id=locked_hset.hypothesis_set_id)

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
