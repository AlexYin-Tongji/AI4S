"""M5 Independent Audit, Five-State Cognitive Verdict & ACE Atomic KB Refinement Pipeline."""

from __future__ import annotations

import math
import sqlite3
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from scipy.special import logsumexp

from rsi.anchor.ledger import canonical_hash
from rsi.anchor.math_engine import decide_five_state_verdict
from rsi.config import RSISettings
from rsi.kb.manager import KnowledgeBase
from rsi.kb.models import ACEOperation, ACEOperationType, AnomalyResidual, HypothesisSet
from rsi.kb.t3_cold_pool import CONFLICT_DOMAIN_TAG
from rsi.llm.gateway import LLMGateway
from rsi.m1.schemas import ConvergenceTrack
from rsi.m1.stagnation import StagnationTracker
from rsi.m4.pipeline import M4_STREAM, TelemetryStore, compute_host_telemetry_signature
from rsi.m4.schemas import SignedEmpiricalTelemetry
from rsi.m5.auditor import SingleClaimBlindAuditor
from rsi.m5.schemas import (
    BlindAuditReport,
    M5AuditOutcome,
    M5RunRequest,
    NextRouteAction,
)
from rsi.types import CallerContext, HypothesisRole, ModuleRole, VerdictCode

M5_STREAM = "M5_AUDIT"


class UnsignedTelemetryError(PermissionError):
    """Raised when M5 encounters unsigned or tampered telemetry (0% unsigned log ingestion)."""


class AuditStore:
    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS m5_audits (
                    audit_id TEXT PRIMARY KEY,
                    telemetry_id TEXT NOT NULL,
                    verdict TEXT NOT NULL,
                    audit_hash TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        return conn

    def save(self, out: M5AuditOutcome) -> M5AuditOutcome:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO m5_audits (
                    audit_id, telemetry_id, verdict, audit_hash, payload_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    out.audit_id,
                    out.telemetry_id,
                    out.verdict.value,
                    out.audit_hash,
                    out.model_dump_json(),
                    out.created_at,
                ),
            )
        return out

    def list_audits(self) -> List[M5AuditOutcome]:
        with self._connect() as conn:
            rows = conn.execute("SELECT payload_json FROM m5_audits ORDER BY rowid ASC").fetchall()
        return [M5AuditOutcome.model_validate_json(r["payload_json"]) for r in rows]


def compute_bayesian_model_update(
    prior_weights: Dict[str, float],
    log_likelihoods: Dict[str, float],
    null_hid: str,
) -> Tuple[Dict[str, float], float, float, float]:
    """Exact log-space Bayesian posterior update, Bayes Factors, and Realized KL (bits)."""
    hids = [h for h in prior_weights if h in log_likelihoods and prior_weights[h] > 0]
    if not hids:
        return dict(prior_weights), 1.0, 1.0, 0.0

    w_sum = sum(prior_weights[h] for h in hids)
    priors = {h: prior_weights[h] / w_sum for h in hids}
    log_unnorm = {h: math.log(priors[h]) + float(log_likelihoods[h]) for h in hids}
    log_z = float(logsumexp(list(log_unnorm.values())))
    post = {h: round(math.exp(log_unnorm[h] - log_z), 6) for h in hids}

    # Realized KL divergence D_KL(P_post || P_prior) in bits
    kl_bits = sum(
        p * math.log2(max(p, 1e-12) / max(priors[h], 1e-12))
        for h, p in post.items()
        if p > 1e-12
    )

    non_null = [h for h in hids if h != null_hid]
    if non_null:
        non_null_sorted = sorted(non_null, key=lambda h: log_likelihoods[h], reverse=True)
        best = non_null_sorted[0]
        ll_null = log_likelihoods.get(null_hid, log_likelihoods[best])
        bf_best_vs_null = float(math.exp(max(-50.0, min(50.0, log_likelihoods[best] - ll_null))))
        if len(non_null_sorted) >= 2:
            second = non_null_sorted[1]
            bf_best_vs_second = float(
                math.exp(max(-50.0, min(50.0, log_likelihoods[best] - log_likelihoods[second])))
            )
        else:
            bf_best_vs_second = bf_best_vs_null
    else:
        bf_best_vs_null, bf_best_vs_second = 1.0, 1.0

    return post, round(bf_best_vs_second, 4), round(bf_best_vs_null, 4), round(max(0.0, kl_bits), 4)


class M5AuditRefinementPipeline:
    """Orchestrates Module 5: Signature Verify -> Bayesian Inference -> Blind Audit -> Verdict -> ACE Update."""

    def __init__(self, kb: KnowledgeBase, llm: LLMGateway) -> None:
        self.kb = kb
        self.llm = llm
        self.telemetry_store = TelemetryStore(self.kb.db_path)
        self.audit_store = AuditStore(self.kb.db_path)
        self.m1_tracker = StagnationTracker(self.kb.db_path)
        self.auditor = SingleClaimBlindAuditor(llm=llm)

    @classmethod
    def from_settings(
        cls,
        settings: RSISettings,
        project_id: str,
        llm: Optional[LLMGateway] = None,
    ) -> "M5AuditRefinementPipeline":
        kb = KnowledgeBase(project_id=project_id, project_dir=settings.project_dir(project_id))
        return cls(kb=kb, llm=llm or LLMGateway.from_settings(settings))

    def verify_telemetry_signature(self, tel: SignedEmpiricalTelemetry) -> None:
        """Hard 0% unsigned log gate: verifies host signature & ImmutableEventLedger registration."""
        expected = compute_host_telemetry_signature(tel)
        if not tel.host_signature_hash or tel.host_signature_hash != expected:
            raise UnsignedTelemetryError(
                f"Telemetry '{tel.telemetry_id}' failed host signature verification! "
                "Unsigned or tampered logs are strictly rejected."
            )
        ledger_events = self.kb.ledger.list_events(stream=M4_STREAM)
        found = any(
            e.payload.get("telemetry_id") == tel.telemetry_id
            and e.payload.get("host_signature_hash") == tel.host_signature_hash
            for e in ledger_events
        )
        if not found:
            raise UnsignedTelemetryError(
                f"Telemetry '{tel.telemetry_id}' is not registered in ImmutableEventLedger ({M4_STREAM})."
            )

    def _resolve_telemetry_and_hset(
        self,
        m5_ctx: CallerContext,
        telemetry_id: Optional[str],
    ) -> Tuple[SignedEmpiricalTelemetry, HypothesisSet]:
        if telemetry_id:
            tel = next((t for t in self.telemetry_store.list_telemetry() if t.telemetry_id == telemetry_id), None)
        else:
            tel = self.telemetry_store.get_latest()
        if tel is None:
            raise RuntimeError("尚未有 M4 执行遥测日志可供审计。")

        self.verify_telemetry_signature(tel)

        hsets = self.kb.t2.list_hypothesis_sets(m5_ctx)
        hset = next((h for h in hsets if h.hypothesis_set_id == tel.hypothesis_set_id), None)
        if hset is None:
            raise RuntimeError(f"T2 账本中未找到对应预注册假设群: {tel.hypothesis_set_id}")
        return tel, hset

    async def run(self, req: Optional[M5RunRequest] = None) -> M5AuditOutcome:
        run_req = req or M5RunRequest()
        m5_ctx = CallerContext(role=ModuleRole.M5)
        anchor_ctx = CallerContext(role=ModuleRole.ANCHOR)

        tel, hset = self._resolve_telemetry_and_hset(m5_ctx, run_req.telemetry_id)

        # Handle M4 PROTOCOL_INFEASIBLE fallback routing
        if tel.status == "PROTOCOL_INFEASIBLE":
            recent_same_channel = [
                t
                for t in self.telemetry_store.list_telemetry()[-2:]
                if t.channel == tel.channel and t.status == "PROTOCOL_INFEASIBLE"
            ]
            route = (
                NextRouteAction.FALLBACK_M1_CHANNEL
                if len(recent_same_channel) >= 2
                else NextRouteAction.FALLBACK_M3_INFEASIBLE
            )
            out = M5AuditOutcome(
                project_id=self.kb.project_id,
                telemetry_id=tel.telemetry_id,
                hypothesis_set_id=hset.hypothesis_set_id,
                verdict=VerdictCode.INCONCLUSIVE_CONTINUE,
                next_route=route,
                blind_audit=BlindAuditReport(
                    all_passed=False, total_claims=0, supported_count=0, unsupported_count=0, contradicted_count=0
                ),
                explanation_markdown=f"M4 执行返回 `PROTOCOL_INFEASIBLE`: {tel.infeasible_reason}，按路由退回 `{route.value}`。",
            )
            ahash = canonical_hash(out.model_dump(mode="json", exclude={"audit_hash", "created_at"}))
            finalized = out.model_copy(update={"audit_hash": ahash})
            self.audit_store.save(finalized)
            return finalized

        # 1. Deterministic Bayesian model update
        null_h = next(
            (h for h in hset.competing_hypotheses if h.role == HypothesisRole.NULL_BASELINE),
            hset.competing_hypotheses[0],
        )
        prior_w = (
            dict(run_req.prior_weights_override)
            if run_req.prior_weights_override
            else {h.hid: h.prior_weight for h in hset.competing_hypotheses}
        )
        post_probs, bf_best_2nd, bf_best_null, realized_kl = compute_bayesian_model_update(
            prior_weights=prior_w,
            log_likelihoods=tel.per_hypothesis_log_likelihoods,
            null_hid=null_h.hid,
        )

        # Normalize key "H0" view for decide_five_state_verdict compatibility
        verdict_probs = {("H0" if k == null_h.hid else k): v for k, v in post_probs.items()}

        # 2. Explanation synthesis + Independent Single-Claim Blind Audit (with rewrite loop)
        explanation_md = ""
        blind_report = BlindAuditReport(
            all_passed=False, total_claims=0, supported_count=0, unsupported_count=0, contradicted_count=0
        )
        rewrite_feedback = ""
        for rewrite_idx in range(run_req.max_audit_rewrites + 1):
            draft = await self.auditor.generate_explanation(
                hset=hset,
                telemetry=tel,
                posterior_probs=post_probs,
                bf_best_vs_null=bf_best_null,
                bf_best_vs_second=bf_best_2nd,
                rewrite_feedback=rewrite_feedback,
            )
            explanation_md = draft.summary_markdown
            blind_report = await self.auditor.verify_claims_independently(
                hset=hset,
                telemetry=tel,
                posterior_probs=post_probs,
                claims=draft.atomic_claims,
                rewrite_rounds_used=rewrite_idx,
            )
            if blind_report.all_passed:
                break
            bad_lines = [
                f"- [{v.status}] {v.claim_text} (reason: {v.reason})"
                for v in blind_report.verdicts
                if v.status != "SUPPORTED"
            ]
            rewrite_feedback = "\n".join(bad_lines)

        # 3. Preview rMAP conflict factor from T1 current state
        t1_before = self.kb.t1.replay(m5_ctx)
        max_bf_conflict = max((e.bf_conflict for e in t1_before.active_edges()), default=1.0)

        # Determine paradigm track from parent M1 Objective
        objectives = self.m1_tracker.list_objectives()
        parent_obj = next((o for o in objectives if o.objective_id == hset.parent_objective_id), None)
        track = (
            parent_obj.convergence_track
            if parent_obj is not None
            else ConvergenceTrack.PROPORTION_ESTIMATION
        )
        verdict_paradigm = (
            "PROPORTION_ESTIMATION"
            if track == ConvergenceTrack.PROPORTION_ESTIMATION
            else "STRUCTURAL_CAUSAL"
        )

        # 4. Deterministic Five-State Cognitive Verdict Machine (Frozen Anchor)
        verdict = decide_five_state_verdict(
            paradigm=verdict_paradigm,
            posterior_probs=verdict_probs,
            bf_best_vs_second=bf_best_2nd,
            bf_best_vs_null=bf_best_null,
            ppc_pvals_mechanistic=tel.ppc_pvals_mechanistic,
            has_structured_residual=tel.has_structured_residual,
            bf_conflict_rmap=max_bf_conflict,
            budget_remaining=run_req.budget_remaining,
            min_next_cost=run_req.min_next_cost,
            audit_passed=blind_report.all_passed,
            max_ri_hdi_width=tel.max_ri_hdi_width,
            effect_hdi=tel.effect_hdi,
            target_ri_width=run_req.target_ri_width,
        )

        # 5. ACE Atomic KB Updates (STRICTLY blocked if blind audit failed or paradigm anomaly!)
        ace_count = 0
        anomaly_id: Optional[str] = None
        if verdict == VerdictCode.PARADIGM_ANOMALY:
            min_ppc = min(tel.ppc_pvals_mechanistic.values(), default=0.0)
            anom = self.kb.t2.record_anomaly(
                m5_ctx,
                AnomalyResidual(
                    hypothesis_set_id=hset.hypothesis_set_id,
                    description=(
                        f"M5 检出范式异常：全部机理假设 PPC 失配 (min p={min_ppc:.4f}) "
                        f"且存在结构性残差/冲突，需回退 M1 排查潜调节变量。"
                    ),
                    ppc_pvalue=min_ppc,
                    bf_conflict=max_bf_conflict,
                ),
            )
            anomaly_id = anom.anomaly_id
        elif blind_report.all_passed:
            # Apply ACE atomic empirical updates to T1 edges
            for eid, upd in tel.empirical_edge_updates.items():
                if eid in t1_before.edges and t1_before.edges[eid].active:
                    self.kb.t1.apply_operation(
                        m5_ctx,
                        ACEOperation(
                            op_type=ACEOperationType.APPLY_EMPIRICAL_EDGE_UPDATE,
                            payload={"edge_id": eid, **upd},
                            reason=f"M5 audited empirical update from {tel.telemetry_id}",
                        ),
                    )
                    ace_count += 1

            # Apply ACE atomic empirical proportion update to active ParameterCluster
            if tel.empirical_proportion_counts:
                for cl in t1_before.active_clusters():
                    if len(cl.emp_counts) == len(tel.empirical_proportion_counts):
                        self.kb.t1.apply_operation(
                            m5_ctx,
                            ACEOperation(
                                op_type=ACEOperationType.APPLY_EMPIRICAL_PROPORTION_UPDATE,
                                payload={
                                    "cluster_id": cl.cluster_id,
                                    "emp_counts_delta": tel.empirical_proportion_counts,
                                },
                                reason=f"M5 audited proportion update from {tel.telemetry_id}",
                            ),
                        )
                        ace_count += 1

            # Tag severely conflicting literature in T3 (BF_conflict > 20) without deleting provenance
            t1_after = self.kb.t1.replay(m5_ctx)
            max_bf_conflict = max((e.bf_conflict for e in t1_after.active_edges()), default=max_bf_conflict)
            for e in t1_after.active_edges():
                if e.bf_conflict > 20.0:
                    for sid in e.supporting_source_ids:
                        try:
                            self.kb.t3.tag_source(anchor_ctx, sid, CONFLICT_DOMAIN_TAG)
                        except KeyError:
                            pass

        # 6. Append audit score to T2 & update M1 stagnation tracker
        self.kb.t2.append_audit_score(
            m5_ctx,
            hset.hypothesis_set_id,
            {
                "telemetry_id": tel.telemetry_id,
                "verdict": verdict.value,
                "posterior_probs": post_probs,
                "bf_best_vs_null": bf_best_null,
                "realized_kl_bits": realized_kl,
                "blind_audit_passed": blind_report.all_passed,
            },
        )
        if parent_obj is not None:
            self.m1_tracker.record_kl_outcome(parent_obj.selected_subgraph_id, realized_kl=realized_kl)

        route_map = {
            VerdictCode.CONVERGED_SUPPORT: NextRouteAction.DELIVER_CONVERGED_SUPPORT,
            VerdictCode.CONVERGED_FALSIFIED: NextRouteAction.DELIVER_FALSIFIED_OR_REFRAME,
            VerdictCode.INCONCLUSIVE_CONTINUE: NextRouteAction.CONTINUE_TO_M3,
            VerdictCode.PARADIGM_ANOMALY: NextRouteAction.REENTER_M1_ANOMALY,
            VerdictCode.BUDGET_EXHAUSTED_PARTIAL: NextRouteAction.DELIVER_BUDGET_EXHAUSTED,
        }

        t1_final = self.kb.t1.replay(m5_ctx)
        avg_u = (
            sum(e.opinion_u for e in t1_final.active_edges()) / len(t1_final.active_edges())
            if t1_final.active_edges()
            else 0.5
        )
        out = M5AuditOutcome(
            project_id=self.kb.project_id,
            telemetry_id=tel.telemetry_id,
            hypothesis_set_id=hset.hypothesis_set_id,
            verdict=verdict,
            next_route=route_map[verdict],
            posterior_probs=post_probs,
            bf_best_vs_second=bf_best_2nd,
            bf_best_vs_null=bf_best_null,
            realized_kl_bits=realized_kl,
            max_bf_conflict_rmap=round(max_bf_conflict, 4),
            blind_audit=blind_report,
            explanation_markdown=explanation_md,
            ace_ops_applied_count=ace_count,
            anomaly_recorded_id=anomaly_id,
            remaining_uncertainty_summary={
                "mean_edge_u": round(avg_u, 4),
                "max_ri_hdi_width": tel.max_ri_hdi_width,
                "budget_remaining": run_req.budget_remaining,
                "ri_estimates": [r.model_dump() for r in tel.ri_estimates],
            },
        )
        ahash = canonical_hash(out.model_dump(mode="json", exclude={"audit_hash", "created_at"}))
        finalized = out.model_copy(update={"audit_hash": ahash})

        self.audit_store.save(finalized)
        self.kb.ledger.append(
            stream=M5_STREAM,
            actor_role=ModuleRole.M5.value,
            event_type="AUDIT_AND_VERDICT",
            payload={
                "audit_id": finalized.audit_id,
                "telemetry_id": finalized.telemetry_id,
                "verdict": finalized.verdict.value,
                "next_route": finalized.next_route.value,
                "blind_audit_passed": finalized.blind_audit.all_passed,
                "ace_ops_applied": finalized.ace_ops_applied_count,
                "audit_hash": finalized.audit_hash,
            },
        )
        return finalized
