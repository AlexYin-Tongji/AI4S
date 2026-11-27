"""M5 Independent Audit, Five-State Cognitive Verdict & ACE Atomic KB Refinement Pipeline."""

from __future__ import annotations

import math
import sqlite3
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from scipy.special import logsumexp

from rsi.anchor.ledger import canonical_hash
from rsi.anchor.math_engine import decide_five_state_verdict
from rsi.config import RSISettings
from rsi.evolve.trace_store import InnerLoopDiagnosticTrace, MetaTraceStore
from rsi.kb.manager import KnowledgeBase
from rsi.kb.models import (
    ACEOperation,
    ACEOperationType,
    AnomalyResidual,
    ExperimentRef,
    HypothesisSet,
    ResearchIssue,
)
from rsi.kb.t3_cold_pool import CONFLICT_DOMAIN_TAG
from rsi.llm.gateway import LLMGateway
from rsi.m1.schemas import ConvergenceTrack
from rsi.m1.stagnation import StagnationTracker
from rsi.m4.pipeline import M4_STREAM, TelemetryStore, compute_host_telemetry_signature
from rsi.m4.schemas import SignedEmpiricalTelemetry
from rsi.m3.pipeline import verify_preregistration
from rsi.m5.auditor import SingleClaimBlindAuditor
from rsi.m5.schemas import (
    BlindAuditReport,
    M5AuditOutcome,
    M5RunRequest,
    NextRouteAction,
)
from rsi.types import (
    CallerContext,
    EvidenceScope,
    HypothesisRole,
    HypothesisStatus,
    IssueKind,
    IssueStatus,
    ModuleRole,
    VerdictCode,
)

M5_STREAM = "M5_AUDIT"
OBSERVED_SOURCES = {"real_uploaded_csv", "public_observed_csv"}
SIMULATION_SOURCES = {"preregistered_model_simulation", "computational_experiment"}
IN_SILICO_SCORED_MODES = frozenset({"in_silico_prediction_vs_simulation", "in_silico_mechanism_ablation"})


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
    post = {h: math.exp(log_unnorm[h] - log_z) for h in hids}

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

    def __init__(
        self,
        kb: KnowledgeBase,
        llm: LLMGateway,
        trace_store: Optional[MetaTraceStore] = None,
    ) -> None:
        self.kb = kb
        self.llm = llm
        self.trace_store = trace_store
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
        trace_store = MetaTraceStore(settings.data_dir / "meta_evolution.sqlite3", kb.project_dir)
        return cls(
            kb=kb,
            llm=llm or LLMGateway.from_settings(settings),
            trace_store=trace_store,
        )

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

    def _archive_audit(self, outcome: M5AuditOutcome) -> M5AuditOutcome:
        digest = canonical_hash(outcome.model_dump(mode="json", exclude={"audit_hash", "created_at"}))
        receipt = outcome.model_copy(update={"audit_hash": digest})
        self.kb.ledger.append(
            stream=M5_STREAM, actor_role=ModuleRole.M5.value, event_type="AUDIT_AND_VERDICT",
            payload={"audit_id": receipt.audit_id, "telemetry_id": receipt.telemetry_id,
                     "verdict": receipt.verdict.value, "next_route": receipt.next_route.value,
                     "blind_audit_passed": receipt.blind_audit.all_passed,
                     "ace_ops_applied": receipt.ace_ops_applied_count, "audit_hash": receipt.audit_hash},
        )
        return self.audit_store.save(receipt)

    def verify_audit_signature(self, audit: M5AuditOutcome) -> None:
        digest = canonical_hash(audit.model_dump(mode="json", exclude={"audit_hash", "created_at"}))
        signed = any(e.payload.get("audit_id") == audit.audit_id and e.payload.get("audit_hash") == digest
                     for e in self.kb.ledger.list_events(stream=M5_STREAM))
        if digest != audit.audit_hash or not signed:
            raise UnsignedTelemetryError("已有审计记录与签名账本不一致。")

    def cached_audit(self, tel: SignedEmpiricalTelemetry) -> Optional[M5AuditOutcome]:
        previous = next((a for a in reversed(self.audit_store.list_audits())
                         if a.telemetry_id == tel.telemetry_id), None)
        if previous is None:
            return None
        # Older releases saved infeasibility notices without an audit ledger receipt. Recreate
        # these notices from signed M4 telemetry; they contained no scores or empirical updates.
        if (tel.status == "PROTOCOL_INFEASIBLE" and previous.next_route in
                (NextRouteAction.FALLBACK_M3_INFEASIBLE, NextRouteAction.FALLBACK_M1_CHANNEL)
                and not any(e.payload.get("audit_id") == previous.audit_id
                            for e in self.kb.ledger.list_events(stream=M5_STREAM))):
            return None
        self.verify_audit_signature(previous)
        return previous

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
        if hset.preregistration_hash != tel.preregistration_hash:
            raise UnsignedTelemetryError("遥测记录引用的预注册签名与 T2 不一致。")
        return tel, hset

    def _prior_observations(self, tel: SignedEmpiricalTelemetry) -> tuple[list[SignedEmpiricalTelemetry], bool]:
        """Pool scores only for observable, disjoint holdout units under the same preregistration."""
        current_units = set(tel.metrics.get("holdout_unit_hashes", []))
        current_participants = current_units.union(tel.metrics.get("train_unit_hashes", []))
        used_units = set(current_participants)
        seen_files = set()
        selected = []
        current_tasks = Counter(tel.metrics.get("observed_task_hashes", []))
        receipts = {a.telemetry_id: a for a in self.audit_store.list_audits()}
        signed_audits = {(e.payload.get("audit_id"), e.payload.get("audit_hash"))
                         for e in self.kb.ledger.list_events(stream=M5_STREAM)}
        for previous in self.telemetry_store.list_telemetry():
            audit = receipts.get(previous.telemetry_id)
            if (audit is None or previous.status != "EXECUTED" or
                    previous.metrics.get("data_source") not in OBSERVED_SOURCES or
                    previous.metrics.get("model_scoring") != "held_out_predictive_log_score"):
                continue
            self.verify_telemetry_signature(previous)
            # Re-scoring the same file cannot supply independent evidence even with a new split.
            units = set(previous.metrics.get("holdout_unit_hashes", []))
            previous_participants = units.union(previous.metrics.get("train_unit_hashes", []))
            records_hash = tel.metrics.get("observed_records_sha256")
            previous_tasks = Counter(previous.metrics.get("observed_task_hashes", []))
            if (tel.dataset_sha256 == previous.dataset_sha256 or current_participants.intersection(previous_participants)
                    or (records_hash and records_hash == previous.metrics.get("observed_records_sha256"))
                    or (current_tasks and previous_tasks and
                        (current_tasks <= previous_tasks or previous_tasks <= current_tasks))):
                return [], True
            if (previous.preregistration_hash != tel.preregistration_hash or not current_units or not units or
                    previous_participants.intersection(used_units) or
                    not previous.dataset_sha256 or previous.dataset_sha256 in seen_files or
                    not audit.blind_audit.all_passed):
                continue
            if (canonical_hash(audit.model_dump(mode="json", exclude={"audit_hash", "created_at"})) != audit.audit_hash
                    or (audit.audit_id, audit.audit_hash) not in signed_audits):
                raise UnsignedTelemetryError("历史证据的 M5 审计记录与账本不一致，无法累积评分。")
            selected.append(previous)
            seen_files.add(previous.dataset_sha256)
            used_units.update(previous_participants)
        return selected, False

    def _prior_in_silico_observations(self, tel: SignedEmpiricalTelemetry) -> tuple[list[SignedEmpiricalTelemetry], bool]:
        """Pool scores only across disjoint computational condition sets under the same preregistration."""
        current_conds = set(tel.metrics.get("computational_condition_hashes", []))
        if not current_conds:
            return [], False
        used_conds = set(current_conds)
        selected: list[SignedEmpiricalTelemetry] = []
        receipts = {a.telemetry_id: a for a in self.audit_store.list_audits()}
        signed_audits = {
            (e.payload.get("audit_id"), e.payload.get("audit_hash"))
            for e in self.kb.ledger.list_events(stream=M5_STREAM)
        }
        for previous in self.telemetry_store.list_telemetry():
            if previous.telemetry_id == tel.telemetry_id:
                continue
            audit = receipts.get(previous.telemetry_id)
            if (
                audit is None
                or previous.status != "EXECUTED"
                or previous.preregistration_hash != tel.preregistration_hash
                or previous.metrics.get("data_source") != "computational_experiment"
                or previous.metrics.get("model_scoring") not in IN_SILICO_SCORED_MODES
            ):
                continue
            self.verify_telemetry_signature(previous)
            prev_conds = set(previous.metrics.get("computational_condition_hashes", []))
            if not prev_conds:
                continue
            if current_conds <= prev_conds or prev_conds <= current_conds:
                return [], True
            if prev_conds.intersection(used_conds) or not audit.blind_audit.all_passed:
                continue
            if (
                canonical_hash(audit.model_dump(mode="json", exclude={"audit_hash", "created_at"})) != audit.audit_hash
                or (audit.audit_id, audit.audit_hash) not in signed_audits
            ):
                raise UnsignedTelemetryError("历史仿真证据的 M5 审计记录与账本不一致，无法累积评分。")
            selected.append(previous)
            used_conds.update(prev_conds)
        return selected, False

    async def run(self, req: Optional[M5RunRequest] = None) -> M5AuditOutcome:
        run_req = req or M5RunRequest()
        m5_ctx = CallerContext(role=ModuleRole.M5)
        anchor_ctx = CallerContext(role=ModuleRole.ANCHOR)

        ledger_check = self.kb.ledger.verify_chain_integrity()
        if not ledger_check.ok:
            raise UnsignedTelemetryError(f"账本完整性检查失败，事件序号 {ledger_check.broken_seq}。")
        tel, hset = self._resolve_telemetry_and_hset(m5_ctx, run_req.telemetry_id)
        verify_preregistration(self.kb, hset)
        parent_obj = next((o for o in self.m1_tracker.list_objectives()
                           if o.objective_id == hset.parent_objective_id and
                           o.objective_hash == hset.parent_objective_hash), None)
        if (parent_obj is None or canonical_hash(parent_obj.model_dump(
                mode="json", exclude={"objective_hash", "created_at"})) != parent_obj.objective_hash):
            raise UnsignedTelemetryError("无法核对预注册所引用的 M1 研究问题。")
        source = tel.metrics.get("data_source")
        in_silico_scored = (
            source == "computational_experiment"
            and tel.metrics.get("model_scoring") in IN_SILICO_SCORED_MODES
            and bool(tel.per_hypothesis_log_likelihoods)
        )
        unscored_simulation = (source in SIMULATION_SOURCES) and not in_silico_scored
        evidence_scope = (
            EvidenceScope.IN_SILICO
            if (source in SIMULATION_SOURCES or tel.evidence_scope == EvidenceScope.IN_SILICO)
            else EvidenceScope.EMPIRICAL
        )
        if tel.status == "EXECUTED" and source not in SIMULATION_SOURCES and (
            source not in OBSERVED_SOURCES or not tel.dataset_sha256 or
            tel.metrics.get("model_scoring") != "held_out_predictive_log_score"
        ):
            raise UnsignedTelemetryError("旧版或来源不明的遥测缺少真实观测评分记录，请重新执行签名实验。")
        previous = self.cached_audit(tel)
        if previous is not None:
            return previous

        if tel.status == "EXECUTED" and not unscored_simulation:
            history, reused = (
                self._prior_in_silico_observations(tel)
                if in_silico_scored
                else self._prior_observations(tel)
            )
        else:
            history, reused = [], False
        if tel.status == "PROTOCOL_INFEASIBLE" or reused:
            attempts = []
            for attempt in self.telemetry_store.list_telemetry():
                if attempt.hypothesis_set_id == tel.hypothesis_set_id:
                    attempts.append(attempt)
                if attempt.telemetry_id == tel.telemetry_id:
                    break
            repeated_failure = len(attempts) >= 2 and all(
                attempt.channel == tel.channel and attempt.status == "PROTOCOL_INFEASIBLE" for attempt in attempts[-2:]
            )
            route = (
                NextRouteAction.FALLBACK_M1_CHANNEL
                if repeated_failure
                else NextRouteAction.FALLBACK_M3_INFEASIBLE
            )
            if reused:
                route = (
                    NextRouteAction.CONTINUE_TO_M3
                    if in_silico_scored
                    else NextRouteAction.REQUEST_NEW_OBSERVATIONS
                )
                reason = (
                    "此组仿真条件与历史已审计条件完全重复，不增加新信息，请设计新参数区间。"
                    if in_silico_scored
                    else "此观测文件或其中的留出样本已用于该组预注册假设。再次评分不增加证据，需改用独立样本。"
                )
            else:
                reason = f"M4 实验条件不可行：{tel.infeasible_reason}"
            out = M5AuditOutcome(
                project_id=self.kb.project_id,
                telemetry_id=tel.telemetry_id,
                hypothesis_set_id=hset.hypothesis_set_id,
                verdict=VerdictCode.INCONCLUSIVE_CONTINUE,
                evidence_scope=evidence_scope,
                next_route=route,
                blind_audit=BlindAuditReport(
                    all_passed=False, total_claims=0, supported_count=0, unsupported_count=0, contradicted_count=0
                ),
                explanation_markdown=reason,
                remaining_uncertainty_summary={"evidence_reused": reused},
            )
            return self._archive_audit(out)

        # 1. Deterministic Bayesian model update
        null_h = next(
            (h for h in hset.competing_hypotheses if h.role == HypothesisRole.NULL_BASELINE),
            hset.competing_hypotheses[0],
        )
        prior_w = {h.hid: h.prior_weight for h in hset.competing_hypotheses}
        if not unscored_simulation and set(tel.per_hypothesis_log_likelihoods) != set(prior_w):
            raise UnsignedTelemetryError("留出或仿真评分缺少已预注册模型。")
        previous_scores = {hid: 0.0 for hid in prior_w}
        for previous_tel in history:
            if set(previous_tel.per_hypothesis_log_likelihoods) != set(prior_w):
                raise UnsignedTelemetryError("历史评分缺少已预注册模型。")
            for hid, score in previous_tel.per_hypothesis_log_likelihoods.items():
                previous_scores[hid] += score
        prior_log_scores = {hid: math.log(weight) + previous_scores[hid] for hid, weight in prior_w.items()}
        log_normalizer = float(logsumexp(list(prior_log_scores.values())))
        prior_log_probs = {hid: value - log_normalizer for hid, value in prior_log_scores.items()}
        if run_req.prior_weights_override is not None and not unscored_simulation:
            supplied = run_req.prior_weights_override
            if set(supplied) != set(prior_w) or any(
                not math.isclose(supplied[h], math.exp(prior_log_probs[h]), abs_tol=1e-6) for h in prior_w
            ):
                raise UnsignedTelemetryError("指定的先验权重与可核验、无重复的记录不符。")
        scores = {h: ll + previous_scores[h] for h, ll in tel.per_hypothesis_log_likelihoods.items()}
        post_probs, bf_best_2nd, bf_best_null, realized_kl = compute_bayesian_model_update(
            prior_weights=prior_w, log_likelihoods=scores,
            null_hid=null_h.hid,
        )
        if unscored_simulation:
            post_probs = {}
            realized_kl = 0.0
        elif history:
            realized_kl = max(0.0, sum(p * (math.log(p) - prior_log_probs[h]) / math.log(2)
                                      for h, p in post_probs.items() if p > 0))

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
                scored_telemetry_ids=[item.telemetry_id for item in (*history, tel)] if not unscored_simulation else [],
            )
            explanation_md = draft.summary_markdown
            blind_report = await self.auditor.verify_claims_independently(
                hset=hset,
                telemetry=tel,
                posterior_probs=post_probs,
                claims=draft.atomic_claims,
                rewrite_rounds_used=rewrite_idx,
                scored_telemetry_ids=[item.telemetry_id for item in (*history, tel)] if not unscored_simulation else [],
                bayes_factors=({"bf_best_vs_null": bf_best_null, "bf_best_vs_second": bf_best_2nd}
                               if not unscored_simulation else {}),
            )
            if blind_report.all_passed:
                # The explainer can otherwise put extra unreviewed claims in its prose.
                explanation_md = "\n".join(f"- {claim.claim_text}" for claim in blind_report.verdicts)
                break
            bad_lines = [
                f"- [{v.status}] {v.claim_text} (reason: {v.reason})"
                for v in blind_report.verdicts
                if v.status != "SUPPORTED"
            ]
            rewrite_feedback = "\n".join(bad_lines)

        if not blind_report.all_passed:
            explanation_md = "解释草稿未通过独立逐条核验，未采纳为研究结论。请查看盲审记录中的主张、判定和依据。"
        elif in_silico_scored:
            explanation_md = (
                "【仿真内验证结论 · IN_SILICO】以下结论在已声明的仿真模型公理与参数空间内成立，尚未经真实世界观测数据验证。\n\n"
                + explanation_md
            )
        elif unscored_simulation:
            kind = "数值实验" if source == "computational_experiment" else "模型条件预测比较"
            explanation_md = f"本轮为{kind}，结论限于所执行的实验条件。\n\n" + explanation_md

        # 3. Preview rMAP conflict factor from T1 current state
        t1_before = self.kb.t1.replay(m5_ctx)
        max_bf_conflict = max((e.bf_conflict for e in t1_before.active_edges()), default=1.0)

        # Determine paradigm track from parent M1 Objective
        track = parent_obj.convergence_track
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
            ppc_pvals_mechanistic={h: p for h, p in tel.ppc_pvals_mechanistic.items() if h != null_h.hid},
            has_structured_residual=tel.has_structured_residual,
            bf_conflict_rmap=max_bf_conflict,
            budget_remaining=run_req.budget_remaining,
            min_next_cost=run_req.min_next_cost,
            audit_passed=blind_report.all_passed,
            max_ri_hdi_width=tel.max_ri_hdi_width,
            effect_hdi=tel.effect_hdi,
            target_ri_width=run_req.target_ri_width,
            rank_stability_ok=tel.rank_stability_passed,
            iterations_remaining=run_req.iterations_remaining,
        )

        # 5. ACE Atomic KB Updates (STRICTLY blocked if blind audit failed or paradigm anomaly!)
        budget_depleted = run_req.budget_remaining <= 0 or run_req.budget_remaining < run_req.min_next_cost
        if verdict in (VerdictCode.CONVERGED_SUPPORT, VerdictCode.CONVERGED_FALSIFIED) and (
            not blind_report.all_passed or
            (verdict == VerdictCode.CONVERGED_SUPPORT and verdict_paradigm == "STRUCTURAL_CAUSAL"
             and tel.effect_hdi is None)
        ):
            verdict = (VerdictCode.BUDGET_EXHAUSTED_PARTIAL if budget_depleted
                       or run_req.iterations_remaining == 0 else VerdictCode.INCONCLUSIVE_CONTINUE)
        ace_count = 0
        anomaly_id: Optional[str] = None
        if unscored_simulation:
            verdict = (VerdictCode.BUDGET_EXHAUSTED_PARTIAL if budget_depleted
                       or run_req.iterations_remaining == 0 else VerdictCode.INCONCLUSIVE_CONTINUE)
        elif verdict == VerdictCode.PARADIGM_ANOMALY:
            min_ppc = min(tel.ppc_pvals_mechanistic.values(), default=0.0)
            anom = self.kb.t2.record_anomaly(
                m5_ctx,
                AnomalyResidual(
                    hypothesis_set_id=hset.hypothesis_set_id,
                    description=(
                        f"M5 检出范式异常 ({evidence_scope.value})：全部机理假设 PPC 失配 (min p={min_ppc:.4f}) "
                        f"且存在结构性残差/冲突，需回退 M1 排查潜调节变量。"
                    ),
                    ppc_pvalue=min_ppc,
                    bf_conflict=max_bf_conflict,
                ),
            )
            anomaly_id = anom.anomaly_id
            self.kb.t2.upsert_issue(
                m5_ctx,
                ResearchIssue(
                    issue_id=f"iss_{anom.anomaly_id}",
                    kind=IssueKind.ANOMALY,
                    title=f"范式异常：{parent_obj.selected_subgraph_title[:48]}",
                    summary=anom.description,
                    target_node_ids=list(parent_obj.minimal_sufficient_node_ids),
                    target_edge_ids=list(parent_obj.minimal_sufficient_edge_ids),
                    run_ids=[tel.telemetry_id],
                ),
            )
        elif blind_report.all_passed:
            # Apply ACE atomic edge updates with structured ExperimentRef spatial provenance
            for eid, upd in tel.empirical_edge_updates.items():
                if eid in t1_before.edges and t1_before.edges[eid].active:
                    exp_ref = ExperimentRef(
                        hypothesis_id=hset.hypothesis_set_id,
                        telemetry_id=tel.telemetry_id,
                        evidence_scope=evidence_scope,
                        effect_summary=f"verdict={verdict.value}, BF_null={bf_best_null:.2f}, KL={realized_kl:.3f} bits",
                    )
                    payload = {
                        "edge_id": eid,
                        "evidence_scope": evidence_scope.value,
                        "telemetry_id": tel.telemetry_id,
                        "hypothesis_id": hset.hypothesis_set_id,
                        "experiment_ref": exp_ref.model_dump(mode="json"),
                        **upd,
                    }
                    self.kb.t1.apply_operation(
                        m5_ctx,
                        ACEOperation(
                            op_type=ACEOperationType.APPLY_EMPIRICAL_EDGE_UPDATE,
                            payload=payload,
                            reason=f"M5 audited {evidence_scope.value} update from {tel.telemetry_id}",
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
                                    "evidence_scope": evidence_scope.value,
                                },
                                reason=f"M5 audited {evidence_scope.value} proportion update from {tel.telemetry_id}",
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
                if e.recommend_regime_split:
                    self.kb.t2.upsert_issue(
                        m5_ctx,
                        ResearchIssue(
                            issue_id=f"iss_split_{e.edge_id[:20]}",
                            kind=IssueKind.CONFLICT,
                            title=f"数学引擎建议条件分裂：{e.edge_id}",
                            summary=f"实证更新后冲突度 c={e.conflict_score:.2f} 超过分裂阈值，存在未控调节条件（Regime）。",
                            target_node_ids=[e.source_id, e.target_id],
                            target_edge_ids=[e.edge_id],
                            run_ids=[tel.telemetry_id],
                        ),
                    )

        # 6. Append audit score to T2 & update M1 stagnation tracker
        self.kb.t2.append_audit_score(
            m5_ctx,
            hset.hypothesis_set_id,
            {
                "telemetry_id": tel.telemetry_id,
                "evidence_scope": evidence_scope.value,
                "verdict": verdict.value,
                "posterior_probs": post_probs,
                "bf_best_vs_null": None if unscored_simulation else bf_best_null,
                "realized_kl_bits": realized_kl,
                "blind_audit_passed": blind_report.all_passed,
            },
        )
        if not unscored_simulation:
            self.m1_tracker.record_kl_outcome(parent_obj.selected_subgraph_id, realized_kl=realized_kl)

        route_map = {
            VerdictCode.CONVERGED_SUPPORT: NextRouteAction.DELIVER_CONVERGED_SUPPORT,
            VerdictCode.CONVERGED_FALSIFIED: NextRouteAction.DELIVER_FALSIFIED_OR_REFRAME,
            VerdictCode.INCONCLUSIVE_CONTINUE: NextRouteAction.CONTINUE_TO_M3,
            VerdictCode.PARADIGM_ANOMALY: NextRouteAction.REENTER_M1_ANOMALY,
            VerdictCode.BUDGET_EXHAUSTED_PARTIAL: NextRouteAction.DELIVER_BUDGET_EXHAUSTED,
        }
        if run_req.iterations_remaining == 0 and not budget_depleted:
            route_map[VerdictCode.BUDGET_EXHAUSTED_PARTIAL] = NextRouteAction.DELIVER_ITERATION_LIMIT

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
            evidence_scope=evidence_scope,
            next_route=route_map[verdict],
            posterior_probs=post_probs,
            bf_best_vs_second=None if unscored_simulation else bf_best_2nd,
            bf_best_vs_null=None if unscored_simulation else bf_best_null,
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
                "evidence_source": source,
                "evidence_scope": evidence_scope.value,
                "scored_telemetry_ids": [t.telemetry_id for t in (*history, tel)] if not unscored_simulation else [],
                "scores_pooled_over_disjoint_holdouts": bool(history),
            },
        )
        finalized = self._archive_audit(out)

        # Synchronize V3 HypothesisCards, resolve closed issues/conflicts, and freeze 4-tier epoch checkpoint
        card_status = (
            HypothesisStatus.SUPPORTED
            if verdict == VerdictCode.CONVERGED_SUPPORT
            else (
                HypothesisStatus.REFUTED
                if verdict == VerdictCode.CONVERGED_FALSIFIED
                else HypothesisStatus.INCONCLUSIVE
            )
        )
        for card in self.kb.t2.list_hypothesis_cards(m5_ctx):
            if card.linked_hypothesis_set_id == hset.hypothesis_set_id:
                self.kb.t2.append_hypothesis_audit(
                    m5_ctx,
                    card.hypothesis_id,
                    card_status,
                    {
                        "audit_id": finalized.audit_id,
                        "telemetry_id": tel.telemetry_id,
                        "verdict": verdict.value,
                        "evidence_scope": evidence_scope.value,
                        "summary": finalized.explanation_markdown[:240],
                    },
                )
        if verdict in (VerdictCode.CONVERGED_SUPPORT, VerdictCode.CONVERGED_FALSIFIED) and blind_report.all_passed:
            scoped_edges = set(parent_obj.minimal_sufficient_edge_ids)
            for iss in self.kb.t2.list_issues(m5_ctx, status=IssueStatus.OPEN):
                if iss.issue_id == hset.target_issue_id or (scoped_edges & set(iss.target_edge_ids)):
                    self.kb.t2.resolve_issue(
                        m5_ctx,
                        iss.issue_id,
                        resolved_by_hypothesis_id=hset.hypothesis_set_id,
                        resolved_by_audit_id=finalized.audit_id,
                    )
            for anom in self.kb.t2.list_anomalies(m5_ctx):
                if not anom.resolved and anom.hypothesis_set_id == hset.hypothesis_set_id:
                    self.kb.t2.resolve_anomaly(m5_ctx, anom.anomaly_id, resolved_by_audit_id=finalized.audit_id)
        if blind_report.all_passed and ace_count > 0:
            self.kb.freeze_epoch_snapshot(
                anchor_ctx,
                label=f"KB_audit_{finalized.audit_id}",
                metadata={"audit_id": finalized.audit_id, "verdict": verdict.value, "ace_ops": ace_count},
            )

        # Emit sanitized cross-round diagnostic trace to MetaTraceStore for M6 (Section 3 & Table 7)
        if self.trace_store is not None:
            self.trace_store.save_m5_trace(
                InnerLoopDiagnosticTrace(
                    project_id=self.kb.project_id,
                    audit_id=finalized.audit_id,
                    hypothesis_set_id=finalized.hypothesis_set_id,
                    verdict=finalized.verdict.value,
                    next_route=finalized.next_route.value,
                    realized_kl_bits=finalized.realized_kl_bits,
                    max_bf_conflict_rmap=finalized.max_bf_conflict_rmap,
                    blind_audit_passed=finalized.blind_audit.all_passed,
                    unsupported_or_contradicted_claims=(
                        finalized.blind_audit.unsupported_count + finalized.blind_audit.contradicted_count
                    ),
                    anomaly_recorded=finalized.anomaly_recorded_id is not None,
                    ace_ops_applied=finalized.ace_ops_applied_count,
                )
            )
        return finalized
