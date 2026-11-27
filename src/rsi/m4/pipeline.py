"""M4 Isolated Execution Pipeline & Host-Signed Tamper-Proof Telemetry Recorder."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Dict, List, Optional

from rsi.anchor.camel_guard import CaMeLGuard
from rsi.anchor.ledger import canonical_hash
from rsi.config import RSISettings
from rsi.kb.manager import KnowledgeBase
from rsi.m1.stagnation import StagnationTracker
from rsi.m2.prior_sandbox import read_preregistered_program
from rsi.m3.pipeline import M3_STREAM, ProtocolStore, verify_preregistration
from rsi.m3.schemas import SignedEmpiricalProtocol
from rsi.m4.adapters import (
    CodeSimSandboxAdapter,
    EmpiricalChannelAdapter,
    OfflineDataQueryAdapter,
    SurveyDCEDispatchAdapter,
)
from rsi.m4.schemas import M4RunRequest, SignedEmpiricalTelemetry
from rsi.m4.computational import execute_computational_experiment
from rsi.types import ActionKind, CallerContext, EvidenceScope, HypothesisRole, ModuleRole, ResourceKind

M4_STREAM = "M4_TELEMETRY"


class MissingProtocolError(RuntimeError):
    """Raised when M4 is invoked without a signed M3 protocol."""


class TelemetryStore:
    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS m4_telemetry (
                    telemetry_id TEXT PRIMARY KEY,
                    protocol_id TEXT NOT NULL,
                    status TEXT NOT NULL,
                    host_signature_hash TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    executed_at TEXT NOT NULL
                )
                """
            )

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        return conn

    def save(self, tel: SignedEmpiricalTelemetry) -> SignedEmpiricalTelemetry:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO m4_telemetry (
                    telemetry_id, protocol_id, status, host_signature_hash, payload_json, executed_at
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    tel.telemetry_id,
                    tel.protocol_id,
                    tel.status,
                    tel.host_signature_hash,
                    tel.model_dump_json(),
                    tel.executed_at,
                ),
            )
        return tel

    def list_telemetry(self) -> List[SignedEmpiricalTelemetry]:
        with self._connect() as conn:
            rows = conn.execute("SELECT payload_json FROM m4_telemetry ORDER BY rowid ASC").fetchall()
        return [SignedEmpiricalTelemetry.model_validate_json(r["payload_json"]) for r in rows]

    def get_latest(self) -> Optional[SignedEmpiricalTelemetry]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT payload_json FROM m4_telemetry ORDER BY rowid DESC LIMIT 1"
            ).fetchone()
        return SignedEmpiricalTelemetry.model_validate_json(row["payload_json"]) if row else None


def compute_host_telemetry_signature(tel: SignedEmpiricalTelemetry) -> str:
    """Deterministic host anchor signature over telemetry payload (verified by M5 before trusting logs)."""
    material = tel.model_dump(mode="json", exclude={"host_signature_hash"})
    return canonical_hash(material)


class M4IsolatedExecutionPipeline:
    """Executes signed M3 protocols under strict ModuleRole.M4 isolation; Host Anchor signs telemetry."""

    def __init__(self, kb: KnowledgeBase) -> None:
        self.kb = kb
        self.protocol_store = ProtocolStore(self.kb.db_path)
        self.telemetry_store = TelemetryStore(self.kb.db_path)
        self.adapters: Dict[str, EmpiricalChannelAdapter] = {
            "OFFLINE_DATA_QUERY": OfflineDataQueryAdapter(),
            "SURVEY_DCE_DISPATCH": SurveyDCEDispatchAdapter(),
            "CODE_SIM_SANDBOX": CodeSimSandboxAdapter(),
        }

    @classmethod
    def from_settings(cls, settings: RSISettings, project_id: str) -> "M4IsolatedExecutionPipeline":
        kb = KnowledgeBase(project_id=project_id, project_dir=settings.project_dir(project_id))
        return cls(kb=kb)

    def _resolve_protocol(self, protocol_id: Optional[str]) -> SignedEmpiricalProtocol:
        if protocol_id:
            for p in self.protocol_store.list_protocols():
                if p.protocol_id == protocol_id:
                    return p
            raise MissingProtocolError(f"未找到 M3 签名协议: {protocol_id}")
        latest = self.protocol_store.get_latest()
        if latest is None:
            raise MissingProtocolError("尚未生成 M3 签名实证方案，禁止执行 M4。")
        return latest

    def run(self, req: Optional[M4RunRequest] = None) -> SignedEmpiricalTelemetry:
        run_req = req or M4RunRequest()
        m4_ctx = CallerContext(role=ModuleRole.M4)
        anchor_ctx = CallerContext(role=ModuleRole.ANCHOR)

        # CaMeL check: M4 is only permitted sandbox execution + read-only vault access
        CaMeLGuard.assert_allowed(m4_ctx, ResourceKind.CODE_EXECUTION, ActionKind.EXECUTE_SANDBOX)

        # Host Anchor resolves metadata needed to dispatch the signed protocol (M4 itself never reads KB)
        protocol = self._resolve_protocol(run_req.protocol_id)
        hsets = self.kb.t2.list_hypothesis_sets(anchor_ctx)
        hset = next((h for h in hsets if h.hypothesis_set_id == protocol.hypothesis_set_id), None)
        expected = canonical_hash(protocol.model_dump(mode="json", exclude={"protocol_hash", "created_at"}))
        registered = any(ev.payload.get("protocol_hash") == expected and
                         ev.payload.get("protocol_id") == protocol.protocol_id
                         for ev in self.kb.ledger.list_events(stream=M3_STREAM))
        if (expected != protocol.protocol_hash or not registered or hset is None or
                protocol.preregistration_hash != hset.preregistration_hash):
            raise MissingProtocolError("M3 协议签名、预注册或反方审查记录未通过。")
        verify_preregistration(self.kb, hset)
        design = protocol.selected_design
        declared = (hset.dedup_summary.get("probe") or {}).get("response_mode", "categorical")
        if design.execution_spec.get("response_mode", "categorical") != declared:
            raise MissingProtocolError("M3 与 M2 对同一组候选声明了不同的预测样本空间。")
        try:
            programs = {h.hid: read_preregistered_program(self.kb.project_dir, h)
                        for h in hset.competing_hypotheses}
        except (ValueError, OSError) as exc:
            raise MissingProtocolError(str(exc)) from exc
        signed_dataset = design.execution_spec.get("dataset_id")
        if run_req.dataset_id and run_req.dataset_id != signed_dataset:
            raise MissingProtocolError("请求的数据集与 M3 签名方案不一致。")
        effective_req = run_req.model_copy(update={"dataset_id": signed_dataset})
        null_h = next((h for h in hset.competing_hypotheses if h.role == HypothesisRole.NULL_BASELINE), hset.competing_hypotheses[0])
        parent_obj = next(
            (o for o in StagnationTracker(self.kb.db_path).list_objectives() if o.objective_id == protocol.parent_objective_id),
            None,
        )
        target_edges = list(parent_obj.minimal_sufficient_edge_ids) if parent_obj else []
        if ({"computational_experiment", "python_experiment"} & design.execution_spec.keys()
                and design.channel in {"CODE_SIM_SANDBOX", "OFFLINE_DATA_QUERY"}):
            try:
                raw_out = execute_computational_experiment(
                    self.kb.project_dir, m4_ctx, protocol, programs, self.kb.vault, effective_req,
                    null_hid=null_h.hid, target_edge_ids=target_edges,
                )
            except (ValueError, TypeError, ArithmeticError, OSError, KeyError) as exc:
                raw_out = {"status":"PROTOCOL_INFEASIBLE", "evidence_scope": EvidenceScope.IN_SILICO, "infeasible_reason":str(exc),
                           "guard_checks":[{"check_name":"computational_experiment", "passed":False, "detail":str(exc)}]}
        else:
            raw_out = self.adapters[design.channel].execute(m4_ctx, protocol, programs, self.kb.vault, effective_req)

        default_scope = EvidenceScope.IN_SILICO if design.channel == "CODE_SIM_SANDBOX" else EvidenceScope.EMPIRICAL
        unsigned = SignedEmpiricalTelemetry(
            project_id=self.kb.project_id,
            protocol_id=protocol.protocol_id,
            protocol_hash=protocol.protocol_hash,
            hypothesis_set_id=protocol.hypothesis_set_id,
            preregistration_hash=protocol.preregistration_hash,
            channel=protocol.selected_design.channel,
            evidence_scope=raw_out.get("evidence_scope", default_scope),
            status=raw_out["status"],  # type: ignore[arg-type]
            infeasible_reason=raw_out.get("infeasible_reason"),  # type: ignore[arg-type]
            dataset_id=raw_out.get("dataset_id"),  # type: ignore[arg-type]
            dataset_sha256=raw_out.get("dataset_sha256"),  # type: ignore[arg-type]
            n_train=int(raw_out.get("n_train", 0)),  # type: ignore[arg-type]
            n_holdout=int(raw_out.get("n_holdout", 0)),  # type: ignore[arg-type]
            seeds_used=raw_out.get("seeds_used", []),
            guard_checks=raw_out.get("guard_checks", []),  # type: ignore[arg-type]
            cost_spent=protocol.selected_design.cost if raw_out["status"] == "EXECUTED" else 0.0,
            per_hypothesis_log_likelihoods=raw_out.get("per_hypothesis_log_likelihoods", {}),  # type: ignore[arg-type]
            ppc_pvals_mechanistic=raw_out.get("ppc_pvals_mechanistic", {}),  # type: ignore[arg-type]
            has_structured_residual=bool(raw_out.get("has_structured_residual", False)),
            ri_estimates=raw_out.get("ri_estimates", []),  # type: ignore[arg-type]
            max_ri_hdi_width=raw_out.get("max_ri_hdi_width"),  # type: ignore[arg-type]
            top3_rank_stability_prob=raw_out.get("top3_rank_stability_prob"),  # type: ignore[arg-type]
            rank_stability_passed=bool(raw_out.get("rank_stability_passed", True)),
            effect_hdi=raw_out.get("effect_hdi"),  # type: ignore[arg-type]
            empirical_edge_updates=raw_out.get("empirical_edge_updates", {}),  # type: ignore[arg-type]
            empirical_proportion_counts=raw_out.get("empirical_proportion_counts", []),  # type: ignore[arg-type]
            metrics=raw_out.get("metrics", {}),  # type: ignore[arg-type]
        )

        # Host Anchor directly signs and writes telemetry into ImmutableEventLedger (0% unsigned logs!)
        sig = compute_host_telemetry_signature(unsigned)
        signed = unsigned.model_copy(update={"host_signature_hash": sig})
        self.telemetry_store.save(signed)
        self.kb.ledger.append(
            stream=M4_STREAM,
            actor_role=ModuleRole.ANCHOR.value,
            event_type="HOST_SIGNED_TELEMETRY",
            payload={
                "telemetry_id": signed.telemetry_id,
                "protocol_id": signed.protocol_id,
                "status": signed.status,
                "cost_spent": signed.cost_spent,
                "host_signature_hash": signed.host_signature_hash,
            },
        )
        return signed
