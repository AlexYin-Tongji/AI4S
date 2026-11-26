"""M4 Isolated Execution Pipeline & Host-Signed Tamper-Proof Telemetry Recorder."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Dict, List, Optional

from rsi.anchor.camel_guard import CaMeLGuard
from rsi.anchor.ledger import ImmutableEventLedger, canonical_hash
from rsi.config import RSISettings
from rsi.kb.manager import KnowledgeBase
from rsi.m3.pipeline import ProtocolStore
from rsi.m3.schemas import SignedEmpiricalProtocol
from rsi.m4.adapters import (
    CodeSimSandboxAdapter,
    EmpiricalChannelAdapter,
    OfflineDataQueryAdapter,
    SurveyDCEDispatchAdapter,
)
from rsi.m4.schemas import GuardCheckOutcome, M4RunRequest, SignedEmpiricalTelemetry
from rsi.types import ActionKind, CallerContext, ModuleRole, ResourceKind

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
        hypothesis_ids = [h.hid for h in hset.competing_hypotheses] if hset else ["H0", "H1", "H2"]

        t1_state = self.kb.t1.replay(anchor_ctx)
        node_names = {n.node_id: n.name for n in t1_state.active_nodes()}
        factor_names: List[str] = []
        for cl in t1_state.active_clusters():
            factor_names = [node_names.get(fid, fid) for fid in cl.factor_node_ids]
            break
        if not factor_names:
            factor_names = ["综合费用", "快充功率", "桩位空闲率", "设备完好率"]

        # Resolve private dataset ID from vault if not specified
        dataset_id = run_req.dataset_id
        if dataset_id is None and protocol.selected_design.channel == "OFFLINE_DATA_QUERY":
            entries = self.kb.vault.list_entries(m4_ctx)
            if entries:
                dataset_id = entries[-1].dataset_id
        effective_req = run_req.model_copy(update={"dataset_id": dataset_id})

        if effective_req.inject_infeasible:
            raw_out: Dict[str, object] = {
                "status": "PROTOCOL_INFEASIBLE",
                "infeasible_reason": "Injected PROTOCOL_INFEASIBLE fault for fallback testing.",
                "guard_checks": [
                    GuardCheckOutcome(check_name="feasibility_gate", passed=False, detail="Injected fault")
                ],
            }
        else:
            adapter = self.adapters.get(protocol.selected_design.channel)
            if adapter is None:
                raw_out = {
                    "status": "PROTOCOL_INFEASIBLE",
                    "infeasible_reason": f"Unsupported channel: {protocol.selected_design.channel}",
                    "guard_checks": [],
                }
            else:
                raw_out = adapter.execute(
                    m4_ctx=m4_ctx,
                    protocol=protocol,
                    hypothesis_ids=hypothesis_ids,
                    factor_names=factor_names,
                    vault=self.kb.vault,
                    req=effective_req,
                )

        # Build empirical edge updates for T1 edges connected to outcome
        edge_updates: Dict[str, Dict[str, object]] = {}
        if raw_out.get("status") == "EXECUTED":
            n_ho = int(raw_out.get("n_holdout", 40))  # type: ignore[arg-type]
            acc = float(raw_out.get("metrics", {}).get("holdout_accuracy", 0.7))  # type: ignore[union-attr]
            eff_n = min(20, max(10, n_ho // 5))
            eff_k = int(round(eff_n * min(0.95, max(0.55, acc))))
            for e in t1_state.active_edges():
                edge_updates[e.edge_id] = {
                    "k": eff_k,
                    "n": eff_n,
                    "grade_weight": 1.0,
                    "causal_r_delta": [float(eff_k), 0.0, 1.0, 1.0, float(eff_n - eff_k)],
                }

        unsigned = SignedEmpiricalTelemetry(
            project_id=self.kb.project_id,
            protocol_id=protocol.protocol_id,
            protocol_hash=protocol.protocol_hash,
            hypothesis_set_id=protocol.hypothesis_set_id,
            preregistration_hash=protocol.preregistration_hash,
            channel=protocol.selected_design.channel,
            status=raw_out["status"],  # type: ignore[arg-type]
            infeasible_reason=raw_out.get("infeasible_reason"),  # type: ignore[arg-type]
            dataset_id=raw_out.get("dataset_id"),  # type: ignore[arg-type]
            dataset_sha256=raw_out.get("dataset_sha256"),  # type: ignore[arg-type]
            n_train=int(raw_out.get("n_train", 0)),  # type: ignore[arg-type]
            n_holdout=int(raw_out.get("n_holdout", 0)),  # type: ignore[arg-type]
            seeds_used=list(effective_req.seeds),
            guard_checks=raw_out.get("guard_checks", []),  # type: ignore[arg-type]
            cost_spent=protocol.selected_design.cost if raw_out["status"] == "EXECUTED" else 0.0,
            per_hypothesis_log_likelihoods=raw_out.get("per_hypothesis_log_likelihoods", {}),  # type: ignore[arg-type]
            ppc_pvals_mechanistic=raw_out.get("ppc_pvals_mechanistic", {}),  # type: ignore[arg-type]
            has_structured_residual=bool(raw_out.get("has_structured_residual", False)),
            ri_estimates=raw_out.get("ri_estimates", []),  # type: ignore[arg-type]
            max_ri_hdi_width=raw_out.get("max_ri_hdi_width"),  # type: ignore[arg-type]
            effect_hdi=raw_out.get("effect_hdi"),  # type: ignore[arg-type]
            empirical_edge_updates=edge_updates,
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
