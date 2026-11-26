"""T2 Hypothesis & Immutable Preregistration Ledger (conflicts, drafts, SHA-256 locked hypotheses)."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any, Dict, List, Optional

from rsi.anchor.camel_guard import AnchorViolationError, CaMeLGuard
from rsi.anchor.ledger import ImmutableEventLedger, canonical_hash
from rsi.kb.models import (
    AnomalyResidual,
    HypothesisSet,
    ModelingRouteDraft,
    OpenConflict,
)
from rsi.types import ActionKind, CallerContext, ResourceKind


class T2HypothesisLedger:
    """Manages M0 conflicts/modeling drafts and M2/M5 SHA-256 preregistered hypothesis chains."""

    def __init__(self, db_path: Path, ledger: ImmutableEventLedger) -> None:
        self.db_path = db_path
        self.ledger = ledger
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS t2_conflicts (
                    conflict_id TEXT PRIMARY KEY,
                    payload_json TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS t2_route_drafts (
                    route_id TEXT PRIMARY KEY,
                    payload_json TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS t2_hypothesis_sets (
                    hypothesis_set_id TEXT PRIMARY KEY,
                    preregistration_hash TEXT NOT NULL,
                    supersedes_id TEXT,
                    payload_json TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS t2_anomalies (
                    anomaly_id TEXT PRIMARY KEY,
                    payload_json TEXT NOT NULL
                );
                """
            )

    # ---- M0 Drafts (strictly preregistration_hash = None) ----
    def add_open_conflict(self, ctx: CallerContext, conflict: OpenConflict) -> OpenConflict:
        CaMeLGuard.assert_allowed(ctx, ResourceKind.T2_LEDGER, ActionKind.WRITE_DRAFT)
        with self._connect() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO t2_conflicts (conflict_id, payload_json) VALUES (?, ?)",
                (conflict.conflict_id, conflict.model_dump_json()),
            )
        self.ledger.append("T2", ctx.role.value, "UPSERT_OPEN_CONFLICT", conflict.model_dump(mode="json"))
        return conflict

    def add_modeling_route_draft(
        self,
        ctx: CallerContext,
        draft: ModelingRouteDraft,
    ) -> ModelingRouteDraft:
        CaMeLGuard.assert_allowed(ctx, ResourceKind.T2_LEDGER, ActionKind.WRITE_DRAFT)
        CaMeLGuard.assert_m0_t2_draft_invariants(draft.preregistration_hash)
        with self._connect() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO t2_route_drafts (route_id, payload_json) VALUES (?, ?)",
                (draft.route_id, draft.model_dump_json()),
            )
        self.ledger.append("T2", ctx.role.value, "UPSERT_ROUTE_DRAFT", draft.model_dump(mode="json"))
        return draft

    def list_open_conflicts(self, ctx: CallerContext) -> List[OpenConflict]:
        CaMeLGuard.assert_allowed(ctx, ResourceKind.T2_LEDGER, ActionKind.READ)
        with self._connect() as conn:
            rows = conn.execute("SELECT payload_json FROM t2_conflicts ORDER BY conflict_id ASC").fetchall()
        return [OpenConflict.model_validate_json(r["payload_json"]) for r in rows]

    def list_route_drafts(self, ctx: CallerContext) -> List[ModelingRouteDraft]:
        CaMeLGuard.assert_allowed(ctx, ResourceKind.T2_LEDGER, ActionKind.READ)
        with self._connect() as conn:
            rows = conn.execute("SELECT payload_json FROM t2_route_drafts ORDER BY route_id ASC").fetchall()
        return [ModelingRouteDraft.model_validate_json(r["payload_json"]) for r in rows]

    # ---- M2/M5 Preregistered Hypothesis Sets (immutable SHA-256 lock) ----
    def preregister_hypothesis_set(
        self,
        ctx: CallerContext,
        hset: HypothesisSet,
    ) -> HypothesisSet:
        """Validate H0 + normalized priors and lock SHA-256 preregistration hash."""
        CaMeLGuard.assert_allowed(ctx, ResourceKind.T2_LEDGER, ActionKind.WRITE_APPEND)
        CaMeLGuard.assert_t2_preregistration_invariants(
            [h.model_dump(mode="json") for h in hset.competing_hypotheses]
        )
        lock_material = {
            "hypothesis_set_id": hset.hypothesis_set_id,
            "paradigm": hset.paradigm.value,
            "competing_hypotheses": [h.model_dump(mode="json") for h in hset.competing_hypotheses],
            "supersedes_id": hset.supersedes_id,
            "parent_objective_id": hset.parent_objective_id,
            "parent_objective_hash": hset.parent_objective_hash,
        }
        prereg_hash = canonical_hash(lock_material)
        locked = hset.model_copy(update={"preregistration_hash": prereg_hash})

        with self._connect() as conn:
            existing = conn.execute(
                "SELECT 1 FROM t2_hypothesis_sets WHERE hypothesis_set_id = ?",
                (locked.hypothesis_set_id,),
            ).fetchone()
            if existing is not None:
                raise AnchorViolationError(
                    f"HypothesisSet '{locked.hypothesis_set_id}' already preregistered; "
                    "append a new record with supersedes_id instead of mutating."
                )
            conn.execute(
                """
                INSERT INTO t2_hypothesis_sets (
                    hypothesis_set_id, preregistration_hash, supersedes_id, payload_json
                ) VALUES (?, ?, ?, ?)
                """,
                (
                    locked.hypothesis_set_id,
                    prereg_hash,
                    locked.supersedes_id,
                    locked.model_dump_json(),
                ),
            )
        self.ledger.append("T2", ctx.role.value, "PREREGISTER_HYPOTHESIS_SET", locked.model_dump(mode="json"))
        return locked

    def append_audit_score(
        self,
        ctx: CallerContext,
        hypothesis_set_id: str,
        score_record: Dict[str, Any],
    ) -> HypothesisSet:
        """Append M5 audit scores without altering locked predictions or preregistration hash."""
        CaMeLGuard.assert_allowed(ctx, ResourceKind.T2_LEDGER, ActionKind.WRITE_APPEND)
        with self._connect() as conn:
            row = conn.execute(
                "SELECT payload_json FROM t2_hypothesis_sets WHERE hypothesis_set_id = ?",
                (hypothesis_set_id,),
            ).fetchone()
            if row is None:
                raise KeyError(f"Unknown hypothesis_set_id: {hypothesis_set_id}")
            hset = HypothesisSet.model_validate_json(row["payload_json"])
            updated = hset.model_copy(update={"audit_scores": [*hset.audit_scores, score_record]})
            conn.execute(
                "UPDATE t2_hypothesis_sets SET payload_json = ? WHERE hypothesis_set_id = ?",
                (updated.model_dump_json(), hypothesis_set_id),
            )
        self.ledger.append(
            "T2",
            ctx.role.value,
            "APPEND_AUDIT_SCORE",
            {"hypothesis_set_id": hypothesis_set_id, "score": score_record},
        )
        return updated

    def list_hypothesis_sets(self, ctx: CallerContext) -> List[HypothesisSet]:
        CaMeLGuard.assert_allowed(ctx, ResourceKind.T2_LEDGER, ActionKind.READ)
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT payload_json FROM t2_hypothesis_sets ORDER BY rowid ASC"
            ).fetchall()
        return [HypothesisSet.model_validate_json(r["payload_json"]) for r in rows]

    def record_anomaly(self, ctx: CallerContext, anomaly: AnomalyResidual) -> AnomalyResidual:
        CaMeLGuard.assert_allowed(ctx, ResourceKind.T2_LEDGER, ActionKind.WRITE_APPEND)
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO t2_anomalies (anomaly_id, payload_json) VALUES (?, ?)",
                (anomaly.anomaly_id, anomaly.model_dump_json()),
            )
        self.ledger.append("T2", ctx.role.value, "RECORD_ANOMALY", anomaly.model_dump(mode="json"))
        return anomaly

    def list_anomalies(self, ctx: CallerContext) -> List[AnomalyResidual]:
        CaMeLGuard.assert_allowed(ctx, ResourceKind.T2_LEDGER, ActionKind.READ)
        with self._connect() as conn:
            rows = conn.execute("SELECT payload_json FROM t2_anomalies ORDER BY rowid ASC").fetchall()
        return [AnomalyResidual.model_validate_json(r["payload_json"]) for r in rows]
