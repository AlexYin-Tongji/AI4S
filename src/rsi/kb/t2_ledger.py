"""T2 Simplified Graph-Anchored Research Issues & Hypothesis Preregistration Ledger."""

from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from rsi.anchor.camel_guard import AnchorViolationError, CaMeLGuard
from rsi.anchor.ledger import ImmutableEventLedger, canonical_hash
from rsi.kb.models import (
    AnomalyResidual,
    HypothesisCard,
    HypothesisSet,
    ModelingRouteDraft,
    OpenConflict,
    ResearchIssue,
)
from rsi.types import ActionKind, CallerContext, HypothesisStatus, IssueStatus, ResourceKind


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class T2HypothesisLedger:
    """Manages V3 graph-anchored ResearchIssues & HypothesisCards plus legacy competing sets."""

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
                CREATE TABLE IF NOT EXISTS t2_issues (
                    issue_id TEXT PRIMARY KEY,
                    status TEXT NOT NULL,
                    payload_json TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS t2_hypotheses (
                    hypothesis_id TEXT PRIMARY KEY,
                    preregistration_hash TEXT,
                    parent_id TEXT,
                    status TEXT NOT NULL,
                    payload_json TEXT NOT NULL
                );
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

    # ============================================================
    # V3 Unified Research Issues (Conflict / Blind Spot / Anomaly)
    # ============================================================
    def upsert_issue(self, ctx: CallerContext, issue: ResearchIssue) -> ResearchIssue:
        try:
            CaMeLGuard.assert_allowed(ctx, ResourceKind.T2_LEDGER, ActionKind.WRITE_APPEND)
        except Exception:
            CaMeLGuard.assert_allowed(ctx, ResourceKind.T2_LEDGER, ActionKind.WRITE_DRAFT)
        with self._connect() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO t2_issues (issue_id, status, payload_json) VALUES (?, ?, ?)",
                (issue.issue_id, issue.status.value, issue.model_dump_json()),
            )
        self.ledger.append("T2", ctx.role.value, "UPSERT_RESEARCH_ISSUE", issue.model_dump(mode="json"))
        return issue

    def resolve_issue(
        self,
        ctx: CallerContext,
        issue_id: str,
        resolved_by_hypothesis_id: Optional[str] = None,
        resolved_by_audit_id: Optional[str] = None,
    ) -> ResearchIssue:
        CaMeLGuard.assert_allowed(ctx, ResourceKind.T2_LEDGER, ActionKind.WRITE_APPEND)
        with self._connect() as conn:
            row = conn.execute(
                "SELECT payload_json FROM t2_issues WHERE issue_id = ?", (issue_id,)
            ).fetchone()
            if row is None:
                raise KeyError(f"Unknown issue_id: {issue_id}")
            issue = ResearchIssue.model_validate_json(row["payload_json"])
            resolved = issue.model_copy(
                update={
                    "status": IssueStatus.RESOLVED,
                    "resolved_by_hypothesis_id": resolved_by_hypothesis_id or issue.resolved_by_hypothesis_id,
                    "resolved_by_audit_id": resolved_by_audit_id or issue.resolved_by_audit_id,
                    "resolved_at": _utc_now(),
                }
            )
            conn.execute(
                "UPDATE t2_issues SET status = ?, payload_json = ? WHERE issue_id = ?",
                (resolved.status.value, resolved.model_dump_json(), issue_id),
            )
        self.ledger.append("T2", ctx.role.value, "RESOLVE_RESEARCH_ISSUE", resolved.model_dump(mode="json"))
        return resolved

    def list_issues(
        self,
        ctx: CallerContext,
        status: Optional[IssueStatus] = None,
    ) -> List[ResearchIssue]:
        CaMeLGuard.assert_allowed(ctx, ResourceKind.T2_LEDGER, ActionKind.READ)
        with self._connect() as conn:
            if status is not None:
                rows = conn.execute(
                    "SELECT payload_json FROM t2_issues WHERE status = ? ORDER BY rowid ASC",
                    (status.value,),
                ).fetchall()
            else:
                rows = conn.execute("SELECT payload_json FROM t2_issues ORDER BY rowid ASC").fetchall()
        return [ResearchIssue.model_validate_json(r["payload_json"]) for r in rows]

    # ============================================================
    # V3 Simplified Graph-Anchored Hypothesis Cards (SHA-256 Locked)
    # ============================================================
    def preregister_hypothesis_card(
        self,
        ctx: CallerContext,
        card: HypothesisCard,
    ) -> HypothesisCard:
        """Validate & lock a minimal graph-anchored hypothesis card before experiment execution."""
        CaMeLGuard.assert_allowed(ctx, ResourceKind.T2_LEDGER, ActionKind.WRITE_APPEND)
        CaMeLGuard.assert_v3_hypothesis_card_invariants(
            mechanism_statement=card.mechanism_statement,
            baseline_ref=card.baseline_ref,
            falsifiable_criteria=card.falsifiable_criteria,
            proposed_pag_patch=card.proposed_pag_patch.model_dump(mode="json"),
        )
        lock_material = {
            "hypothesis_id": card.hypothesis_id,
            "parent_id": card.parent_id,
            "competing_group_id": card.competing_group_id,
            "target_issue_id": card.target_issue_id,
            "title": card.title,
            "mechanism_statement": card.mechanism_statement,
            "baseline_ref": card.baseline_ref,
            "falsifiable_criteria": card.falsifiable_criteria,
            "proposed_pag_patch": card.proposed_pag_patch.model_dump(mode="json"),
            "grounded_in": card.grounded_in.model_dump(mode="json"),
        }
        prereg_hash = canonical_hash(lock_material)
        locked = card.model_copy(
            update={"preregistration_hash": prereg_hash, "status": HypothesisStatus.PREREGISTERED}
        )
        with self._connect() as conn:
            existing = conn.execute(
                "SELECT 1 FROM t2_hypotheses WHERE hypothesis_id = ?", (locked.hypothesis_id,)
            ).fetchone()
            if existing is not None:
                raise AnchorViolationError(
                    f"HypothesisCard '{locked.hypothesis_id}' already preregistered; "
                    "create a child card with parent_id instead of mutating."
                )
            conn.execute(
                """
                INSERT INTO t2_hypotheses (
                    hypothesis_id, preregistration_hash, parent_id, status, payload_json
                ) VALUES (?, ?, ?, ?, ?)
                """,
                (
                    locked.hypothesis_id,
                    prereg_hash,
                    locked.parent_id,
                    locked.status.value,
                    locked.model_dump_json(),
                ),
            )
        self.ledger.append("T2", ctx.role.value, "PREREGISTER_HYPOTHESIS_CARD", locked.model_dump(mode="json"))
        return locked

    def append_hypothesis_audit(
        self,
        ctx: CallerContext,
        hypothesis_id: str,
        new_status: HypothesisStatus,
        audit_record: Dict[str, Any],
    ) -> HypothesisCard:
        """Append audit outcome to a preregistered HypothesisCard without altering its locked contract."""
        CaMeLGuard.assert_allowed(ctx, ResourceKind.T2_LEDGER, ActionKind.WRITE_APPEND)
        with self._connect() as conn:
            row = conn.execute(
                "SELECT payload_json FROM t2_hypotheses WHERE hypothesis_id = ?", (hypothesis_id,)
            ).fetchone()
            if row is None:
                raise KeyError(f"Unknown hypothesis_id: {hypothesis_id}")
            card = HypothesisCard.model_validate_json(row["payload_json"])
            updated = card.model_copy(
                update={
                    "status": new_status,
                    "audit_records": [*card.audit_records, audit_record],
                }
            )
            conn.execute(
                "UPDATE t2_hypotheses SET status = ?, payload_json = ? WHERE hypothesis_id = ?",
                (updated.status.value, updated.model_dump_json(), hypothesis_id),
            )
        self.ledger.append(
            "T2",
            ctx.role.value,
            "APPEND_HYPOTHESIS_AUDIT",
            {"hypothesis_id": hypothesis_id, "status": new_status.value, "audit_record": audit_record},
        )
        return updated

    def list_hypothesis_cards(
        self,
        ctx: CallerContext,
        status: Optional[HypothesisStatus] = None,
    ) -> List[HypothesisCard]:
        CaMeLGuard.assert_allowed(ctx, ResourceKind.T2_LEDGER, ActionKind.READ)
        with self._connect() as conn:
            if status is not None:
                rows = conn.execute(
                    "SELECT payload_json FROM t2_hypotheses WHERE status = ? ORDER BY rowid ASC",
                    (status.value,),
                ).fetchall()
            else:
                rows = conn.execute("SELECT payload_json FROM t2_hypotheses ORDER BY rowid ASC").fetchall()
        return [HypothesisCard.model_validate_json(r["payload_json"]) for r in rows]

    # ============================================================
    # M0 Drafts & Competing Hypothesis Sets (Backward-Compatible)
    # ============================================================
    def add_open_conflict(self, ctx: CallerContext, conflict: OpenConflict) -> OpenConflict:
        CaMeLGuard.assert_allowed(ctx, ResourceKind.T2_LEDGER, ActionKind.WRITE_DRAFT)
        with self._connect() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO t2_conflicts (conflict_id, payload_json) VALUES (?, ?)",
                (conflict.conflict_id, conflict.model_dump_json()),
            )
        self.ledger.append("T2", ctx.role.value, "UPSERT_OPEN_CONFLICT", conflict.model_dump(mode="json"))
        return conflict

    def resolve_conflict(
        self,
        ctx: CallerContext,
        conflict_id: str,
        resolved_by_audit_id: Optional[str] = None,
    ) -> OpenConflict:
        CaMeLGuard.assert_allowed(ctx, ResourceKind.T2_LEDGER, ActionKind.WRITE_APPEND)
        with self._connect() as conn:
            row = conn.execute(
                "SELECT payload_json FROM t2_conflicts WHERE conflict_id = ?", (conflict_id,)
            ).fetchone()
            if row is None:
                raise KeyError(f"Unknown conflict_id: {conflict_id}")
            conf = OpenConflict.model_validate_json(row["payload_json"])
            updated = conf.model_copy(
                update={"resolved": True, "resolved_by_audit_id": resolved_by_audit_id}
            )
            conn.execute(
                "UPDATE t2_conflicts SET payload_json = ? WHERE conflict_id = ?",
                (updated.model_dump_json(), conflict_id),
            )
        self.ledger.append("T2", ctx.role.value, "RESOLVE_OPEN_CONFLICT", updated.model_dump(mode="json"))
        return updated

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

    def preregister_hypothesis_set(
        self,
        ctx: CallerContext,
        hset: HypothesisSet,
    ) -> HypothesisSet:
        """Validate competing set and lock SHA-256 preregistration hash."""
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

    def resolve_anomaly(
        self,
        ctx: CallerContext,
        anomaly_id: str,
        resolved_by_audit_id: Optional[str] = None,
    ) -> AnomalyResidual:
        CaMeLGuard.assert_allowed(ctx, ResourceKind.T2_LEDGER, ActionKind.WRITE_APPEND)
        with self._connect() as conn:
            row = conn.execute(
                "SELECT payload_json FROM t2_anomalies WHERE anomaly_id = ?", (anomaly_id,)
            ).fetchone()
            if row is None:
                raise KeyError(f"Unknown anomaly_id: {anomaly_id}")
            anom = AnomalyResidual.model_validate_json(row["payload_json"])
            updated = anom.model_copy(
                update={"resolved": True, "resolved_by_audit_id": resolved_by_audit_id}
            )
            conn.execute(
                "UPDATE t2_anomalies SET payload_json = ? WHERE anomaly_id = ?",
                (updated.model_dump_json(), anomaly_id),
            )
        self.ledger.append("T2", ctx.role.value, "RESOLVE_ANOMALY", updated.model_dump(mode="json"))
        return updated

    def list_anomalies(self, ctx: CallerContext) -> List[AnomalyResidual]:
        CaMeLGuard.assert_allowed(ctx, ResourceKind.T2_LEDGER, ActionKind.READ)
        with self._connect() as conn:
            rows = conn.execute("SELECT payload_json FROM t2_anomalies ORDER BY rowid ASC").fetchall()
        return [AnomalyResidual.model_validate_json(r["payload_json"]) for r in rows]
