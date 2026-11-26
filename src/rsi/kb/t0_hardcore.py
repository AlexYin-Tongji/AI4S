"""T0 Hard Core Invariants, Research Scope, and Frozen ResearchProgramCharter Store."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import List, Optional

from rsi.anchor.camel_guard import AnchorViolationError, CaMeLGuard
from rsi.anchor.ledger import ImmutableEventLedger, canonical_hash
from rsi.kb.models import (
    HardCoreAxiom,
    OperationalDefinition,
    ResearchProgramCharter,
    ResearchScope,
)
from rsi.types import ActionKind, CallerContext, HardCoreStatus, ResearchParadigm, ResourceKind


class ImmutableHardCoreError(RuntimeError):
    """Raised when attempting to modify T0 after human lock."""


class T0HardCoreStore:
    """Manages T0 axioms, scope, operational definitions, and the frozen ResearchProgramCharter."""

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
                CREATE TABLE IF NOT EXISTS t0_axioms (
                    axiom_id TEXT PRIMARY KEY,
                    payload_json TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS t0_scope (
                    id INTEGER PRIMARY KEY CHECK (id = 1),
                    payload_json TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS t0_definitions (
                    def_id TEXT PRIMARY KEY,
                    payload_json TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS t0_charter (
                    id INTEGER PRIMARY KEY CHECK (id = 1),
                    payload_json TEXT NOT NULL
                );
                """
            )

    def is_locked(self) -> bool:
        with self._connect() as conn:
            row = conn.execute("SELECT 1 FROM t0_charter WHERE id = 1").fetchone()
        return row is not None

    def _assert_not_locked(self) -> None:
        if self.is_locked():
            raise ImmutableHardCoreError(
                "T0 Hard Core is LOCKED by ResearchProgramCharter; inner-loop mutation is forbidden."
            )

    def upsert_axiom(self, ctx: CallerContext, axiom: HardCoreAxiom) -> HardCoreAxiom:
        CaMeLGuard.assert_allowed(ctx, ResourceKind.T0_HARDCORE, ActionKind.WRITE_DRAFT)
        self._assert_not_locked()
        if axiom.status == HardCoreStatus.LOCKED:
            raise AnchorViolationError("Cannot write LOCKED axiom via draft endpoint; use lock_charter().")
        with self._connect() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO t0_axioms (axiom_id, payload_json) VALUES (?, ?)",
                (axiom.axiom_id, axiom.model_dump_json()),
            )
        self.ledger.append("T0", ctx.role.value, "UPSERT_AXIOM_DRAFT", axiom.model_dump(mode="json"))
        return axiom

    def set_scope(self, ctx: CallerContext, scope: ResearchScope) -> ResearchScope:
        CaMeLGuard.assert_allowed(ctx, ResourceKind.T0_HARDCORE, ActionKind.WRITE_DRAFT)
        self._assert_not_locked()
        if scope.status == HardCoreStatus.LOCKED:
            raise AnchorViolationError("Cannot write LOCKED scope via draft endpoint; use lock_charter().")
        with self._connect() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO t0_scope (id, payload_json) VALUES (1, ?)",
                (scope.model_dump_json(),),
            )
        self.ledger.append("T0", ctx.role.value, "SET_SCOPE_DRAFT", scope.model_dump(mode="json"))
        return scope

    def upsert_definition(
        self,
        ctx: CallerContext,
        definition: OperationalDefinition,
    ) -> OperationalDefinition:
        CaMeLGuard.assert_allowed(ctx, ResourceKind.T0_HARDCORE, ActionKind.WRITE_DRAFT)
        self._assert_not_locked()
        if definition.status == HardCoreStatus.LOCKED:
            raise AnchorViolationError("Cannot write LOCKED definition via draft endpoint.")
        with self._connect() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO t0_definitions (def_id, payload_json) VALUES (?, ?)",
                (definition.def_id, definition.model_dump_json()),
            )
        self.ledger.append(
            "T0", ctx.role.value, "UPSERT_DEFINITION_DRAFT", definition.model_dump(mode="json")
        )
        return definition

    def list_axioms(self, ctx: CallerContext) -> List[HardCoreAxiom]:
        CaMeLGuard.assert_allowed(ctx, ResourceKind.T0_HARDCORE, ActionKind.READ)
        with self._connect() as conn:
            rows = conn.execute("SELECT payload_json FROM t0_axioms ORDER BY axiom_id ASC").fetchall()
        return [HardCoreAxiom.model_validate_json(r["payload_json"]) for r in rows]

    def get_scope(self, ctx: CallerContext) -> Optional[ResearchScope]:
        CaMeLGuard.assert_allowed(ctx, ResourceKind.T0_HARDCORE, ActionKind.READ)
        with self._connect() as conn:
            row = conn.execute("SELECT payload_json FROM t0_scope WHERE id = 1").fetchone()
        return ResearchScope.model_validate_json(row["payload_json"]) if row else None

    def list_definitions(self, ctx: CallerContext) -> List[OperationalDefinition]:
        CaMeLGuard.assert_allowed(ctx, ResourceKind.T0_HARDCORE, ActionKind.READ)
        with self._connect() as conn:
            rows = conn.execute("SELECT payload_json FROM t0_definitions ORDER BY def_id ASC").fetchall()
        return [OperationalDefinition.model_validate_json(r["payload_json"]) for r in rows]

    def get_charter(self, ctx: CallerContext) -> Optional[ResearchProgramCharter]:
        CaMeLGuard.assert_allowed(ctx, ResourceKind.T0_HARDCORE, ActionKind.READ)
        with self._connect() as conn:
            row = conn.execute("SELECT payload_json FROM t0_charter WHERE id = 1").fetchone()
        return ResearchProgramCharter.model_validate_json(row["payload_json"]) if row else None

    def lock_charter(
        self,
        ctx: CallerContext,
        project_id: str,
        query_raw: str,
        research_paradigm: ResearchParadigm,
        kb_v0_hash: str,
        attached_dataset_ids: Optional[List[str]] = None,
    ) -> ResearchProgramCharter:
        """Freeze T0 drafts into an immutable ResearchProgramCharter (ANCHOR + HAG token only)."""
        CaMeLGuard.assert_allowed(ctx, ResourceKind.T0_HARDCORE, ActionKind.LOCK)
        if not ctx.hag_approval_token:
            raise AnchorViolationError("Locking T0 requires a valid human-signed hag_approval_token.")
        self._assert_not_locked()

        scope = self.get_scope(ctx)
        if scope is None:
            raise AnchorViolationError("Cannot lock T0 Charter without a confirmed ResearchScope.")
        axioms = self.list_axioms(ctx)
        defs = self.list_definitions(ctx)

        locked_scope = scope.model_copy(update={"status": HardCoreStatus.LOCKED})
        locked_axioms = [a.model_copy(update={"status": HardCoreStatus.LOCKED}) for a in axioms]
        locked_defs = [d.model_copy(update={"status": HardCoreStatus.LOCKED}) for d in defs]

        charter_body = {
            "project_id": project_id,
            "query_raw": query_raw,
            "research_paradigm": research_paradigm.value,
            "scope": locked_scope.model_dump(mode="json"),
            "operational_definitions": [d.model_dump(mode="json") for d in locked_defs],
            "axioms": [a.model_dump(mode="json") for a in locked_axioms],
            "attached_dataset_ids": attached_dataset_ids or [],
            "kb_v0_hash": kb_v0_hash,
        }
        charter_hash = canonical_hash(charter_body)
        charter = ResearchProgramCharter(
            project_id=project_id,
            query_raw=query_raw,
            research_paradigm=research_paradigm,
            scope=locked_scope,
            operational_definitions=locked_defs,
            axioms=locked_axioms,
            attached_dataset_ids=attached_dataset_ids or [],
            charter_hash=charter_hash,
            kb_v0_hash=kb_v0_hash,
        )

        with self._connect() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO t0_scope (id, payload_json) VALUES (1, ?)",
                (locked_scope.model_dump_json(),),
            )
            for a in locked_axioms:
                conn.execute(
                    "INSERT OR REPLACE INTO t0_axioms (axiom_id, payload_json) VALUES (?, ?)",
                    (a.axiom_id, a.model_dump_json()),
                )
            for d in locked_defs:
                conn.execute(
                    "INSERT OR REPLACE INTO t0_definitions (def_id, payload_json) VALUES (?, ?)",
                    (d.def_id, d.model_dump_json()),
                )
            conn.execute(
                "INSERT INTO t0_charter (id, payload_json) VALUES (1, ?)",
                (charter.model_dump_json(),),
            )
        self.ledger.append("T0", ctx.role.value, "LOCK_CHARTER", charter.model_dump(mode="json"))
        return charter
