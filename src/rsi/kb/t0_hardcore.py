"""T0 Starting Premises, Unified Glossary, Research Scope & Versioned Charter Store."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import List, Optional

from rsi.anchor.camel_guard import AnchorViolationError, CaMeLGuard
from rsi.anchor.ledger import ImmutableEventLedger, canonical_hash
from rsi.kb.models import (
    CanonicalTerm,
    EvalAnchor,
    HardCoreAxiom,
    OperationalDefinition,
    ResearchProgramCharter,
    ResearchScope,
)
from rsi.types import ActionKind, CallerContext, HardCoreStatus, ResearchParadigm, ResourceKind


class ImmutableHardCoreError(RuntimeError):
    """Raised when attempting to mutate T0 drafts after human charter lock."""


def compile_charter_prompt_block(
    query_raw: str,
    scope: ResearchScope,
    glossary: List[CanonicalTerm],
    axioms: List[HardCoreAxiom],
    definitions: List[OperationalDefinition],
    eval_anchor: Optional[EvalAnchor] = None,
    version: int = 1,
) -> str:
    """Compile T0 into a concise, high-signal Markdown prefix (600-1000 tokens) for direct LLM injection."""
    lines: List[str] = [
        f"## T0 研究宪法（Charter v{version} · 本次研究不可违背的共同出发点）",
        f"- **核心研究目标**：{query_raw}",
        f"- **研究边界**：对象={scope.population} | 场景={scope.scenario} | 时间={scope.time_window} | 地域/环境={scope.region}",
    ]
    if scope.exclusions:
        lines.append(f"- **明确排除**：{'；'.join(scope.exclusions)}")
    if scope.calibrated_choices:
        cal_str = "；".join(
            f"{c.question}={c.value}" for c in scope.calibrated_choices.values() if c.value
        )
        if cal_str:
            lines.append(f"- **人工校准口径**：{cal_str}")

    if glossary:
        lines.append("\n### 统一术语与符号词典（严禁自造冲突符号）")
        for g in glossary[:16]:
            sym = f" `{g.symbol}`" if g.symbol else ""
            alias_txt = f"（原文献别名：{', '.join(g.aliases[:4])}）" if g.aliases else ""
            lines.append(f"- **{g.canonical_name}**{sym}：{g.definition}{alias_txt}")

    if axioms:
        lines.append("\n### 既定核心公理与研究前提")
        for idx, ax in enumerate(axioms[:10], 1):
            expr = f" [`{ax.expression}`]" if ax.expression else ""
            lines.append(f"{idx}. **{ax.name}** ({ax.premise_type.value}){expr}：{ax.description}")

    if eval_anchor is not None:
        lines.append("\n### 核心评测锚点")
        lines.append(f"- **主指标**：{eval_anchor.primary_metric}")
        if eval_anchor.guardrail_metrics:
            lines.append(f"- **护栏指标**：{', '.join(eval_anchor.guardrail_metrics)}")
        if eval_anchor.baseline_definition:
            lines.append(f"- **基线标准**：{eval_anchor.baseline_definition}")
        if eval_anchor.allowed_channels:
            lines.append(f"- **授权通道**：{', '.join(eval_anchor.allowed_channels)}")
    elif definitions:
        lines.append("\n### 操作化指标定义")
        for d in definitions[:6]:
            lines.append(
                f"- **{d.target_construct}** → `{d.metric_name}` = `{d.mathematical_formula}`（通道：{d.empirical_channel}）"
            )

    return "\n".join(lines).strip()


class T0HardCoreStore:
    """Manages T0 starting premises, unified glossary, scope, eval anchor, and versioned Charters."""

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
                CREATE TABLE IF NOT EXISTS t0_glossary (
                    term_id TEXT PRIMARY KEY,
                    payload_json TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS t0_eval_anchor (
                    id INTEGER PRIMARY KEY CHECK (id = 1),
                    payload_json TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS t0_charter (
                    id INTEGER PRIMARY KEY CHECK (id = 1),
                    payload_json TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS t0_charter_versions (
                    version INTEGER PRIMARY KEY,
                    charter_id TEXT NOT NULL UNIQUE,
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
                "T0 Hard Core is LOCKED by ResearchProgramCharter; inner-loop mutation is forbidden. "
                "Use ANCHOR.revise_charter() with a human approval token to issue a new Charter version."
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

    def upsert_glossary_term(self, ctx: CallerContext, term: CanonicalTerm) -> CanonicalTerm:
        CaMeLGuard.assert_allowed(ctx, ResourceKind.T0_HARDCORE, ActionKind.WRITE_DRAFT)
        self._assert_not_locked()
        with self._connect() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO t0_glossary (term_id, payload_json) VALUES (?, ?)",
                (term.term_id, term.model_dump_json()),
            )
        self.ledger.append("T0", ctx.role.value, "UPSERT_GLOSSARY_DRAFT", term.model_dump(mode="json"))
        return term

    def set_eval_anchor(self, ctx: CallerContext, anchor: EvalAnchor) -> EvalAnchor:
        CaMeLGuard.assert_allowed(ctx, ResourceKind.T0_HARDCORE, ActionKind.WRITE_DRAFT)
        self._assert_not_locked()
        with self._connect() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO t0_eval_anchor (id, payload_json) VALUES (1, ?)",
                (anchor.model_dump_json(),),
            )
        self.ledger.append("T0", ctx.role.value, "SET_EVAL_ANCHOR_DRAFT", anchor.model_dump(mode="json"))
        return anchor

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

    def list_glossary(self, ctx: CallerContext) -> List[CanonicalTerm]:
        CaMeLGuard.assert_allowed(ctx, ResourceKind.T0_HARDCORE, ActionKind.READ)
        with self._connect() as conn:
            rows = conn.execute("SELECT payload_json FROM t0_glossary ORDER BY term_id ASC").fetchall()
        return [CanonicalTerm.model_validate_json(r["payload_json"]) for r in rows]

    def get_eval_anchor(self, ctx: CallerContext) -> Optional[EvalAnchor]:
        CaMeLGuard.assert_allowed(ctx, ResourceKind.T0_HARDCORE, ActionKind.READ)
        with self._connect() as conn:
            row = conn.execute("SELECT payload_json FROM t0_eval_anchor WHERE id = 1").fetchone()
        return EvalAnchor.model_validate_json(row["payload_json"]) if row else None

    def get_charter(self, ctx: CallerContext) -> Optional[ResearchProgramCharter]:
        CaMeLGuard.assert_allowed(ctx, ResourceKind.T0_HARDCORE, ActionKind.READ)
        with self._connect() as conn:
            row = conn.execute("SELECT payload_json FROM t0_charter WHERE id = 1").fetchone()
        return ResearchProgramCharter.model_validate_json(row["payload_json"]) if row else None

    def list_charter_versions(self, ctx: CallerContext) -> List[ResearchProgramCharter]:
        CaMeLGuard.assert_allowed(ctx, ResourceKind.T0_HARDCORE, ActionKind.READ)
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT payload_json FROM t0_charter_versions ORDER BY version ASC"
            ).fetchall()
        if rows:
            return [ResearchProgramCharter.model_validate_json(r["payload_json"]) for r in rows]
        current = self.get_charter(ctx)
        return [current] if current else []

    def _persist_charter(
        self,
        charter: ResearchProgramCharter,
        locked_scope: ResearchScope,
        locked_axioms: List[HardCoreAxiom],
        locked_defs: List[OperationalDefinition],
        glossary: List[CanonicalTerm],
        eval_anchor: Optional[EvalAnchor],
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO t0_scope (id, payload_json) VALUES (1, ?)",
                (locked_scope.model_dump_json(),),
            )
            conn.execute("DELETE FROM t0_axioms")
            for a in locked_axioms:
                conn.execute(
                    "INSERT OR REPLACE INTO t0_axioms (axiom_id, payload_json) VALUES (?, ?)",
                    (a.axiom_id, a.model_dump_json()),
                )
            conn.execute("DELETE FROM t0_definitions")
            for d in locked_defs:
                conn.execute(
                    "INSERT OR REPLACE INTO t0_definitions (def_id, payload_json) VALUES (?, ?)",
                    (d.def_id, d.model_dump_json()),
                )
            conn.execute("DELETE FROM t0_glossary")
            for g in glossary:
                conn.execute(
                    "INSERT OR REPLACE INTO t0_glossary (term_id, payload_json) VALUES (?, ?)",
                    (g.term_id, g.model_dump_json()),
                )
            if eval_anchor is not None:
                conn.execute(
                    "INSERT OR REPLACE INTO t0_eval_anchor (id, payload_json) VALUES (1, ?)",
                    (eval_anchor.model_dump_json(),),
                )
            conn.execute(
                "INSERT OR REPLACE INTO t0_charter (id, payload_json) VALUES (1, ?)",
                (charter.model_dump_json(),),
            )
            conn.execute(
                "INSERT INTO t0_charter_versions (version, charter_id, payload_json) VALUES (?, ?, ?)",
                (charter.version, charter.charter_id, charter.model_dump_json()),
            )

    def lock_charter(
        self,
        ctx: CallerContext,
        project_id: str,
        query_raw: str,
        research_paradigm: ResearchParadigm,
        kb_v0_hash: str,
        attached_dataset_ids: Optional[List[str]] = None,
    ) -> ResearchProgramCharter:
        """Freeze T0 drafts into immutable ResearchProgramCharter v1 (ANCHOR + HAG token only)."""
        CaMeLGuard.assert_allowed(ctx, ResourceKind.T0_HARDCORE, ActionKind.LOCK)
        if not ctx.hag_approval_token:
            raise AnchorViolationError("Locking T0 requires a valid human-signed hag_approval_token.")
        self._assert_not_locked()

        scope = self.get_scope(ctx)
        if scope is None:
            raise AnchorViolationError("Cannot lock T0 Charter without a confirmed ResearchScope.")
        axioms = self.list_axioms(ctx)
        defs = self.list_definitions(ctx)
        glossary = self.list_glossary(ctx)
        eval_anchor = self.get_eval_anchor(ctx)

        locked_scope = scope.model_copy(update={"status": HardCoreStatus.LOCKED})
        locked_axioms = [a.model_copy(update={"status": HardCoreStatus.LOCKED}) for a in axioms]
        locked_defs = [d.model_copy(update={"status": HardCoreStatus.LOCKED}) for d in defs]
        compiled_prompt = compile_charter_prompt_block(
            query_raw=query_raw,
            scope=locked_scope,
            glossary=glossary,
            axioms=locked_axioms,
            definitions=locked_defs,
            eval_anchor=eval_anchor,
            version=1,
        )

        charter_body = {
            "project_id": project_id,
            "version": 1,
            "query_raw": query_raw,
            "research_paradigm": research_paradigm.value,
            "scope": locked_scope.model_dump(mode="json"),
            "glossary": [g.model_dump(mode="json") for g in glossary],
            "operational_definitions": [d.model_dump(mode="json") for d in locked_defs],
            "axioms": [a.model_dump(mode="json") for a in locked_axioms],
            "eval_anchor": eval_anchor.model_dump(mode="json") if eval_anchor else None,
            "attached_dataset_ids": attached_dataset_ids or [],
            "kb_v0_hash": kb_v0_hash,
        }
        charter = ResearchProgramCharter(
            project_id=project_id,
            version=1,
            query_raw=query_raw,
            research_paradigm=research_paradigm,
            scope=locked_scope,
            glossary=glossary,
            operational_definitions=locked_defs,
            axioms=locked_axioms,
            eval_anchor=eval_anchor,
            attached_dataset_ids=attached_dataset_ids or [],
            compiled_prompt_block=compiled_prompt,
            charter_hash=canonical_hash(charter_body),
            kb_v0_hash=kb_v0_hash,
        )
        self._persist_charter(charter, locked_scope, locked_axioms, locked_defs, glossary, eval_anchor)
        self.ledger.append("T0", ctx.role.value, "LOCK_CHARTER", charter.model_dump(mode="json"))
        return charter

    def revise_charter(
        self,
        ctx: CallerContext,
        revision_reason: str,
        kb_snapshot_hash: str,
        scope: Optional[ResearchScope] = None,
        axioms: Optional[List[HardCoreAxiom]] = None,
        glossary: Optional[List[CanonicalTerm]] = None,
        definitions: Optional[List[OperationalDefinition]] = None,
        eval_anchor: Optional[EvalAnchor] = None,
        attached_dataset_ids: Optional[List[str]] = None,
    ) -> ResearchProgramCharter:
        """Issue human-signed Charter v(k+1) after a T0 review alert without starting a new project."""
        CaMeLGuard.assert_allowed(ctx, ResourceKind.T0_HARDCORE, ActionKind.REVISE_CHARTER)
        if not ctx.hag_approval_token:
            raise AnchorViolationError("Revising locked T0 Charter requires a human-signed hag_approval_token.")
        current = self.get_charter(ctx)
        if current is None:
            raise AnchorViolationError("Cannot revise Charter before initial v1 lock.")

        next_version = current.version + 1
        next_scope = (scope or current.scope).model_copy(update={"status": HardCoreStatus.LOCKED})
        next_axioms = [
            a.model_copy(update={"status": HardCoreStatus.LOCKED, "version": next_version})
            for a in (axioms if axioms is not None else current.axioms)
        ]
        next_defs = [
            d.model_copy(update={"status": HardCoreStatus.LOCKED})
            for d in (definitions if definitions is not None else current.operational_definitions)
        ]
        next_glossary = glossary if glossary is not None else current.glossary
        next_anchor = eval_anchor if eval_anchor is not None else current.eval_anchor
        next_datasets = attached_dataset_ids if attached_dataset_ids is not None else current.attached_dataset_ids
        compiled_prompt = compile_charter_prompt_block(
            query_raw=current.query_raw,
            scope=next_scope,
            glossary=next_glossary,
            axioms=next_axioms,
            definitions=next_defs,
            eval_anchor=next_anchor,
            version=next_version,
        )
        body = {
            "project_id": current.project_id,
            "version": next_version,
            "supersedes_charter_id": current.charter_id,
            "revision_reason": revision_reason,
            "query_raw": current.query_raw,
            "research_paradigm": current.research_paradigm.value,
            "scope": next_scope.model_dump(mode="json"),
            "glossary": [g.model_dump(mode="json") for g in next_glossary],
            "operational_definitions": [d.model_dump(mode="json") for d in next_defs],
            "axioms": [a.model_dump(mode="json") for a in next_axioms],
            "eval_anchor": next_anchor.model_dump(mode="json") if next_anchor else None,
            "attached_dataset_ids": next_datasets,
            "kb_v0_hash": kb_snapshot_hash,
        }
        revised = ResearchProgramCharter(
            project_id=current.project_id,
            version=next_version,
            supersedes_charter_id=current.charter_id,
            revision_reason=revision_reason,
            query_raw=current.query_raw,
            research_paradigm=current.research_paradigm,
            scope=next_scope,
            glossary=next_glossary,
            operational_definitions=next_defs,
            axioms=next_axioms,
            eval_anchor=next_anchor,
            attached_dataset_ids=next_datasets,
            compiled_prompt_block=compiled_prompt,
            charter_hash=canonical_hash(body),
            kb_v0_hash=kb_snapshot_hash,
        )
        self._persist_charter(revised, next_scope, next_axioms, next_defs, next_glossary, next_anchor)
        self.ledger.append("T0", ctx.role.value, "REVISE_CHARTER", revised.model_dump(mode="json"))
        return revised
