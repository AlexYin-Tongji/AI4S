"""Meta-evolution trace store persisting M0_Alignment_Diff and future epoch signals."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List
from uuid import uuid4

from pydantic import BaseModel, Field
from rsi.workspaces import safe_project_file, write_json_file


class VariableMergeRecord(BaseModel):
    merged_from: List[str]
    merged_into: str


class M0AlignmentDiff(BaseModel):
    """Structured human-vs-draft alignment signal Delta_M0 (Section 1.4)."""

    diff_id: str = Field(default_factory=lambda: f"diff_{uuid4().hex[:12]}")
    project_id: str
    revision_rounds: int = 0
    v_add: List[str] = Field(default_factory=list)
    v_del: List[str] = Field(default_factory=list)
    v_merge: List[VariableMergeRecord] = Field(default_factory=list)
    c_scope: Dict[str, Dict[str, Any]] = Field(default_factory=dict)
    e_dir_fix: List[Dict[str, str]] = Field(default_factory=list)
    s_ban: List[str] = Field(default_factory=list)
    s_upload: List[str] = Field(default_factory=list)
    alignment_f1: float
    initial_var_count: int
    final_var_count: int
    created_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


class InnerLoopDiagnosticTrace(BaseModel):
    """Sanitized M5 cross-round diagnostic & calibration trace consumed by M6 at epoch boundaries."""

    trace_id: str = Field(default_factory=lambda: f"m5tr_{uuid4().hex[:12]}")
    project_id: str
    audit_id: str
    hypothesis_set_id: str
    verdict: str
    next_route: str
    realized_kl_bits: float = 0.0
    max_bf_conflict_rmap: float = 1.0
    blind_audit_passed: bool = True
    unsupported_or_contradicted_claims: int = 0
    anomaly_recorded: bool = False
    ace_ops_applied: int = 0
    created_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


class MetaTraceStore:
    """SQLite store for meta-learning feedback signals (M0_Alignment_Diff & M5 diagnostic traces) consumed by M6."""

    def __init__(self, db_path: Path, project_dir: Path | None = None) -> None:
        self.db_path = db_path
        self.project_dir = project_dir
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
                CREATE TABLE IF NOT EXISTS m0_alignment_diffs (
                    diff_id TEXT PRIMARY KEY,
                    project_id TEXT NOT NULL,
                    revision_rounds INTEGER NOT NULL,
                    alignment_f1 REAL NOT NULL,
                    payload_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS m5_diagnostic_traces (
                    trace_id TEXT PRIMARY KEY,
                    project_id TEXT NOT NULL,
                    verdict TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                """
            )

    def save_m0_diff(self, diff: M0AlignmentDiff) -> M0AlignmentDiff:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO m0_alignment_diffs (
                    diff_id, project_id, revision_rounds, alignment_f1, payload_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    diff.diff_id,
                    diff.project_id,
                    diff.revision_rounds,
                    diff.alignment_f1,
                    diff.model_dump_json(),
                    diff.created_at,
                ),
            )
        if self.project_dir:
            write_json_file(safe_project_file(self.project_dir, f"traces/{diff.diff_id}.json"), diff.model_dump(mode="json"))
        return diff

    def list_m0_diffs(self, project_id: str | None = None) -> List[M0AlignmentDiff]:
        with self._connect() as conn:
            if project_id:
                rows = conn.execute(
                    "SELECT payload_json FROM m0_alignment_diffs WHERE project_id = ? ORDER BY created_at ASC",
                    (project_id,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT payload_json FROM m0_alignment_diffs ORDER BY created_at ASC"
                ).fetchall()
        return [M0AlignmentDiff.model_validate_json(r["payload_json"]) for r in rows]

    def save_m5_trace(self, trace: InnerLoopDiagnosticTrace) -> InnerLoopDiagnosticTrace:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO m5_diagnostic_traces (
                    trace_id, project_id, verdict, payload_json, created_at
                ) VALUES (?, ?, ?, ?, ?)
                """,
                (
                    trace.trace_id,
                    trace.project_id,
                    trace.verdict,
                    trace.model_dump_json(),
                    trace.created_at,
                ),
            )
        if self.project_dir:
            write_json_file(safe_project_file(self.project_dir, f"traces/{trace.trace_id}.json"), trace.model_dump(mode="json"))
        return trace

    def list_m5_traces(self, project_id: str | None = None) -> List[InnerLoopDiagnosticTrace]:
        with self._connect() as conn:
            if project_id:
                rows = conn.execute(
                    "SELECT payload_json FROM m5_diagnostic_traces WHERE project_id = ? ORDER BY created_at ASC",
                    (project_id,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT payload_json FROM m5_diagnostic_traces ORDER BY created_at ASC"
                ).fetchall()
        return [InnerLoopDiagnosticTrace.model_validate_json(r["payload_json"]) for r in rows]
