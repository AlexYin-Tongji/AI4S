"""SQLite persistence for M1 subgraph stagnation counters, anomaly streaks, and InquiryObjectives."""

from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Optional

from pydantic import BaseModel

from rsi.m1.schemas import InquiryObjective


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class SubgraphProgressRecord(BaseModel):
    subgraph_id: str
    n_stagnant: int = 0
    consecutive_anomalies: int = 0
    total_attempts: int = 0
    last_realized_kl: Optional[float] = None
    updated_at: str = ""


class StagnationTracker:
    """Tracks n_stagnant(g), consecutive paradigm anomalies, and persisted InquiryObjectives."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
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
                CREATE TABLE IF NOT EXISTS m1_subgraph_progress (
                    subgraph_id TEXT PRIMARY KEY,
                    n_stagnant INTEGER NOT NULL DEFAULT 0,
                    consecutive_anomalies INTEGER NOT NULL DEFAULT 0,
                    total_attempts INTEGER NOT NULL DEFAULT 0,
                    last_realized_kl REAL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS m1_objectives (
                    objective_id TEXT PRIMARY KEY,
                    round_index INTEGER NOT NULL,
                    selected_subgraph_id TEXT NOT NULL,
                    objective_hash TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                """
            )

    def get_progress(self, subgraph_id: str) -> SubgraphProgressRecord:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM m1_subgraph_progress WHERE subgraph_id = ?",
                (subgraph_id,),
            ).fetchone()
        if row is None:
            return SubgraphProgressRecord(subgraph_id=subgraph_id)
        return SubgraphProgressRecord(
            subgraph_id=row["subgraph_id"],
            n_stagnant=int(row["n_stagnant"]),
            consecutive_anomalies=int(row["consecutive_anomalies"]),
            total_attempts=int(row["total_attempts"]),
            last_realized_kl=row["last_realized_kl"],
            updated_at=row["updated_at"],
        )

    def _upsert_progress(self, rec: SubgraphProgressRecord) -> SubgraphProgressRecord:
        updated = rec.model_copy(update={"updated_at": _utc_now()})
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO m1_subgraph_progress (
                    subgraph_id, n_stagnant, consecutive_anomalies,
                    total_attempts, last_realized_kl, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    updated.subgraph_id,
                    updated.n_stagnant,
                    updated.consecutive_anomalies,
                    updated.total_attempts,
                    updated.last_realized_kl,
                    updated.updated_at,
                ),
            )
        return updated

    def record_kl_outcome(
        self,
        subgraph_id: str,
        realized_kl: float,
        delta_min: float = 0.02,
    ) -> SubgraphProgressRecord:
        """Update stagnation streak after an inner-loop iteration completes."""
        cur = self.get_progress(subgraph_id)
        next_stagnant = cur.n_stagnant + 1 if realized_kl < delta_min else 0
        return self._upsert_progress(
            cur.model_copy(
                update={
                    "n_stagnant": next_stagnant,
                    "total_attempts": cur.total_attempts + 1,
                    "last_realized_kl": float(realized_kl),
                }
            )
        )

    def record_anomaly_event(self, subgraph_id: str) -> SubgraphProgressRecord:
        """Increment consecutive paradigm anomaly streak (triggers T0 review alert at threshold)."""
        cur = self.get_progress(subgraph_id)
        return self._upsert_progress(
            cur.model_copy(
                update={
                    "consecutive_anomalies": cur.consecutive_anomalies + 1,
                    "total_attempts": cur.total_attempts + 1,
                }
            )
        )

    def reset_anomalies(self, subgraph_id: str) -> SubgraphProgressRecord:
        cur = self.get_progress(subgraph_id)
        return self._upsert_progress(cur.model_copy(update={"consecutive_anomalies": 0}))

    def next_round_index(self) -> int:
        with self._connect() as conn:
            row = conn.execute("SELECT MAX(round_index) AS max_r FROM m1_objectives").fetchone()
        return int(row["max_r"] or 0) + 1

    def save_objective(self, obj: InquiryObjective) -> InquiryObjective:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO m1_objectives (
                    objective_id, round_index, selected_subgraph_id,
                    objective_hash, payload_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    obj.objective_id,
                    obj.round_index,
                    obj.selected_subgraph_id,
                    obj.objective_hash,
                    obj.model_dump_json(),
                    obj.created_at,
                ),
            )
        return obj

    def list_objectives(self) -> List[InquiryObjective]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT payload_json FROM m1_objectives ORDER BY round_index ASC, rowid ASC"
            ).fetchall()
        return [InquiryObjective.model_validate_json(r["payload_json"]) for r in rows]

    def get_latest_objective(self) -> Optional[InquiryObjective]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT payload_json FROM m1_objectives ORDER BY round_index DESC, rowid DESC LIMIT 1"
            ).fetchone()
        return InquiryObjective.model_validate_json(row["payload_json"]) if row else None
