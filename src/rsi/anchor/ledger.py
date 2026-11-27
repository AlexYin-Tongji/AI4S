"""Immutable hash-chained event ledger and deterministic canonical hashing."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional
from uuid import uuid4

from pydantic import BaseModel

GENESIS_HASH = "sha256:" + ("0" * 64)


def _json_default(obj: Any) -> Any:
    if isinstance(obj, BaseModel):
        return obj.model_dump(mode="json")
    if isinstance(obj, datetime):
        return obj.astimezone(timezone.utc).isoformat()
    if isinstance(obj, Path):
        return obj.as_posix()
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def canonical_json(obj: Any) -> str:
    """Deterministic UTF-8 JSON representation for hashing and signature checks."""
    return json.dumps(
        obj,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        default=_json_default,
    )


def sha256_hex(data: str | bytes) -> str:
    raw = data.encode("utf-8") if isinstance(data, str) else data
    return hashlib.sha256(raw).hexdigest()


def canonical_hash(obj: Any) -> str:
    return f"sha256:{sha256_hex(canonical_json(obj))}"


class LedgerEvent(BaseModel):
    seq: int
    event_id: str
    timestamp: str
    stream: str
    actor_role: str
    event_type: str
    payload: Dict[str, Any]
    prev_hash: str
    event_hash: str


class LedgerVerificationReport(BaseModel):
    ok: bool
    total_events: int
    broken_seq: Optional[int] = None
    reason: Optional[str] = None
    head_hash: str = GENESIS_HASH


class SnapshotRecord(BaseModel):
    snapshot_id: str
    label: str
    created_at: str
    head_event_seq: int
    head_event_hash: str
    content_hash: str
    layer_hashes: Dict[str, str] = {}
    metadata: Dict[str, Any] = {}


class ImmutableEventLedger:
    """SQLite-backed append-only hash-chained ledger for auditability and replay."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS immutable_events (
                    seq INTEGER PRIMARY KEY AUTOINCREMENT,
                    event_id TEXT NOT NULL UNIQUE,
                    timestamp TEXT NOT NULL,
                    stream TEXT NOT NULL,
                    actor_role TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    prev_hash TEXT NOT NULL,
                    event_hash TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS immutable_snapshots (
                    snapshot_id TEXT PRIMARY KEY,
                    label TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    head_event_seq INTEGER NOT NULL,
                    head_event_hash TEXT NOT NULL,
                    content_hash TEXT NOT NULL,
                    layer_hashes_json TEXT NOT NULL DEFAULT '{}',
                    state_json TEXT,
                    metadata_json TEXT NOT NULL
                );
                """
            )
            cols = {r["name"] for r in conn.execute("PRAGMA table_info(immutable_snapshots)").fetchall()}
            if "layer_hashes_json" not in cols:
                conn.execute("ALTER TABLE immutable_snapshots ADD COLUMN layer_hashes_json TEXT NOT NULL DEFAULT '{}'")
            if "state_json" not in cols:
                conn.execute("ALTER TABLE immutable_snapshots ADD COLUMN state_json TEXT")

    def _compute_event_hash(
        self,
        event_id: str,
        timestamp: str,
        stream: str,
        actor_role: str,
        event_type: str,
        payload_json: str,
        prev_hash: str,
    ) -> str:
        material = "|".join(
            [prev_hash, event_id, timestamp, stream, actor_role, event_type, payload_json]
        )
        return f"sha256:{sha256_hex(material)}"

    def append(
        self,
        stream: str,
        actor_role: str,
        event_type: str,
        payload: Dict[str, Any],
    ) -> LedgerEvent:
        event_id = f"evt_{uuid4().hex[:16]}"
        timestamp = datetime.now(timezone.utc).isoformat()
        payload_json = canonical_json(payload)

        with self._connect() as conn:
            # Serialize competing appenders before reading the previous chain head.
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute(
                "SELECT event_hash FROM immutable_events ORDER BY seq DESC LIMIT 1"
            ).fetchone()
            prev_hash = row["event_hash"] if row is not None else GENESIS_HASH
            event_hash = self._compute_event_hash(
                event_id=event_id,
                timestamp=timestamp,
                stream=stream,
                actor_role=actor_role,
                event_type=event_type,
                payload_json=payload_json,
                prev_hash=prev_hash,
            )
            cur = conn.execute(
                """
                INSERT INTO immutable_events (
                    event_id, timestamp, stream, actor_role, event_type,
                    payload_json, prev_hash, event_hash
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    event_id,
                    timestamp,
                    stream,
                    actor_role,
                    event_type,
                    payload_json,
                    prev_hash,
                    event_hash,
                ),
            )
            seq = int(cur.lastrowid)

        return LedgerEvent(
            seq=seq,
            event_id=event_id,
            timestamp=timestamp,
            stream=stream,
            actor_role=actor_role,
            event_type=event_type,
            payload=json.loads(payload_json),
            prev_hash=prev_hash,
            event_hash=event_hash,
        )

    def list_events(
        self,
        stream: Optional[str] = None,
        up_to_seq: Optional[int] = None,
        up_to_timestamp: Optional[str] = None,
    ) -> List[LedgerEvent]:
        clauses: List[str] = []
        params: List[Any] = []
        if stream is not None:
            clauses.append("stream = ?")
            params.append(stream)
        if up_to_seq is not None:
            clauses.append("seq <= ?")
            params.append(up_to_seq)
        if up_to_timestamp is not None:
            clauses.append("timestamp <= ?")
            params.append(up_to_timestamp)

        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"SELECT * FROM immutable_events {where} ORDER BY seq ASC"
        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()
        return [
            LedgerEvent(
                seq=int(r["seq"]),
                event_id=r["event_id"],
                timestamp=r["timestamp"],
                stream=r["stream"],
                actor_role=r["actor_role"],
                event_type=r["event_type"],
                payload=json.loads(r["payload_json"]),
                prev_hash=r["prev_hash"],
                event_hash=r["event_hash"],
            )
            for r in rows
        ]

    def verify_chain_integrity(self) -> LedgerVerificationReport:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM immutable_events ORDER BY seq ASC").fetchall()
        expected_prev = GENESIS_HASH
        for row in rows:
            seq = int(row["seq"])
            if row["prev_hash"] != expected_prev:
                return LedgerVerificationReport(
                    ok=False,
                    total_events=len(rows),
                    broken_seq=seq,
                    reason=f"prev_hash mismatch at seq={seq}",
                    head_hash=expected_prev,
                )
            recomputed = self._compute_event_hash(
                event_id=row["event_id"],
                timestamp=row["timestamp"],
                stream=row["stream"],
                actor_role=row["actor_role"],
                event_type=row["event_type"],
                payload_json=row["payload_json"],
                prev_hash=row["prev_hash"],
            )
            if row["event_hash"] != recomputed:
                return LedgerVerificationReport(
                    ok=False,
                    total_events=len(rows),
                    broken_seq=seq,
                    reason=f"event_hash tampered at seq={seq}",
                    head_hash=expected_prev,
                )
            expected_prev = row["event_hash"]
        return LedgerVerificationReport(
            ok=True,
            total_events=len(rows),
            head_hash=expected_prev,
        )

    def freeze_snapshot(
        self,
        label: str,
        content_payload: Dict[str, Any],
        metadata: Optional[Dict[str, Any]] = None,
        store_state: bool = True,
    ) -> SnapshotRecord:
        report = self.verify_chain_integrity()
        if not report.ok:
            raise RuntimeError(f"Cannot freeze snapshot on corrupted ledger: {report.reason}")
        layer_hashes: Dict[str, str] = {}
        for layer_key in ("t0", "t1", "t2", "t3", "vault"):
            if layer_key in content_payload:
                layer_hashes[layer_key] = canonical_hash(content_payload[layer_key])
        with self._connect() as conn:
            row = conn.execute(
                "SELECT seq, event_hash FROM immutable_events ORDER BY seq DESC LIMIT 1"
            ).fetchone()
            head_seq = int(row["seq"]) if row is not None else 0
            head_hash = row["event_hash"] if row is not None else GENESIS_HASH

            snapshot_id = f"snap_{uuid4().hex[:12]}"
            created_at = datetime.now(timezone.utc).isoformat()
            content_hash = canonical_hash(content_payload)
            meta = metadata or {}
            state_str = canonical_json(content_payload) if store_state else None
            conn.execute(
                """
                INSERT INTO immutable_snapshots (
                    snapshot_id, label, created_at, head_event_seq,
                    head_event_hash, content_hash, layer_hashes_json, state_json, metadata_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    snapshot_id,
                    label,
                    created_at,
                    head_seq,
                    head_hash,
                    content_hash,
                    canonical_json(layer_hashes),
                    state_str,
                    canonical_json(meta),
                ),
            )
        return SnapshotRecord(
            snapshot_id=snapshot_id,
            label=label,
            created_at=created_at,
            head_event_seq=head_seq,
            head_event_hash=head_hash,
            content_hash=content_hash,
            layer_hashes=layer_hashes,
            metadata=meta,
        )

    @staticmethod
    def _row_to_snapshot(row: sqlite3.Row) -> SnapshotRecord:
        raw_layers = row["layer_hashes_json"] if "layer_hashes_json" in row.keys() else "{}"
        return SnapshotRecord(
            snapshot_id=row["snapshot_id"],
            label=row["label"],
            created_at=row["created_at"],
            head_event_seq=int(row["head_event_seq"]),
            head_event_hash=row["head_event_hash"],
            content_hash=row["content_hash"],
            layer_hashes=json.loads(raw_layers or "{}"),
            metadata=json.loads(row["metadata_json"]),
        )

    def get_snapshot(self, label: str) -> Optional[SnapshotRecord]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM immutable_snapshots WHERE label = ? ORDER BY created_at DESC LIMIT 1",
                (label,),
            ).fetchone()
        if row is None:
            return None
        return self._row_to_snapshot(row)

    def list_snapshots(self) -> List[SnapshotRecord]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM immutable_snapshots ORDER BY rowid ASC").fetchall()
        return [self._row_to_snapshot(r) for r in rows]

    def get_snapshot_state(self, snapshot_id_or_label: str) -> Optional[Dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT state_json FROM immutable_snapshots
                WHERE snapshot_id = ? OR label = ?
                ORDER BY rowid DESC LIMIT 1
                """,
                (snapshot_id_or_label, snapshot_id_or_label),
            ).fetchone()
        if row is None or not row["state_json"]:
            return None
        return json.loads(row["state_json"])
