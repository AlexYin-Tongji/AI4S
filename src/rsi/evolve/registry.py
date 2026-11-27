"""Registry for # EVOLVE-BLOCK prompt/strategy surfaces (M6-only write, CaMeL-guarded)."""

from __future__ import annotations

import json
import sqlite3
from contextlib import nullcontext
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field

from rsi.anchor.camel_guard import CaMeLGuard
from rsi.anchor.ledger import canonical_hash
from rsi.types import ActionKind, CallerContext, ResourceKind


class EvolveBlockRecord(BaseModel):
    block_id: str
    module: str
    version: int
    content: str
    content_hash: str
    updated_at: str
    metadata: Dict[str, Any] = Field(default_factory=dict)


class EvolveBlockRegistry:
    """Stores versioned # EVOLVE-BLOCK templates. Only M6 can mutate after gating."""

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
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS evolve_blocks (
                    block_id TEXT NOT NULL,
                    version INTEGER NOT NULL,
                    module TEXT NOT NULL,
                    content TEXT NOT NULL,
                    content_hash TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    metadata_json TEXT NOT NULL,
                    PRIMARY KEY (block_id, version)
                )
                """
            )

    def seed_default(
        self,
        block_id: str,
        module: str,
        content: str,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> EvolveBlockRecord:
        """Idempotently seed v1 default template if not yet registered."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM evolve_blocks WHERE block_id = ? ORDER BY version DESC LIMIT 1",
                (block_id,),
            ).fetchone()
            if row is not None:
                return EvolveBlockRecord(
                    block_id=row["block_id"],
                    module=row["module"],
                    version=int(row["version"]),
                    content=row["content"],
                    content_hash=row["content_hash"],
                    updated_at=row["updated_at"],
                    metadata=json.loads(row["metadata_json"]),
                )
            now = datetime.now(timezone.utc).isoformat()
            chash = canonical_hash({"block_id": block_id, "content": content})
            meta = metadata or {"origin": "default_seed"}
            conn.execute(
                """
                INSERT INTO evolve_blocks (
                    block_id, version, module, content, content_hash, updated_at, metadata_json
                ) VALUES (?, 1, ?, ?, ?, ?, ?)
                """,
                (block_id, module, content, chash, now, json.dumps(meta, ensure_ascii=False)),
            )
        return EvolveBlockRecord(
            block_id=block_id,
            module=module,
            version=1,
            content=content,
            content_hash=chash,
            updated_at=now,
            metadata=meta,
        )

    def get_latest(self, ctx: CallerContext, block_id: str) -> Optional[EvolveBlockRecord]:
        CaMeLGuard.assert_allowed(ctx, ResourceKind.EVOLVE_BLOCK, ActionKind.READ)
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM evolve_blocks WHERE block_id = ? ORDER BY version DESC LIMIT 1",
                (block_id,),
            ).fetchone()
        if row is None:
            return None
        return EvolveBlockRecord(
            block_id=row["block_id"],
            module=row["module"],
            version=int(row["version"]),
            content=row["content"],
            content_hash=row["content_hash"],
            updated_at=row["updated_at"],
            metadata=json.loads(row["metadata_json"]),
        )

    def update_block(
        self,
        ctx: CallerContext,
        block_id: str,
        module: str,
        new_content: str,
        metadata: Optional[Dict[str, Any]] = None,
        *,
        connection: Optional[sqlite3.Connection] = None,
        expected_version: Optional[int] = None,
    ) -> EvolveBlockRecord:
        """Write a new version of an # EVOLVE-BLOCK (strictly restricted to ModuleRole.M6)."""
        CaMeLGuard.assert_allowed(ctx, ResourceKind.EVOLVE_BLOCK, ActionKind.WRITE_EVOLVE)
        with (nullcontext(connection) if connection is not None else self._connect()) as conn:
            if not conn.in_transaction:
                conn.execute("BEGIN IMMEDIATE")
            row = conn.execute(
                "SELECT MAX(version) AS max_v FROM evolve_blocks WHERE block_id = ?",
                (block_id,),
            ).fetchone()
            next_v = int(row["max_v"] or 0) + 1
            if expected_version is not None and next_v != expected_version + 1:
                raise ValueError("当前主干已更新，请以最新主干重新评测候选。")
            now = datetime.now(timezone.utc).isoformat()
            chash = canonical_hash({"block_id": block_id, "version": next_v, "content": new_content})
            meta = metadata or {}
            conn.execute(
                """
                INSERT INTO evolve_blocks (
                    block_id, version, module, content, content_hash, updated_at, metadata_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (block_id, next_v, module, new_content, chash, now, json.dumps(meta, ensure_ascii=False)),
            )
        return EvolveBlockRecord(
            block_id=block_id,
            module=module,
            version=next_v,
            content=new_content,
            content_hash=chash,
            updated_at=now,
            metadata=meta,
        )

    def list_blocks(self, ctx: CallerContext) -> List[EvolveBlockRecord]:
        CaMeLGuard.assert_allowed(ctx, ResourceKind.EVOLVE_BLOCK, ActionKind.READ)
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT e.* FROM evolve_blocks e
                INNER JOIN (
                    SELECT block_id, MAX(version) AS max_v FROM evolve_blocks GROUP BY block_id
                ) m ON e.block_id = m.block_id AND e.version = m.max_v
                ORDER BY e.block_id ASC
                """
            ).fetchall()
        return [
            EvolveBlockRecord(
                block_id=r["block_id"],
                module=r["module"],
                version=int(r["version"]),
                content=r["content"],
                content_hash=r["content_hash"],
                updated_at=r["updated_at"],
                metadata=json.loads(r["metadata_json"]),
            )
            for r in rows
        ]
