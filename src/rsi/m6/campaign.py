"""Persistent outer-loop schedule. Each round owns one epoch or a recorded duplicate."""

from __future__ import annotations

import os
import sqlite3
from contextlib import contextmanager
from uuid import uuid4

from rsi.m6.evolution_engine import HGMCladeArchive
from rsi.m6.schemas import M6CampaignRequest, M6CampaignResult, M6EpochResult, SkippedEpoch


class CampaignStore:
    def __init__(self, archive: HGMCladeArchive):
        self.archive = archive
        with archive.connect() as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS m6_campaigns (
                    campaign_id TEXT PRIMARY KEY, block_id TEXT NOT NULL, config TEXT NOT NULL,
                    max_epochs INTEGER NOT NULL, status TEXT NOT NULL, last_error TEXT NOT NULL DEFAULT ''
                );
                CREATE UNIQUE INDEX IF NOT EXISTS m6_active_campaign ON m6_campaigns(block_id)
                    WHERE status IN ('READY','AWAITING_BENCHMARK');
                CREATE TABLE IF NOT EXISTS m6_campaign_rounds (
                    campaign_id TEXT NOT NULL, ordinal INTEGER NOT NULL, epoch_id TEXT UNIQUE,
                    reason TEXT NOT NULL DEFAULT '', PRIMARY KEY(campaign_id, ordinal)
                );
            """)

    def start(self, request: M6CampaignRequest) -> str:
        with self.archive.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            existing = db.execute(
                "SELECT campaign_id, config FROM m6_campaigns WHERE block_id=? AND status IN "
                "('READY','AWAITING_BENCHMARK')", (request.target_block_id,),
            ).fetchone()
            if existing:
                if M6CampaignRequest.model_validate_json(existing["config"]) != request:
                    raise ValueError("该策略块已有进行中的外环。请先完成或停止当前计划。")
                return existing["campaign_id"]
            cid = f"campaign_{uuid4().hex}"
            db.execute("INSERT INTO m6_campaigns(campaign_id, block_id, config, max_epochs, status) "
                       "VALUES(?,?,?,?, 'READY')", (cid, request.target_block_id, request.model_dump_json(), request.max_epochs))
            return cid

    def get(self, cid: str) -> M6CampaignResult:
        with self.archive.connect() as db:
            db.execute("BEGIN")
            item = db.execute("SELECT * FROM m6_campaigns WHERE campaign_id=?", (cid,)).fetchone()
            if item is None:
                raise KeyError(f"外环计划不存在：{cid}")
            rounds = db.execute("SELECT r.ordinal, r.reason, e.result_json FROM m6_campaign_rounds r "
                                "LEFT JOIN m6_epochs e ON e.epoch_id=r.epoch_id "
                                "WHERE r.campaign_id=? ORDER BY r.ordinal", (cid,)).fetchall()
        epochs = [M6EpochResult.model_validate_json(r["result_json"]) for r in rounds if r["result_json"]]
        return M6CampaignResult(
            campaign_id=cid, target_block_id=item["block_id"], max_epochs=item["max_epochs"], status=item["status"],
            attempted_epochs=len(rounds), completed_epochs=sum(e.status in {"PROMOTED","REJECTED"} for e in epochs),
            epochs=epochs, last_error=item["last_error"],
            skipped_epochs=[SkippedEpoch(ordinal=r["ordinal"], reason=r["reason"]) for r in rounds if r["reason"]],
        )

    def request(self, cid: str) -> M6CampaignRequest:
        with self.archive.connect() as db:
            row = db.execute("SELECT config FROM m6_campaigns WHERE campaign_id=?", (cid,)).fetchone()
        if row is None:
            raise KeyError(f"外环计划不存在：{cid}")
        return M6CampaignRequest.model_validate_json(row[0])

    def list(self) -> list[M6CampaignResult]:
        with self.archive.connect() as db:
            ids = [r[0] for r in db.execute("SELECT campaign_id FROM m6_campaigns ORDER BY rowid DESC")]
        return [self.get(cid) for cid in ids]

    def stop(self, cid: str) -> M6CampaignResult:
        with self.archive.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            changed = db.execute(
                "UPDATE m6_campaigns SET status='STOPPED', last_error='' WHERE campaign_id=? "
                "AND status IN ('READY','AWAITING_BENCHMARK')", (cid,),
            ).rowcount
            if changed:
                row = db.execute(
                    "SELECT e.result_json FROM m6_campaign_rounds r JOIN m6_epochs e ON e.epoch_id=r.epoch_id "
                    "WHERE r.campaign_id=? ORDER BY r.ordinal DESC LIMIT 1", (cid,),
                ).fetchone()
                if row:
                    epoch = M6EpochResult.model_validate_json(row[0])
                    if epoch.status == "AWAITING_BENCHMARK":
                        epoch.status = "STOPPED"
                        db.execute("UPDATE m6_epochs SET result_json=? WHERE epoch_id=?",
                                   (epoch.model_dump_json(), epoch.epoch_id))
        return self.get(cid)

    def record_error(self, cid: str, error: str) -> None:
        with self.archive.connect() as db:
            db.execute("UPDATE m6_campaigns SET last_error=? WHERE campaign_id=? AND status='READY'", (error, cid))

    @staticmethod
    def ready_or_exhausted(db: sqlite3.Connection, cid: str, reason: str = "") -> None:
        db.execute(
            "UPDATE m6_campaigns SET status=CASE WHEN (SELECT COUNT(*) FROM m6_campaign_rounds "
            "WHERE campaign_id=?) >= max_epochs THEN 'LIMIT_REACHED' ELSE 'READY' END, last_error=? "
            "WHERE campaign_id=? AND status IN ('READY','AWAITING_BENCHMARK')", (cid, reason, cid),
        )

    @contextmanager
    def generation_lock(self, cid: str):
        # One paid generation per round. OS ownership is released if the worker exits.
        folder = self.archive.db_path.parent / "m6_locks"
        folder.mkdir(exist_ok=True)
        with (folder / (cid + ".lock")).open("a+b") as stream:
            try:
                if os.name == "nt":
                    import msvcrt
                    stream.seek(0)
                    msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl
                    fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError as exc:
                raise ValueError("该外环计划正在生成候选，请刷新进度。") from exc
            yield
