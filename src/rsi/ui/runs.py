"""Durable research run journal and cross-process single-writer project leases."""

from __future__ import annotations

import json
import os
import sqlite3
import logging
from contextlib import closing, contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterator
from uuid import uuid4

from pydantic import BaseModel
from rsi.anchor.ledger import ImmutableEventLedger
from rsi.kb.t2_ledger import T2HypothesisLedger
from rsi.m2.adversary import accepted_review
from rsi.types import CallerContext, ModuleRole
from rsi.workspaces import ProjectCatalog, WorkspaceConflict, safe_project_file, write_json_file


class ProjectBusy(RuntimeError):
    pass


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


class RunJournal:
    def __init__(self, data_dir: Path) -> None:
        self.projects = ProjectCatalog(data_dir)
        self.lock_dir = data_dir / "run_locks"
        self.lock_dir.mkdir(parents=True, exist_ok=True)
        self.path = data_dir / "research_runs.sqlite3"
        with self._connection() as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.executescript("""
                CREATE TABLE IF NOT EXISTS runs (
                    run_id TEXT PRIMARY KEY, project_id TEXT NOT NULL, kind TEXT NOT NULL,
                    query_raw TEXT NOT NULL, status TEXT NOT NULL, stage TEXT NOT NULL,
                    iteration INTEGER NOT NULL, created_at TEXT NOT NULL, updated_at TEXT NOT NULL,
                    error TEXT, result TEXT
                );
                CREATE INDEX IF NOT EXISTS runs_project ON runs(project_id, created_at DESC);
                CREATE TABLE IF NOT EXISTS events (
                    id INTEGER PRIMARY KEY, run_id TEXT NOT NULL, stage TEXT NOT NULL,
                    iteration INTEGER NOT NULL, at TEXT NOT NULL, state TEXT NOT NULL,
                    artifact TEXT, detail TEXT
                );
                CREATE INDEX IF NOT EXISTS events_run ON events(run_id, id);
            """)
            db.execute("BEGIN IMMEDIATE")
            if "detail" not in {row[1] for row in db.execute("PRAGMA table_info(events)")}:
                db.execute("ALTER TABLE events ADD COLUMN detail TEXT")
            columns = {row[1] for row in db.execute("PRAGMA table_info(runs)")}
            for field in ("stop_reason", "stop_code", "artifact_error", "parameters"):
                if field not in columns:
                    db.execute(f"ALTER TABLE runs ADD COLUMN {field} TEXT")
            # M2 historically recorded a quality gate rejection as a runtime failure.
            # A network failure during a later revision remains a genuine failure.
            db.execute("UPDATE runs SET status='needs_revision', stop_code='M2_REVISION_REQUIRED', "
                       "stop_reason=error, error=NULL WHERE status='failed' AND stage='M2' AND "
                       "(error LIKE 'M2 候选仍需修订%' OR error LIKE 'M2 模型代码未通过无网沙盒自检%' "
                       "OR error LIKE 'M2 候选假设未通过先验偏移去重门控%')")
            db.execute("UPDATE runs SET stop_code='EXECUTION_ERROR' WHERE status='failed' AND stop_code IS NULL")
            db.execute("UPDATE runs SET stop_code='MODEL_TIMEOUT' WHERE stage='M2' AND status='failed' "
                       "AND stop_code='EXECUTION_ERROR' AND error GLOB 'm2_* · * 在 [0-9]* 秒内未完成。'")

    @contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        with closing(sqlite3.connect(self.path, timeout=10)) as db:
            db.row_factory = sqlite3.Row
            with db:
                yield db

    @contextmanager
    def lease(self, project_id: str) -> Iterator[None]:
        # The OS releases this lock even if the server is killed mid-experiment.
        with (self.lock_dir / f"{project_id}.lock").open("a+b") as handle:
            try:
                if os.name == "nt":
                    import msvcrt
                    handle.seek(0)
                    msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl
                    fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError as exc:
                raise ProjectBusy("该项目已有任务在运行，请查看当前运行记录。") from exc
            yield

    def interrupt_abandoned(self, project_id: str) -> None:
        """Called only while holding the project lease."""
        with self._connection() as db:
            affected = db.execute("UPDATE runs SET status='interrupted', updated_at=?, error=?, "
                                  "stop_code='SERVICE_INTERRUPTED' WHERE project_id=? AND status IN "
                                  "('queued', 'running') RETURNING run_id", (_now(), "运行服务已退出。已保存的阶段产物可在本记录中查看。",
                                 project_id)).fetchall()
        for row in affected:
            self.export(row["run_id"])

    def _recover(self, project_id: str | None) -> None:
        with self._connection() as db:
            sql = "SELECT DISTINCT project_id FROM runs WHERE status IN ('queued', 'running')"
            rows = db.execute(sql + (" AND project_id=?" if project_id else ""),
                              (project_id,) if project_id else ()).fetchall()
        for row in rows:
            try:
                with self.lease(row["project_id"]):
                    self.interrupt_abandoned(row["project_id"])
            except ProjectBusy:
                pass

    def create(self, project_id: str, kind: str, query: str, stage: str, parameters: dict | None = None) -> str:
        run_id, now = f"run_{uuid4().hex}", _now()
        with self._connection() as db:
            db.execute("INSERT INTO runs (run_id, project_id, kind, query_raw, status, stage, iteration, created_at, updated_at, parameters) "
                       "VALUES (?, ?, ?, ?, 'queued', ?, 0, ?, ?, ?)",
                       (run_id, project_id, kind, query, stage, now, now, json.dumps(parameters or {}, ensure_ascii=False)))
        return run_id

    def progress(self, run_id: str, stage: str, iteration: int, artifact: BaseModel | None,
                 detail: str | None = None) -> None:
        now = _now()
        state = "completed" if artifact is not None else ("progress" if detail else "started")
        with self._connection() as db:
            db.execute("UPDATE runs SET status='running', stage=?, iteration=?, updated_at=? WHERE run_id=?",
                       (stage, iteration, now, run_id))
            db.execute("INSERT INTO events (run_id, stage, iteration, at, state, artifact, detail) VALUES (?,?,?,?,?,?,?)",
                       (run_id, stage, iteration, now, state,
                        artifact.model_dump_json() if artifact is not None else None, detail))

    def finish(self, run_id: str, *, result: BaseModel | None = None, error: str | None = None,
               status: str | None = None, stop_reason: str | None = None, stop_code: str | None = None,
               release: Callable[[], None] | None = None) -> None:
        status = status or ("failed" if error is not None else "completed")
        stop_code = stop_code or ("EXECUTION_ERROR" if error else None)
        timestamp = _now()
        if release:
            snapshot = self.get(run_id)
            snapshot.update(status=status, error=error, result=result.model_dump(mode="json") if result else None,
                            updated_at=timestamp, stop_reason=stop_reason, stop_code=stop_code)
            self.export(run_id, snapshot=snapshot)
        with self._connection() as db:
            db.execute("UPDATE runs SET status=?, error=?, result=?, updated_at=?, stop_reason=?, stop_code=? WHERE run_id=?",
                       (status, error, result.model_dump_json() if result is not None else None,
                        timestamp, stop_reason, stop_code, run_id))
            if release:
                # The terminal state becomes visible only after the lease is released.
                # A subsequent writer waits for this transaction in interrupt_abandoned.
                release()

    def export(self, run_id: str, *, snapshot: dict | None = None) -> None:
        """Publish the complete journal snapshot atomically alongside the project's other files."""
        run = snapshot if snapshot is not None else self.get(run_id)
        if not run:
            return
        try:
            project = self.projects.resolve(run["project_id"])
            if project.is_dir():
                run["artifact_error"] = None
                if run["kind"] == "inner_loop" and any(e["stage"] == "M2" for e in run["events"]):
                    db_path = safe_project_file(project, "kb.sqlite3")
                    if db_path.is_file():
                        self.attach_drafts(run, db_path)
                target = safe_project_file(project, f"runs/{run_id}.json")
                write_json_file(target, run)
                with self._connection() as db:
                    db.execute("UPDATE runs SET artifact_error=NULL WHERE run_id=? AND artifact_error IS NOT NULL",
                               (run_id,))
        except (OSError, sqlite3.DatabaseError, WorkspaceConflict) as exc:
            # The central journal remains available if a portable project drive disconnects mid-run.
            logging.getLogger(__name__).warning("Cannot save research run %s to its workspace: %s", run_id, exc)
            with self._connection() as db:
                db.execute("UPDATE runs SET artifact_error=? WHERE run_id=?",
                           (f"无法将本次运行记录写入项目目录：{exc}", run_id))

    def attach_drafts(self, run: dict, db_path: Path) -> None:
        """Distinguish this run's output from a previous draft the same objective can resume."""
        run.update(draft_events=[], recovered_draft=None, can_resume_draft=False)
        objectives = [(e["artifact"] or {}).get("objective_id") for e in run["events"]
                      if e["stage"] == "M1" and e["state"] == "completed"]
        if not objectives or not objectives[-1]:
            return
        objective_id = objectives[-1]
        ledger = ImmutableEventLedger(db_path)
        events = ledger.list_events(stream="M2_DRAFTS")
        run["draft_events"] = [e.model_dump(mode="json") for e in events
                               if e.payload.get("objective_id") in objectives and run["created_at"] <= e.timestamp
                               and (run["status"] in {"queued", "running"} or e.timestamp <= run["updated_at"])]
        selected = [e for e in events if e.payload.get("objective_id") == objective_id]
        if run["stage"] != "M2":
            return
        current = [e for e in run["draft_events"] if e["payload"].get("objective_id") == objective_id]
        previous = [e for e in selected if e.timestamp < run["created_at"]]
        sets = [hs for hs in T2HypothesisLedger(db_path, ledger).list_hypothesis_sets(CallerContext(role=ModuleRole.M2))
                if hs.parent_objective_id == objective_id]
        historical = [hs for hs in sets if hs.created_at < run["created_at"]]
        if not any(e["event_type"] == "CANDIDATE_DRAFT" for e in current):
            if previous and previous[-1].event_type != "PREREGISTERED":
                latest = previous[-1]
                attempt = latest.payload.get("attempt_id")
                batch = [e.model_dump(mode="json") for e in previous if attempt and e.payload.get("attempt_id") == attempt]
                if any(e["event_type"] == "CANDIDATE_DRAFT" for e in batch):
                    with self._connection() as db:
                        source = db.execute("SELECT run_id FROM runs WHERE project_id=? AND kind='inner_loop' "
                                            "AND created_at<=? AND updated_at>=? ORDER BY created_at DESC LIMIT 1",
                                            (run["project_id"], latest.timestamp, latest.timestamp)).fetchone()
                    run["recovered_draft"] = {
                        "source": "previous_run", "source_run_id": source["run_id"] if source else None,
                        "objective_id": objective_id, "as_of": latest.timestamp, "events": batch,
                    }
            elif historical and not accepted_review(historical[-1]):
                hs = historical[-1]
                run["recovered_draft"] = {
                    "source": "legacy_hypothesis_set", "source_run_id": None, "objective_id": objective_id,
                    "as_of": hs.created_at, "events": [], "hypothesis_set": hs.model_dump(mode="json"),
                }
        # A newer accepted registration closes the old draft, including when browsing old records.
        has_current_draft = any(e["event_type"] == "CANDIDATE_DRAFT" for e in current)
        last_review_time = selected[-1].timestamp if selected else ""
        accepted_after = any(accepted_review(hs) and hs.created_at >= last_review_time for hs in sets)
        still_open = not (selected and selected[-1].event_type == "PREREGISTERED") and not accepted_after
        run["can_resume_draft"] = bool(still_open and (has_current_draft or run["recovered_draft"])
                                       and run["status"] in {"failed", "interrupted", "needs_revision"})

    def list(self, project_id: str | None = None) -> list[dict[str, Any]]:
        self._recover(project_id)
        fields = ("run_id, project_id, kind, query_raw, status, stage, iteration, created_at, updated_at, "
                  "error, stop_reason, stop_code, artifact_error")
        with self._connection() as db:
            rows = db.execute(f"SELECT {fields} FROM runs " + ("WHERE project_id=? " if project_id else "")
                              + "ORDER BY created_at DESC", (project_id,) if project_id else ())
            return [dict(r) for r in rows]

    def get(self, run_id: str) -> dict[str, Any] | None:
        with self._connection() as db:
            row = db.execute("SELECT project_id, status FROM runs WHERE run_id=?", (run_id,)).fetchone()
        if row is None:
            return None
        if row["status"] in ("queued", "running"):
            self._recover(row["project_id"])
        with self._connection() as db:
            db.execute("BEGIN")
            run = dict(db.execute("SELECT * FROM runs WHERE run_id=?", (run_id,)).fetchone())
            run["result"] = json.loads(run["result"]) if run["result"] else None
            run["parameters"] = json.loads(run["parameters"] or "{}")
            run["events"] = []
            for event in db.execute("SELECT stage, iteration, at, state, artifact, detail FROM events "
                                    "WHERE run_id=? ORDER BY id", (run_id,)):
                item = dict(event)
                item["artifact"] = json.loads(item["artifact"]) if item["artifact"] else None
                run["events"].append(item)
            return run
