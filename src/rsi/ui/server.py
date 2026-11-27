"""FastAPI backend powering the Scientific RSI Local Web UI."""

from __future__ import annotations

import asyncio
import json
import logging
import shutil
import sqlite3
import tempfile
import threading
import time
from contextlib import ExitStack, closing, contextmanager
from pathlib import Path
from typing import Annotated, Any, Dict, List, Literal, Optional
from urllib.parse import urlsplit
from uuid import uuid4

import httpx
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from starlette.background import BackgroundTask
from fastapi.staticfiles import StaticFiles
from pydantic import AfterValidator, BaseModel, ConfigDict, Field, StringConstraints, model_validator

from rsi.config import RSISettings
from rsi.limits import MAX_INNER_ITERATIONS, MIN_AGENT_ROUNDS, MIN_INNER_ITERATIONS
from rsi.workspaces import ProjectCatalog, WorkspaceConflict, safe_project_file
from rsi.ui.artifacts import listed_artifacts, verify_digest
from rsi.evolve import MetaTraceStore
from rsi.kb.manager import KnowledgeBase
from rsi.kb.t3_cold_pool import BANNED_TAG
from rsi.llm.gateway import LLMGateway
from rsi.llm.providers import LLMMessage, ModelTimeoutError, OpenAICompatibleProvider
from rsi.m0.hag import HAGController
from rsi.m0.pipeline import M0ColdStartPipeline
from rsi.m0.schemas import HumanRevisionPatch
from rsi.m1.pipeline import CharterNotLockedError, M1ProblemFramingPipeline
from rsi.m1.schemas import M1EntryReason, M1RunRequest
from rsi.m1.stagnation import StagnationTracker
from rsi.m1.subgraph_scorer import SubgraphTensionScorer
from rsi.m2.pipeline import (
    DuplicateHypothesisError,
    M2HypothesisPipeline,
    MissingObjectiveError,
    ReviewRequiredError,
    SandboxValidationError,
)
from rsi.m2.schemas import M2RunRequest
from rsi.m3.pipeline import ProtocolStore, accepted_review
from rsi.m4.pipeline import TelemetryStore
from rsi.m5.pipeline import AuditStore, OBSERVED_SOURCES, SIMULATION_SOURCES
from rsi.m5.schemas import NextRouteAction
from rsi.m6 import BenchmarkEvidence, M6CampaignRequest, M6EpochRequest, M6MetaEvolutionPipeline
from rsi.orchestrator import InnerLoopConfig, InnerLoopOrchestrator
from rsi.types import CallerContext, ModuleRole
from rsi.ui.runs import ProjectBusy, RunJournal
from rsi.ui.settings_store import (
    LLM_ROLE_DESCRIPTIONS,
    SettingsStore,
    UISettingsUpdatePayload,
)

ProjectID = Annotated[str, StringConstraints(pattern=r"^[\w-][\w.-]{0,127}$"), AfterValidator(ProjectCatalog.validate_id)]
logger = logging.getLogger(__name__)

STATIC_DIR = Path(__file__).resolve().parent / "static"


class FetchModelsRequest(BaseModel):
    provider_id: str
    base_url: str
    api_key: Optional[str] = None
    api_key_env: str = ""


class TestProviderRequest(BaseModel):
    provider_id: str
    base_url: str
    model: str
    api_key: Optional[str] = None
    api_key_env: str = ""
    enable_thinking: bool = False


class FormalRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    @model_validator(mode="before")
    @classmethod
    def accept_legacy_inactive_flags(cls, values):
        if not isinstance(values, dict):
            return values
        clean = dict(values)
        if clean.get("demo_mode") in (None, False):
            clean.pop("demo_mode", None)
        if clean.get("inject_paradigm_anomaly_on_iter") is None:
            clean.pop("inject_paradigm_anomaly_on_iter", None)
        return clean


class M0StartRequest(FormalRequest):
    query_raw: str
    workspace_dir: Optional[Path] = None
    project_id: Optional[ProjectID] = None


class M0FeedbackRequest(FormalRequest):
    patch: HumanRevisionPatch


class T3RecallRequest(BaseModel):
    query: str
    top_k: int = Field(default=5, ge=1, le=10)


class KBAskRequest(FormalRequest):
    question: str
    top_k: int = Field(default=5, ge=1, le=8)


class T3TagRequest(BaseModel):
    tag: str = BANNED_TAG


class T0ReviseCharterRequest(FormalRequest):
    revision_reason: str = Field(min_length=3, max_length=1000)
    scope_overrides: Dict[str, Any] = Field(default_factory=dict)
    add_axioms: List[Dict[str, Any]] = Field(default_factory=list)
    add_glossary: List[Dict[str, Any]] = Field(default_factory=list)


class M1FrameAPIRequest(FormalRequest):
    entry_reason: M1EntryReason = M1EntryReason.NORMAL_ADVANCE
    infeasible_channels: List[str] = Field(default_factory=list)
    force_subgraph_id: Optional[str] = None
    t3_top_k: int = Field(default=4, ge=3, le=5)
    notes: str = ""


class M2ProposeAPIRequest(FormalRequest):
    objective_id: Optional[str] = None
    supersedes_id: Optional[str] = None
    tau_sim: float = Field(default=0.88, gt=0.0, lt=1.0)
    tau_pred: float = Field(default=0.05, ge=0.0, le=1.0)
    enable_adversary: Literal[True] = True
    max_revision_rounds: int = Field(default=MIN_INNER_ITERATIONS, ge=MIN_AGENT_ROUNDS, le=50)
    notes: str = ""


class InnerLoopAPIRequest(FormalRequest):
    initial_budget: float = Field(default=60.0, gt=0.0)
    max_iterations: int = Field(default=MIN_INNER_ITERATIONS, ge=MIN_INNER_ITERATIONS, le=MAX_INNER_ITERATIONS)
    target_ri_width: float = Field(default=0.12, gt=0.0, lt=1.0)
    resume_objective_id: Optional[str] = None
    resume_hypothesis_set_id: Optional[str] = None
    start_from_m1: bool = False


class ResearchRunRequest(InnerLoopAPIRequest):
    kind: Literal["m0", "feedback", "inner_loop"]
    project_id: Optional[ProjectID] = None
    query_raw: str = ""
    patch: Optional[HumanRevisionPatch] = None
    workspace_dir: Optional[Path] = None


class M6EpochAPIRequest(FormalRequest):
    target_block_id: str = "m0.scoper.system"
    delta_min_gain: float = Field(default=0.02, ge=0.0)
    delta_tol: float = Field(default=0.01, ge=0.0)


class AdvanceCampaignRequest(FormalRequest):
    evidence: Optional[BenchmarkEvidence] = None
    stop: bool = False


def create_app(data_dir: Optional[Path] = None) -> FastAPI:
    base_settings = RSISettings()
    effective_data_dir = data_dir or base_settings.data_dir
    store = SettingsStore(data_dir=effective_data_dir, env_settings=base_settings)

    app = FastAPI(title="Scientific RSI Workbench", version="0.1.0")
    if STATIC_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    projects = ProjectCatalog(effective_data_dir)

    @app.exception_handler(WorkspaceConflict)
    async def workspace_conflict(request, exc):
        return JSONResponse(status_code=409, content={"detail": str(exc)})

    def _project_meta_path(project_id: ProjectID) -> Path:
        return projects.resolve(project_id) / "ui_meta.json"

    journal = RunJournal(effective_data_dir)

    def _formal_project(project_id: ProjectID) -> Path:
        pdir = projects.resolve(project_id)
        if not pdir.is_dir():
            raise HTTPException(404, "该项目不存在。")
        meta = _project_meta_path(project_id)
        if meta.exists() and json.loads(meta.read_text(encoding="utf-8")).get("demo_mode"):
            raise HTTPException(409, "历史演示项目只供查阅。请创建正式研究项目。")
        return pdir

    @contextmanager
    def _project_writer(project_id: ProjectID):
        try:
            with journal.lease(project_id):
                journal.interrupt_abandoned(project_id)
                yield
        except ProjectBusy as exc:
            raise HTTPException(409, str(exc)) from exc

    def _require_model(runtime: RSISettings, *, extraction: bool = False) -> None:
        roles = [("P-LLM", runtime.pllm_base_url, runtime.pllm_api_key)]
        if extraction:
            roles.append(("Q-LLM", runtime.qllm_base_url, runtime.effective_qllm_api_key()))
        for role, url, key in roles:
            if not key and urlsplit(url).hostname not in {"localhost", "127.0.0.1", "::1"}:
                raise HTTPException(400, f"请先在模型设置中配置 {role} 的 API Key。")

    def _resume_config(req: ResearchRunRequest, kb: KnowledgeBase) -> InnerLoopConfig:
        objective_id = req.resume_objective_id
        hset_id = req.resume_hypothesis_set_id
        m1_entry = M1EntryReason.NORMAL_ADVANCE
        infeasible_channels = []
        if sum(bool(v) for v in (objective_id, hset_id, req.start_from_m1)) > 1:
            raise HTTPException(422, "只能选择一个继续执行的目标或预注册假设集。")
        ctx = CallerContext(role=ModuleRole.ANCHOR)
        sets = kb.t2.list_hypothesis_sets(ctx)
        latest_obj = StagnationTracker(kb.db_path).get_latest_objective()
        if hset_id:
            chosen = next((hs for hs in sets if hs.hypothesis_set_id == hset_id), None)
            if not chosen:
                raise HTTPException(404, "所选预注册假设集不存在。")
        elif not objective_id and not req.start_from_m1 and latest_obj:
            if latest_obj.t0_review_alert:
                raise HTTPException(409, latest_obj.t0_review_reason or "研究章程待人工复核。请先核对边界。")
            same = [hs for hs in sets if hs.parent_objective_id == latest_obj.objective_id]
            chosen = same[-1] if same else None
            if chosen and accepted_review(chosen):
                latest_id = chosen.hypothesis_set_id
                reports = [a for a in AuditStore(kb.db_path).list_audits() if a.hypothesis_set_id == latest_id]
                audit_route = reports[-1].next_route.value if reports else None
                route = audit_route
                reason = ""
                for entry in journal.list(kb.project_id):
                    if entry["kind"] != "inner_loop" or entry["status"] != "completed":
                        continue
                    if reports and entry["updated_at"] < reports[-1].created_at:
                        break
                    summary = journal.get(entry["run_id"])["result"] or {}
                    package = summary.get("latest_preregistration") or {}
                    if (package.get("hypothesis_set") or {}).get("hypothesis_set_id") == latest_id:
                        route = summary.get("final_route", route)
                        reason = summary.get("stop_reason", "")
                        break
                if route in {NextRouteAction.DELIVER_BUDGET_EXHAUSTED.value, NextRouteAction.DELIVER_ITERATION_LIMIT.value} and audit_route in {
                    NextRouteAction.REENTER_M1_ANOMALY.value, NextRouteAction.REQUEST_HUMAN_REVIEW.value, NextRouteAction.FALLBACK_M1_CHANNEL.value,
                }:
                    route = audit_route
                if route == NextRouteAction.REQUEST_HUMAN_REVIEW.value:
                    raise HTTPException(409, reason or "上次审计请求人工复核。请先检查已保存的审计解释。")
                if route in {NextRouteAction.DELIVER_CONVERGED_SUPPORT.value,
                             NextRouteAction.DELIVER_FALSIFIED_OR_REFRAME.value,
                             NextRouteAction.REENTER_M1_ANOMALY.value, NextRouteAction.FALLBACK_M1_CHANNEL.value}:
                    chosen = None
                    if route == NextRouteAction.REENTER_M1_ANOMALY.value:
                        m1_entry = M1EntryReason.ANOMALY_REENTRY
                    elif route == NextRouteAction.FALLBACK_M1_CHANNEL.value:
                        m1_entry = M1EntryReason.CHANNEL_FALLBACK
                        if reports:
                            infeasible_channels = [t.channel for t in TelemetryStore(kb.db_path).list_telemetry()
                                                   if t.telemetry_id == reports[-1].telemetry_id]
            if not same and not latest_obj.human_data_request and not latest_obj.t0_review_alert:
                objective_id = latest_obj.objective_id
        else:
            chosen = None
        if chosen:
            if not accepted_review(chosen):
                if hset_id:
                    raise HTTPException(409, "该假设集未通过反方审查，请从其研究目标重新提出候选。")
                objective_id = chosen.parent_objective_id
            else:
                hset_id = chosen.hypothesis_set_id
        return InnerLoopConfig(initial_budget=req.initial_budget, max_iterations=req.max_iterations,
                               target_ri_width=req.target_ri_width, resume_objective_id=objective_id,
                               resume_hypothesis_set_id=hset_id, initial_m1_entry=m1_entry,
                               initial_infeasible_channels=infeasible_channels)

    def _submit(req: ResearchRunRequest, *, local_dataset_paths: bool = False) -> dict:
        if req.kind != "m0" and not req.project_id:
            raise HTTPException(422, "请选择研究项目。")
        pid = req.project_id or f"proj_{uuid4().hex[:12]}"
        runtime = store.to_runtime_rsi_settings()
        stage = {"m0": "M0", "feedback": "HAG", "inner_loop": "M1"}[req.kind]
        pdir = projects.resolve(pid)
        # Acquire before validation to prevent two requests from passing the same gate.
        guard = ExitStack()
        try:
            guard.enter_context(_project_writer(pid))
            config = None
            if req.kind == "m0":
                if not req.query_raw.strip():
                    raise HTTPException(422, "请输入研究问题。")
                _require_model(runtime, extraction=True)
                try:
                    pdir = projects.register(pid, req.workspace_dir)
                except WorkspaceConflict:
                    raise
                except (ValueError, OSError) as exc:
                    raise HTTPException(422, f"无法使用项目目录：{exc}") from exc
            else:
                if req.workspace_dir is not None:
                    raise HTTPException(422, "项目目录只能在创建研究时指定。")
                _formal_project(pid)
                if not (pdir / "m0_session.json").exists():
                    raise HTTPException(409, "项目尚未完成冷启动。")
                kb = KnowledgeBase(pid, pdir)
                if req.kind == "feedback":
                    if req.patch is None:
                        raise HTTPException(422, "请提交研究边界校准决策。")
                    if kb.t0.is_locked() or (pdir / "exploratory_evidence_report.md").exists():
                        raise HTTPException(409, "该项目的校准已结束。")
                    if req.patch.upload_dataset_paths and not local_dataset_paths:
                        raise HTTPException(422, "请使用数据上传入口提交研究文件。")
                    if req.patch.decision.value == "STOP" or (
                        req.patch.decision.value == "REVISE" and req.patch.delta_search_queries
                    ):
                        _require_model(runtime, extraction=bool(req.patch.delta_search_queries))
                else:
                    if not kb.t0.is_locked():
                        raise HTTPException(409, "请先确认研究边界并锁定章程。")
                    _require_model(runtime)
                    config = _resume_config(req, kb)
            parameters = config.model_dump(mode="json") if config else req.model_dump(
                mode="json", include={"patch", "workspace_dir"}, exclude_none=True,
            )
            run_id = journal.create(pid, req.kind, req.query_raw.strip(), stage, parameters=parameters)
            journal.export(run_id)

            async def execute():
                def progress(stage, iteration, artifact, detail=None):
                    journal.progress(run_id, stage, iteration, artifact, detail)
                    journal.export(run_id)

                if req.kind == "inner_loop":
                    orch = InnerLoopOrchestrator.from_settings(runtime, project_id=pid)
                    return await orch.run(
                        config, on_progress=progress,
                        on_detail=lambda stage, iteration, detail: progress(stage, iteration, None, detail),
                    )
                progress(stage, 0, None)
                m0 = M0ColdStartPipeline.from_settings(runtime, project_id=pid)
                if req.kind == "m0":
                    result = await m0.start(
                        req.query_raw.strip(),
                        on_step=lambda detail: progress("M0", 0, None, detail),
                    )
                else:
                    result = await m0.submit_human_feedback(req.patch)
                progress(stage, 0, result)
                return result

            def worker():
                try:
                    result = asyncio.run(execute())
                    route = getattr(result, "final_route", None)
                    terminal = dict(result=result, stop_reason=getattr(result, "stop_reason", None),
                                    stop_code=route.value if route else getattr(result, "status", None))
                except (ReviewRequiredError, DuplicateHypothesisError, SandboxValidationError) as exc:
                    terminal = dict(status="needs_revision", stop_reason=str(exc), stop_code="M2_REVISION_REQUIRED")
                except ModelTimeoutError as exc:
                    terminal = dict(error=str(exc), stop_code="MODEL_TIMEOUT")
                except Exception as exc:
                    terminal = dict(error=str(exc) or type(exc).__name__)
                try:
                    journal.finish(run_id, **terminal, release=guard.close)
                finally:
                    guard.close()

            threading.Thread(target=worker, name=f"research-{pid}", daemon=True).start()
        except BaseException:
            guard.close()
            raise
        return {**journal.get(run_id), "workspace_dir": str(pdir),
                "custom_workspace": pdir != projects.defaults / pid}

    @app.post("/api/runs", status_code=202)
    def start_run(req: ResearchRunRequest) -> dict:
        return {"run": _submit(req)}

    @app.get("/api/runs")
    def list_runs(project_id: Optional[ProjectID] = None) -> dict:
        return {"runs": journal.list(project_id)}

    @app.get("/api/runs/{run_id}")
    def get_run(run_id: str) -> dict:
        run = journal.get(run_id)
        if run is None:
            raise HTTPException(404, "运行记录不存在。")
        run.update(draft_events=[], recovered_draft=None, can_resume_draft=False)
        if run["kind"] == "inner_loop" and any(e["stage"] == "M2" for e in run["events"]):
            pid = run["project_id"]
            pdir = projects.resolve(pid)
            if (pdir / "kb.sqlite3").exists():
                journal.attach_drafts(run, pdir / "kb.sqlite3")
        workspace = projects.locations().get(run["project_id"])
        run["workspace_dir"] = str(workspace) if workspace else None
        run["custom_workspace"] = bool(workspace and workspace != projects.defaults / run["project_id"])
        return {"run": run}

    async def _wait_for_record(req: ResearchRunRequest, *, local_dataset_paths: bool = False) -> dict:
        run = await asyncio.to_thread(_submit, req, local_dataset_paths=local_dataset_paths)
        while run["status"] in {"queued", "running"}:
            await asyncio.sleep(0.25)
            run = await asyncio.to_thread(journal.get, run["run_id"])
        return run

    app.state.run_research = _wait_for_record

    async def _wait_for_run(req: ResearchRunRequest) -> dict:
        run = await _wait_for_record(req)
        if run["status"] != "completed":
            if run["status"] == "needs_revision":
                return {"project_id": run["project_id"], "run_id": run["run_id"], "status": "needs_revision",
                        "stop_reason": run["stop_reason"], "stop_code": run["stop_code"]}
            raise HTTPException(422, run["error"] or run["stop_reason"])
        return run["result"]

    @app.get("/")
    async def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    # ============================================================
    # 1. Settings & DeepSeek-Harness-style Provider Pool Endpoints
    # ============================================================
    @app.get("/api/settings")
    async def get_settings() -> Dict[str, Any]:
        state = store.load_state()
        return {
            "settings": state.model_dump(mode="json"),
            "role_descriptions": LLM_ROLE_DESCRIPTIONS,
            "frozen_anchor_summary": (
                "以下组件不依赖大模型，由冻结外部锚点（确定性 Python/SciPy）严格执行："
                "主观逻辑观点元组、5态因果 PAG 投影、分离存储 rMAP 矩匹配、GRADE→ESS 封顶、"
                "DOI/arXiv 真实性核验、CaMeL 权限拦截与 SHA-256 哈希链账本。"
            ),
        }

    @app.put("/api/settings")
    async def update_settings(payload: UISettingsUpdatePayload) -> Dict[str, Any]:
        try:
            updated = store.save_state(payload)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        return {"ok": True, "settings": updated.model_dump(mode="json")}

    @app.post("/api/providers/fetch-models")
    async def fetch_provider_models(req: FetchModelsRequest) -> Dict[str, Any]:
        """DeepSeek-Harness-style 'Fetch available models' against OpenAI-compatible /models endpoint."""
        api_key = (
            req.api_key.strip()
            if req.api_key and req.api_key.strip()
            else store.resolve_provider_test_key(req.provider_id, req.base_url)
        )
        base = req.base_url.rstrip("/")
        url = f"{base}/models" if base.endswith("/v1") or "compatible-mode" in base else f"{base}/v1/models"
        headers: Dict[str, str] = {}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"

        try:
            async with httpx.AsyncClient(timeout=15.0) as client:
                resp = await client.get(url, headers=headers)
                if resp.status_code != 200 and url.endswith("/v1/models"):
                    # Fallback for providers hosting /models directly under base_url
                    resp = await client.get(f"{base}/models", headers=headers)
                resp.raise_for_status()
                body = resp.json()
            models = sorted(
                {str(m["id"]) for m in body.get("data", []) if isinstance(m, dict) and m.get("id")}
            )
            return {"ok": True, "models": models, "count": len(models)}
        except Exception as exc:
            return {"ok": False, "models": [], "error": f"拉取模型列表失败：{exc}"}

    @app.post("/api/providers/test")
    async def test_provider_connection(req: TestProviderRequest) -> Dict[str, Any]:
        api_key = (
            req.api_key.strip()
            if req.api_key and req.api_key.strip()
            else store.resolve_provider_test_key(req.provider_id, req.base_url)
        )
        provider = OpenAICompatibleProvider(
            api_key=api_key,
            base_url=req.base_url.strip(),
            model=req.model.strip(),
            timeout_seconds=25.0,
        )
        extra = {"thinking": {"type": "enabled"}} if req.enable_thinking else None
        t0 = time.perf_counter()
        try:
            resp = await provider.complete(
                messages=[LLMMessage(role="user", content="Reply with OK only.")],
                temperature=0.0,
                extra_body=extra,
            )
            ms = int((time.perf_counter() - t0) * 1000)
            return {
                "ok": True,
                "latency_ms": ms,
                "model": resp.model,
                "reply_preview": resp.content[:80],
            }
        except Exception as exc:
            ms = int((time.perf_counter() - t0) * 1000)
            return {"ok": False, "latency_ms": ms, "error": str(exc)}

    # ============================================================
    # 2. Projects & M0 Cold-Start Workbench Endpoints
    # ============================================================
    @app.get("/api/projects")
    def list_projects() -> Dict[str, Any]:
        locations = projects.locations()
        latest_runs = {}
        for run in journal.list():
            latest_runs.setdefault(run["project_id"], run)
        items: List[Dict[str, Any]] = []
        anchor_ctx = CallerContext(role=ModuleRole.ANCHOR)
        for pid, pdir in locations.items():
            try:
                pdir = projects.resolve(pid)
                session_file = pdir / "m0_session.json"
                if not session_file.is_file():
                    continue
                sess = json.loads(session_file.read_text(encoding="utf-8"))
                kb = KnowledgeBase(pid, pdir)
                locked = kb.t0.is_locked()
                report_exists = (pdir / "exploratory_evidence_report.md").exists()
                meta = (
                    json.loads(_project_meta_path(pid).read_text(encoding="utf-8"))
                    if _project_meta_path(pid).exists()
                    else {}
                )
                t1_state = kb.t1.replay(anchor_ctx)
                audits = AuditStore(kb.db_path).list_audits()
                latest_verdict = audits[-1].verdict.value if audits else None
                status = ("APPROVED_READY_FOR_M1" if locked else
                          "STOPPED_WITH_REPORT" if report_exists else "AWAITING_HAG")
                if audits:
                    audit = audits[-1]
                    telemetry = next((t for t in TelemetryStore(kb.db_path).list_telemetry()
                                      if t.telemetry_id == audit.telemetry_id), None)
                    source = telemetry.metrics.get("data_source") if telemetry else None
                    if audit.next_route.value == "REQUEST_NEW_OBSERVATIONS":
                        status = "AWAITING_DATA"
                    elif audit.next_route.value == "DELIVER_SIMULATION_COMPARISON":
                        status = "SIMULATION_COMPLETE"
                    elif telemetry and telemetry.status != "EXECUTED":
                        status = "AWAITING_DATA"
                    elif source in SIMULATION_SOURCES:
                        if latest_verdict in {"1_CONVERGED_SUPPORT", "-1_CONVERGED_FALSIFIED"}:
                            status = "CONVERGED_IN_SILICO"
                        else:
                            status = "SIMULATION_COMPLETE"
                    elif source not in OBSERVED_SOURCES:
                        status = "LEGACY_RESULT"
                    elif latest_verdict in {"1_CONVERGED_SUPPORT", "-1_CONVERGED_FALSIFIED"}:
                        status = "CONVERGED"
                    else:
                        status = "PARTIAL_RESULT"
                items.append(
                    {
                        "project_id": pid,
                        "latest_run": latest_runs.get(pid),
                        "query_raw": sess.get("intent", {}).get("query_raw", ""),
                        "paradigm": sess.get("intent", {}).get("research_paradigm", ""),
                        "revision_rounds": sess.get("revision_rounds", 0),
                        "status": status,
                        "charter_locked": locked,
                        "latest_verdict": latest_verdict,
                        "demo_mode": bool(meta.get("demo_mode", False)),
                        "sources_count": len(kb.t3.list_sources(anchor_ctx, include_banned=False)),
                        "nodes_count": len(t1_state.active_nodes()),
                        "edges_count": len(t1_state.active_edges()),
                        "hsets_count": len(kb.t2.list_hypothesis_sets(anchor_ctx)),
                        "conflicts_count": len([c for c in kb.t2.list_open_conflicts(anchor_ctx) if not c.resolved]),
                        "audits_count": len(audits),
                    }
                )
            except (ValueError, OSError, sqlite3.DatabaseError) as exc:
                logger.warning("Cannot read project %s: %s", pid, exc)
                items.append({"project_id": pid, "status": "READ_ERROR", "error": str(exc),
                              "latest_run": latest_runs.get(pid)})
        known = {p["project_id"] for p in items}
        for pid, run in latest_runs.items():
            if pid not in known:
                items.append({"project_id": pid, "query_raw": run["query_raw"],
                              "status": run["status"].upper(), "latest_run": run,
                              "demo_mode": False, "charter_locked": False})
        for project in items:
            pid = project["project_id"]
            pdir = locations.get(pid, projects.defaults / pid)
            project["workspace_dir"] = str(pdir)
            project["custom_workspace"] = pdir != projects.defaults / pid
            if project.get("latest_run", {}) and project["latest_run"]["status"] == "needs_revision":
                project["status"] = "NEEDS_REVISION"
        items.sort(key=lambda p: (p.get("latest_run") or {}).get("updated_at", ""), reverse=True)
        return {"projects": items}

    @app.get("/api/projects/{project_id}/artifacts")
    def get_artifacts(project_id: ProjectID) -> dict:
        root = projects.resolve(project_id)
        if not root.is_dir():
            raise HTTPException(404, "项目目录不存在。")
        return {"workspace_dir": str(root), "artifacts": listed_artifacts(project_id, root)}

    @app.get("/api/projects/{project_id}/artifacts/{relative_path:path}")
    def get_artifact(project_id: ProjectID, relative_path: str) -> FileResponse:
        root = projects.resolve(project_id)
        artifact = next((a for a in listed_artifacts(project_id, root) if a["path"] == relative_path), None)
        if artifact is None:
            raise HTTPException(404, "项目产物不存在。")
        path = safe_project_file(root, relative_path)
        if artifact.get("sha256") and not verify_digest(path, artifact["sha256"]):
            raise HTTPException(409, "该文件自归档后已修改，与已记录的 SHA-256 不一致。")
        if relative_path == "kb.sqlite3":
            # SQLite WAL writes can still be pending. Return a consistent online snapshot.
            with tempfile.NamedTemporaryFile(suffix=".sqlite3", delete=False) as tmp:
                target = Path(tmp.name)
            try:
                with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as src, closing(sqlite3.connect(target)) as dst:
                    src.backup(dst)
            except BaseException:
                target.unlink(missing_ok=True)
                raise
            return FileResponse(target, filename=path.name, media_type="application/octet-stream",
                                background=BackgroundTask(target.unlink, missing_ok=True))
        return FileResponse(path, filename=path.name, media_type="application/octet-stream")

    @app.post("/api/m0/start")
    async def m0_start(req: M0StartRequest) -> Dict[str, Any]:
        return await _wait_for_run(ResearchRunRequest(kind="m0", **req.model_dump()))

    @app.get("/api/projects/{project_id}/m0")
    async def get_project_m0(project_id: ProjectID) -> Dict[str, Any]:
        pdir = projects.resolve(project_id)
        session_file = pdir / "m0_session.json"
        if not session_file.exists():
            raise HTTPException(status_code=404, detail=f"项目 {project_id} 不存在")

        meta = (
            json.loads(_project_meta_path(project_id).read_text(encoding="utf-8"))
            if _project_meta_path(project_id).exists()
            else {}
        )
        demo_mode = bool(meta.get("demo_mode", False))
        state = M0ColdStartPipeline.read_session(pdir)
        kb = KnowledgeBase(project_id, pdir)
        anchor_ctx = CallerContext(role=ModuleRole.ANCHOR)
        pkg = HAGController.build_calibration_package(
            ctx=anchor_ctx,
            kb=kb,
            intent=state.intent,
            slot_selections=state.current_slot_selections,
            revision_round=state.revision_rounds,
        )
        charter = kb.t0.get_charter(anchor_ctx)
        snap = kb.ledger.get_snapshot("KB_v0")
        traces = MetaTraceStore(effective_data_dir / "meta_evolution.sqlite3")
        diffs = traces.list_m0_diffs(project_id)
        report_path = pdir / "exploratory_evidence_report.md"
        report_md = report_path.read_text(encoding="utf-8") if report_path.exists() else None
        status = (
            "APPROVED_READY_FOR_M1"
            if charter is not None
            else ("STOPPED_WITH_REPORT" if report_md is not None else "AWAITING_HAG")
        )
        return {
            "project_id": project_id,
            "demo_mode": demo_mode,
            "status": status,
            "revision_rounds": state.revision_rounds,
            "intent": state.intent.model_dump(mode="json"),
            "calibration_package": pkg.model_dump(mode="json"),
            "charter": charter.model_dump(mode="json") if charter else None,
            "kb_v0_snapshot": snap.model_dump(mode="json") if snap else None,
            "alignment_diff": diffs[-1].model_dump(mode="json") if diffs else None,
            "exploratory_report_md": report_md,
        }

    @app.post("/api/projects/{project_id}/m0/feedback")
    async def submit_m0_feedback(project_id: ProjectID, req: M0FeedbackRequest) -> Dict[str, Any]:
        return await _wait_for_run(ResearchRunRequest(kind="feedback", project_id=project_id, patch=req.patch))

    @app.post("/api/projects/{project_id}/vault/upload")
    def upload_private_dataset(
        project_id: ProjectID,
        file: UploadFile = File(...),
        description: str = "",
    ) -> Dict[str, Any]:
        pdir = _formal_project(project_id)
        kb = KnowledgeBase(project_id, pdir)
        m0_ctx = CallerContext(role=ModuleRole.M0)
        name = Path(file.filename or "upload.csv").name
        if not name or name in {".", ".."} or ":" in name:
            raise HTTPException(422, "上传文件的名称无效。")
        with _project_writer(project_id), tempfile.TemporaryDirectory() as td:
            tmp_file = Path(td) / name
            with tmp_file.open("wb") as destination:
                shutil.copyfileobj(file.file, destination)
            try:
                entry = kb.vault.mount_file(m0_ctx, tmp_file, description=description or "网页上传")
            except (UnicodeError, ValueError) as exc:
                raise HTTPException(422, f"无法读取数据文件：{exc}") from exc
        return {"ok": True, "entry": entry.model_dump(mode="json")}

    # ============================================================
    # 3. Four-Tier KB Inspector, Bi-Temporal Replay, Lineage & Context Projector
    # ============================================================
    @app.get("/api/projects/{project_id}/kb")
    async def inspect_project_kb(
        project_id: ProjectID,
        t1_up_to_seq: Optional[int] = Query(default=None),
        valid_era: Optional[str] = Query(default=None),
        regime_filter: Optional[str] = Query(default=None),
    ) -> Dict[str, Any]:
        pdir = projects.resolve(project_id)
        if not pdir.exists():
            raise HTTPException(status_code=404, detail=f"项目 {project_id} 不存在")
        kb = KnowledgeBase(project_id, pdir)
        anchor_ctx = CallerContext(role=ModuleRole.ANCHOR)

        integrity = kb.ledger.verify_chain_integrity()
        t1_state = kb.t1.replay(
            anchor_ctx,
            up_to_seq=t1_up_to_seq,
            valid_era=valid_era,
            regime_filter=regime_filter,
        )
        all_events = kb.ledger.list_events()
        stream_counts: Dict[str, int] = {}
        for e in all_events:
            stream_counts[e.stream] = stream_counts.get(e.stream, 0) + 1
        t1_events = [
            {
                "seq": e.seq,
                "timestamp": e.timestamp,
                "actor_role": e.actor_role,
                "event_type": e.event_type,
                "reason": e.payload.get("reason", ""),
                "event_hash": e.event_hash,
            }
            for e in all_events
            if e.stream == "T1_ACE"
        ]
        charter = kb.t0.get_charter(anchor_ctx)
        charter_versions = kb.t0.list_charter_versions(anchor_ctx)
        scope = kb.t0.get_scope(anchor_ctx)
        glossary = kb.t0.list_glossary(anchor_ctx)
        eval_anchor = kb.t0.get_eval_anchor(anchor_ctx)
        snap_v0 = kb.ledger.get_snapshot("KB_v0")
        all_snapshots = kb.ledger.list_snapshots()
        t1_diff_from_v0 = (
            kb.t1.diff(anchor_ctx, from_seq=snap_v0.head_event_seq, to_seq=t1_up_to_seq).model_dump(mode="json")
            if snap_v0 is not None
            else None
        )
        audits = AuditStore(kb.db_path).list_audits() if (pdir / "kb.sqlite3").exists() else []
        return {
            "project_id": project_id,
            "ledger_integrity": integrity.model_dump(mode="json"),
            "ledger_stream_counts": stream_counts,
            "kb_v0_snapshot": snap_v0.model_dump(mode="json") if snap_v0 else None,
            "snapshots": [s.model_dump(mode="json") for s in all_snapshots],
            "t1_timeline": t1_events,
            "t1_replayed_seq": t1_up_to_seq or t1_state.last_seq,
            "t1_diff_from_v0": t1_diff_from_v0,
            "t0": {
                "locked": kb.t0.is_locked(),
                "scope": scope.model_dump(mode="json") if scope else None,
                "glossary": [g.model_dump(mode="json") for g in glossary],
                "axioms": [a.model_dump(mode="json") for a in kb.t0.list_axioms(anchor_ctx)],
                "definitions": [d.model_dump(mode="json") for d in kb.t0.list_definitions(anchor_ctx)],
                "eval_anchor": eval_anchor.model_dump(mode="json") if eval_anchor else None,
                "charter": charter.model_dump(mode="json") if charter else None,
                "charter_versions": [c.model_dump(mode="json") for c in charter_versions],
                "compiled_prompt_block": (
                    charter.compiled_prompt_block
                    if charter and charter.compiled_prompt_block
                    else kb.projector.view_v1_t0_charter(anchor_ctx)
                ),
            },
            "t1": {
                "active_nodes": [n.model_dump(mode="json") for n in t1_state.active_nodes()],
                "inactive_nodes": [n.model_dump(mode="json") for n in t1_state.nodes.values() if not n.active],
                "active_edges": [e.model_dump(mode="json") for e in t1_state.active_edges()],
                "active_clusters": [c.model_dump(mode="json") for c in t1_state.active_clusters()],
                "mermaid": t1_state.to_mermaid(),
            },
            "t2": {
                "issues": [i.model_dump(mode="json") for i in kb.t2.list_issues(anchor_ctx)],
                "hypotheses": [h.model_dump(mode="json") for h in kb.t2.list_hypothesis_cards(anchor_ctx)],
                "conflicts": [c.model_dump(mode="json") for c in kb.t2.list_open_conflicts(anchor_ctx)],
                "route_drafts": [r.model_dump(mode="json") for r in kb.t2.list_route_drafts(anchor_ctx)],
                "hypothesis_sets": [h.model_dump(mode="json") for h in kb.t2.list_hypothesis_sets(anchor_ctx)],
                "anomalies": [a.model_dump(mode="json") for a in kb.t2.list_anomalies(anchor_ctx)],
            },
            "t3": {
                "sources": [s.model_dump(mode="json") for s in kb.t3.list_sources(anchor_ctx, include_banned=True)],
                "public_datasets": [d.model_dump(mode="json") for d in kb.t3.list_public_datasets(anchor_ctx)],
            },
            "vault": [e.model_dump(mode="json") for e in kb.vault.list_entries(anchor_ctx)],
            "latest_audit": audits[-1].model_dump(mode="json") if audits else None,
        }

    @app.get("/api/projects/{project_id}/kb/lineage/{entity_id}")
    async def get_kb_lineage(project_id: ProjectID, entity_id: str) -> Dict[str, Any]:
        """Bidirectional spatial provenance tracing across T3 <-> T1 <-> T2."""
        pdir = projects.resolve(project_id)
        if not pdir.exists():
            raise HTTPException(status_code=404, detail=f"项目 {project_id} 不存在")
        kb = KnowledgeBase(project_id, pdir)
        anchor_ctx = CallerContext(role=ModuleRole.ANCHOR)
        try:
            report = kb.trace_lineage(anchor_ctx, entity_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return report.model_dump(mode="json")

    @app.get("/api/projects/{project_id}/kb/project")
    async def preview_kb_context_projection(
        project_id: ProjectID,
        stage: Literal["M1_FRAME", "M2_PROPOSE", "M3_DESIGN", "M5_AUDIT", "M5_REFINE"] = Query(default="M1_FRAME"),
        focus_node_ids: str = Query(default=""),
        focus_edge_ids: str = Query(default=""),
        sparse_query: str = Query(default=""),
    ) -> Dict[str, Any]:
        """Preview exact deterministic LLM Context Projection for any downstream stage."""
        pdir = projects.resolve(project_id)
        if not pdir.exists():
            raise HTTPException(status_code=404, detail=f"项目 {project_id} 不存在")
        kb = KnowledgeBase(project_id, pdir)
        anchor_ctx = CallerContext(role=ModuleRole.ANCHOR)
        nids = [x.strip() for x in focus_node_ids.split(",") if x.strip()]
        eids = [x.strip() for x in focus_edge_ids.split(",") if x.strip()]
        projected = kb.projector.project_for_stage(
            anchor_ctx,
            stage,
            focus_node_ids=nids,
            focus_edge_ids=eids,
            sparse_query=sparse_query,
        )
        return projected.model_dump(mode="json")

    @app.get("/api/projects/{project_id}/kb/diff")
    async def diff_project_kb(
        project_id: ProjectID,
        from_seq: int = Query(default=0, ge=0),
        to_seq: Optional[int] = Query(default=None),
        from_snapshot: Optional[str] = Query(default=None),
        to_snapshot: Optional[str] = Query(default=None),
    ) -> Dict[str, Any]:
        """Compute structured temporal diff across T1 sequence points or 4-tier epoch snapshots."""
        pdir = projects.resolve(project_id)
        if not pdir.exists():
            raise HTTPException(status_code=404, detail=f"项目 {project_id} 不存在")
        kb = KnowledgeBase(project_id, pdir)
        anchor_ctx = CallerContext(role=ModuleRole.ANCHOR)
        if from_snapshot:
            try:
                return kb.diff_epochs(anchor_ctx, from_snapshot, to_snapshot)
            except KeyError as exc:
                raise HTTPException(status_code=404, detail=str(exc)) from exc
        return kb.t1.diff(anchor_ctx, from_seq=from_seq, to_seq=to_seq).model_dump(mode="json")

    @app.post("/api/projects/{project_id}/t0/revise-charter")
    async def revise_t0_charter(project_id: ProjectID, req: T0ReviseCharterRequest) -> Dict[str, Any]:
        """Issue human-signed Charter v(k+1) with an updated epoch snapshot."""
        pdir = _formal_project(project_id)
        kb = KnowledgeBase(project_id, pdir)
        anchor_ctx = CallerContext(role=ModuleRole.ANCHOR, hag_approval_token=f"hag_rev_{uuid4().hex[:10]}")
        current = kb.t0.get_charter(anchor_ctx)
        if current is None:
            raise HTTPException(409, "尚未锁定初始章程，请先在 M0 校准门控中完成批准。")
        from rsi.kb.models import CanonicalTerm, HardCoreAxiom, ResearchScope

        next_scope = (
            ResearchScope.model_validate({**current.scope.model_dump(), **req.scope_overrides})
            if req.scope_overrides
            else current.scope
        )
        next_axioms = [*current.axioms, *(HardCoreAxiom.model_validate(a) for a in req.add_axioms)]
        next_glossary = [*current.glossary, *(CanonicalTerm.model_validate(g) for g in req.add_glossary)]
        with _project_writer(project_id):
            snap = kb.freeze_epoch_snapshot(
                anchor_ctx,
                label=f"KB_charter_v{current.version + 1}",
                metadata={"revision_reason": req.revision_reason},
            )
            revised = kb.t0.revise_charter(
                ctx=anchor_ctx,
                revision_reason=req.revision_reason,
                kb_snapshot_hash=snap.content_hash,
                scope=next_scope,
                axioms=next_axioms,
                glossary=next_glossary,
            )
        return {"ok": True, "charter": revised.model_dump(mode="json"), "snapshot": snap.model_dump(mode="json")}

    @app.post("/api/projects/{project_id}/t3/recall")
    async def recall_t3_sparse(project_id: ProjectID, req: T3RecallRequest) -> Dict[str, Any]:
        pdir = projects.resolve(project_id)
        if not pdir.exists():
            raise HTTPException(status_code=404, detail=f"项目 {project_id} 不存在")
        kb = KnowledgeBase(project_id, pdir)
        m1_ctx = CallerContext(role=ModuleRole.M1)
        hits = kb.t3.sparse_recall(m1_ctx, query=req.query, top_k=req.top_k)
        return {"results": [h.model_dump(mode="json") for h in hits]}

    @app.post("/api/projects/{project_id}/t3/{source_id}/tag")
    async def tag_t3_source(project_id: ProjectID, source_id: str, req: T3TagRequest) -> Dict[str, Any]:
        pdir = projects.resolve(project_id)
        if not pdir.exists():
            raise HTTPException(status_code=404, detail=f"项目 {project_id} 不存在")
        kb = KnowledgeBase(project_id, pdir)
        anchor_ctx = CallerContext(role=ModuleRole.ANCHOR)
        try:
            _formal_project(project_id)
            with _project_writer(project_id):
                updated = kb.t3.tag_source(anchor_ctx, source_id, req.tag)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return {"ok": True, "source": updated.model_dump(mode="json")}

    @app.post("/api/projects/{project_id}/kb/ask")
    async def ask_knowledge_base(project_id: ProjectID, req: KBAskRequest) -> Dict[str, Any]:
        """Interactive Knowledge-Base-grounded Q&A combining T0-T2 state + T3 HippoRAG-2 PPR recall."""
        pdir = projects.resolve(project_id)
        if not pdir.exists():
            raise HTTPException(status_code=404, detail=f"项目 {project_id} 不存在")
        question = req.question.strip()
        if not question:
            raise HTTPException(status_code=400, detail="请输入您想向知识库提问的内容")

        kb = KnowledgeBase(project_id, pdir)
        anchor_ctx = CallerContext(role=ModuleRole.ANCHOR)
        m1_ctx = CallerContext(role=ModuleRole.M1)

        scope = kb.t0.get_scope(anchor_ctx)
        charter = kb.t0.get_charter(anchor_ctx)
        axioms = kb.t0.list_axioms(anchor_ctx)
        t1_state = kb.t1.replay(anchor_ctx)
        active_nodes = t1_state.active_nodes()
        active_edges = t1_state.active_edges()
        clusters = t1_state.active_clusters()
        conflicts = kb.t2.list_open_conflicts(anchor_ctx)
        hsets = kb.t2.list_hypothesis_sets(anchor_ctx)
        anomalies = kb.t2.list_anomalies(anchor_ctx)
        t3_hits = kb.t3.sparse_recall(m1_ctx, query=question, top_k=req.top_k)

        audits = AuditStore(kb.db_path).list_audits()
        latest_audit = audits[-1] if audits else None
        evidence_source = "暂无审计记录"
        if latest_audit:
            telemetry = next((t for t in TelemetryStore(kb.db_path).list_telemetry()
                              if t.telemetry_id == latest_audit.telemetry_id), None)
            evidence_source = "历史来源未核实"
            if telemetry:
                evidence_source = telemetry.metrics.get("data_source") or evidence_source
                if telemetry.status != "EXECUTED":
                    evidence_source = f"执行受阻：{telemetry.infeasible_reason or telemetry.status}"

        node_map = {n.node_id: n.name for n in active_nodes}
        # Match relevant T1 nodes/edges for citation cards
        q_low = question.lower()
        cited_nodes = [
            {"node_id": n.node_id, "name": n.name, "role": n.role.value, "origin": n.origin}
            for n in active_nodes
            if n.name.lower() in q_low or n.node_id.lower() in q_low or any(a.lower() in q_low for a in n.aliases)
        ]
        if not cited_nodes:
            cited_nodes = [
                {"node_id": n.node_id, "name": n.name, "role": n.role.value, "origin": n.origin}
                for n in active_nodes[:5]
            ]

        # Suggest contextual next actions based on KB state
        suggested_actions: List[Dict[str, str]] = []
        if charter is None:
            suggested_actions.append({"action": "goto_hag", "label": "前往 M0 人机校准（确认并锁定 T0 Charter）"})
        elif not hsets:
            suggested_actions.append({"action": "run_inner_loop", "label": "启动 M1–M5 科学发现闭环"})
        elif latest_audit and latest_audit.verdict.value == "2_PARADIGM_ANOMALY":
            suggested_actions.append({"action": "run_inner_loop", "label": "检出范式异常：重新进入 M1 排查潜变量"})
        else:
            suggested_actions.append({"action": "goto_discovery", "label": "查看或推进 M1–M5 实证发现闭环"})

        _formal_project(project_id)
        runtime = store.to_runtime_rsi_settings()
        _require_model(runtime)

        # Build concise grounded context from T0-T3 + M5
        edge_lines = [
            f"- {node_map.get(e.source_id, e.source_id)} {e.pag_endpoint.value} {node_map.get(e.target_id, e.target_id)} "
            f"(b={e.opinion_b:.2f}, d={e.opinion_d:.2f}, u={e.opinion_u:.2f}, conflict={e.conflict_score:.2f}, w_lit={e.w_lit_post:.2f}, emp_n={e.emp_n:.0f})"
            for e in active_edges[:12]
        ]
        cluster_lines = []
        for cl in clusters:
            pairs = ", ".join(
                f"{node_map.get(fid, fid)}={p * 100:.1f}%"
                for fid, p in zip(cl.factor_node_ids, cl.posterior_proportions)
            )
            cluster_lines.append(f"- {cl.name} ({cl.operationalization}, w_lit={cl.w_lit_post:.2f}): {pairs}")
        conflict_lines = [f"- [{c.factor_or_edge}] {c.summary} (疑似调节变量: {', '.join(c.suspected_moderators) or '无'})" for c in conflicts[:6]]
        t3_lines = [
            f"- [文献 {i}] {h.source.title} ({h.source.pub_year}, {h.source.grade.value}, ESS={h.source.ess_single:.2f}, PPR={h.score_breakdown.get('ppr', 0):.2f}): "
            + "; ".join(f"{t.subject} {t.predicate} {t.obj}" for t in h.matched_triples[:2])
            for i, h in enumerate(t3_hits, 1)
        ]

        try:
            gw = LLMGateway.from_settings(runtime)
            sys_p = (
                "你是 Scientific RSI 四层知识库科研助手。严格基于下方 T0-T3 知识库与 M5 审计结果回答用户问题，"
                "向研究者区分文献先验、代码仿真与真实观测。上传或公开获取的实测数据可支持观测结论。"
                "以研究变量的可读名称及文献标题或[文献 1]这样的编号引用依据。"
                "在面向研究者的回答中省略内部字段名、记录编号和程序枚举。保留科学符号、数量、单位及来源限制。"
            )
            usr_p = (
                f"用户问题：{question}\n\n"
                f"【T0 硬核与边界】locked={charter is not None}; "
                f"population={scope.population if scope else '未定'}; scenario={scope.scenario if scope else '未定'}; "
                f"axioms={len(axioms)}\n"
                f"【T1 因果骨架与主观逻辑】\n" + ("\n".join(edge_lines) or "无") + "\n"
                f"【T1 占比参数簇】\n" + ("\n".join(cluster_lines) or "无") + "\n"
                f"【T2 分歧与异常】conflicts={len(conflicts)}, hsets={len(hsets)}, anomalies={len(anomalies)}\n"
                + ("\n".join(conflict_lines) or "无") + "\n"
                f"【T3 HippoRAG-2 召回文献】\n" + ("\n".join(t3_lines) or "无") + "\n"
                f"【最新 M5 实证审计】"
                + (
                    f"来源={evidence_source}, verdict={latest_audit.verdict.value}, "
                    + (f"BF_null={latest_audit.bf_best_vs_null}, "
                       if latest_audit.bf_best_vs_null is not None else "")
                    + f"ri={latest_audit.remaining_uncertainty_summary.get('ri_estimates', [])}"
                    if latest_audit
                    else "尚未执行实证闭环"
                )
            )
            answer_md = await gw.privileged.complete_text(sys_p, usr_p, call_tag="kb_ask")
            if not answer_md.strip():
                raise ValueError("模型返回空回答")
        except Exception as exc:
            raise HTTPException(502, f"知识库问答失败：{exc}") from exc

        return {
            "ok": True,
            "mode": "pllm_kb_grounded",
            "question": question,
            "answer_markdown": answer_md,
            "cited_t3": [h.model_dump(mode="json") for h in t3_hits],
            "cited_t1_nodes": cited_nodes,
            "t2_conflicts_count": len([c for c in conflicts if not c.resolved]),
            "suggested_actions": suggested_actions,
        }

    # ============================================================
    # 4. Module 1 (M1): Problem Framing & Local Subgraph Activation
    # ============================================================
    @app.get("/api/projects/{project_id}/m1/candidates")
    async def preview_m1_candidates(
        project_id: ProjectID,
        entry_reason: M1EntryReason = Query(default=M1EntryReason.NORMAL_ADVANCE),
    ) -> Dict[str, Any]:
        pdir = projects.resolve(project_id)
        if not pdir.exists():
            raise HTTPException(status_code=404, detail=f"项目 {project_id} 不存在")
        meta = (
            json.loads(_project_meta_path(project_id).read_text(encoding="utf-8"))
            if _project_meta_path(project_id).exists()
            else {}
        )
        kb = KnowledgeBase(project_id, pdir)
        tracker = StagnationTracker(kb.db_path)
        locked = kb.t0.is_locked()
        candidates = SubgraphTensionScorer().rank_candidates(
            CallerContext(role=ModuleRole.M1), kb, tracker, entry_reason,
        ) if locked else []
        lock_error = None if locked else "请先确认研究边界并锁定章程。"
        objectives = tracker.list_objectives()
        return {
            "project_id": project_id,
            "charter_locked": locked,
            "lock_error": lock_error,
            "demo_mode": bool(meta.get("demo_mode", False)),
            "candidates": [c.model_dump(mode="json") for c in candidates],
            "objectives": [o.model_dump(mode="json") for o in objectives],
        }

    @app.post("/api/projects/{project_id}/m1/frame")
    async def run_m1_framing(project_id: ProjectID, req: M1FrameAPIRequest) -> Dict[str, Any]:
        pdir = projects.resolve(project_id)
        if not pdir.exists():
            raise HTTPException(status_code=404, detail=f"项目 {project_id} 不存在")
        _formal_project(project_id)
        runtime = store.to_runtime_rsi_settings()
        _require_model(runtime)
        pipeline = M1ProblemFramingPipeline.from_settings(runtime, project_id)
        with _project_writer(project_id):
            try:
                obj = await pipeline.run(
                    M1RunRequest(
                        entry_reason=req.entry_reason,
                        infeasible_channels=req.infeasible_channels,
                        force_subgraph_id=req.force_subgraph_id,
                        t3_top_k=req.t3_top_k,
                        notes=req.notes,
                    )
                )
            except CharterNotLockedError as exc:
                raise HTTPException(status_code=409, detail=str(exc)) from exc
            except Exception as exc:
                raise HTTPException(status_code=500, detail=f"M1 问题界定执行失败：{exc}") from exc
        return {"ok": True, "objective": obj.model_dump(mode="json")}

    @app.get("/api/projects/{project_id}/m1/objectives")
    async def list_m1_objectives(project_id: ProjectID) -> Dict[str, Any]:
        pdir = projects.resolve(project_id)
        if not pdir.exists():
            raise HTTPException(status_code=404, detail=f"项目 {project_id} 不存在")
        tracker = StagnationTracker(pdir / "kb.sqlite3")
        return {"objectives": [o.model_dump(mode="json") for o in tracker.list_objectives()]}

    # ============================================================
    # 5. Module 2 (M2): Competing Hypotheses & Immutable Preregistration
    # ============================================================
    @app.get("/api/projects/{project_id}/m2")
    async def get_m2_overview(project_id: ProjectID) -> Dict[str, Any]:
        pdir = projects.resolve(project_id)
        if not pdir.exists():
            raise HTTPException(status_code=404, detail=f"项目 {project_id} 不存在")
        kb = KnowledgeBase(project_id, pdir)
        m2_ctx = CallerContext(role=ModuleRole.M2)
        objectives = StagnationTracker(kb.db_path).list_objectives()
        hsets = kb.t2.list_hypothesis_sets(m2_ctx)
        # Attach model source code previews safely from projects/<pid>/models/
        code_map: Dict[str, str] = {}
        for hs in hsets:
            for h in hs.competing_hypotheses:
                p = (pdir / h.model_program_ref).resolve()
                if p.is_file() and p.is_relative_to((pdir / "models").resolve()):
                    code_map[h.model_program_ref] = p.read_text(encoding="utf-8")
        return {
            "project_id": project_id,
            "has_objectives": bool(objectives),
            "objectives": [o.model_dump(mode="json") for o in objectives],
            "hypothesis_sets": [hs.model_dump(mode="json") for hs in hsets],
            "model_codes": code_map,
            "probe_experiments": [e.payload for e in kb.ledger.list_events(stream="M2_PROBE_EXPERIMENTS")],
            "draft_events": [e.model_dump(mode="json") for e in kb.ledger.list_events(stream="M2_DRAFTS")],
        }

    @app.post("/api/projects/{project_id}/m2/propose")
    async def run_m2_propose(project_id: ProjectID, req: M2ProposeAPIRequest) -> Dict[str, Any]:
        pdir = projects.resolve(project_id)
        if not pdir.exists():
            raise HTTPException(status_code=404, detail=f"项目 {project_id} 不存在")
        _formal_project(project_id)
        runtime = store.to_runtime_rsi_settings()
        _require_model(runtime)
        pipeline = M2HypothesisPipeline.from_settings(runtime, project_id)
        with _project_writer(project_id):
            try:
                pkg = await pipeline.run(
                    M2RunRequest(
                        objective_id=req.objective_id,
                        supersedes_id=req.supersedes_id,
                        tau_sim=req.tau_sim,
                        tau_pred=req.tau_pred,
                        enable_adversary=req.enable_adversary,
                        max_revision_rounds=req.max_revision_rounds,
                        notes=req.notes,
                    )
                )
            except (CharterNotLockedError, MissingObjectiveError) as exc:
                raise HTTPException(status_code=409, detail=str(exc)) from exc
            except (DuplicateHypothesisError, SandboxValidationError, ReviewRequiredError) as exc:
                return {"ok": False, "status": "needs_revision", "stop_code": "M2_REVISION_REQUIRED",
                        "stop_reason": str(exc)}
            except Exception as exc:
                raise HTTPException(status_code=500, detail=f"M2 预注册执行失败：{exc}") from exc
        return {"ok": True, "package": pkg.model_dump(mode="json")}

    # ============================================================
    # 6. Modules 3-5 & Inner-Loop Orchestrator (M3 -> M4 -> M5)
    # ============================================================
    @app.get("/api/projects/{project_id}/inner-loop")
    async def get_inner_loop_state(project_id: ProjectID) -> Dict[str, Any]:
        pdir = projects.resolve(project_id)
        if not pdir.exists():
            raise HTTPException(status_code=404, detail=f"项目 {project_id} 不存在")
        db = pdir / "kb.sqlite3"
        return {
            "project_id": project_id,
            "protocols": [p.model_dump(mode="json") for p in ProtocolStore(db).list_protocols()],
            "telemetry": [t.model_dump(mode="json") for t in TelemetryStore(db).list_telemetry()],
            "audits": [a.model_dump(mode="json") for a in AuditStore(db).list_audits()],
        }

    @app.post("/api/projects/{project_id}/inner-loop/run")
    async def run_inner_loop(project_id: ProjectID, req: InnerLoopAPIRequest) -> Dict[str, Any]:
        summary = await _wait_for_run(ResearchRunRequest(kind="inner_loop", project_id=project_id,
                                                         **req.model_dump()))
        return {"ok": True, "summary": summary}

    # ============================================================
    # 7. Module 6 (M6): Outer-Loop Meta-Evolution Endpoints
    # ============================================================
    @app.get("/api/m6/status")
    async def get_m6_status() -> Dict[str, Any]:
        m6 = M6MetaEvolutionPipeline(effective_data_dir / "meta_evolution.sqlite3")
        m6_ctx = CallerContext(role=ModuleRole.M6)
        blocks = m6.registry.list_blocks(m6_ctx)
        diffs = m6.trace_store.list_m0_diffs()
        m5_traces = m6.trace_store.list_m5_traces()
        archive_nodes = m6.archive.list_nodes()
        return {
            "epochs": [e.model_dump(mode="json") for e in m6.list_epochs()],
            "campaigns": [c.model_dump(mode="json") for c in m6.list_campaigns()],
            "evolve_blocks": [b.model_dump(mode="json") for b in blocks],
            "m0_alignment_diffs": [d.model_dump(mode="json") for d in diffs],
            "m5_diagnostic_traces": [t.model_dump(mode="json") for t in m5_traces],
            "archive_nodes": [n.model_dump(mode="json") for n in archive_nodes],
        }

    @app.post("/api/m6/campaigns")
    async def start_campaign(req: M6CampaignRequest) -> dict:
        runtime = store.to_runtime_rsi_settings()
        _require_model(runtime)
        m6 = M6MetaEvolutionPipeline.from_settings(runtime)
        try:
            campaign = await m6.start_campaign(req)
        except KeyError as exc:
            raise HTTPException(404, str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        return {"campaign": campaign.model_dump(mode="json")}

    @app.post("/api/m6/campaigns/{campaign_id}/advance")
    async def advance_campaign(campaign_id: str, req: AdvanceCampaignRequest) -> dict:
        if req.stop and req.evidence is not None:
            raise HTTPException(422, "请选择提交评测或停止外环。")
        try:
            if req.stop:
                m6 = M6MetaEvolutionPipeline(effective_data_dir / "meta_evolution.sqlite3")
                campaign = m6.stop_campaign(campaign_id)
            else:
                m6 = M6MetaEvolutionPipeline.from_settings(store.to_runtime_rsi_settings())
                campaign = await m6.advance_campaign(campaign_id, req.evidence)
        except KeyError as exc:
            raise HTTPException(404, str(exc)) from exc
        except (ValueError, RuntimeError) as exc:
            raise HTTPException(409, str(exc)) from exc
        return {"campaign": campaign.model_dump(mode="json")}

    @app.post("/api/m6/epoch")
    async def run_m6_epoch(req: M6EpochAPIRequest) -> Dict[str, Any]:
        runtime = store.to_runtime_rsi_settings()
        _require_model(runtime)
        m6 = M6MetaEvolutionPipeline.from_settings(runtime)
        try:
            res = await m6.run_epoch(
                M6EpochRequest(
                    target_block_id=req.target_block_id,
                    delta_min_gain=req.delta_min_gain,
                    delta_tol=req.delta_tol,
                )
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"M6 纪元进化执行失败：{exc}") from exc
        return {"ok": True, "result": res.model_dump(mode="json")}

    @app.post("/api/m6/epochs/{epoch_id}/evaluation")
    def evaluate_epoch(epoch_id: str, evidence: BenchmarkEvidence) -> dict:
        m6 = M6MetaEvolutionPipeline(effective_data_dir / "meta_evolution.sqlite3")
        try:
            result = m6.evaluate_epoch(epoch_id, evidence)
        except KeyError as exc:
            raise HTTPException(404, str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(409, str(exc)) from exc
        return {"ok": True, "result": result.model_dump(mode="json")}

    app.state.read_calibration = get_project_m0
    return app
