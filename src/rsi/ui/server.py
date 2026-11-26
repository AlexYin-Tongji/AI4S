"""FastAPI backend powering the Scientific RSI Local Web UI."""

from __future__ import annotations

import json
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional
from uuid import uuid4

import httpx
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from rsi.config import RSISettings
from rsi.evolve import MetaTraceStore
from rsi.kb.manager import KnowledgeBase
from rsi.llm.providers import LLMMessage, OpenAICompatibleProvider
from rsi.m0.pipeline import M0ColdStartPipeline
from rsi.m0.schemas import HumanRevisionPatch
from rsi.m1.pipeline import CharterNotLockedError, M1ProblemFramingPipeline
from rsi.m1.schemas import M1EntryReason, M1RunRequest
from rsi.m2.pipeline import (
    DuplicateHypothesisError,
    M2HypothesisPipeline,
    MissingObjectiveError,
    SandboxValidationError,
)
from rsi.m2.schemas import M2RunRequest
from rsi.m3 import M3DesignSelectionPipeline, M3RunRequest, MissingPreregistrationError, NoFeasibleDesignError
from rsi.m4 import M4IsolatedExecutionPipeline, M4RunRequest, MissingProtocolError
from rsi.m5 import M5AuditRefinementPipeline, M5RunRequest, UnsignedTelemetryError
from rsi.m6 import M6EpochRequest, M6MetaEvolutionPipeline
from rsi.orchestrator import InnerLoopConfig, InnerLoopOrchestrator
from rsi.types import CallerContext, ModuleRole
from rsi.ui.demo_mock import build_demo_gateway_and_router
from rsi.ui.settings_store import (
    LLM_ROLE_DESCRIPTIONS,
    SettingsStore,
    UISettingsUpdatePayload,
)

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


class M0StartRequest(BaseModel):
    query_raw: str
    project_id: Optional[str] = None
    demo_mode: bool = False


class M0FeedbackRequest(BaseModel):
    patch: HumanRevisionPatch
    demo_mode: bool = False


class T3RecallRequest(BaseModel):
    query: str
    top_k: int = Field(default=5, ge=1, le=10)


class M1FrameAPIRequest(BaseModel):
    entry_reason: M1EntryReason = M1EntryReason.NORMAL_ADVANCE
    infeasible_channels: List[str] = Field(default_factory=list)
    force_subgraph_id: Optional[str] = None
    t3_top_k: int = Field(default=4, ge=3, le=5)
    notes: str = ""
    demo_mode: Optional[bool] = None


class M2ProposeAPIRequest(BaseModel):
    objective_id: Optional[str] = None
    supersedes_id: Optional[str] = None
    tau_sim: float = Field(default=0.88, gt=0.0, lt=1.0)
    tau_pred: float = Field(default=0.05, ge=0.0, le=1.0)
    enable_adversary: bool = True
    notes: str = ""
    demo_mode: Optional[bool] = None


class InnerLoopAPIRequest(BaseModel):
    initial_budget: float = Field(default=60.0, gt=0.0)
    max_iterations: int = Field(default=3, ge=1, le=10)
    target_ri_width: float = Field(default=0.12, gt=0.0, lt=1.0)
    inject_paradigm_anomaly_on_iter: Optional[int] = None
    demo_mode: Optional[bool] = None


class M6EpochAPIRequest(BaseModel):
    target_block_id: str = "m0.scoper.system"
    delta_min_gain: float = Field(default=0.02, ge=0.0)
    delta_tol: float = Field(default=0.01, ge=0.0)
    demo_mode: bool = True


def create_app(data_dir: Optional[Path] = None) -> FastAPI:
    base_settings = RSISettings()
    effective_data_dir = data_dir or base_settings.data_dir
    store = SettingsStore(data_dir=effective_data_dir, env_settings=base_settings)

    app = FastAPI(title="Scientific RSI Workbench", version="0.1.0")
    if STATIC_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    def _project_meta_path(project_id: str) -> Path:
        return effective_data_dir / "projects" / project_id / "ui_meta.json"

    def _build_pipeline(project_id: str, demo_mode: bool) -> M0ColdStartPipeline:
        runtime = store.to_runtime_rsi_settings()
        if demo_mode:
            gw, router = build_demo_gateway_and_router()
            return M0ColdStartPipeline.from_settings(
                runtime, project_id=project_id, llm=gw, search_router=router
            )
        if not runtime.pllm_api_key and "127.0.0.1" not in runtime.pllm_base_url and "localhost" not in runtime.pllm_base_url:
            raise HTTPException(
                status_code=400,
                detail="尚未配置 P-LLM 的 API Key。请先在「模型与搜索配置」页面填写 API Key 并保存，或勾选「离线演示模式」体验。",
            )
        return M0ColdStartPipeline.from_settings(runtime, project_id=project_id)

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
        updated = store.save_state(payload)
        return {"ok": True, "settings": updated.model_dump(mode="json")}

    @app.post("/api/providers/fetch-models")
    async def fetch_provider_models(req: FetchModelsRequest) -> Dict[str, Any]:
        """DeepSeek-Harness-style 'Fetch available models' against OpenAI-compatible /models endpoint."""
        api_key = (
            req.api_key.strip()
            if req.api_key and req.api_key.strip()
            else store.resolve_provider_api_key(req.provider_id, req.api_key_env)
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
            else store.resolve_provider_api_key(req.provider_id, req.api_key_env)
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
    async def list_projects() -> Dict[str, Any]:
        projects_root = effective_data_dir / "projects"
        if not projects_root.exists():
            return {"projects": []}
        items: List[Dict[str, Any]] = []
        anchor_ctx = CallerContext(role=ModuleRole.ANCHOR)
        for pdir in sorted(projects_root.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
            if not pdir.is_dir():
                continue
            pid = pdir.name
            session_file = pdir / "m0_session.json"
            if not session_file.exists():
                continue
            try:
                sess = json.loads(session_file.read_text(encoding="utf-8"))
                kb = KnowledgeBase(pid, pdir)
                locked = kb.t0.is_locked()
                report_exists = (pdir / "exploratory_evidence_report.md").exists()
                meta = (
                    json.loads(_project_meta_path(pid).read_text(encoding="utf-8"))
                    if _project_meta_path(pid).exists()
                    else {}
                )
                status = (
                    "APPROVED_READY_FOR_M1"
                    if locked
                    else ("STOPPED_WITH_REPORT" if report_exists else "AWAITING_HAG")
                )
                items.append(
                    {
                        "project_id": pid,
                        "query_raw": sess.get("intent", {}).get("query_raw", ""),
                        "paradigm": sess.get("intent", {}).get("research_paradigm", ""),
                        "revision_rounds": sess.get("revision_rounds", 0),
                        "status": status,
                        "demo_mode": bool(meta.get("demo_mode", False)),
                        "sources_count": len(kb.t3.list_sources(anchor_ctx, include_banned=False)),
                    }
                )
            except Exception:
                continue
        return {"projects": items}

    @app.post("/api/m0/start")
    async def m0_start(req: M0StartRequest) -> Dict[str, Any]:
        if not req.query_raw.strip():
            raise HTTPException(status_code=400, detail="请输入一句话科研需求")
        pid = req.project_id or f"proj_{uuid4().hex[:8]}"
        pipeline = _build_pipeline(pid, demo_mode=req.demo_mode)
        try:
            result = await pipeline.start(req.query_raw.strip())
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"M0 冷启动执行失败：{exc}") from exc

        _project_meta_path(pid).write_text(
            json.dumps({"demo_mode": req.demo_mode}, ensure_ascii=False), encoding="utf-8"
        )
        return result.model_dump(mode="json")

    @app.get("/api/projects/{project_id}/m0")
    async def get_project_m0(project_id: str) -> Dict[str, Any]:
        pdir = effective_data_dir / "projects" / project_id
        session_file = pdir / "m0_session.json"
        if not session_file.exists():
            raise HTTPException(status_code=404, detail=f"项目 {project_id} 不存在")

        meta = (
            json.loads(_project_meta_path(project_id).read_text(encoding="utf-8"))
            if _project_meta_path(project_id).exists()
            else {}
        )
        demo_mode = bool(meta.get("demo_mode", False))
        # Build lightweight pipeline (using mock LLM just for read-only HAG package construction)
        gw, router = build_demo_gateway_and_router()
        pipeline = M0ColdStartPipeline.from_settings(
            store.to_runtime_rsi_settings(), project_id=project_id, llm=gw, search_router=router
        )
        state = pipeline._load_state()
        anchor_ctx = CallerContext(role=ModuleRole.ANCHOR)
        pkg = pipeline.hag.build_calibration_package(
            ctx=anchor_ctx,
            kb=pipeline.kb,
            intent=state.intent,
            slot_selections=state.current_slot_selections,
            revision_round=state.revision_rounds,
        )
        charter = pipeline.kb.t0.get_charter(anchor_ctx)
        snap = pipeline.kb.ledger.get_snapshot("KB_v0")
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
    async def submit_m0_feedback(project_id: str, req: M0FeedbackRequest) -> Dict[str, Any]:
        meta = (
            json.loads(_project_meta_path(project_id).read_text(encoding="utf-8"))
            if _project_meta_path(project_id).exists()
            else {}
        )
        demo_mode = req.demo_mode or bool(meta.get("demo_mode", False))
        pipeline = _build_pipeline(project_id, demo_mode=demo_mode)
        try:
            result = await pipeline.submit_human_feedback(req.patch)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"HAG 校准执行失败：{exc}") from exc
        return result.model_dump(mode="json")

    @app.post("/api/projects/{project_id}/vault/upload")
    async def upload_private_dataset(
        project_id: str,
        file: UploadFile = File(...),
        description: str = "",
    ) -> Dict[str, Any]:
        pdir = effective_data_dir / "projects" / project_id
        if not pdir.exists():
            raise HTTPException(status_code=404, detail=f"项目 {project_id} 不存在")
        kb = KnowledgeBase(project_id, pdir)
        m0_ctx = CallerContext(role=ModuleRole.M0)
        suffix = Path(file.filename or "upload.csv").suffix or ".csv"
        with tempfile.TemporaryDirectory() as td:
            tmp_file = Path(td) / (Path(file.filename or f"data{suffix}").name)
            content = await file.read()
            tmp_file.write_bytes(content)
            entry = kb.vault.mount_file(m0_ctx, tmp_file, description=description or "Uploaded via Web UI")
        return {"ok": True, "entry": entry.model_dump(mode="json")}

    # ============================================================
    # 3. Four-Tier KB Inspector, Bitemporal Replay & T3 HippoRAG-2 Recall
    # ============================================================
    @app.get("/api/projects/{project_id}/kb")
    async def inspect_project_kb(
        project_id: str,
        t1_up_to_seq: Optional[int] = Query(default=None),
    ) -> Dict[str, Any]:
        pdir = effective_data_dir / "projects" / project_id
        if not pdir.exists():
            raise HTTPException(status_code=404, detail=f"项目 {project_id} 不存在")
        kb = KnowledgeBase(project_id, pdir)
        anchor_ctx = CallerContext(role=ModuleRole.ANCHOR)

        integrity = kb.ledger.verify_chain_integrity()
        t1_state = kb.t1.replay(anchor_ctx, up_to_seq=t1_up_to_seq)
        all_events = kb.ledger.list_events()
        t1_events = [
            {
                "seq": e.seq,
                "timestamp": e.timestamp,
                "actor_role": e.actor_role,
                "event_type": e.event_type,
                "event_hash": e.event_hash,
            }
            for e in all_events
            if e.stream == "T1_ACE"
        ]
        charter = kb.t0.get_charter(anchor_ctx)
        scope = kb.t0.get_scope(anchor_ctx)
        return {
            "project_id": project_id,
            "ledger_integrity": integrity.model_dump(mode="json"),
            "t1_timeline": t1_events,
            "t1_replayed_seq": t1_up_to_seq or t1_state.last_seq,
            "t0": {
                "locked": kb.t0.is_locked(),
                "scope": scope.model_dump(mode="json") if scope else None,
                "axioms": [a.model_dump(mode="json") for a in kb.t0.list_axioms(anchor_ctx)],
                "definitions": [d.model_dump(mode="json") for d in kb.t0.list_definitions(anchor_ctx)],
                "charter": charter.model_dump(mode="json") if charter else None,
            },
            "t1": {
                "active_nodes": [n.model_dump(mode="json") for n in t1_state.active_nodes()],
                "active_edges": [e.model_dump(mode="json") for e in t1_state.active_edges()],
                "active_clusters": [c.model_dump(mode="json") for c in t1_state.active_clusters()],
                "mermaid": t1_state.to_mermaid(),
            },
            "t2": {
                "conflicts": [c.model_dump(mode="json") for c in kb.t2.list_open_conflicts(anchor_ctx)],
                "route_drafts": [r.model_dump(mode="json") for r in kb.t2.list_route_drafts(anchor_ctx)],
                "hypothesis_sets": [h.model_dump(mode="json") for h in kb.t2.list_hypothesis_sets(anchor_ctx)],
            },
            "t3": {
                "sources": [s.model_dump(mode="json") for s in kb.t3.list_sources(anchor_ctx, include_banned=True)],
                "public_datasets": [d.model_dump(mode="json") for d in kb.t3.list_public_datasets(anchor_ctx)],
            },
            "vault": [e.model_dump(mode="json") for e in kb.vault.list_entries(anchor_ctx)],
        }

    @app.post("/api/projects/{project_id}/t3/recall")
    async def recall_t3_sparse(project_id: str, req: T3RecallRequest) -> Dict[str, Any]:
        pdir = effective_data_dir / "projects" / project_id
        if not pdir.exists():
            raise HTTPException(status_code=404, detail=f"项目 {project_id} 不存在")
        kb = KnowledgeBase(project_id, pdir)
        m1_ctx = CallerContext(role=ModuleRole.M1)
        hits = kb.t3.sparse_recall(m1_ctx, query=req.query, top_k=req.top_k)
        return {"results": [h.model_dump(mode="json") for h in hits]}

    # ============================================================
    # 4. Module 1 (M1): Problem Framing & Local Subgraph Activation
    # ============================================================
    def _build_m1_pipeline(project_id: str, demo_mode: bool) -> M1ProblemFramingPipeline:
        runtime = store.to_runtime_rsi_settings()
        if demo_mode:
            gw, _ = build_demo_gateway_and_router()
            return M1ProblemFramingPipeline.from_settings(runtime, project_id=project_id, llm=gw)
        if not runtime.pllm_api_key and "127.0.0.1" not in runtime.pllm_base_url and "localhost" not in runtime.pllm_base_url:
            raise HTTPException(
                status_code=400,
                detail="尚未配置 P-LLM API Key。请先在「模型与搜索配置」填写 Key，或在演示项目中使用离线演示模式。",
            )
        return M1ProblemFramingPipeline.from_settings(runtime, project_id=project_id)

    @app.get("/api/projects/{project_id}/m1/candidates")
    async def preview_m1_candidates(
        project_id: str,
        entry_reason: M1EntryReason = Query(default=M1EntryReason.NORMAL_ADVANCE),
    ) -> Dict[str, Any]:
        pdir = effective_data_dir / "projects" / project_id
        if not pdir.exists():
            raise HTTPException(status_code=404, detail=f"项目 {project_id} 不存在")
        meta = (
            json.loads(_project_meta_path(project_id).read_text(encoding="utf-8"))
            if _project_meta_path(project_id).exists()
            else {}
        )
        # Read-only candidate preview uses mock LLM placeholder (zero LLM calls made)
        pipeline = _build_m1_pipeline(project_id, demo_mode=True)
        try:
            candidates = pipeline.preview_candidates(entry_reason=entry_reason)
            locked = True
            lock_error = None
        except CharterNotLockedError as exc:
            candidates = []
            locked = False
            lock_error = str(exc)

        objectives = pipeline.tracker.list_objectives()
        return {
            "project_id": project_id,
            "charter_locked": locked,
            "lock_error": lock_error,
            "demo_mode": bool(meta.get("demo_mode", False)),
            "candidates": [c.model_dump(mode="json") for c in candidates],
            "objectives": [o.model_dump(mode="json") for o in objectives],
        }

    @app.post("/api/projects/{project_id}/m1/frame")
    async def run_m1_framing(project_id: str, req: M1FrameAPIRequest) -> Dict[str, Any]:
        pdir = effective_data_dir / "projects" / project_id
        if not pdir.exists():
            raise HTTPException(status_code=404, detail=f"项目 {project_id} 不存在")
        meta = (
            json.loads(_project_meta_path(project_id).read_text(encoding="utf-8"))
            if _project_meta_path(project_id).exists()
            else {}
        )
        demo_mode = bool(meta.get("demo_mode", False)) if req.demo_mode is None else req.demo_mode
        pipeline = _build_m1_pipeline(project_id, demo_mode=demo_mode)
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
    async def list_m1_objectives(project_id: str) -> Dict[str, Any]:
        pdir = effective_data_dir / "projects" / project_id
        if not pdir.exists():
            raise HTTPException(status_code=404, detail=f"项目 {project_id} 不存在")
        pipeline = _build_m1_pipeline(project_id, demo_mode=True)
        return {"objectives": [o.model_dump(mode="json") for o in pipeline.tracker.list_objectives()]}

    # ============================================================
    # 5. Module 2 (M2): Competing Hypotheses & Immutable Preregistration
    # ============================================================
    def _build_m2_pipeline(project_id: str, demo_mode: bool) -> M2HypothesisPipeline:
        runtime = store.to_runtime_rsi_settings()
        if demo_mode:
            gw, _ = build_demo_gateway_and_router()
            return M2HypothesisPipeline.from_settings(runtime, project_id=project_id, llm=gw)
        if not runtime.pllm_api_key and "127.0.0.1" not in runtime.pllm_base_url and "localhost" not in runtime.pllm_base_url:
            raise HTTPException(status_code=400, detail="尚未配置 P-LLM API Key。")
        return M2HypothesisPipeline.from_settings(runtime, project_id=project_id)

    @app.get("/api/projects/{project_id}/m2")
    async def get_m2_overview(project_id: str) -> Dict[str, Any]:
        pdir = effective_data_dir / "projects" / project_id
        if not pdir.exists():
            raise HTTPException(status_code=404, detail=f"项目 {project_id} 不存在")
        pipeline = _build_m2_pipeline(project_id, demo_mode=True)
        m2_ctx = CallerContext(role=ModuleRole.M2)
        objectives = pipeline.m1_tracker.list_objectives()
        hsets = pipeline.kb.t2.list_hypothesis_sets(m2_ctx)
        # Attach model source code previews safely from projects/<pid>/models/
        code_map: Dict[str, str] = {}
        for hs in hsets:
            for h in hs.competing_hypotheses:
                p = (pdir / h.model_program_ref).resolve()
                if p.exists() and p.is_relative_to(pdir.resolve()):
                    code_map[h.model_program_ref] = p.read_text(encoding="utf-8")
        return {
            "project_id": project_id,
            "has_objectives": bool(objectives),
            "objectives": [o.model_dump(mode="json") for o in objectives],
            "hypothesis_sets": [hs.model_dump(mode="json") for hs in hsets],
            "model_codes": code_map,
        }

    @app.post("/api/projects/{project_id}/m2/propose")
    async def run_m2_propose(project_id: str, req: M2ProposeAPIRequest) -> Dict[str, Any]:
        pdir = effective_data_dir / "projects" / project_id
        if not pdir.exists():
            raise HTTPException(status_code=404, detail=f"项目 {project_id} 不存在")
        meta = (
            json.loads(_project_meta_path(project_id).read_text(encoding="utf-8"))
            if _project_meta_path(project_id).exists()
            else {}
        )
        demo_mode = bool(meta.get("demo_mode", False)) if req.demo_mode is None else req.demo_mode
        pipeline = _build_m2_pipeline(project_id, demo_mode=demo_mode)
        try:
            pkg = await pipeline.run(
                M2RunRequest(
                    objective_id=req.objective_id,
                    supersedes_id=req.supersedes_id,
                    tau_sim=req.tau_sim,
                    tau_pred=req.tau_pred,
                    enable_adversary=req.enable_adversary,
                    notes=req.notes,
                )
            )
        except (CharterNotLockedError, MissingObjectiveError) as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except (DuplicateHypothesisError, SandboxValidationError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"M2 预注册执行失败：{exc}") from exc
        return {"ok": True, "package": pkg.model_dump(mode="json")}

    # ============================================================
    # 6. Modules 3-5 & Inner-Loop Orchestrator (M3 -> M4 -> M5)
    # ============================================================
    def _resolve_demo_flag(project_id: str, override: Optional[bool]) -> bool:
        if override is not None:
            return override
        meta_path = _project_meta_path(project_id)
        if meta_path.exists():
            return bool(json.loads(meta_path.read_text(encoding="utf-8")).get("demo_mode", False))
        return False

    @app.get("/api/projects/{project_id}/inner-loop")
    async def get_inner_loop_state(project_id: str) -> Dict[str, Any]:
        pdir = effective_data_dir / "projects" / project_id
        if not pdir.exists():
            raise HTTPException(status_code=404, detail=f"项目 {project_id} 不存在")
        runtime = store.to_runtime_rsi_settings()
        gw, _ = build_demo_gateway_and_router()
        m3 = M3DesignSelectionPipeline.from_settings(runtime, project_id=project_id, llm=gw)
        m4 = M4IsolatedExecutionPipeline.from_settings(runtime, project_id=project_id)
        m5 = M5AuditRefinementPipeline.from_settings(runtime, project_id=project_id, llm=gw)
        return {
            "project_id": project_id,
            "protocols": [p.model_dump(mode="json") for p in m3.protocol_store.list_protocols()],
            "telemetry": [t.model_dump(mode="json") for t in m4.telemetry_store.list_telemetry()],
            "audits": [a.model_dump(mode="json") for a in m5.audit_store.list_audits()],
        }

    @app.post("/api/projects/{project_id}/inner-loop/run")
    async def run_inner_loop(project_id: str, req: InnerLoopAPIRequest) -> Dict[str, Any]:
        pdir = effective_data_dir / "projects" / project_id
        if not pdir.exists():
            raise HTTPException(status_code=404, detail=f"项目 {project_id} 不存在")
        demo_mode = _resolve_demo_flag(project_id, req.demo_mode)
        runtime = store.to_runtime_rsi_settings()
        llm = build_demo_gateway_and_router()[0] if demo_mode else None
        orch = InnerLoopOrchestrator.from_settings(runtime, project_id=project_id, llm=llm)
        try:
            summary = await orch.run(
                InnerLoopConfig(
                    initial_budget=req.initial_budget,
                    max_iterations=req.max_iterations,
                    target_ri_width=req.target_ri_width,
                    inject_paradigm_anomaly_on_iter=req.inject_paradigm_anomaly_on_iter,
                )
            )
        except (CharterNotLockedError, MissingObjectiveError, MissingPreregistrationError, MissingProtocolError) as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except (NoFeasibleDesignError, UnsignedTelemetryError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"内环 M1-M5 执行失败：{exc}") from exc
        return {"ok": True, "summary": summary.model_dump(mode="json")}

    # ============================================================
    # 7. Module 6 (M6): Outer-Loop Meta-Evolution Endpoints
    # ============================================================
    @app.get("/api/m6/status")
    async def get_m6_status() -> Dict[str, Any]:
        runtime = store.to_runtime_rsi_settings()
        gw, _ = build_demo_gateway_and_router()
        m6 = M6MetaEvolutionPipeline.from_settings(runtime, llm=gw)
        m6_ctx = CallerContext(role=ModuleRole.M6)
        blocks = m6.registry.list_blocks(m6_ctx)
        diffs = m6.trace_store.list_m0_diffs()
        archive_nodes = m6.archive.list_nodes()
        return {
            "evolve_blocks": [b.model_dump(mode="json") for b in blocks],
            "m0_alignment_diffs": [d.model_dump(mode="json") for d in diffs],
            "archive_nodes": [n.model_dump(mode="json") for n in archive_nodes],
        }

    @app.post("/api/m6/epoch")
    async def run_m6_epoch(req: M6EpochAPIRequest) -> Dict[str, Any]:
        runtime = store.to_runtime_rsi_settings()
        llm = build_demo_gateway_and_router()[0] if req.demo_mode else None
        m6 = M6MetaEvolutionPipeline.from_settings(runtime, llm=llm)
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
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"M6 纪元进化执行失败：{exc}") from exc
        return {"ok": True, "result": res.model_dump(mode="json")}

    return app
