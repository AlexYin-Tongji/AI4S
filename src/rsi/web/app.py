"""FastAPI web server hosting both the semantic REST/SSE API and the compiled React UI."""

from __future__ import annotations

import asyncio
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional
from uuid import uuid4

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from rsi.anchor.citation_verifier import CitationVerifier
from rsi.config import RSISettings
from rsi.kb.builder import FourTierKBBuilder, SpiralBuildConfig
from rsi.kb.info.chunker import DocumentFetcher
from rsi.kb.info.connectors import MultiSourceRouter
from rsi.kb.info.embeddings import build_embedding_provider
from rsi.kb.info.models import DeepResearchBudget
from rsi.kb.manager import KnowledgeBase
from rsi.llm.gateway import LLMGateway
from rsi.types import CallerContext, ModuleRole
from rsi.web.demo_seed import DEMO_PROJECT_ID, ensure_demo_project
from rsi.web.presenter import (
    generate_llm_brief,
    present_causal_identification,
    present_causal_world,
    present_charter,
    present_evidence_atlas,
    present_evidence_search,
    present_hypotheses_arena,
    present_milestone_diff,
    present_overview,
    present_project_summary,
    present_scm_simulation,
    present_source_detail,
    present_timeline,
    present_unified_lineage,
)
from rsi.workspaces import ProjectCatalog


# ============================================================
# Request Models & Human-Friendly Progress Translator
# ============================================================
class CreateStudyRequest(BaseModel):
    topic: str = Field(..., min_length=2)
    project_id: Optional[str] = None
    mode: str = Field(default="online")  # online | local_only | hybrid
    local_dir: Optional[str] = None
    max_rounds: int = Field(default=3, ge=1, le=12)


class IdentifyRequest(BaseModel):
    treatment_id: str
    outcome_id: str


class SimulateRequest(BaseModel):
    inputs: Dict[str, float]


@dataclass
class BuildJobState:
    job_id: str
    project_id: str
    topic: str
    status: str = "running"  # running | completed | failed
    stage: int = 1
    stage_title: str = "正在梳理研究视角并深度研读文献"
    events: List[Dict[str, Any]] = field(default_factory=list)
    error: str = ""
    subscribers: List[asyncio.Queue] = field(default_factory=list)

    def push(self, stage: int, stage_title: str, message: str, status: Optional[str] = None) -> None:
        self.stage = stage
        self.stage_title = stage_title
        if status:
            self.status = status
        payload = {
            "job_id": self.job_id,
            "project_id": self.project_id,
            "status": self.status,
            "stage": self.stage,
            "stage_title": self.stage_title,
            "message": message,
        }
        self.events.append(payload)
        for q in list(self.subscribers):
            q.put_nowait(payload)


_STAGE_TITLES = {
    1: "深度研读文献与构建主题导览",
    2: "构建因果世界图谱",
    3: "挖掘科学问题并开展假设辩论",
    4: "整理研究规范与标准术语词典",
}


def _stage_from_marker(stage: int, raw: str) -> tuple[int, str, str]:
    """Map an explicit "[Stage N/4 ...]" marker to its researcher-facing milestone text."""
    if stage == 4:
        return 4, _STAGE_TITLES[4], "正在统一术语定义、量纲单位与研究边界规范，并执行一致性检查…"
    if stage == 3:
        if "追搜" in raw or "补" in raw:
            return 3, "围绕新发现盲区定向补充文献", "发现深层证据盲区，正在定向回查反例与边界文献…"
        return 3, _STAGE_TITLES[3], "正在精读文献局限与图谱盲区，挖掘深度科学问题并组织假设辩论…"
    if stage == 2:
        return 2, _STAGE_TITLES[2], "正在归一化核心变量、梳理前因后果拓扑结构并检验因果方向…"
    if "本地" in raw:
        return 1, _STAGE_TITLES[1], "正在将目录内的文献与数据全量剖析入库并构建主题树…"
    return 1, _STAGE_TITLES[1], "正在拆解多维研究视角、多轮检索并精读文献…"


def _translate_progress(raw: str) -> tuple[int, str, str]:
    """Translate internal builder progress strings into clean, jargon-free researcher milestones.

    The message must stay distinct for every internal step, otherwise the UI looks frozen while
    the build is actually advancing (a single generic string gets re-sent dozens of times).
    """
    lower = raw.lower()

    # Stage markers in the raw string are authoritative — they are emitted as "[Stage N/4 · ...]".
    # Check them first, because stage-1 wording also mentions 缺口/L3-ish words that would
    # otherwise be misclassified by the keyword heuristics below.
    m = re.search(r"\[?stage\s*([1-4])\s*/\s*4", lower)
    if m:
        return _stage_from_marker(int(m.group(1)), raw)

    # --- Stage 4: formalization ---
    if "l1" in lower or "形式化" in raw or "规范" in raw:
        if "快照" in raw or "snapshot" in lower:
            return 4, _STAGE_TITLES[4], "正在封存里程碑快照并登记不可篡改的演化账本…"
        return 4, _STAGE_TITLES[4], "正在统一术语定义、量纲单位与研究边界规范，并执行一致性检查…"

    # --- Stage 3: questions / hypotheses / follow-up search ---
    if "l3" in lower or "假设" in raw or "辩论" in raw or "追搜" in raw:
        if "追搜" in raw or "补" in raw:
            return 3, "围绕新发现盲区定向补充文献", "发现深层证据盲区，正在定向回查反例与边界文献…"
        if "问题" in raw or "挖掘" in raw:
            return 3, _STAGE_TITLES[3], "正在从文献局限与图谱盲区提炼高价值科学问题…"
        if "辩论" in raw or "排位" in raw or "假设" in raw:
            return 3, _STAGE_TITLES[3], "正在组织竞争假设辩论并按证据强度排位…"
        return 3, _STAGE_TITLES[3], "正在从文献局限与图谱盲区提炼高价值问题，并组织竞争假设辩论排位…"

    # --- Stage 2: causal world model ---
    if "l2" in lower or "因果" in raw:
        if "meek" in lower or "传导" in raw:
            return 2, _STAGE_TITLES[2], "正在执行 Meek 规则传导，补全隐含的因果方向…"
        if "归一" in raw or "变量" in raw:
            return 2, _STAGE_TITLES[2], "正在归一化核心变量并统一术语口径…"
        return 2, _STAGE_TITLES[2], "正在归一化核心变量、梳理前因后果拓扑结构并检验因果方向…"

    # --- Stage 1: deep research (keep every internal step distinguishable) ---
    if "round 0" in lower or "拆解" in raw:
        return 1, _STAGE_TITLES[1], "正在拆解多维研究视角并生成初始知识缺口…"
    if "规划动作" in raw or "plan" in lower:
        return 1, _STAGE_TITLES[1], "正在读取工作记忆并为下一轮调研规划检索动作…"
    if "检索：" in raw:
        query = raw.split("检索：", 1)[1].strip()
        return 1, _STAGE_TITLES[1], f"正在检索文献：{query}…"
    if "滚雪球" in raw or "引文" in raw:
        return 1, _STAGE_TITLES[1], "正在沿引文网络滚雪球，回溯与追踪关键文献…"
    if "精读" in raw:
        return 1, _STAGE_TITLES[1], "正在对高价值文献执行定向精读…"
    if "反思" in raw:
        return 1, _STAGE_TITLES[1], "正在反思新增证据并更新知识缺口状态…"
    if "主题" in raw and ("树" in raw or "导览" in raw):
        return 1, _STAGE_TITLES[1], "正在构建 RAPTOR 分层主题导览树…"
    if "入库" in raw or "剖析" in raw:
        return 1, _STAGE_TITLES[1], "正在解析并入库本地文献与数据…"
    if "第" in raw and "轮" in raw:
        return 1, _STAGE_TITLES[1], "正在推进本轮深度调研…"
    return 1, _STAGE_TITLES[1], "正在拆解多维研究视角、核验文献来源并按章节提炼核心证据…"


def _slugify_project_id(topic: str, explicit: Optional[str] = None) -> str:
    if explicit and explicit.strip():
        cleaned = re.sub(r"[^\w.-]+", "_", explicit.strip())[:48].strip(".")
        if cleaned:
            return cleaned
    ascii_part = re.sub(r"[^a-zA-Z0-9]+", "_", topic).strip("_").lower()[:24]
    suffix = uuid4().hex[:6]
    return f"study_{ascii_part}_{suffix}" if ascii_part else f"study_{suffix}"


def _open_kb(settings: RSISettings, project_id: str) -> KnowledgeBase:
    pdir = settings.project_dir(project_id)
    kb = KnowledgeBase(
        project_id=project_id,
        project_dir=pdir,
        ess_max_single=settings.ess_max_single,
        ess_max_total=settings.ess_max_total,
    )
    kb.info.configure_embedder(build_embedding_provider(settings))
    return kb


def create_app(
    settings: Optional[RSISettings] = None,
    frontend_dist: Optional[Path] = None,
    auto_seed_demo: bool = True,
) -> FastAPI:
    eff_settings = settings or RSISettings()
    app = FastAPI(title="Scientific RSI · 科研知识探索台", docs_url=None, redoc_url=None)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    jobs: Dict[str, BuildJobState] = {}

    if auto_seed_demo:
        demo_kb = _open_kb(eff_settings, DEMO_PROJECT_ID)
        ensure_demo_project(demo_kb)

    def _get_kb_or_404(project_id: str) -> KnowledgeBase:
        catalog = ProjectCatalog(eff_settings.data_dir)
        locs = catalog.locations()
        if project_id not in locs:
            raise HTTPException(status_code=404, detail="未找到该项目。")
        return _open_kb(eff_settings, project_id)

    # ------------------------------------------------------------
    # Projects & Creation / Upload Endpoints
    # ------------------------------------------------------------
    @app.get("/api/projects")
    def list_projects() -> Dict[str, Any]:
        catalog = ProjectCatalog(eff_settings.data_dir)
        locs = catalog.locations()
        items = []
        for pid in sorted(locs.keys(), key=lambda x: (0 if x == DEMO_PROJECT_ID else 1, x)):
            try:
                kb = _open_kb(eff_settings, pid)
                summary = present_project_summary(kb)
                summary["is_demo"] = pid == DEMO_PROJECT_ID
                items.append(summary)
            except Exception:
                continue
        return {"projects": items}

    @app.post("/api/projects/seed-demo")
    def seed_demo() -> Dict[str, Any]:
        demo_kb = _open_kb(eff_settings, DEMO_PROJECT_ID)
        ensure_demo_project(demo_kb)
        return present_project_summary(demo_kb)

    @app.post("/api/projects/build")
    async def start_study_build(req: CreateStudyRequest) -> Dict[str, Any]:
        project_id = _slugify_project_id(req.topic, req.project_id)
        kb = _open_kb(eff_settings, project_id)
        job_id = f"job_{uuid4().hex[:10]}"
        job = BuildJobState(job_id=job_id, project_id=project_id, topic=req.topic)
        jobs[job_id] = job
        job.push(1, "正在启动四层科研知识库构建", f"已为课题「{req.topic}」创建独立研究空间，正在准备多源文献研读…")

        local_paths: Optional[List[Path]] = None
        if req.local_dir and req.local_dir.strip():
            p = Path(req.local_dir.strip()).expanduser()
            if not p.exists():
                raise HTTPException(status_code=400, detail="指定的本地资料目录不存在，请检查路径。")
            local_paths = [p]

        async def _runner() -> None:
            try:
                llm = LLMGateway.from_settings(eff_settings)
                router = MultiSourceRouter.from_settings(eff_settings)
                verifier = CitationVerifier(online=eff_settings.online_citation_verify, allow_grey_literature=True)
                fetcher = DocumentFetcher.from_settings(eff_settings, online=verifier.online)
                cfg = SpiralBuildConfig(
                    l4_budget=DeepResearchBudget(
                        min_rounds=min(2, req.max_rounds),
                        max_rounds=req.max_rounds,
                        max_sources_total=eff_settings.l4_max_sources_total,
                    ),
                    local_only=(req.mode == "local_only"),
                )
                builder = FourTierKBBuilder(kb=kb, llm=llm, router=router, verifier=verifier, fetcher=fetcher)
                await builder.build(
                    topic=req.topic,
                    config=cfg,
                    local_paths=local_paths,
                    on_progress=lambda msg: job.push(*_translate_progress(msg)),
                )
                job.push(4, "四层知识库构建完成", "文献全景、因果图谱、竞争假设与研究规范已全部就绪！", status="completed")
            except Exception as exc:
                job.error = str(exc)
                job.push(
                    job.stage,
                    "构建过程遇到问题",
                    f"无法完成自动构建，请检查模型接口密钥或网络配置（详情：{exc}）。",
                    status="failed",
                )

        asyncio.create_task(_runner())
        return {"job_id": job_id, "project_id": project_id, "status": "running"}

    @app.post("/api/projects/{project_id}/upload")
    async def upload_local_files(
        project_id: str,
        topic: str = Form(""),
        files: List[UploadFile] = File(...),
    ) -> Dict[str, Any]:
        kb = _get_kb_or_404(project_id)
        upload_dir = kb.project_dir / "uploads" / uuid4().hex[:8]
        upload_dir.mkdir(parents=True, exist_ok=True)
        saved_paths: List[Path] = []
        for f in files:
            safe_name = Path(f.filename or f"file_{uuid4().hex[:6]}").name
            dest = upload_dir / safe_name
            dest.write_bytes(await f.read())
            saved_paths.append(dest)

        report = await kb.info.ingest_local_directory_from_settings(
            ctx=CallerContext(role=ModuleRole.M0),
            paths=saved_paths,
            settings=eff_settings,
            topic=topic,
            vault=kb.vault,
            rebuild_topic_tree=True,
        )
        return {
            "ingested_documents": report.ingested_documents,
            "ingested_datasets": report.ingested_datasets,
            "claims_extracted": report.total_claims_extracted,
        }

    @app.get("/api/jobs/{job_id}")
    def get_job_status(job_id: str, project_id: Optional[str] = Query(None)) -> Dict[str, Any]:
        """Pollable snapshot of a build job, used by the UI to recover after an SSE drop."""
        project_id_hint = project_id
        job = jobs.get(job_id)
        if job is None:
            # The job registry is in-memory, so a server restart loses it. Recover from the project
            # database when the caller tells us which project the job belonged to; otherwise 404
            # rather than guessing at some unrelated project's state.
            project_id = project_id_hint or ""
            if not project_id or project_id not in ProjectCatalog(eff_settings.data_dir).locations():
                raise HTTPException(status_code=404, detail="未找到对应的构建任务。")
            try:
                kb = _open_kb(eff_settings, project_id)
                recovered = kb.info.store.load_latest_session()
            except Exception:
                recovered = None
            if recovered is None:
                raise HTTPException(status_code=404, detail="未找到对应的构建任务。")
            status, memory = recovered
            if status == "completed" or (memory.stop_reason and memory.stop_reason != "running"):
                return {
                    "job_id": job_id,
                    "project_id": project_id,
                    "status": "completed",
                    "stage": 4,
                    "stage_title": "四层知识库构建完成",
                    "message": "文献全景、因果图谱、竞争假设与研究规范已全部就绪！",
                    "error": "",
                }
            return {
                "job_id": job_id,
                "project_id": project_id,
                "status": "failed",
                "stage": 1,
                "stage_title": "构建任务已中断",
                "message": "构建服务曾重启，该任务已中断，请重新发起构建。",
                "error": "",
            }
        return {
            "job_id": job.job_id,
            "project_id": job.project_id,
            "status": job.status,
            "stage": job.stage,
            "stage_title": job.stage_title,
            "message": job.events[-1]["message"] if job.events else "",
            "error": job.error,
        }

    @app.get("/api/jobs/{job_id}/events")
    async def stream_job_events(job_id: str) -> StreamingResponse:
        job = jobs.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="未找到对应的构建任务。")

        async def _gen():
            queue: asyncio.Queue = asyncio.Queue()
            job.subscribers.append(queue)
            try:
                for ev in list(job.events):
                    yield f"data: {json.dumps(ev, ensure_ascii=False)}\n\n"
                if job.status in ("completed", "failed"):
                    return
                while True:
                    try:
                        ev = await asyncio.wait_for(queue.get(), timeout=20.0)
                        yield f"data: {json.dumps(ev, ensure_ascii=False)}\n\n"
                        if ev.get("status") in ("completed", "failed"):
                            return
                    except asyncio.TimeoutError:
                        yield ": keep-alive\n\n"
            finally:
                if queue in job.subscribers:
                    job.subscribers.remove(queue)

        return StreamingResponse(_gen(), media_type="text/event-stream")

    # ------------------------------------------------------------
    # Knowledge Exploration Endpoints (5 Core Views + Lineage)
    # ------------------------------------------------------------
    @app.get("/api/projects/{project_id}/overview")
    def get_overview(project_id: str) -> Dict[str, Any]:
        return present_overview(_get_kb_or_404(project_id))

    @app.post("/api/projects/{project_id}/brief/refresh")
    async def refresh_brief(project_id: str) -> Dict[str, Any]:
        kb = _get_kb_or_404(project_id)
        brief = await generate_llm_brief(kb, eff_settings)
        return {"brief": brief}

    @app.get("/api/projects/{project_id}/causal")
    def get_causal_world(project_id: str) -> Dict[str, Any]:
        return present_causal_world(_get_kb_or_404(project_id))

    @app.post("/api/projects/{project_id}/causal/identify")
    def identify_causal_path(project_id: str, req: IdentifyRequest) -> Dict[str, Any]:
        kb = _get_kb_or_404(project_id)
        try:
            return present_causal_identification(kb, req.treatment_id, req.outcome_id)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/projects/{project_id}/causal/simulate")
    def simulate_causal(project_id: str, req: SimulateRequest) -> Dict[str, Any]:
        kb = _get_kb_or_404(project_id)
        try:
            return present_scm_simulation(kb, req.inputs)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/projects/{project_id}/hypotheses")
    def get_hypotheses(project_id: str) -> Dict[str, Any]:
        return present_hypotheses_arena(_get_kb_or_404(project_id))

    @app.post("/api/projects/{project_id}/hypotheses/{hypothesis_id}/preregister")
    def preregister_hypothesis(project_id: str, hypothesis_id: str) -> Dict[str, Any]:
        kb = _get_kb_or_404(project_id)
        try:
            ctx_anchor = CallerContext(role=ModuleRole.ANCHOR, hag_approval_token=f"human_ui_{uuid4().hex[:8]}")
            locked = kb.hypothesis.preregister(ctx_anchor, hypothesis_id)
            return {"ok": True, "id": locked.hypothesis_id, "status_label": "已封存预注册"}
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/projects/{project_id}/evidence")
    def get_evidence_atlas(project_id: str) -> Dict[str, Any]:
        return present_evidence_atlas(_get_kb_or_404(project_id))

    @app.get("/api/projects/{project_id}/evidence/source/{source_id}")
    def get_source_detail(project_id: str, source_id: str) -> Dict[str, Any]:
        detail = present_source_detail(_get_kb_or_404(project_id), source_id)
        if detail is None:
            raise HTTPException(status_code=404, detail="未找到该篇文献。")
        return detail

    @app.get("/api/projects/{project_id}/evidence/search")
    async def search_evidence(
        project_id: str,
        q: str = Query(..., min_length=1),
        section: Optional[str] = Query(None),
    ) -> Dict[str, Any]:
        return await present_evidence_search(_get_kb_or_404(project_id), query=q, section=section)

    @app.get("/api/projects/{project_id}/charter")
    def get_charter(project_id: str) -> Dict[str, Any]:
        return present_charter(_get_kb_or_404(project_id))

    @app.post("/api/projects/{project_id}/charter/lock")
    def lock_charter(project_id: str) -> Dict[str, Any]:
        kb = _get_kb_or_404(project_id)
        try:
            ctx_anchor = CallerContext(role=ModuleRole.ANCHOR, hag_approval_token=f"human_ui_{uuid4().hex[:8]}")
            locked = kb.formal.lock_spec(ctx_anchor)
            return {"ok": True, "version": locked.version, "status_label": "已批准锁定"}
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/projects/{project_id}/timeline")
    def get_timeline(project_id: str) -> Dict[str, Any]:
        return present_timeline(_get_kb_or_404(project_id))

    @app.get("/api/projects/{project_id}/timeline/diff")
    def get_milestone_diff(
        project_id: str,
        from_id: str = Query(...),
        to_id: str = Query(...),
    ) -> Dict[str, Any]:
        try:
            return present_milestone_diff(_get_kb_or_404(project_id), from_id, to_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.get("/api/projects/{project_id}/lineage/{entity_id}")
    def get_lineage(project_id: str, entity_id: str) -> Dict[str, Any]:
        try:
            return present_unified_lineage(_get_kb_or_404(project_id), entity_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    # ------------------------------------------------------------
    # Serve Compiled Frontend Static Assets (SPA Fallback)
    # ------------------------------------------------------------
    dist_dir = frontend_dist or (Path(__file__).resolve().parents[3] / "frontend" / "dist")
    if dist_dir.is_dir():
        assets_dir = dist_dir / "assets"
        if assets_dir.is_dir():
            app.mount("/assets", StaticFiles(directory=assets_dir), name="assets")

        @app.get("/{full_path:path}")
        def serve_spa(full_path: str):
            candidate = (dist_dir / full_path).resolve()
            if full_path and candidate.is_file() and candidate.is_relative_to(dist_dir.resolve()):
                return FileResponse(candidate)
            index_file = dist_dir / "index.html"
            if index_file.is_file():
                return FileResponse(index_file)
            raise HTTPException(status_code=404, detail="前端构建产物不存在，请先构建 frontend。")

    return app
