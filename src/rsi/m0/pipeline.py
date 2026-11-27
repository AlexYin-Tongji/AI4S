"""End-to-end stateful M0 Cold-Start & Human Alignment Gate (HAG) Pipeline."""

from __future__ import annotations

import json
import hashlib
from pathlib import Path
from typing import Callable, Dict, List, Optional
from uuid import uuid4

from pydantic import BaseModel, Field

from rsi.anchor.citation_verifier import CitationVerifier
from rsi.config import RSISettings
from rsi.workspaces import ProjectCatalog, safe_project_file
from rsi.evolve.registry import EvolveBlockRegistry
from rsi.evolve.trace_store import MetaTraceStore
from rsi.kb.manager import KnowledgeBase
from rsi.kb.models import VariableNode
from rsi.kb.t0_hardcore import ImmutableHardCoreError
from rsi.llm.gateway import LLMGateway
from rsi.m0.bootstrapper import KBBootstrapper, detect_literature_conflicts
from rsi.m0.diff_logger import AlignmentDiffLogger
from rsi.m0.hag import HAGController
from rsi.m0.prompts import seed_m0_evolve_blocks
from rsi.m0.retriever import SnowballRetriever
from rsi.m0.schemas import HumanRevisionPatch, IntentDecomposition, M0RunResult
from rsi.m0.scoper import IntentScoper
from rsi.m0.search_providers import CompositeSearchRouter
from rsi.types import CallerContext, HAGDecision, ModuleRole


class _M0SessionState(BaseModel):
    project_id: str
    intent: IntentDecomposition
    revision_rounds: int = 0
    initial_nodes: List[VariableNode] = Field(default_factory=list)
    initial_slot_defaults: Dict[str, str] = Field(default_factory=dict)
    current_slot_selections: Dict[str, str] = Field(default_factory=dict)
    applied_patches: List[HumanRevisionPatch] = Field(default_factory=list)
    uploaded_dataset_ids: List[str] = Field(default_factory=list)


class M0ColdStartPipeline:
    """Orchestrates M0-1 -> M0-2 -> M0-3 -> M0-4 (HAG loop) -> M0-5 (freeze & alignment diff)."""

    def __init__(
        self,
        kb: KnowledgeBase,
        llm: LLMGateway,
        search_router: CompositeSearchRouter,
        evolve_registry: EvolveBlockRegistry,
        trace_store: MetaTraceStore,
        citation_verifier: Optional[CitationVerifier] = None,
        m0_u_min: float = 0.50,
        default_w_vague: float = 0.30,
        input_directory: Path | None = None,
    ) -> None:
        self.kb = kb
        self.input_directory = input_directory
        self.llm = llm
        self.evolve_registry = evolve_registry
        seed_m0_evolve_blocks(self.evolve_registry)

        verifier = citation_verifier or CitationVerifier(online=True)
        self.scoper = IntentScoper(llm=llm, evolve_registry=evolve_registry)
        self.retriever = SnowballRetriever(
            llm=llm,
            search_router=search_router,
            citation_verifier=verifier,
            evolve_registry=evolve_registry,
        )
        self.bootstrapper = KBBootstrapper(
            llm=llm,
            evolve_registry=evolve_registry,
            m0_u_min=m0_u_min,
            default_w_vague=default_w_vague,
        )
        self.hag = HAGController(llm=llm, evolve_registry=evolve_registry)
        self.diff_logger = AlignmentDiffLogger(trace_store=trace_store)
        self._state_path = self.kb.project_dir / "m0_session.json"

    @classmethod
    def from_settings(
        cls,
        settings: RSISettings,
        project_id: str,
        llm: Optional[LLMGateway] = None,
        search_router: Optional[CompositeSearchRouter] = None,
    ) -> "M0ColdStartPipeline":
        proj_dir = settings.project_dir(project_id)
        kb = KnowledgeBase(
            project_id=project_id,
            project_dir=proj_dir,
            ess_max_single=settings.ess_max_single,
            ess_max_total=settings.ess_max_total,
        )
        evolve_db = settings.data_dir / "meta_evolution.sqlite3"
        return cls(
            kb=kb,
            llm=llm or LLMGateway.from_settings(settings),
            search_router=search_router or CompositeSearchRouter.from_settings(settings),
            evolve_registry=EvolveBlockRegistry(evolve_db),
            trace_store=MetaTraceStore(evolve_db, kb.project_dir),
            citation_verifier=CitationVerifier(online=settings.online_citation_verify),
            m0_u_min=settings.m0_min_uncertainty,
            default_w_vague=settings.rmap_default_w_vague,
            input_directory=ProjectCatalog(settings.data_dir).input_directory(project_id),
        )

    def _save_state(self, state: _M0SessionState) -> None:
        temporary = self._state_path.with_suffix(f".{uuid4().hex}.tmp")
        try:
            temporary.write_text(state.model_dump_json(indent=2), encoding="utf-8")
            temporary.replace(self._state_path)
        finally:
            temporary.unlink(missing_ok=True)

    def _load_state(self) -> _M0SessionState:
        return self.read_session(self.kb.project_dir)

    @staticmethod
    def read_session(project_dir: Path) -> _M0SessionState:
        path = project_dir / "m0_session.json"
        if not path.exists():
            raise RuntimeError(
                f"No active M0 session found at {path}; call start() first."
            )
        return _M0SessionState.model_validate_json(path.read_text(encoding="utf-8"))

    async def start(
        self,
        query_raw: str,
        current_year: Optional[int] = None,
        *,
        on_step: Optional[Callable[[str], None]] = None,
    ) -> M0RunResult:
        """Execute M0-1 -> M0-2 -> M0-3 and pause at M0-4 HAG with the 5-card CalibrationPackage."""
        if self.kb.t0.is_locked():
            raise ImmutableHardCoreError("此项目的研究章程已经冻结。如需改变研究口径，请创建新项目。")
        m0_ctx = CallerContext(role=ModuleRole.M0)
        if self.input_directory and self.input_directory.is_dir():
            if on_step:
                on_step("归档工作目录 inputs 中的 CSV 并核验 SHA-256")
            self._mount_workspace_inputs(m0_ctx)

        # M0-1: Intent & Paradigm Scoping
        if on_step:
            on_step("解析研究问题与研究范式")
        intent = await self.scoper.decompose(m0_ctx, query_raw)
        slot_defaults = {s.slot_id: s.default_for_draft for s in intent.ambiguity_slots}

        # M0-2: 3-round Snowball Search + Q-LLM Quarantine -> T3
        if on_step:
            on_step("检索文献并提取证据")
        await self.retriever.run_snowball_search(
            m0_ctx, self.kb, intent, current_year=current_year, on_step=on_step
        )

        # M0-3: Four-Tier KB Draft Bootstrapping
        if on_step:
            on_step("构建知识库与候选研究路线")
        await self.bootstrapper.bootstrap(m0_ctx, self.kb, intent)

        t1_initial = self.kb.t1.replay(m0_ctx)
        state = _M0SessionState(
            project_id=self.kb.project_id,
            intent=intent,
            revision_rounds=0,
            initial_nodes=t1_initial.active_nodes(),
            initial_slot_defaults=slot_defaults,
            current_slot_selections=dict(slot_defaults),
        )
        self._save_state(state)

        # M0-4: Build 5-card CalibrationPackage & save markdown copy
        if on_step:
            on_step("整理研究边界与待确认事项")
        pkg = self.hag.build_calibration_package(
            ctx=m0_ctx,
            kb=self.kb,
            intent=intent,
            slot_selections=state.current_slot_selections,
            revision_round=0,
        )
        (self.kb.project_dir / "calibration_package_r0.md").write_text(
            pkg.to_markdown(), encoding="utf-8"
        )
        return M0RunResult(
            project_id=self.kb.project_id,
            status="AWAITING_HAG",
            revision_rounds=0,
            intent=intent,
            calibration_package=pkg,
        )

    def _mount_workspace_inputs(self, ctx: CallerContext) -> None:
        root = self.kb.project_dir
        directory = safe_project_file(root, "inputs")
        verified = {(e.original_filename, e.sha256): e for e in self.kb.vault.list_entries(ctx)}
        for original in sorted(directory.glob("*.csv")):
            source = safe_project_file(root, original.relative_to(root).as_posix())
            if not source.is_file():
                continue
            with source.open("rb") as file:
                digest = "sha256:" + hashlib.file_digest(file, "sha256").hexdigest()
            entry = verified.get((source.name, digest))
            if entry:
                self.kb.vault.get_verified_path(ctx, entry.dataset_id)
                continue
            entry = self.kb.vault.mount_file(ctx, source, description=f"项目输入 inputs/{source.name}",
                                             expected_sha256=digest)
            self.kb.ledger.append(stream="M0_INPUTS", actor_role=ctx.role.value, event_type="INPUT_ARCHIVED",
                                  payload={"path": f"inputs/{source.name}", "dataset_id": entry.dataset_id,
                                           "sha256": entry.sha256, "row_count": entry.row_count})

    async def submit_human_feedback(
        self,
        patch: HumanRevisionPatch,
        current_year: Optional[int] = None,
    ) -> M0RunResult:
        """Handle human HAG decision: REVISE (Delta Search), APPROVE (Freeze v0), or STOP (Report)."""
        if self.kb.t0.is_locked():
            raise ImmutableHardCoreError("此项目的研究章程已经冻结，无法再次提交冷启动校准。")
        state = self._load_state()
        m0_ctx = CallerContext(role=ModuleRole.M0)

        # Apply any structural edits / slot choices / source bans / private dataset uploads
        updated_slots, newly_mounted = self.hag.apply_human_patch(
            ctx=m0_ctx,
            kb=self.kb,
            patch=patch,
            slot_selections=state.current_slot_selections,
            ambiguity_slots=state.intent.ambiguity_slots,
        )
        state.current_slot_selections = updated_slots
        state.applied_patches.append(patch)
        state.uploaded_dataset_ids.extend(newly_mounted)

        if patch.decision == HAGDecision.REVISE:
            state.revision_rounds += 1
            if patch.delta_search_queries:
                new_sources, _ = await self.retriever.run_delta_search(
                    m0_ctx, self.kb, patch.delta_search_queries, current_year=current_year
                )
                if new_sources:
                    # Re-evaluate T2 open conflicts incrementally after delta search
                    active_sources = self.kb.t3.list_sources(m0_ctx, include_banned=False)
                    for conf in detect_literature_conflicts(active_sources, spread_threshold=0.15):
                        self.kb.t2.add_open_conflict(m0_ctx, conf)
            self._save_state(state)
            pkg = self.hag.build_calibration_package(
                ctx=m0_ctx,
                kb=self.kb,
                intent=state.intent,
                slot_selections=state.current_slot_selections,
                revision_round=state.revision_rounds,
            )
            (self.kb.project_dir / f"calibration_package_r{state.revision_rounds}.md").write_text(
                pkg.to_markdown(), encoding="utf-8"
            )
            return M0RunResult(
                project_id=self.kb.project_id,
                status="AWAITING_HAG",
                revision_rounds=state.revision_rounds,
                intent=state.intent,
                calibration_package=pkg,
            )

        if patch.decision == HAGDecision.STOP:
            self._save_state(state)
            pkg = self.hag.build_calibration_package(
                ctx=m0_ctx,
                kb=self.kb,
                intent=state.intent,
                slot_selections=state.current_slot_selections,
                revision_round=state.revision_rounds,
            )
            report_md = await self.hag.generate_stop_report(m0_ctx, pkg)
            (self.kb.project_dir / "exploratory_evidence_report.md").write_text(
                report_md, encoding="utf-8"
            )
            return M0RunResult(
                project_id=self.kb.project_id,
                status="STOPPED_WITH_REPORT",
                revision_rounds=state.revision_rounds,
                intent=state.intent,
                calibration_package=pkg,
                exploratory_report_md=report_md,
            )

        # HAGDecision.APPROVE -> Anchor freezes KB_v0 & locks T0 Charter + M0-5 logs Delta_M0
        self._save_state(state)
        approval_token = f"hag_approved_{uuid4().hex[:12]}"
        anchor_ctx = CallerContext(role=ModuleRole.ANCHOR, hag_approval_token=approval_token)
        all_vault_ids = sorted(
            set(state.uploaded_dataset_ids)
            | {e.dataset_id for e in self.kb.vault.list_entries(anchor_ctx)}
        )
        charter, snap = self.kb.freeze_v0(
            anchor_ctx=anchor_ctx,
            query_raw=state.intent.query_raw,
            research_paradigm=state.intent.research_paradigm,
            attached_dataset_ids=all_vault_ids,
        )

        final_nodes = self.kb.t1.replay(anchor_ctx).active_nodes()
        diff = self.diff_logger.record(
            project_id=self.kb.project_id,
            initial_nodes=state.initial_nodes,
            final_nodes=final_nodes,
            initial_slot_defaults=state.initial_slot_defaults,
            final_slot_selections=state.current_slot_selections,
            applied_patches=state.applied_patches,
            revision_rounds=state.revision_rounds,
            uploaded_dataset_ids=all_vault_ids,
        )
        pkg = self.hag.build_calibration_package(
            ctx=anchor_ctx,
            kb=self.kb,
            intent=state.intent,
            slot_selections=state.current_slot_selections,
            revision_round=state.revision_rounds,
        )
        (self.kb.project_dir / "charter_v0.json").write_text(
            charter.model_dump_json(indent=2), encoding="utf-8"
        )
        return M0RunResult(
            project_id=self.kb.project_id,
            status="APPROVED_READY_FOR_M1",
            revision_rounds=state.revision_rounds,
            intent=state.intent,
            calibration_package=pkg,
            charter=charter,
            kb_v0_snapshot=snap,
            alignment_diff=diff,
        )
