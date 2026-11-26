"""End-to-end stateful M0 Cold-Start & Human Alignment Gate (HAG) Pipeline."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional
from uuid import uuid4

from pydantic import BaseModel, Field

from rsi.anchor.citation_verifier import CitationVerifier
from rsi.config import RSISettings
from rsi.evolve.registry import EvolveBlockRegistry
from rsi.evolve.trace_store import MetaTraceStore
from rsi.kb.manager import KnowledgeBase
from rsi.kb.models import VariableNode
from rsi.llm.gateway import LLMGateway
from rsi.m0.bootstrapper import KBBootstrapper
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
    ) -> None:
        self.kb = kb
        self.llm = llm
        self.evolve_registry = evolve_registry
        seed_m0_evolve_blocks(self.evolve_registry)

        verifier = citation_verifier or CitationVerifier(online=False)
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
            trace_store=MetaTraceStore(evolve_db),
            citation_verifier=CitationVerifier(online=settings.online_citation_verify),
            m0_u_min=settings.m0_min_uncertainty,
            default_w_vague=settings.rmap_default_w_vague,
        )

    def _save_state(self, state: _M0SessionState) -> None:
        self._state_path.write_text(state.model_dump_json(indent=2), encoding="utf-8")

    def _load_state(self) -> _M0SessionState:
        if not self._state_path.exists():
            raise RuntimeError(
                f"No active M0 session found at {self._state_path}; call start() first."
            )
        return _M0SessionState.model_validate_json(self._state_path.read_text(encoding="utf-8"))

    async def start(
        self,
        query_raw: str,
        current_year: Optional[int] = None,
    ) -> M0RunResult:
        """Execute M0-1 -> M0-2 -> M0-3 and pause at M0-4 HAG with the 5-card CalibrationPackage."""
        m0_ctx = CallerContext(role=ModuleRole.M0)

        # M0-1: Intent & Paradigm Scoping
        intent = await self.scoper.decompose(m0_ctx, query_raw)
        slot_defaults = {s.slot_id: s.default_for_draft for s in intent.ambiguity_slots}

        # M0-2: 3-round Snowball Search + Q-LLM Quarantine -> T3
        await self.retriever.run_snowball_search(
            m0_ctx, self.kb, intent, current_year=current_year
        )

        # M0-3: Four-Tier KB Draft Bootstrapping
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

    async def submit_human_feedback(
        self,
        patch: HumanRevisionPatch,
        current_year: Optional[int] = None,
    ) -> M0RunResult:
        """Handle human HAG decision: REVISE (Delta Search), APPROVE (Freeze v0), or STOP (Report)."""
        state = self._load_state()
        m0_ctx = CallerContext(role=ModuleRole.M0)

        # Apply any structural edits / slot choices / source bans / private dataset uploads
        updated_slots, newly_mounted = self.hag.apply_human_patch(
            ctx=m0_ctx,
            kb=self.kb,
            patch=patch,
            slot_selections=state.current_slot_selections,
        )
        state.current_slot_selections = updated_slots
        state.applied_patches.append(patch)
        state.uploaded_dataset_ids.extend(newly_mounted)

        if patch.decision == HAGDecision.REVISE:
            state.revision_rounds += 1
            if patch.delta_search_queries:
                await self.retriever.run_delta_search(
                    m0_ctx, self.kb, patch.delta_search_queries, current_year=current_year
                )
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
