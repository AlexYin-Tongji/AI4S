"""Unified CaMeL-guarded facade over the Four-Tier Lakatosian Knowledge Base (T0-T3)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

from rsi.anchor.data_vault import ReadOnlyDataVault
from rsi.anchor.ledger import ImmutableEventLedger, SnapshotRecord
from rsi.kb.models import ResearchProgramCharter
from rsi.kb.t0_hardcore import T0HardCoreStore
from rsi.kb.t1_causal_graph import T1CausalGraphStore
from rsi.kb.t2_ledger import T2HypothesisLedger
from rsi.kb.t3_cold_pool import T3ColdPool
from rsi.types import CallerContext, ModuleRole, ResearchParadigm


class KnowledgeBase:
    """Central Four-Tier Knowledge Core (T0 Hard Core, T1 Causal Graph, T2 Ledger, T3 Cold Pool)."""

    def __init__(
        self,
        project_id: str,
        project_dir: Path,
        ess_max_single: float = 2.0,
        ess_max_total: float = 5.0,
    ) -> None:
        self.project_id = project_id
        self.project_dir = project_dir
        self.project_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = self.project_dir / "kb.sqlite3"

        self.ledger = ImmutableEventLedger(self.db_path)
        self.t0 = T0HardCoreStore(self.db_path, self.ledger)
        self.t1 = T1CausalGraphStore(self.ledger)
        self.t2 = T2HypothesisLedger(self.db_path, self.ledger)
        self.t3 = T3ColdPool(
            self.db_path,
            self.ledger,
            ess_max_single=ess_max_single,
            ess_max_total=ess_max_total,
        )
        self.vault = ReadOnlyDataVault(self.project_dir / "vault")

    def export_state_dict(self, ctx: CallerContext) -> Dict[str, Any]:
        """Serialize complete T0-T3 + DataVault snapshot for deterministic hashing."""
        t1_state = self.t1.replay(ctx)
        scope = self.t0.get_scope(ctx)
        return {
            "project_id": self.project_id,
            "t0": {
                "scope": scope.model_dump(mode="json") if scope else None,
                "axioms": [a.model_dump(mode="json") for a in self.t0.list_axioms(ctx)],
                "definitions": [d.model_dump(mode="json") for d in self.t0.list_definitions(ctx)],
            },
            "t1": t1_state.to_dict(),
            "t2": {
                "conflicts": [c.model_dump(mode="json") for c in self.t2.list_open_conflicts(ctx)],
                "route_drafts": [r.model_dump(mode="json") for r in self.t2.list_route_drafts(ctx)],
                "hypothesis_sets": [h.model_dump(mode="json") for h in self.t2.list_hypothesis_sets(ctx)],
            },
            "t3": {
                "sources": [s.model_dump(mode="json") for s in self.t3.list_sources(ctx, include_banned=True)],
                "public_datasets": [d.model_dump(mode="json") for d in self.t3.list_public_datasets(ctx)],
            },
            "vault": [e.model_dump(mode="json") for e in self.vault.list_entries(ctx)],
        }

    def freeze_v0(
        self,
        anchor_ctx: CallerContext,
        query_raw: str,
        research_paradigm: ResearchParadigm,
        attached_dataset_ids: Optional[List[str]] = None,
    ) -> tuple[ResearchProgramCharter, SnapshotRecord]:
        """Freeze KB_v0 snapshot and lock T0 ResearchProgramCharter after human HAG APPROVE."""
        if anchor_ctx.role != ModuleRole.ANCHOR:
            raise PermissionError("freeze_v0 must be executed by ModuleRole.ANCHOR")
        snapshot_payload = self.export_state_dict(anchor_ctx)
        snap = self.ledger.freeze_snapshot(
            label="KB_v0",
            content_payload=snapshot_payload,
            metadata={"project_id": self.project_id, "paradigm": research_paradigm.value},
        )
        charter = self.t0.lock_charter(
            ctx=anchor_ctx,
            project_id=self.project_id,
            query_raw=query_raw,
            research_paradigm=research_paradigm,
            kb_v0_hash=snap.content_hash,
            attached_dataset_ids=attached_dataset_ids,
        )
        return charter, snap
