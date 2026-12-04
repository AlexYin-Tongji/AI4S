"""Unified CaMeL-guarded facade over the V3 Four-Tier Knowledge Base (T0-T3), Projector & Lineage."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

from rsi.anchor.data_vault import ReadOnlyDataVault
from rsi.anchor.ledger import ImmutableEventLedger, SnapshotRecord
from rsi.kb.formal.facade import FormalLayerFacade
from rsi.kb.hypothesis.facade import HypothesisLayerFacade
from rsi.kb.info.facade import InformationLayerFacade
from rsi.kb.info.local_ingestor import LocalIngestReport
from rsi.kb.lineage import LineageGraphReport, trace_entity_lineage
from rsi.kb.models import ResearchProgramCharter, T1StateDiff
from rsi.kb.projector import KnowledgeContextProjector
from rsi.kb.t0_hardcore import T0HardCoreStore
from rsi.kb.t1_causal_graph import T1CausalGraphStore, T1GraphState, diff_t1_states
from rsi.kb.t2_ledger import T2HypothesisLedger
from rsi.kb.t3_cold_pool import T3ColdPool
from rsi.kb.world.facade import WorldModelFacade
from rsi.llm.gateway import LLMGateway
from rsi.types import CallerContext, ModuleRole, ResearchParadigm


class KnowledgeBase:
    """Central Four-Tier Knowledge Core (T0 Charter, T1 PAG, T2 Issues/Hypotheses, T3 Literature Cold Pool)."""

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
        self.info = InformationLayerFacade(
            project_dir=self.project_dir,
            db_path=self.db_path,
            ledger=self.ledger,
            ess_max_single=ess_max_single,
            ess_max_total=ess_max_total,
            vault=self.vault,
        )
        self.world = WorldModelFacade(db_path=self.db_path, ledger=self.ledger, t1_store=self.t1)
        self.hypothesis = HypothesisLayerFacade(db_path=self.db_path, ledger=self.ledger, t2_ledger=self.t2)
        self.formal = FormalLayerFacade(
            project_id=self.project_id, db_path=self.db_path, ledger=self.ledger, t0_store=self.t0
        )
        self.projector = KnowledgeContextProjector(self)

    async def ingest_local_directory(
        self,
        ctx: CallerContext,
        paths: Sequence[Path],
        llm: LLMGateway,
        topic: str = "",
        rebuild_topic_tree: bool = True,
        current_year: Optional[int] = None,
        on_progress: Optional[Callable[[str], None]] = None,
    ) -> LocalIngestReport:
        """Directly ingest all user-curated literature & datasets from local paths into SQLite + Vault."""
        return await self.info.ingest_local_directory(
            ctx=ctx,
            paths=paths,
            llm=llm,
            topic=topic,
            vault=self.vault,
            rebuild_topic_tree=rebuild_topic_tree,
            current_year=current_year,
            on_progress=on_progress,
        )

    def export_state_dict(self, ctx: CallerContext) -> Dict[str, Any]:
        """Serialize complete T0-T3 + DataVault snapshot for deterministic Merkle hashing."""
        t1_state = self.t1.replay(ctx)
        scope = self.t0.get_scope(ctx)
        eval_anchor = self.t0.get_eval_anchor(ctx)
        charter = self.t0.get_charter(ctx)
        l1_spec = self.formal.get_spec(ctx)
        l2_state = self.world.get_state(ctx)
        return {
            "project_id": self.project_id,
            "t0": {
                "scope": scope.model_dump(mode="json") if scope else None,
                "glossary": [g.model_dump(mode="json") for g in self.t0.list_glossary(ctx)],
                "axioms": [a.model_dump(mode="json") for a in self.t0.list_axioms(ctx)],
                "definitions": [d.model_dump(mode="json") for d in self.t0.list_definitions(ctx)],
                "eval_anchor": eval_anchor.model_dump(mode="json") if eval_anchor else None,
                "charter_version": charter.version if charter else 0,
                "l1_formal_spec": l1_spec.model_dump(mode="json") if l1_spec else None,
            },
            "t1": {
                **t1_state.to_dict(),
                "l2_world": l2_state.model_dump(mode="json"),
            },
            "t2": {
                "issues": [i.model_dump(mode="json") for i in self.t2.list_issues(ctx)],
                "hypotheses": [h.model_dump(mode="json") for h in self.t2.list_hypothesis_cards(ctx)],
                "conflicts": [c.model_dump(mode="json") for c in self.t2.list_open_conflicts(ctx)],
                "route_drafts": [r.model_dump(mode="json") for r in self.t2.list_route_drafts(ctx)],
                "hypothesis_sets": [h.model_dump(mode="json") for h in self.t2.list_hypothesis_sets(ctx)],
                "anomalies": [a.model_dump(mode="json") for a in self.t2.list_anomalies(ctx)],
                "l3_questions": [q.model_dump(mode="json") for q in self.hypothesis.list_questions(ctx)],
                "l3_hypotheses": [h.model_dump(mode="json") for h in self.hypothesis.list_hypotheses(ctx)],
            },
            "t3": {
                "sources": [s.model_dump(mode="json") for s in self.t3.list_sources(ctx, include_banned=True)],
                "public_datasets": [d.model_dump(mode="json") for d in self.t3.list_public_datasets(ctx)],
                "l4_sources": [s.model_dump(mode="json") for s in self.info.list_sources(ctx, include_banned=True)],
                "l4_topic_nodes": [n.model_dump(mode="json") for n in self.info.list_topic_nodes(ctx)],
            },
            "vault": [e.model_dump(mode="json") for e in self.vault.list_entries(ctx)],
        }

    def freeze_epoch_snapshot(
        self,
        anchor_ctx: CallerContext,
        label: str,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> SnapshotRecord:
        """Freeze a unified 4-tier Epoch Checkpoint with per-layer Merkle hashes."""
        if anchor_ctx.role != ModuleRole.ANCHOR:
            raise PermissionError("freeze_epoch_snapshot must be executed by ModuleRole.ANCHOR")
        snapshot_payload = self.export_state_dict(anchor_ctx)
        return self.ledger.freeze_snapshot(
            label=label,
            content_payload=snapshot_payload,
            metadata={"project_id": self.project_id, **(metadata or {})},
            store_state=True,
        )

    def diff_epochs(
        self,
        ctx: CallerContext,
        from_snapshot: str,
        to_snapshot: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Compute structured evolution diff between two frozen 4-tier snapshots (or snapshot vs current)."""
        before_raw = self.ledger.get_snapshot_state(from_snapshot)
        if before_raw is None:
            raise KeyError(f"Snapshot state not found: {from_snapshot}")
        after_raw = (
            self.ledger.get_snapshot_state(to_snapshot)
            if to_snapshot is not None
            else self.export_state_dict(ctx)
        )
        if after_raw is None:
            raise KeyError(f"Snapshot state not found: {to_snapshot}")

        t1_before = T1GraphState.from_dict(before_raw.get("t1", {}))
        t1_after = T1GraphState.from_dict(after_raw.get("t1", {}))
        t1_diff: T1StateDiff = diff_t1_states(t1_before, t1_after)

        t3_before_ids = {s["source_id"] for s in before_raw.get("t3", {}).get("sources", [])}
        t3_after_ids = {s["source_id"] for s in after_raw.get("t3", {}).get("sources", [])}
        t2_before_hyps = {h["hypothesis_id"] for h in before_raw.get("t2", {}).get("hypotheses", [])}
        t2_after_hyps = {h["hypothesis_id"] for h in after_raw.get("t2", {}).get("hypotheses", [])}

        return {
            "from_snapshot": from_snapshot,
            "to_snapshot": to_snapshot or "CURRENT",
            "t0_charter_version_before": before_raw.get("t0", {}).get("charter_version", 0),
            "t0_charter_version_after": after_raw.get("t0", {}).get("charter_version", 0),
            "t1_diff": t1_diff.model_dump(mode="json"),
            "t2_new_hypotheses": sorted(t2_after_hyps - t2_before_hyps),
            "t3_new_sources": sorted(t3_after_ids - t3_before_ids),
        }

    def trace_lineage(self, ctx: CallerContext, entity_id: str) -> LineageGraphReport:
        """Trace bidirectional spatial provenance for any KB entity ID."""
        return trace_entity_lineage(self, ctx, entity_id)

    def freeze_v0(
        self,
        anchor_ctx: CallerContext,
        query_raw: str,
        research_paradigm: ResearchParadigm,
        attached_dataset_ids: Optional[List[str]] = None,
    ) -> tuple[ResearchProgramCharter, SnapshotRecord]:
        """Freeze KB_v0 snapshot and lock T0 ResearchProgramCharter v1 after human HAG APPROVE."""
        if anchor_ctx.role != ModuleRole.ANCHOR:
            raise PermissionError("freeze_v0 must be executed by ModuleRole.ANCHOR")
        snap = self.freeze_epoch_snapshot(
            anchor_ctx=anchor_ctx,
            label="KB_v0",
            metadata={"paradigm": research_paradigm.value},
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
