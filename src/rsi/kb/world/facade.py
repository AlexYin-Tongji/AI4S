"""L2 Persistent World Model Store & Unified Facade (synced with T1 ACE Event-Sourced Ledger)."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from rsi.anchor.camel_guard import CaMeLGuard
from rsi.anchor.ledger import ImmutableEventLedger
from rsi.anchor.math_engine import evaluate_pag_edge_math
from rsi.kb.info.facade import InformationLayerFacade
from rsi.kb.models import (
    ACEOperation,
    ACEOperationType,
    CausalEdgeRecord,
    PAGPatchProposal,
    VariableNode,
)
from rsi.kb.t1_causal_graph import T1CausalGraphStore
from rsi.kb.world.extractor import FourStageWorldExtractor
from rsi.kb.world.math_engine import (
    bayesian_continuous_meta_update,
    hybrid_pc_discover,
    identify_causal_effect,
    propagate_meek_rules,
    rank_interventions_by_eig,
    simulate_scm_intervention,
)
from rsi.kb.world.models import (
    CausalIdentificationResult,
    DataDiscoveryReport,
    InterventionInfoGain,
    MeekPropagationReport,
    SCMInterventionResult,
    StructuralEquationSpec,
    VariableCategory,
    WorldBuildReport,
    WorldCausalEdge,
    WorldGraphState,
    WorldVariable,
)
from rsi.llm.gateway import LLMGateway
from rsi.types import ActionKind, CallerContext, EvidenceScope, PAGEndpoint, ResourceKind


class WorldModelStore:
    """SQLite persistence for L2 WorldVariables, WorldCausalEdges, and StructuralEquationSpecs."""

    def __init__(self, db_path: Path, ledger: ImmutableEventLedger, t1_store: T1CausalGraphStore) -> None:
        self.db_path = db_path
        self.ledger = ledger
        self.t1 = t1_store
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS l2_variables (
                    node_id TEXT PRIMARY KEY,
                    category TEXT NOT NULL,
                    active INTEGER NOT NULL,
                    payload_json TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS l2_edges (
                    edge_id TEXT PRIMARY KEY,
                    source_id TEXT NOT NULL,
                    target_id TEXT NOT NULL,
                    active INTEGER NOT NULL,
                    payload_json TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS l2_equations (
                    eq_id TEXT PRIMARY KEY,
                    target_node_id TEXT NOT NULL,
                    payload_json TEXT NOT NULL
                );
                """
            )

    def _assert_write(self, ctx: CallerContext) -> None:
        try:
            CaMeLGuard.assert_allowed(ctx, ResourceKind.T1_CAUSAL_GRAPH, ActionKind.WRITE_SKELETON)
        except Exception:
            CaMeLGuard.assert_allowed(ctx, ResourceKind.T1_CAUSAL_GRAPH, ActionKind.WRITE_ACE_ATOMIC)

    def upsert_variable(self, ctx: CallerContext, var: WorldVariable, sync_t1: bool = True) -> WorldVariable:
        self._assert_write(ctx)
        with self._connect() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO l2_variables (node_id, category, active, payload_json) VALUES (?, ?, ?, ?)",
                (var.node_id, var.category.value, 1 if var.active else 0, var.model_dump_json()),
            )
        if sync_t1:
            t1_state = self.t1.replay(ctx)
            if var.node_id not in t1_state.nodes:
                self.t1.apply_operation(
                    ctx,
                    ACEOperation(
                        op_type=ACEOperationType.ADD_NODE,
                        payload=VariableNode(
                            node_id=var.node_id,
                            name=var.name,
                            symbol=var.symbol,
                            role=var.category.to_legacy_role(),
                            description=var.description,
                            unit=var.unit,
                            value_range=var.value_range,
                            aliases=var.aliases,
                            origin=var.origin,
                            provenance_refs=var.claim_refs,
                        ).model_dump(mode="json"),
                        reason=f"L2 WorldVariable sync: {var.node_id}",
                    ),
                )
        self.ledger.append("L2", ctx.role.value, "UPSERT_WORLD_VARIABLE", var.model_dump(mode="json"))
        return var

    def upsert_edge(self, ctx: CallerContext, edge: WorldCausalEdge, sync_t1: bool = True) -> WorldCausalEdge:
        self._assert_write(ctx)
        with self._connect() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO l2_edges (edge_id, source_id, target_id, active, payload_json) VALUES (?, ?, ?, ?, ?)",
                (edge.edge_id, edge.source_id, edge.target_id, 1 if edge.active else 0, edge.model_dump_json()),
            )
        if sync_t1 and edge.pag_endpoint in (PAGEndpoint.PARTIAL_UV, PAGEndpoint.PARTIAL_VU, PAGEndpoint.CIRCLE):
            t1_state = self.t1.replay(ctx)
            if edge.source_id in t1_state.nodes and edge.target_id in t1_state.nodes and edge.opinion_u >= 0.50:
                rec = CausalEdgeRecord(
                    edge_id=edge.edge_id,
                    source_id=edge.source_id,
                    target_id=edge.target_id,
                    relation_kind=edge.relation_kind,
                    effect_sign=edge.effect_sign,
                    effect_summary=edge.effect_summary,
                    alpha_lit=edge.alpha_lit,
                    beta_lit=edge.beta_lit,
                    w_vague=edge.w_vague,
                    pag_endpoint=edge.pag_endpoint,
                    opinion_b=edge.opinion_b,
                    opinion_d=edge.opinion_d,
                    opinion_u=edge.opinion_u,
                    opinion_a=edge.opinion_a,
                    conflict_score=edge.conflict_score,
                    condition_context=edge.condition_context,
                    supporting_source_ids=edge.supporting_source_ids,
                    claim_refs=edge.claim_refs,
                )
                self.t1.apply_operation(
                    ctx,
                    ACEOperation(
                        op_type=ACEOperationType.UPSERT_EDGE_SKELETON,
                        payload=rec.model_dump(mode="json"),
                        reason=f"L2 WorldCausalEdge sync: {edge.edge_id}",
                    ),
                )
        self.ledger.append("L2", ctx.role.value, "UPSERT_WORLD_EDGE", edge.model_dump(mode="json"))
        return edge

    def upsert_equation(self, ctx: CallerContext, eq: StructuralEquationSpec) -> StructuralEquationSpec:
        self._assert_write(ctx)
        with self._connect() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO l2_equations (eq_id, target_node_id, payload_json) VALUES (?, ?, ?)",
                (eq.eq_id, eq.target_node_id, eq.model_dump_json()),
            )
        self.ledger.append("L2", ctx.role.value, "UPSERT_SCM_EQUATION", eq.model_dump(mode="json"))
        return eq

    def load_state(self, ctx: CallerContext) -> WorldGraphState:
        CaMeLGuard.assert_allowed(ctx, ResourceKind.T1_CAUSAL_GRAPH, ActionKind.READ)
        with self._connect() as conn:
            v_rows = conn.execute("SELECT payload_json FROM l2_variables ORDER BY rowid ASC").fetchall()
            e_rows = conn.execute("SELECT payload_json FROM l2_edges ORDER BY rowid ASC").fetchall()
            q_rows = conn.execute("SELECT payload_json FROM l2_equations ORDER BY rowid ASC").fetchall()
        variables = {v.node_id: v for v in (WorldVariable.model_validate_json(r["payload_json"]) for r in v_rows)}
        edges = {e.edge_id: e for e in (WorldCausalEdge.model_validate_json(r["payload_json"]) for r in e_rows)}
        equations = {q.eq_id: q for q in (StructuralEquationSpec.model_validate_json(r["payload_json"]) for r in q_rows)}
        t1_seq = self.t1.replay(ctx).last_seq
        return WorldGraphState(variables=variables, edges=edges, equations=equations, last_seq=t1_seq)


class WorldModelFacade:
    """Unified L2 Causal World Model facade consumed by L3, L1, and the Spiral Builder."""

    def __init__(self, db_path: Path, ledger: ImmutableEventLedger, t1_store: T1CausalGraphStore) -> None:
        self.store = WorldModelStore(db_path=db_path, ledger=ledger, t1_store=t1_store)

    def get_state(self, ctx: CallerContext) -> WorldGraphState:
        return self.store.load_state(ctx)

    async def build_from_l4(
        self,
        ctx: CallerContext,
        info: InformationLayerFacade,
        llm: LLMGateway,
        research_topic: str,
        max_bfs_nodes: int = 12,
    ) -> WorldBuildReport:
        """Build L2 Causal World Model bottom-up from L4 via 4-stage extractor and persist."""
        extractor = FourStageWorldExtractor(llm=llm)
        report = await extractor.extract_world_graph(
            ctx=ctx, info=info, research_topic=research_topic, max_bfs_nodes=max_bfs_nodes
        )
        for v in report.state.variables.values():
            self.store.upsert_variable(ctx, v, sync_t1=True)
        for e in report.state.edges.values():
            self.store.upsert_edge(ctx, e, sync_t1=True)
        return report.model_copy(update={"state": self.get_state(ctx)})

    def propagate_orientations(
        self, ctx: CallerContext, enforce_tier_order: bool = True
    ) -> Tuple[WorldGraphState, MeekPropagationReport]:
        """Run deterministic Meek R1-R3 orientation propagation and persist updated edges."""
        state = self.get_state(ctx)
        new_state, report = propagate_meek_rules(state, enforce_tier_order=enforce_tier_order)
        for step in report.oriented_steps:
            self.store.upsert_edge(ctx, new_state.edges[step.edge_id], sync_t1=False)
        return self.get_state(ctx), report

    def identify_effect(
        self, ctx: CallerContext, treatment_id: str, outcome_id: str
    ) -> CausalIdentificationResult:
        """Run Pearl Backdoor/Frontdoor identification + Collider trap warnings."""
        return identify_causal_effect(self.get_state(ctx), treatment_id=treatment_id, outcome_id=outcome_id)

    def rank_interventions(self, ctx: CallerContext, top_k: int = 5) -> List[InterventionInfoGain]:
        """Graph-level Causal BOED ranking."""
        return rank_interventions_by_eig(self.get_state(ctx), top_k=top_k)

    def update_edge_continuous_evidence(
        self,
        ctx: CallerContext,
        edge_id: str,
        observations: Sequence[Tuple[float, float]],
        evidence_scope: EvidenceScope = EvidenceScope.EMPIRICAL,
        unit: str = "standardized",
    ) -> WorldCausalEdge:
        """Update an edge using DerSimonian-Laird + rMAP continuous Bayesian meta-analysis."""
        state = self.get_state(ctx)
        if edge_id not in state.edges:
            raise KeyError(f"Unknown L2 edge_id: {edge_id}")
        edge = state.edges[edge_id]
        prior_m = edge.effect_size.mean if edge.effect_size else 0.0
        prior_sd = edge.effect_size.sd if edge.effect_size else 1.0
        meta = bayesian_continuous_meta_update(
            prior_mean=prior_m,
            prior_sd=prior_sd,
            observations=observations,
            w_vague=edge.w_vague,
            unit=unit,
        )
        # Project continuous confidence into epistemic update
        nonzero = (meta.ci_low > 0.0) or (meta.ci_high < 0.0)
        strength = min(10.0, float(meta.n_studies) * (2.0 if nonzero else 0.8))
        k_add = strength if nonzero else strength * 0.25
        emp_k = edge.emp_k + (k_add if evidence_scope == EvidenceScope.EMPIRICAL else 0.0)
        emp_n = edge.emp_n + (strength if evidence_scope == EvidenceScope.EMPIRICAL else 0.0)
        sim_k = edge.sim_k + (k_add if evidence_scope == EvidenceScope.IN_SILICO else 0.0)
        sim_n = edge.sim_n + (strength if evidence_scope == EvidenceScope.IN_SILICO else 0.0)
        r_vec = (
            edge.causal_r_vec[0] + (k_add if nonzero else 0.0),
            edge.causal_r_vec[1],
            edge.causal_r_vec[2],
            edge.causal_r_vec[3],
            edge.causal_r_vec[4] + (0.0 if nonzero else strength * 0.75),
        )
        verdict = evaluate_pag_edge_math(
            alpha_lit=edge.alpha_lit,
            beta_lit=edge.beta_lit,
            emp_k=emp_k,
            emp_n=emp_n,
            sim_k=sim_k,
            sim_n=sim_n,
            w_vague=edge.w_vague,
            causal_r_vec=r_vec,
            current_endpoint=edge.pag_endpoint,
            force_m0_skeleton=False,
        )
        updated = edge.model_copy(
            update={
                "emp_k": emp_k,
                "emp_n": emp_n,
                "sim_k": sim_k,
                "sim_n": sim_n,
                "causal_r_vec": r_vec,
                "pag_endpoint": verdict["pag_endpoint"],
                "evidence_scope": verdict["evidence_scope"],
                "opinion_b": verdict["opinion_b"],
                "opinion_d": verdict["opinion_d"],
                "opinion_u": verdict["opinion_u"],
                "opinion_a": verdict["opinion_a"],
                "conflict_score": max(float(verdict["conflict_score"]), 0.45 if meta.tau_sq >= 0.05 else 0.0),
                "bf_conflict": meta.bf_conflict,
                "w_lit_post": meta.w_lit_post,
                "recommend_regime_split": bool(verdict["recommend_regime_split"] or meta.tau_sq >= 0.05),
                "effect_size": meta,
            }
        )
        return self.store.upsert_edge(ctx, updated, sync_t1=False)

    def apply_patch_proposal(self, ctx: CallerContext, patch: PAGPatchProposal) -> WorldGraphState:
        """Apply a structural patch proposed by L3 (e.g. adding a mediator node or splitting regimes)."""
        state = self.get_state(ctx)
        if patch.patch_type == "ADD_MECHANISM_NODE" and patch.new_node_name:
            nid = patch.new_node_name.strip().lower().replace(" ", "_")
            if nid not in state.variables:
                self.store.upsert_variable(
                    ctx,
                    WorldVariable(
                        node_id=nid,
                        name=patch.new_node_name,
                        category=VariableCategory.MECHANISM_STATE,
                        origin="L3_SPIRAL_PATCH",
                        description=patch.summary,
                    ),
                )
        elif patch.patch_type == "SPLIT_REGIME" and patch.target_edge_id and patch.target_edge_id in state.edges:
            base = state.edges[patch.target_edge_id]
            self.store.upsert_edge(ctx, base.model_copy(update={"active": False}), sync_t1=False)
            for cond in patch.split_conditions or ["regime_A", "regime_B"]:
                safe_c = cond.strip().replace(" ", "_")
                child = base.model_copy(
                    update={
                        "edge_id": f"{base.edge_id}__{safe_c}",
                        "condition_context": cond,
                        "recommend_regime_split": False,
                        "active": True,
                    }
                )
                self.store.upsert_edge(ctx, child, sync_t1=False)
        return self.get_state(ctx)

    def discover_from_observational_data(
        self,
        ctx: CallerContext,
        data: np.ndarray,
        column_names: Sequence[str],
        alpha: float = 0.05,
        max_cond_size: int = 2,
    ) -> DataDiscoveryReport:
        """Run hybrid PC Fisher-Z causal discovery using current L2 causal tiers & prior edges."""
        state = self.get_state(ctx)
        tier_map = {v.node_id: v.category.causal_tier for v in state.active_variables()}
        forbidden: Set[Tuple[str, str]] = set()
        for u in state.active_variables():
            for v in state.active_variables():
                if u.node_id != v.node_id and u.category.causal_tier > v.category.causal_tier:
                    forbidden.add((u.node_id, v.node_id))
        prior_edges = {(e.source_id, e.target_id) for e in state.active_edges()}
        return hybrid_pc_discover(
            data=data,
            column_names=column_names,
            alpha=alpha,
            max_cond_size=max_cond_size,
            tier_map=tier_map,
            forbidden_edges=forbidden,
            prior_edges=prior_edges,
        )

    def mount_equation(self, ctx: CallerContext, eq: StructuralEquationSpec) -> StructuralEquationSpec:
        return self.store.upsert_equation(ctx, eq)

    def simulate_intervention(
        self,
        ctx: CallerContext,
        treatment_id: str,
        outcome_id: str,
        baseline_inputs: Dict[str, float],
        do_low: float = 0.0,
        do_high: float = 1.0,
        mediator_ids: Optional[Sequence[str]] = None,
    ) -> SCMInterventionResult:
        state = self.get_state(ctx)
        return simulate_scm_intervention(
            equations=list(state.equations.values()),
            baseline_inputs=baseline_inputs,
            treatment_id=treatment_id,
            outcome_id=outcome_id,
            do_low=do_low,
            do_high=do_high,
            mediator_ids=mediator_ids,
        )
