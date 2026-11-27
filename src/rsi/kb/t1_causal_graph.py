"""T1 Mechanism PAG with Frozen Math Judge, ACE Atomic Event Sourcing, Checkpoints & True Bi-Temporal Replay."""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import networkx as nx

from rsi.anchor.camel_guard import AnchorViolationError, CaMeLGuard
from rsi.anchor.ledger import ImmutableEventLedger, LedgerEvent
from rsi.anchor.math_engine import (
    dirichlet_rmap_update,
    evaluate_pag_edge_math,
)
from rsi.kb.models import (
    ACEOperation,
    ACEOperationType,
    CausalEdgeRecord,
    ClaimRef,
    ExperimentRef,
    ParameterCluster,
    T1StateDiff,
    VariableNode,
)
from rsi.types import ActionKind, CallerContext, EvidenceScope, ModuleRole, PAGEndpoint, ResourceKind

T1_STREAM = "T1_ACE"
CHECKPOINT_INTERVAL = 25


@dataclass
class T1GraphState:
    """Materialized point-in-time view reconstructed from T1_ACE events + checkpoints."""

    nodes: Dict[str, VariableNode] = field(default_factory=dict)
    edges: Dict[str, CausalEdgeRecord] = field(default_factory=dict)
    clusters: Dict[str, ParameterCluster] = field(default_factory=dict)
    last_seq: int = 0

    def active_nodes(self) -> List[VariableNode]:
        return [n for n in self.nodes.values() if n.active]

    def active_edges(self) -> List[CausalEdgeRecord]:
        return [e for e in self.edges.values() if e.active]

    def active_clusters(self) -> List[ParameterCluster]:
        return [c for c in self.clusters.values() if c.active]

    def to_networkx(self) -> nx.DiGraph:
        g = nx.DiGraph()
        for node in self.active_nodes():
            g.add_node(node.node_id, name=node.name, symbol=node.symbol, role=node.role.value)
        for edge in self.active_edges():
            if edge.source_id in g and edge.target_id in g:
                g.add_edge(
                    edge.source_id,
                    edge.target_id,
                    edge_id=edge.edge_id,
                    endpoint=edge.pag_endpoint.value,
                    relation_kind=edge.relation_kind.value,
                    effect_sign=edge.effect_sign.value,
                    u=edge.opinion_u,
                    conflict=edge.conflict_score,
                )
        return g

    def to_mermaid(self) -> str:
        """Render active T1 PAG skeleton as Mermaid flowchart."""
        lines = ["flowchart LR"]
        for node in self.active_nodes():
            sym = f" [{node.symbol}]" if node.symbol else ""
            label = f"{node.name}{sym} ({node.role.value})"
            lines.append(f'    {node.node_id}["{label}"]')
        for edge in self.active_edges():
            if edge.source_id not in self.nodes or edge.target_id not in self.nodes:
                continue
            if not (self.nodes[edge.source_id].active and self.nodes[edge.target_id].active):
                continue
            regime = f" @{edge.condition_context}" if edge.condition_context != "global" else ""
            tag = f"{edge.pag_endpoint.value}{regime} | u={edge.opinion_u:.2f}, c={edge.conflict_score:.2f}"
            arrow = "-->" if edge.pag_endpoint == PAGEndpoint.DIRECTED_UV else "-.->"
            lines.append(f'    {edge.source_id} {arrow}|"{tag}"| {edge.target_id}')
        return "\n".join(lines)

    def to_dict(self) -> Dict[str, object]:
        return {
            "last_seq": self.last_seq,
            "nodes": {k: v.model_dump(mode="json") for k, v in sorted(self.nodes.items())},
            "edges": {k: v.model_dump(mode="json") for k, v in sorted(self.edges.items())},
            "clusters": {k: v.model_dump(mode="json") for k, v in sorted(self.clusters.items())},
        }

    @classmethod
    def from_dict(cls, data: Dict[str, object]) -> "T1GraphState":
        nodes = {
            k: VariableNode.model_validate(v)
            for k, v in (data.get("nodes") or {}).items()  # type: ignore[union-attr]
        }
        edges = {
            k: CausalEdgeRecord.model_validate(v)
            for k, v in (data.get("edges") or {}).items()  # type: ignore[union-attr]
        }
        clusters = {
            k: ParameterCluster.model_validate(v)
            for k, v in (data.get("clusters") or {}).items()  # type: ignore[union-attr]
        }
        return cls(
            nodes=nodes,
            edges=edges,
            clusters=clusters,
            last_seq=int(data.get("last_seq", 0)),  # type: ignore[arg-type]
        )


def _recompute_edge_view(edge: CausalEdgeRecord, force_m0_skeleton: bool = False) -> CausalEdgeRecord:
    """Delegate ALL edge epistemic updates & PAG endpoint verdicts to the Frozen Math Engine."""
    verdict = evaluate_pag_edge_math(
        alpha_lit=edge.alpha_lit,
        beta_lit=edge.beta_lit,
        emp_k=edge.emp_k,
        emp_n=edge.emp_n,
        sim_k=edge.sim_k,
        sim_n=edge.sim_n,
        w_vague=edge.w_vague,
        alpha_vague=edge.alpha_vague,
        beta_vague=edge.beta_vague,
        causal_r_vec=edge.causal_r_vec,
        current_endpoint=edge.pag_endpoint,
        force_m0_skeleton=force_m0_skeleton,
    )
    return edge.model_copy(
        update={
            "pag_endpoint": verdict["pag_endpoint"],
            "evidence_scope": verdict["evidence_scope"],
            "opinion_b": verdict["opinion_b"],
            "opinion_d": verdict["opinion_d"],
            "opinion_u": verdict["opinion_u"],
            "opinion_a": verdict["opinion_a"],
            "conflict_score": verdict["conflict_score"],
            "bf_conflict": verdict["bf_conflict"],
            "w_lit_post": verdict["w_lit_post"],
            "recommend_regime_split": verdict["recommend_regime_split"],
        }
    )


def _recompute_cluster_view(cluster: ParameterCluster) -> ParameterCluster:
    """Recompute Dirichlet-Multinomial rMAP strictly separating EMPIRICAL vs IN_SILICO counts."""
    sim_counts = cluster.sim_counts if len(cluster.sim_counts) == len(cluster.alpha_lit) else [0.0] * len(cluster.alpha_lit)
    has_emp = any(c > 0 for c in cluster.emp_counts)
    has_sim = any(c > 0 for c in sim_counts)
    if has_emp:
        active_counts = cluster.emp_counts
        scope = EvidenceScope.EMPIRICAL
    elif has_sim:
        active_counts = sim_counts
        scope = EvidenceScope.IN_SILICO
    else:
        active_counts = [0.0] * len(cluster.alpha_lit)
        scope = EvidenceScope.LITERATURE_ONLY

    res = dirichlet_rmap_update(
        alpha_lit=cluster.alpha_lit,
        emp_counts=active_counts,
        w_vague=cluster.w_vague,
    )
    return cluster.model_copy(
        update={
            "sim_counts": sim_counts,
            "evidence_scope": scope,
            "posterior_proportions": [round(float(x), 6) for x in res["posterior_proportions"]],  # type: ignore[index]
            "posterior_sd": [round(float(x), 6) for x in res["posterior_sd"]],  # type: ignore[index]
            "w_lit_post": round(float(res["w_lit_post"]), 6),  # type: ignore[arg-type]
            "bf_conflict": round(float(res["bf_conflict"]), 6),  # type: ignore[arg-type]
        }
    )


def _dedup_claim_refs(refs: List[ClaimRef]) -> List[ClaimRef]:
    seen: set[tuple[str, str]] = set()
    out: List[ClaimRef] = []
    for ref in refs:
        key = (ref.paper_id, ref.claim_id)
        if key not in seen:
            seen.add(key)
            out.append(ref)
    return out


def _apply_op_to_state(state: T1GraphState, op: ACEOperation, actor_role: str) -> None:
    p = op.payload
    t = op.op_type

    if t == ACEOperationType.ADD_NODE:
        node = VariableNode.model_validate(p)
        state.nodes[node.node_id] = node

    elif t == ACEOperationType.UPDATE_NODE:
        nid = p["node_id"]
        if nid not in state.nodes:
            raise KeyError(f"Unknown node_id in UPDATE_NODE: {nid}")
        updates = {k: v for k, v in p.items() if k != "node_id"}
        state.nodes[nid] = state.nodes[nid].model_copy(update=updates)

    elif t == ACEOperationType.REMOVE_NODE:
        nid = p["node_id"]
        if nid in state.nodes:
            state.nodes[nid] = state.nodes[nid].model_copy(
                update={"active": False, "valid_to": op.valid_from}
            )
            for eid, edge in list(state.edges.items()):
                if edge.source_id == nid or edge.target_id == nid:
                    state.edges[eid] = edge.model_copy(
                        update={"active": False, "valid_to": op.valid_from}
                    )
            for cid, cluster in list(state.clusters.items()):
                if not cluster.active or nid not in cluster.factor_node_ids:
                    continue
                sim_c = cluster.sim_counts if len(cluster.sim_counts) == len(cluster.factor_node_ids) else [0.0] * len(cluster.factor_node_ids)
                kept = [
                    (fid, al, cnt, sc)
                    for fid, al, cnt, sc in zip(cluster.factor_node_ids, cluster.alpha_lit, cluster.emp_counts, sim_c)
                    if fid != nid
                ]
                if len(kept) < 2:
                    state.clusters[cid] = cluster.model_copy(update={"active": False})
                else:
                    updated_cluster = cluster.model_copy(
                        update={
                            "factor_node_ids": [k[0] for k in kept],
                            "alpha_lit": [k[1] for k in kept],
                            "emp_counts": [k[2] for k in kept],
                            "sim_counts": [k[3] for k in kept],
                        }
                    )
                    state.clusters[cid] = _recompute_cluster_view(updated_cluster)

    elif t == ACEOperationType.MERGE_NODES:
        source_ids: List[str] = list(p["source_node_ids"])
        new_node = VariableNode.model_validate(p["merged_node"])
        merged_aliases = list(dict.fromkeys([
            *new_node.aliases,
            *(state.nodes[sid].name for sid in source_ids if sid in state.nodes and state.nodes[sid].name),
            *(alias for sid in source_ids if sid in state.nodes for alias in state.nodes[sid].aliases),
        ]))
        merged_prov = _dedup_claim_refs([
            *new_node.provenance_refs,
            *(ref for sid in source_ids if sid in state.nodes for ref in state.nodes[sid].provenance_refs),
        ])
        new_node = new_node.model_copy(
            update={"merged_from": source_ids, "aliases": merged_aliases, "provenance_refs": merged_prov}
        )
        state.nodes[new_node.node_id] = new_node

        rewired_targets: Dict[Tuple[str, str], CausalEdgeRecord] = {}
        for sid in source_ids:
            if sid in state.nodes:
                state.nodes[sid] = state.nodes[sid].model_copy(
                    update={"active": False, "valid_to": op.valid_from}
                )
        for eid, edge in list(state.edges.items()):
            if not edge.active:
                continue
            if edge.source_id in source_ids or edge.target_id in source_ids:
                state.edges[eid] = edge.model_copy(update={"active": False, "valid_to": op.valid_from})
                new_src = new_node.node_id if edge.source_id in source_ids else edge.source_id
                new_dst = new_node.node_id if edge.target_id in source_ids else edge.target_id
                if new_src == new_dst:
                    continue
                pair = (new_src, new_dst)
                if pair not in rewired_targets:
                    merged_edge = edge.model_copy(
                        update={
                            "edge_id": f"e_{new_src}_to_{new_dst}",
                            "source_id": new_src,
                            "target_id": new_dst,
                            "active": True,
                            "valid_from": op.valid_from,
                            "valid_to": None,
                        }
                    )
                    rewired_targets[pair] = merged_edge
                else:
                    prev = rewired_targets[pair]
                    merged_sources = sorted(set(prev.supporting_source_ids + edge.supporting_source_ids))
                    merged_claims = _dedup_claim_refs([*prev.claim_refs, *edge.claim_refs])
                    rewired_targets[pair] = prev.model_copy(
                        update={
                            "alpha_lit": min(3.0, (prev.alpha_lit + edge.alpha_lit) / 2.0 + 0.25),
                            "beta_lit": min(3.0, (prev.beta_lit + edge.beta_lit) / 2.0),
                            "supporting_source_ids": merged_sources,
                            "claim_refs": merged_claims,
                        }
                    )
        for merged_edge in rewired_targets.values():
            state.edges[merged_edge.edge_id] = _recompute_edge_view(
                merged_edge,
                force_m0_skeleton=(actor_role in (ModuleRole.M0.value, ModuleRole.ANCHOR.value) and merged_edge.emp_n == 0),
            )

        for cid, cluster in list(state.clusters.items()):
            if not cluster.active:
                continue
            if any(nid in cluster.factor_node_ids for nid in source_ids):
                sim_c = cluster.sim_counts if len(cluster.sim_counts) == len(cluster.factor_node_ids) else [0.0] * len(cluster.factor_node_ids)
                new_factors: List[str] = []
                new_alphas: List[float] = []
                new_counts: List[float] = []
                new_sims: List[float] = []
                merged_alpha = 0.0
                merged_count = 0.0
                merged_sim = 0.0
                inserted = False
                for fid, al, cnt, sc in zip(cluster.factor_node_ids, cluster.alpha_lit, cluster.emp_counts, sim_c):
                    if fid in source_ids:
                        merged_alpha += al
                        merged_count += cnt
                        merged_sim += sc
                        if not inserted:
                            new_factors.append(new_node.node_id)
                            new_alphas.append(0.0)
                            new_counts.append(0.0)
                            new_sims.append(0.0)
                            inserted = True
                    else:
                        new_factors.append(fid)
                        new_alphas.append(al)
                        new_counts.append(cnt)
                        new_sims.append(sc)
                idx = new_factors.index(new_node.node_id)
                new_alphas[idx] = merged_alpha
                new_counts[idx] = merged_count
                new_sims[idx] = merged_sim
                updated_cluster = cluster.model_copy(
                    update={
                        "factor_node_ids": new_factors,
                        "alpha_lit": new_alphas,
                        "emp_counts": new_counts,
                        "sim_counts": new_sims,
                    }
                )
                state.clusters[cid] = _recompute_cluster_view(updated_cluster)

    elif t == ACEOperationType.UPSERT_EDGE_SKELETON:
        edge = CausalEdgeRecord.model_validate(p)
        recomputed = _recompute_edge_view(edge, force_m0_skeleton=True)
        state.edges[recomputed.edge_id] = recomputed

    elif t == ACEOperationType.FIX_EDGE_DIRECTION:
        eid = p["edge_id"]
        if eid not in state.edges:
            raise KeyError(f"Unknown edge_id in FIX_EDGE_DIRECTION: {eid}")
        new_ep = PAGEndpoint(p["pag_endpoint"])
        state.edges[eid] = state.edges[eid].model_copy(update={"pag_endpoint": new_ep})

    elif t == ACEOperationType.APPLY_EMPIRICAL_EDGE_UPDATE:
        eid = p["edge_id"]
        if eid not in state.edges:
            raise KeyError(f"Unknown edge_id in APPLY_EMPIRICAL_EDGE_UPDATE: {eid}")
        edge = state.edges[eid]
        k = float(p["k"])
        n = float(p["n"])
        grade_weight = float(p.get("grade_weight", 1.0))
        scope = EvidenceScope(p.get("evidence_scope", EvidenceScope.EMPIRICAL.value))
        delta_r = p.get("causal_r_delta")
        new_r = edge.causal_r_vec
        if delta_r is not None:
            new_r = tuple(float(a) + float(b) for a, b in zip(edge.causal_r_vec, delta_r))  # type: ignore[assignment]

        exp_refs = list(edge.experiment_refs)
        if p.get("experiment_ref"):
            exp_refs.append(ExperimentRef.model_validate(p["experiment_ref"]))
        elif p.get("telemetry_id"):
            exp_refs.append(
                ExperimentRef(
                    hypothesis_id=str(p.get("hypothesis_id", "")),
                    telemetry_id=str(p["telemetry_id"]),
                    audit_id=str(p.get("audit_id", "")),
                    evidence_scope=scope,
                    effect_summary=str(p.get("effect_summary", op.reason)),
                )
            )

        updates: Dict[str, object] = {
            "causal_r_vec": new_r,
            "experiment_refs": exp_refs,
        }
        if p.get("effect_summary"):
            updates["effect_summary"] = str(p["effect_summary"])
        if scope == EvidenceScope.IN_SILICO:
            updates["sim_k"] = edge.sim_k + k * grade_weight
            updates["sim_n"] = edge.sim_n + n * grade_weight
        else:
            updates["emp_k"] = edge.emp_k + k * grade_weight
            updates["emp_n"] = edge.emp_n + n * grade_weight
        updated = edge.model_copy(update=updates)
        state.edges[eid] = _recompute_edge_view(updated, force_m0_skeleton=False)

    elif t == ACEOperationType.SPLIT_CONDITION:
        eid = p["edge_id"]
        if eid not in state.edges:
            raise KeyError(f"Unknown edge_id in SPLIT_CONDITION: {eid}")
        base = state.edges[eid]
        state.edges[eid] = base.model_copy(update={"active": False, "valid_to": op.valid_from})
        for branch_ctx in p["conditions"]:
            safe_ctx = str(branch_ctx).strip().replace(" ", "_")
            branch_id = f"{eid}__{safe_ctx}"
            branch_edge = base.model_copy(
                update={
                    "edge_id": branch_id,
                    "condition_context": str(branch_ctx),
                    "recommend_regime_split": False,
                    "active": True,
                    "valid_from": op.valid_from,
                    "valid_to": None,
                }
            )
            state.edges[branch_id] = branch_edge

    elif t == ACEOperationType.DEPRECATE_EDGE:
        eid = p["edge_id"]
        if eid in state.edges:
            state.edges[eid] = state.edges[eid].model_copy(
                update={"active": False, "valid_to": op.valid_from}
            )

    elif t == ACEOperationType.UPSERT_PARAMETER_CLUSTER:
        cluster = ParameterCluster.model_validate(p)
        state.clusters[cluster.cluster_id] = _recompute_cluster_view(cluster)

    elif t == ACEOperationType.APPLY_EMPIRICAL_PROPORTION_UPDATE:
        cid = p["cluster_id"]
        if cid not in state.clusters:
            raise KeyError(f"Unknown cluster_id: {cid}")
        cluster = state.clusters[cid]
        delta_counts = [float(x) for x in p["emp_counts_delta"]]
        if len(delta_counts) != len(cluster.emp_counts):
            raise ValueError("emp_counts_delta length mismatch")
        incoming_scope = EvidenceScope(p.get("evidence_scope", EvidenceScope.EMPIRICAL.value))
        # Physical separation: IN_SILICO counts never mix into emp_counts!
        if incoming_scope == EvidenceScope.IN_SILICO:
            base_sim = cluster.sim_counts if len(cluster.sim_counts) == len(delta_counts) else [0.0] * len(delta_counts)
            new_sim = [a + b for a, b in zip(base_sim, delta_counts)]
            state.clusters[cid] = _recompute_cluster_view(cluster.model_copy(update={"sim_counts": new_sim}))
        else:
            new_counts = [a + b for a, b in zip(cluster.emp_counts, delta_counts)]
            state.clusters[cid] = _recompute_cluster_view(cluster.model_copy(update={"emp_counts": new_counts}))


def diff_t1_states(before: T1GraphState, after: T1GraphState) -> T1StateDiff:
    """Compute a structured temporal diff between two T1 PAG snapshots."""
    b_active_nodes = {n.node_id for n in before.active_nodes()}
    a_active_nodes = {n.node_id for n in after.active_nodes()}
    b_active_edges = {e.edge_id: e for e in before.active_edges()}
    a_active_edges = {e.edge_id: e for e in after.active_edges()}

    added_nodes = sorted(a_active_nodes - b_active_nodes)
    removed_nodes = sorted(b_active_nodes - a_active_nodes)
    added_edges = sorted(set(a_active_edges) - set(b_active_edges))
    deprecated_edges = sorted(set(b_active_edges) - set(a_active_edges))

    endpoint_transitions: List[Dict[str, object]] = []
    uncertainty_deltas: List[Dict[str, object]] = []
    discounted_lit: List[Dict[str, object]] = []
    regime_splits: List[Dict[str, object]] = []

    for eid in sorted(set(b_active_edges) & set(a_active_edges)):
        be, ae = b_active_edges[eid], a_active_edges[eid]
        if be.pag_endpoint != ae.pag_endpoint:
            endpoint_transitions.append(
                {
                    "edge_id": eid,
                    "from": be.pag_endpoint.value,
                    "to": ae.pag_endpoint.value,
                    "evidence_scope": ae.evidence_scope.value,
                }
            )
        du = round(ae.opinion_u - be.opinion_u, 4)
        if abs(du) >= 0.01:
            uncertainty_deltas.append(
                {
                    "edge_id": eid,
                    "u_before": be.opinion_u,
                    "u_after": ae.opinion_u,
                    "delta_u": du,
                }
            )
        if ae.bf_conflict > 20.0 and ae.w_lit_post < be.w_lit_post - 0.1:
            discounted_lit.append(
                {
                    "edge_id": eid,
                    "bf_conflict": ae.bf_conflict,
                    "w_lit_before": be.w_lit_post,
                    "w_lit_after": ae.w_lit_post,
                    "source_ids": ae.supporting_source_ids,
                }
            )

    for old_eid in deprecated_edges:
        children = [new_eid for new_eid in added_edges if new_eid.startswith(f"{old_eid}__")]
        if children:
            regime_splits.append(
                {
                    "parent_edge_id": old_eid,
                    "branch_edge_ids": children,
                    "conditions": [a_active_edges[c].condition_context for c in children],
                }
            )

    return T1StateDiff(
        from_seq=before.last_seq,
        to_seq=after.last_seq,
        added_nodes=added_nodes,
        removed_nodes=removed_nodes,
        added_edges=added_edges,
        deprecated_edges=deprecated_edges,
        endpoint_transitions=endpoint_transitions,
        uncertainty_deltas=uncertainty_deltas,
        regime_splits=regime_splits,
        discounted_literature_edges=discounted_lit,
    )


class T1CausalGraphStore:
    """Event-sourced T1 Mechanism PAG with Frozen Math Judge, Checkpoints & Bi-Temporal Replay."""

    def __init__(self, ledger: ImmutableEventLedger) -> None:
        self.ledger = ledger
        self._init_checkpoint_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.ledger.db_path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        return conn

    def _init_checkpoint_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS t1_checkpoints (
                    seq INTEGER PRIMARY KEY,
                    state_json TEXT NOT NULL
                )
                """
            )

    def _load_nearest_checkpoint(self, up_to_seq: Optional[int]) -> Optional[T1GraphState]:
        with self._connect() as conn:
            if up_to_seq is not None:
                row = conn.execute(
                    "SELECT state_json FROM t1_checkpoints WHERE seq <= ? ORDER BY seq DESC LIMIT 1",
                    (up_to_seq,),
                ).fetchone()
            else:
                row = conn.execute(
                    "SELECT state_json FROM t1_checkpoints ORDER BY seq DESC LIMIT 1"
                ).fetchone()
        if row is None:
            return None
        return T1GraphState.from_dict(json.loads(row["state_json"]))

    def _save_checkpoint(self, state: T1GraphState) -> None:
        if state.last_seq <= 0:
            return
        with self._connect() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO t1_checkpoints (seq, state_json) VALUES (?, ?)",
                (state.last_seq, json.dumps(state.to_dict(), ensure_ascii=False)),
            )

    def _required_action(self, op_type: ACEOperationType) -> ActionKind:
        if op_type in (
            ACEOperationType.ADD_NODE,
            ACEOperationType.UPDATE_NODE,
            ACEOperationType.REMOVE_NODE,
            ACEOperationType.MERGE_NODES,
            ACEOperationType.UPSERT_EDGE_SKELETON,
            ACEOperationType.FIX_EDGE_DIRECTION,
            ACEOperationType.UPSERT_PARAMETER_CLUSTER,
        ):
            return ActionKind.WRITE_SKELETON
        return ActionKind.WRITE_ACE_ATOMIC

    def _validate_operation_invariants(self, ctx: CallerContext, op: ACEOperation) -> None:
        if op.op_type == ACEOperationType.UPSERT_EDGE_SKELETON:
            edge = CausalEdgeRecord.model_validate(op.payload)
            CaMeLGuard.assert_m0_t1_skeleton_invariants(edge.pag_endpoint, edge.opinion_u, u_min=0.50)
            if edge.emp_n > 0:
                raise AnchorViolationError("UPSERT_EDGE_SKELETON cannot inject empirical counts directly.")
        elif op.op_type == ACEOperationType.FIX_EDGE_DIRECTION and ctx.role == ModuleRole.M0:
            new_ep = PAGEndpoint(op.payload["pag_endpoint"])
            CaMeLGuard.assert_m0_t1_skeleton_invariants(new_ep, 0.50, u_min=0.50)

    def apply_operation(self, ctx: CallerContext, op: ACEOperation) -> LedgerEvent:
        required = self._required_action(op.op_type)
        try:
            CaMeLGuard.assert_allowed(ctx, ResourceKind.T1_CAUSAL_GRAPH, required)
        except Exception:
            if required == ActionKind.WRITE_SKELETON:
                CaMeLGuard.assert_allowed(ctx, ResourceKind.T1_CAUSAL_GRAPH, ActionKind.WRITE_ACE_ATOMIC)
            else:
                raise

        self._validate_operation_invariants(ctx, op)

        # Dry-run apply on current state to reject invalid references before appending to immutable ledger
        preview = self.replay(ctx)
        _apply_op_to_state(preview, op, ctx.role.value)

        evt = self.ledger.append(
            stream=T1_STREAM,
            actor_role=ctx.role.value,
            event_type=op.op_type.value,
            payload=op.model_dump(mode="json"),
        )
        preview.last_seq = evt.seq
        if evt.seq % CHECKPOINT_INTERVAL == 0:
            self._save_checkpoint(preview)
        return evt

    def replay(
        self,
        ctx: CallerContext,
        up_to_seq: Optional[int] = None,
        up_to_timestamp: Optional[str] = None,
        valid_era: Optional[str] = None,
        regime_filter: Optional[str] = None,
    ) -> T1GraphState:
        """Reconstruct T1 PAG at any transaction seq/timestamp AND optional valid_era/regime slice."""
        CaMeLGuard.assert_allowed(ctx, ResourceKind.T1_CAUSAL_GRAPH, ActionKind.READ)
        # Use materialized checkpoint when replaying without timestamp filter
        state = T1GraphState()
        min_seq_exclusive = 0
        if up_to_timestamp is None:
            ckpt = self._load_nearest_checkpoint(up_to_seq)
            if ckpt is not None:
                state = ckpt
                min_seq_exclusive = ckpt.last_seq

        events = self.ledger.list_events(
            stream=T1_STREAM,
            up_to_seq=up_to_seq,
            up_to_timestamp=up_to_timestamp,
        )
        for evt in events:
            if evt.seq <= min_seq_exclusive:
                continue
            op = ACEOperation.model_validate(evt.payload)
            _apply_op_to_state(state, op, evt.actor_role)
            state.last_seq = evt.seq

        # True bi-temporal slicing by domain valid_era / regime_filter (without mutating cached checkpoint)
        if valid_era is not None or regime_filter is not None:
            filtered_edges: Dict[str, CausalEdgeRecord] = {}
            for eid, edge in state.edges.items():
                era_ok = valid_era is None or edge.valid_era in (valid_era, "current", "global")
                reg_ok = regime_filter is None or edge.condition_context in (regime_filter, "global")
                if era_ok and reg_ok:
                    filtered_edges[eid] = edge
            state = T1GraphState(
                nodes=dict(state.nodes),
                edges=filtered_edges,
                clusters=dict(state.clusters),
                last_seq=state.last_seq,
            )
        return state

    def diff(
        self,
        ctx: CallerContext,
        from_seq: int,
        to_seq: Optional[int] = None,
    ) -> T1StateDiff:
        """Compute structured temporal evolution diff between two T1 sequence points."""
        before = self.replay(ctx, up_to_seq=from_seq) if from_seq > 0 else T1GraphState()
        after = self.replay(ctx, up_to_seq=to_seq)
        return diff_t1_states(before, after)
