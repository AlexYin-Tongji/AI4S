"""T1 Empirical Causal & Parameter Graph with ACE Atomic Event Sourcing & Bitemporal Replay."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import networkx as nx

from rsi.anchor.camel_guard import AnchorViolationError, CaMeLGuard
from rsi.anchor.ledger import ImmutableEventLedger, LedgerEvent
from rsi.anchor.math_engine import (
    MultinomialCausalOpinion,
    RMAPBinaryEdgeState,
    SubjectiveOpinion,
    compute_m0_init_ess_cap,
    dirichlet_rmap_update,
)
from rsi.kb.models import (
    ACEOperation,
    ACEOperationType,
    CausalEdgeRecord,
    ParameterCluster,
    VariableNode,
)
from rsi.types import ActionKind, CallerContext, EvidenceScope, ModuleRole, PAGEndpoint, ResourceKind, VariableRole

T1_STREAM = "T1_ACE"


@dataclass
class T1GraphState:
    """Materialized point-in-time view reconstructed purely from T1_ACE events."""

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
            g.add_node(node.node_id, name=node.name, role=node.role.value)
        for edge in self.active_edges():
            if edge.source_id in g and edge.target_id in g:
                g.add_edge(
                    edge.source_id,
                    edge.target_id,
                    edge_id=edge.edge_id,
                    endpoint=edge.pag_endpoint.value,
                    u=edge.opinion_u,
                    conflict=edge.conflict_score,
                )
        return g

    def to_mermaid(self) -> str:
        """Render active T1 PAG skeleton as Mermaid flowchart."""
        lines = ["flowchart LR"]
        for node in self.active_nodes():
            label = f"{node.name} ({node.role.value})"
            lines.append(f'    {node.node_id}["{label}"]')
        for edge in self.active_edges():
            if edge.source_id not in self.nodes or edge.target_id not in self.nodes:
                continue
            if not (self.nodes[edge.source_id].active and self.nodes[edge.target_id].active):
                continue
            tag = f"{edge.pag_endpoint.value} | u={edge.opinion_u:.2f}, c={edge.conflict_score:.2f}"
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


def _recompute_edge_view(edge: CausalEdgeRecord, force_m0_skeleton: bool = False) -> CausalEdgeRecord:
    """Deterministically recompute rMAP posterior view & PAG projection from separated storage.

    Authority order: EMPIRICAL (emp_n > 0) > IN_SILICO (sim_n > 0) > LITERATURE_ONLY.
    """
    if not force_m0_skeleton and edge.emp_n > 0:
        active_k, active_n = edge.emp_k, edge.emp_n
        scope = EvidenceScope.EMPIRICAL
    elif not force_m0_skeleton and edge.sim_n > 0:
        active_k, active_n = edge.sim_k, edge.sim_n
        scope = EvidenceScope.IN_SILICO
    else:
        active_k, active_n = 0.0, 0.0
        scope = EvidenceScope.LITERATURE_ONLY

    rmap = RMAPBinaryEdgeState(
        alpha_lit=edge.alpha_lit,
        beta_lit=edge.beta_lit,
        w_vague=edge.w_vague,
        alpha_vague=edge.alpha_vague,
        beta_vague=edge.beta_vague,
        emp_k=active_k,
        emp_n=active_n,
    )
    post = rmap.compute_posterior()
    if force_m0_skeleton:
        # Ensure M0 skeleton view strictly respects u_min >= 0.50 via ESS_init_cap <= 2.0
        ess_cap = compute_m0_init_ess_cap(u_min=0.50, W=2.0)
        lit_r = max(0.0, edge.alpha_lit - 1.0)
        lit_s = max(0.0, edge.beta_lit - 1.0)
        total = lit_r + lit_s
        if total > ess_cap and total > 0:
            scale = ess_cap / total
            lit_r *= scale
            lit_s *= scale
        op = SubjectiveOpinion.from_evidence(r=lit_r, s=lit_s, W=2.0, a=0.5)
        opinion_b, opinion_d, opinion_u, conflict_score = (
            op.belief,
            op.disbelief,
            op.uncertainty,
            op.conflict,
        )
    else:
        opinion_b = post["opinion_b"]
        opinion_d = post["opinion_d"]
        opinion_u = post["opinion_u"]
        conflict_score = post["conflict_score"]

    if (edge.emp_n > 0 or edge.sim_n > 0) and not force_m0_skeleton:
        multi = MultinomialCausalOpinion(evidence_r=edge.causal_r_vec)
        projected = multi.project_to_pag_endpoint()
    else:
        projected = edge.pag_endpoint

    return edge.model_copy(
        update={
            "pag_endpoint": projected,
            "evidence_scope": scope,
            "opinion_b": round(opinion_b, 6),
            "opinion_d": round(opinion_d, 6),
            "opinion_u": round(opinion_u, 6),
            "conflict_score": round(conflict_score, 6),
            "bf_conflict": round(post["bf_conflict"], 6),
            "w_lit_post": round(post["w_lit_post"], 6),
        }
    )


def _recompute_cluster_view(cluster: ParameterCluster) -> ParameterCluster:
    res = dirichlet_rmap_update(
        alpha_lit=cluster.alpha_lit,
        emp_counts=cluster.emp_counts,
        w_vague=cluster.w_vague,
    )
    return cluster.model_copy(
        update={
            "posterior_proportions": [round(float(x), 6) for x in res["posterior_proportions"]],  # type: ignore[index]
            "posterior_sd": [round(float(x), 6) for x in res["posterior_sd"]],  # type: ignore[index]
            "w_lit_post": round(float(res["w_lit_post"]), 6),  # type: ignore[arg-type]
            "bf_conflict": round(float(res["bf_conflict"]), 6),  # type: ignore[arg-type]
        }
    )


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
            # Keep active ParameterClusters synchronized when a factor node is removed
            for cid, cluster in list(state.clusters.items()):
                if not cluster.active or nid not in cluster.factor_node_ids:
                    continue
                kept = [
                    (fid, al, cnt)
                    for fid, al, cnt in zip(cluster.factor_node_ids, cluster.alpha_lit, cluster.emp_counts)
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
        new_node = new_node.model_copy(update={"merged_from": source_ids, "aliases": merged_aliases})
        state.nodes[new_node.node_id] = new_node

        # Deactivate merged source nodes and re-wire incident edges cleanly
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
                    # Aggregate supporting sources & cap literature prior cleanly
                    prev = rewired_targets[pair]
                    merged_sources = sorted(set(prev.supporting_source_ids + edge.supporting_source_ids))
                    rewired_targets[pair] = prev.model_copy(
                        update={
                            "alpha_lit": min(3.0, (prev.alpha_lit + edge.alpha_lit) / 2.0 + 0.25),
                            "beta_lit": min(3.0, (prev.beta_lit + edge.beta_lit) / 2.0),
                            "supporting_source_ids": merged_sources,
                        }
                    )
        for merged_edge in rewired_targets.values():
            state.edges[merged_edge.edge_id] = _recompute_edge_view(
                merged_edge, force_m0_skeleton=(actor_role in (ModuleRole.M0.value, ModuleRole.ANCHOR.value) and merged_edge.emp_n == 0)
            )

        # Update any active parameter clusters referencing merged nodes
        for cid, cluster in list(state.clusters.items()):
            if not cluster.active:
                continue
            if any(nid in cluster.factor_node_ids for nid in source_ids):
                new_factors: List[str] = []
                new_alphas: List[float] = []
                new_counts: List[float] = []
                merged_alpha = 0.0
                merged_count = 0.0
                inserted = False
                for fid, al, cnt in zip(cluster.factor_node_ids, cluster.alpha_lit, cluster.emp_counts):
                    if fid in source_ids:
                        merged_alpha += al
                        merged_count += cnt
                        if not inserted:
                            new_factors.append(new_node.node_id)
                            new_alphas.append(0.0)
                            new_counts.append(0.0)
                            inserted = True
                    else:
                        new_factors.append(fid)
                        new_alphas.append(al)
                        new_counts.append(cnt)
                idx = new_factors.index(new_node.node_id)
                new_alphas[idx] = merged_alpha
                new_counts[idx] = merged_count
                updated_cluster = cluster.model_copy(
                    update={
                        "factor_node_ids": new_factors,
                        "alpha_lit": new_alphas,
                        "emp_counts": new_counts,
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
        if scope == EvidenceScope.IN_SILICO:
            updated = edge.model_copy(
                update={
                    "sim_k": edge.sim_k + k * grade_weight,
                    "sim_n": edge.sim_n + n * grade_weight,
                    "causal_r_vec": new_r,
                }
            )
        else:
            updated = edge.model_copy(
                update={
                    "emp_k": edge.emp_k + k * grade_weight,
                    "emp_n": edge.emp_n + n * grade_weight,
                    "causal_r_vec": new_r,
                }
            )
        state.edges[eid] = _recompute_edge_view(updated, force_m0_skeleton=False)

    elif t == ACEOperationType.SPLIT_CONDITION:
        eid = p["edge_id"]
        if eid not in state.edges:
            raise KeyError(f"Unknown edge_id in SPLIT_CONDITION: {eid}")
        base = state.edges[eid]
        state.edges[eid] = base.model_copy(update={"active": False, "valid_to": op.valid_from})
        for branch_ctx in p["conditions"]:
            branch_id = f"{eid}__{branch_ctx}"
            branch_edge = base.model_copy(
                update={
                    "edge_id": branch_id,
                    "condition_context": str(branch_ctx),
                    "active": True,
                    "valid_from": op.valid_from,
                    "valid_to": None,
                }
            )
            state.edges[branch_id] = branch_edge

    elif t == ACEOperationType.DEPRECATE_EDGE:
        eid = p["edge_id"]
        if eid in state.edges:
            state.edges[eid] = state.edges[eid].model_copy(update={"active": False, "valid_to": op.valid_from})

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
        new_counts = [a + b for a, b in zip(cluster.emp_counts, delta_counts)]
        incoming_scope = EvidenceScope(p.get("evidence_scope", EvidenceScope.EMPIRICAL.value))
        next_scope = (
            EvidenceScope.EMPIRICAL
            if cluster.evidence_scope == EvidenceScope.EMPIRICAL or incoming_scope == EvidenceScope.EMPIRICAL
            else incoming_scope
        )
        state.clusters[cid] = _recompute_cluster_view(
            cluster.model_copy(update={"emp_counts": new_counts, "evidence_scope": next_scope})
        )


class T1CausalGraphStore:
    """Event-sourced T1 Empirical Causal & Parameter Graph with CaMeL guardrails."""

    def __init__(self, ledger: ImmutableEventLedger) -> None:
        self.ledger = ledger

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
        # M5/ANCHOR with WRITE_ACE_ATOMIC can also perform structural node/cluster ops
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

        return self.ledger.append(
            stream=T1_STREAM,
            actor_role=ctx.role.value,
            event_type=op.op_type.value,
            payload=op.model_dump(mode="json"),
        )

    def replay(
        self,
        ctx: CallerContext,
        up_to_seq: Optional[int] = None,
        up_to_timestamp: Optional[str] = None,
    ) -> T1GraphState:
        """Reconstruct exact T1 graph state at any sequence number or bitemporal timestamp."""
        CaMeLGuard.assert_allowed(ctx, ResourceKind.T1_CAUSAL_GRAPH, ActionKind.READ)
        events = self.ledger.list_events(
            stream=T1_STREAM,
            up_to_seq=up_to_seq,
            up_to_timestamp=up_to_timestamp,
        )
        state = T1GraphState()
        for evt in events:
            op = ACEOperation.model_validate(evt.payload)
            _apply_op_to_state(state, op, evt.actor_role)
            state.last_seq = evt.seq
        return state
