"""Deterministic local subgraph extraction and cognitive tension Priority(g) scoring engine."""

from __future__ import annotations

from typing import Dict, List, Set

import networkx as nx

from rsi.anchor.math_engine import compute_subgraph_priority
from rsi.kb.manager import KnowledgeBase
from rsi.kb.models import AnomalyResidual, CausalEdgeRecord, OpenConflict, VariableNode
from rsi.kb.t1_causal_graph import T1GraphState
from rsi.m1.schemas import CandidateSubgraph, M1EntryReason, TensionBreakdown, TriggerMode
from rsi.m1.stagnation import StagnationTracker
from rsi.types import CallerContext, VariableRole


def _compute_reachable_nodes(state: T1GraphState) -> tuple[Set[str], Set[str]]:
    """Compute active node IDs causally/associatively reachable to any OUTCOME goal node."""
    outcome_ids = {n.node_id for n in state.active_nodes() if n.role == VariableRole.OUTCOME}
    if not outcome_ids:
        return set(), set()

    undirected = nx.Graph()
    for n in state.active_nodes():
        undirected.add_node(n.node_id)
    for e in state.active_edges():
        if e.source_id in undirected and e.target_id in undirected:
            undirected.add_edge(e.source_id, e.target_id)

    reachable: Set[str] = set()
    for oid in outcome_ids:
        if oid in undirected:
            reachable.update(nx.node_connected_component(undirected, oid))
    return outcome_ids, reachable


def _match_conflicts_for_nodes(
    nodes: List[VariableNode],
    conflicts: List[OpenConflict],
) -> List[OpenConflict]:
    """Match unresolved T2 OpenConflicts relevant to a set of T1 variable nodes."""
    matched: List[OpenConflict] = []
    node_tokens = [
        (n.node_id.lower(), n.name.lower(), [a.lower() for a in n.aliases], [m.lower() for m in n.merged_from])
        for n in nodes
    ]
    for conf in conflicts:
        if conf.resolved:
            continue
        hay = f"{conf.factor_or_edge} {conf.summary}".lower()
        for nid, name, aliases, merged in node_tokens:
            if (
                (name and (name in hay or conf.factor_or_edge.lower() in name))
                or nid in hay
                or any(a and a in hay for a in aliases)
                or any(m and m in hay for m in merged)
            ):
                matched.append(conf)
                break
    return matched


def _infer_trigger_mode(
    mean_u: float,
    mean_conflict: float,
    has_anomaly: bool,
    has_open_conflicts: bool,
) -> TriggerMode:
    if has_anomaly:
        return TriggerMode.PARADIGM_ANOMALY_RECOVERY
    if mean_conflict >= 0.30 or has_open_conflicts:
        return TriggerMode.HIGH_CONFLICT_MODERATOR_SPLIT
    if mean_u >= 0.50:
        return TriggerMode.HIGH_UNCERTAINTY_BLIND_SPOT
    return TriggerMode.GENERAL_REFINEMENT


class SubgraphTensionScorer:
    """Deterministic cognitive tension ranker over T1/T2 (Symbol side of M1)."""

    def __init__(
        self,
        eta_u: float = 0.45,
        eta_c: float = 0.35,
        eta_a: float = 0.20,
        gamma_sat: float = 0.35,
    ) -> None:
        self.eta_u = eta_u
        self.eta_c = eta_c
        self.eta_a = eta_a
        self.gamma_sat = gamma_sat

    def _score_candidate(
        self,
        subgraph_id: str,
        is_reachable: bool,
        edges: List[CausalEdgeRecord],
        matched_conflicts: List[OpenConflict],
        has_anomaly: bool,
        tracker: StagnationTracker,
        default_u: float = 0.50,
    ) -> TensionBreakdown:
        mean_u = sum(e.opinion_u for e in edges) / len(edges) if edges else default_u
        edge_conflict = sum(e.conflict_score for e in edges) / len(edges) if edges else 0.0
        lit_conflict = max(
            (min(1.0, 2.0 * float(c.spread)) for c in matched_conflicts if c.spread is not None),
            default=0.0,
        )
        mean_conflict = max(edge_conflict, lit_conflict)

        prog = tracker.get_progress(subgraph_id)
        priority = compute_subgraph_priority(
            is_reachable=is_reachable,
            mean_u=mean_u,
            mean_conflict=mean_conflict,
            has_anomaly=has_anomaly,
            n_stagnant=prog.n_stagnant,
            eta_u=self.eta_u,
            eta_c=self.eta_c,
            eta_a=self.eta_a,
            gamma_sat=self.gamma_sat,
        )
        return TensionBreakdown(
            is_reachable=is_reachable,
            mean_u=round(mean_u, 4),
            mean_conflict=round(mean_conflict, 4),
            has_anomaly=has_anomaly,
            n_stagnant=prog.n_stagnant,
            priority_score=round(priority, 6),
        )

    def rank_candidates(
        self,
        ctx: CallerContext,
        kb: KnowledgeBase,
        tracker: StagnationTracker,
        entry_reason: M1EntryReason = M1EntryReason.NORMAL_ADVANCE,
    ) -> List[CandidateSubgraph]:
        """Extract and rank all candidate local subgraphs / parameter clusters deterministically."""
        t1 = kb.t1.replay(ctx)
        active_nodes: Dict[str, VariableNode] = {n.node_id: n for n in t1.active_nodes()}
        active_edges: List[CausalEdgeRecord] = t1.active_edges()
        open_conflicts = [c for c in kb.t2.list_open_conflicts(ctx) if not c.resolved]
        open_anomalies = [a for a in kb.t2.list_anomalies(ctx) if not a.resolved]

        outcome_ids, reachable_ids = _compute_reachable_nodes(t1)
        moderators = [
            n for n in active_nodes.values() if n.role == VariableRole.LATENT_MODERATOR
        ]
        moderator_ids = [m.node_id for m in moderators]
        has_global_anomaly = bool(open_anomalies) or entry_reason == M1EntryReason.ANOMALY_REENTRY

        candidates: List[CandidateSubgraph] = []
        seen_ids: Set[str] = set()

        # 1. Track B: Active Parameter Clusters (e.g., EV charging proportion attribution)
        for cluster in t1.active_clusters():
            sg_id = f"sg_cluster_{cluster.cluster_id}"
            seen_ids.add(sg_id)
            node_ids = sorted(
                {
                    nid
                    for nid in [*cluster.factor_node_ids, cluster.target_node_id, *moderator_ids]
                    if nid in active_nodes
                }
            )
            node_set = set(node_ids)
            rel_edges = [
                e for e in active_edges if e.source_id in node_set and e.target_id in node_set
            ]
            rel_nodes = [active_nodes[nid] for nid in node_ids]
            matched_confs = _match_conflicts_for_nodes(rel_nodes, open_conflicts)
            is_reach = cluster.target_node_id in outcome_ids or any(
                nid in reachable_ids for nid in node_ids
            )
            tension = self._score_candidate(
                subgraph_id=sg_id,
                is_reachable=is_reach,
                edges=rel_edges,
                matched_conflicts=matched_confs,
                has_anomaly=has_global_anomaly,
                tracker=tracker,
            )
            mod_clues = sorted(
                {
                    *[m.name for m in moderators],
                    *(mod for c in matched_confs for mod in c.suspected_moderators),
                }
            )
            candidates.append(
                CandidateSubgraph(
                    subgraph_id=sg_id,
                    title=f"参数归因簇：{cluster.name}",
                    kind="PARAMETER_CLUSTER",
                    node_ids=node_ids,
                    edge_ids=[e.edge_id for e in rel_edges],
                    target_cluster_id=cluster.cluster_id,
                    related_conflict_ids=[c.conflict_id for c in matched_confs],
                    related_anomaly_ids=[a.anomaly_id for a in open_anomalies],
                    suspected_moderators=mod_clues,
                    trigger_mode=_infer_trigger_mode(
                        tension.mean_u, tension.mean_conflict, tension.has_anomaly, bool(matched_confs)
                    ),
                    tension=tension,
                )
            )

        # 2. Dedicated Anomaly Subgraph when unresolved T2 AnomalyResiduals exist
        if open_anomalies:
            sg_id = f"sg_anomaly_{open_anomalies[-1].anomaly_id}"
            seen_ids.add(sg_id)
            reach_nodes = sorted(reachable_ids) if reachable_ids else sorted(active_nodes.keys())
            reach_set = set(reach_nodes)
            rel_edges = [
                e for e in active_edges if e.source_id in reach_set and e.target_id in reach_set
            ]
            tension = self._score_candidate(
                subgraph_id=sg_id,
                is_reachable=bool(outcome_ids),
                edges=rel_edges,
                matched_conflicts=open_conflicts,
                has_anomaly=True,
                tracker=tracker,
            )
            candidates.append(
                CandidateSubgraph(
                    subgraph_id=sg_id,
                    title=f"范式异常排查子图：{open_anomalies[-1].description[:36]}",
                    kind="ANOMALY_SUBGRAPH",
                    node_ids=reach_nodes,
                    edge_ids=[e.edge_id for e in rel_edges],
                    related_conflict_ids=[c.conflict_id for c in open_conflicts],
                    related_anomaly_ids=[a.anomaly_id for a in open_anomalies],
                    suspected_moderators=[m.name for m in moderators],
                    trigger_mode=TriggerMode.PARADIGM_ANOMALY_RECOVERY,
                    tension=tension,
                )
            )

        # 2b. Multi-Variable Mechanism Cluster for causal/simulation studies without a proportion cluster
        if not t1.active_clusters():
            for oid in sorted(outcome_ids):
                incoming = [
                    e for e in active_edges
                    if e.target_id == oid and e.source_id in active_nodes and e.source_id != oid
                ]
                if len(incoming) >= 3:
                    incoming_sorted = sorted(
                        incoming,
                        key=lambda e: (e.opinion_u, e.conflict_score, e.edge_id),
                        reverse=True,
                    )[:4]
                    sg_id = f"sg_mech_cluster_{oid}"
                    if sg_id in seen_ids:
                        continue
                    seen_ids.add(sg_id)
                    node_ids = sorted(
                        {oid, *(e.source_id for e in incoming_sorted), *moderator_ids[:2]}
                        & set(active_nodes.keys())
                    )
                    rel_nodes = [active_nodes[nid] for nid in node_ids]
                    matched_confs = _match_conflicts_for_nodes(rel_nodes, open_conflicts)
                    tension = self._score_candidate(
                        subgraph_id=sg_id,
                        is_reachable=True,
                        edges=incoming_sorted,
                        matched_conflicts=matched_confs,
                        has_anomaly=has_global_anomaly and not open_anomalies,
                        tracker=tracker,
                    )
                    mod_clues = sorted(
                        {
                            *[m.name for m in moderators],
                            *(mod for c in matched_confs for mod in c.suspected_moderators),
                        }
                    )
                    candidates.append(
                        CandidateSubgraph(
                            subgraph_id=sg_id,
                            title=f"核心机制子图：{active_nodes[oid].name}（{len(incoming_sorted)} 项关键因子联合分析）",
                            kind="MECHANISM_CLUSTER",
                            node_ids=node_ids,
                            edge_ids=[e.edge_id for e in incoming_sorted],
                            related_conflict_ids=[c.conflict_id for c in matched_confs],
                            related_anomaly_ids=[a.anomaly_id for a in open_anomalies],
                            suspected_moderators=mod_clues,
                            trigger_mode=_infer_trigger_mode(
                                tension.mean_u, tension.mean_conflict, tension.has_anomaly, bool(matched_confs)
                            ),
                            tension=tension,
                        )
                    )

        # 3. Track A: Local 1-hop Causal / Conflict-Moderator Subgraphs per active edge
        for edge in active_edges:
            if edge.source_id not in active_nodes or edge.target_id not in active_nodes:
                continue
            sg_id = f"sg_edge_{edge.edge_id}"
            if sg_id in seen_ids:
                continue
            seen_ids.add(sg_id)

            src_node = active_nodes[edge.source_id]
            dst_node = active_nodes[edge.target_id]
            matched_confs = _match_conflicts_for_nodes([src_node, dst_node], open_conflicts)
            node_ids = sorted(
                {edge.source_id, edge.target_id, *(moderator_ids if matched_confs else [])}
            )
            is_reach = edge.source_id in reachable_ids or edge.target_id in reachable_ids
            # Only tag anomaly on individual edges if there's no dedicated cluster/anomaly subgraph
            edge_anom = has_global_anomaly and not open_anomalies and not t1.active_clusters()
            tension = self._score_candidate(
                subgraph_id=sg_id,
                is_reachable=is_reach,
                edges=[edge],
                matched_conflicts=matched_confs,
                has_anomaly=edge_anom,
                tracker=tracker,
            )
            mod_clues = sorted(
                {mod for c in matched_confs for mod in c.suspected_moderators}
                | ({m.name for m in moderators} if matched_confs else set())
            )
            kind = "CONFLICT_MODERATOR" if matched_confs else "CAUSAL_LOCAL"
            candidates.append(
                CandidateSubgraph(
                    subgraph_id=sg_id,
                    title=f"局部关系子图：{src_node.name} {edge.pag_endpoint.value} {dst_node.name}",
                    kind=kind,
                    node_ids=node_ids,
                    edge_ids=[edge.edge_id],
                    related_conflict_ids=[c.conflict_id for c in matched_confs],
                    suspected_moderators=mod_clues,
                    trigger_mode=_infer_trigger_mode(
                        tension.mean_u, tension.mean_conflict, tension.has_anomaly, bool(matched_confs)
                    ),
                    tension=tension,
                )
            )

        # 4. Unreachable / isolated nodes (explicitly scored Priority = 0.0 per I_reach=0)
        for nid, node in sorted(active_nodes.items()):
            if nid in reachable_ids or node.role == VariableRole.OUTCOME:
                continue
            sg_id = f"sg_isolated_{nid}"
            if sg_id in seen_ids:
                continue
            tension = self._score_candidate(
                subgraph_id=sg_id,
                is_reachable=False,
                edges=[],
                matched_conflicts=[],
                has_anomaly=False,
                tracker=tracker,
                default_u=0.80,
            )
            candidates.append(
                CandidateSubgraph(
                    subgraph_id=sg_id,
                    title=f"不可达孤立节点：{node.name}",
                    kind="CAUSAL_LOCAL",
                    node_ids=[nid],
                    edge_ids=[],
                    trigger_mode=TriggerMode.HIGH_UNCERTAINTY_BLIND_SPOT,
                    tension=tension,
                )
            )

        # Deterministic sort: highest Priority(g) first, then anomaly, conflict, uncertainty, id
        candidates.sort(
            key=lambda c: (
                c.tension.priority_score,
                1 if c.tension.has_anomaly else 0,
                1 if c.kind in ("ANOMALY_SUBGRAPH", "PARAMETER_CLUSTER", "MECHANISM_CLUSTER") else 0,
                c.tension.mean_conflict,
                c.tension.mean_u,
                c.subgraph_id,
            ),
            reverse=True,
        )
        return candidates
