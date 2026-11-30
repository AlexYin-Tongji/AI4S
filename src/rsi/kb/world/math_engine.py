"""L2 Dual-Layer Mathematical Causal Engine (Frozen Deterministic Logic & Quantitative SCM/Discovery).

Layer A — Graphical Causal Logic:
  - Directed cycle & topological tier auditing
  - Meek / FCI orientation propagation rules (R1 collider avoidance, R2 acyclicity, R3 diamond)
  - Exact d-separation (Bayes-Ball) & Pearl Backdoor / Frontdoor Identification + Collider Trap Warnings
  - Graph-level Causal BOED (Expected Information Gain over uncertain PAG/MEC structure)

Layer B — Quantitative Bayesian & Hybrid Statistical Engine:
  - Continuous Bayesian random-effects meta-analysis (DerSimonian-Laird tau^2 + rMAP robust discounting)
  - Hybrid PC (Fisher-Z conditional independence) constrained by LLM background knowledge
  - Safe AST Structural Equation Model (SCM) do(X=x) interventional & mediation simulator
"""

from __future__ import annotations

import ast
import itertools
import math
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

import networkx as nx
import numpy as np
from scipy.stats import norm

from rsi.kb.world.models import (
    CausalIdentificationResult,
    DataDiscoveryReport,
    EffectSizeSummary,
    InterventionInfoGain,
    MeekPropagationReport,
    MeekPropagationStep,
    Observability,
    SCMInterventionResult,
    StructuralEquationSpec,
    VariableCategory,
    WorldCausalEdge,
    WorldGraphState,
    WorldVariable,
)
from rsi.types import PAGEndpoint, RelationKind

# ============================================================
# Layer A: PAG Graphical Logic, Meek Rules, Pearl ID & Causal BOED
# ============================================================
def _build_directed_and_bidirected(
    state: WorldGraphState,
) -> Tuple[nx.DiGraph, Set[Tuple[str, str]], Set[Tuple[str, str]]]:
    """Return (directed_graph, bidirected_pairs, undirected_pairs) from active WorldGraphState."""
    dg = nx.DiGraph()
    for v in state.active_variables():
        dg.add_node(v.node_id, category=v.category.value, observable=v.observability == Observability.OBSERVABLE)

    bidirected: Set[Tuple[str, str]] = set()
    undirected: Set[Tuple[str, str]] = set()
    for e in state.active_edges():
        if e.source_id not in dg or e.target_id not in dg:
            continue
        if e.pag_endpoint in (PAGEndpoint.NONE, PAGEndpoint.REFUTED):
            continue
        if e.pag_endpoint == PAGEndpoint.DIRECTED_UV:
            dg.add_edge(e.source_id, e.target_id, edge_id=e.edge_id)
        elif e.pag_endpoint == PAGEndpoint.DIRECTED_VU:
            dg.add_edge(e.target_id, e.source_id, edge_id=e.edge_id)
        elif e.pag_endpoint == PAGEndpoint.PARTIAL_UV:
            # Treat partial causal skeleton as tentative directed edge for path analysis,
            # while marking potential latent confounding separately if needed.
            dg.add_edge(e.source_id, e.target_id, edge_id=e.edge_id, partial=True)
        elif e.pag_endpoint == PAGEndpoint.PARTIAL_VU:
            dg.add_edge(e.target_id, e.source_id, edge_id=e.edge_id, partial=True)
        elif e.pag_endpoint == PAGEndpoint.BIDIRECTED:
            pair = (min(e.source_id, e.target_id), max(e.source_id, e.target_id))
            bidirected.add(pair)
        elif e.pag_endpoint == PAGEndpoint.CIRCLE:
            pair = (min(e.source_id, e.target_id), max(e.source_id, e.target_id))
            undirected.add(pair)
    return dg, bidirected, undirected


def propagate_meek_rules(
    state: WorldGraphState,
    enforce_tier_order: bool = True,
) -> Tuple[WorldGraphState, MeekPropagationReport]:
    """Deterministically apply Meek orientation rules (R1-R3) + optional causal-tier checks to uncertain edges.

    Operates on copies of edges; confirmed directed edges ('->') propagate constraints to
    undirected ('o-o') edges to avoid introducing spurious v-structures or cycles.
    """
    edges = {eid: e.model_copy(deep=True) for eid, e in state.edges.items()}
    vars_map = state.variables
    steps: List[MeekPropagationStep] = []
    tier_violations: List[str] = []

    def _active_list() -> List[WorldCausalEdge]:
        return [
            e
            for e in edges.values()
            if e.active and e.pag_endpoint not in (PAGEndpoint.NONE, PAGEndpoint.REFUTED)
        ]

    # Build adjacency helpers
    def _graph_views():
        directed: Dict[str, Set[str]] = {nid: set() for nid in vars_map}
        adjacent: Dict[str, Set[str]] = {nid: set() for nid in vars_map}
        undirected_edges: List[WorldCausalEdge] = []
        for e in _active_list():
            u, v = e.source_id, e.target_id
            if u not in adjacent or v not in adjacent:
                continue
            adjacent[u].add(v)
            adjacent[v].add(u)
            if e.pag_endpoint == PAGEndpoint.DIRECTED_UV:
                directed[u].add(v)
            elif e.pag_endpoint == PAGEndpoint.DIRECTED_VU:
                directed[v].add(u)
            elif e.pag_endpoint == PAGEndpoint.CIRCLE:
                undirected_edges.append(e)
        return directed, adjacent, undirected_edges

    def _orient_undirected(e: WorldCausalEdge, u: str, v: str, rule: str, reason: str) -> None:
        old_ep = e.pag_endpoint
        new_ep = PAGEndpoint.DIRECTED_UV if (e.source_id == u and e.target_id == v) else PAGEndpoint.DIRECTED_VU
        edges[e.edge_id] = e.model_copy(update={"pag_endpoint": new_ep})
        steps.append(
            MeekPropagationStep(
                rule=rule,  # type: ignore[arg-type]
                edge_id=e.edge_id,
                old_endpoint=old_ep,
                new_endpoint=new_ep,
                reason=reason,
            )
        )

    # Check coarse topological tier consistency first
    if enforce_tier_order:
        for e in _active_list():
            if e.relation_kind != RelationKind.CAUSAL_EFFECT:
                continue
            u_var = vars_map.get(e.source_id)
            v_var = vars_map.get(e.target_id)
            if not u_var or not v_var:
                continue
            tu, tv = u_var.category.causal_tier, v_var.category.causal_tier
            if e.pag_endpoint == PAGEndpoint.DIRECTED_UV and tu > tv:
                tier_violations.append(
                    f"{e.edge_id}: {u_var.name} ({u_var.category.value}) -> {v_var.name} ({v_var.category.value}) violates causal tier order"
                )
            elif e.pag_endpoint == PAGEndpoint.CIRCLE and tu != tv:
                if tu < tv:
                    _orient_undirected(
                        e, e.source_id, e.target_id, "TIER_CONSTRAINT",
                        f"Topological tier {u_var.category.value} < {v_var.category.value}",
                    )
                else:
                    _orient_undirected(
                        e, e.target_id, e.source_id, "TIER_CONSTRAINT",
                        f"Topological tier {v_var.category.value} < {u_var.category.value}",
                    )

    # Iterative fixed-point Meek R1, R2, R3 propagation
    for _ in range(32):
        changed = False
        directed, adjacent, undirected_edges = _graph_views()
        dg = nx.DiGraph()
        for u, nbrs in directed.items():
            for v in nbrs:
                dg.add_edge(u, v)

        for e in undirected_edges:
            u, v = e.source_id, e.target_id
            # R1: Orient u - v as u -> v if there exists a -> u and a is NOT adjacent to v (no new unshielded collider)
            u_parents = [a for a, ch in directed.items() if u in ch]
            v_parents = [a for a, ch in directed.items() if v in ch]
            r1_u_to_v = [a for a in u_parents if a != v and a not in adjacent.get(v, set())]
            r1_v_to_u = [a for a in v_parents if a != u and a not in adjacent.get(u, set())]
            if r1_u_to_v and not r1_v_to_u:
                _orient_undirected(
                    e, u, v, "R1_COLLIDER_AVOIDANCE",
                    f"Avoid unshielded collider {r1_u_to_v[0]} -> {u} <- {v}",
                )
                changed = True
                continue
            if r1_v_to_u and not r1_u_to_v:
                _orient_undirected(
                    e, v, u, "R1_COLLIDER_AVOIDANCE",
                    f"Avoid unshielded collider {r1_v_to_u[0]} -> {v} <- {u}",
                )
                changed = True
                continue

            # R2: Orient u - v as u -> v if there is a directed path u -> ... -> v (acyclicity)
            has_uv_path = u in dg and v in dg and nx.has_path(dg, u, v)
            has_vu_path = u in dg and v in dg and nx.has_path(dg, v, u)
            if has_uv_path and not has_vu_path:
                _orient_undirected(e, u, v, "R2_ACYCLICITY", f"Directed path {u} ~> {v} forbids {v} -> {u}")
                changed = True
                continue
            if has_vu_path and not has_uv_path:
                _orient_undirected(e, v, u, "R2_ACYCLICITY", f"Directed path {v} ~> {u} forbids {u} -> {v}")
                changed = True
                continue

            # R3: Diamond rule — orient u - v as u -> v if exist non-adjacent c, d with u - c -> v and u - d -> v
            common_into_v = [
                w for w in adjacent.get(u, set())
                if w != v and v in directed.get(w, set()) and w not in directed.get(u, set()) and u not in directed.get(w, set())
            ]
            r3_done = False
            for c, d in itertools.combinations(common_into_v, 2):
                if d not in adjacent.get(c, set()):
                    _orient_undirected(
                        e, u, v, "R3_DIAMOND",
                        f"Diamond {u} - {{{c}, {d}}} -> {v} with non-adjacent {c}, {d}",
                    )
                    changed = True
                    r3_done = True
                    break
            if r3_done:
                continue

        if not changed:
            break

    # Detect any remaining directed cycles
    final_dg = nx.DiGraph()
    for e in edges.values():
        if not e.active:
            continue
        if e.pag_endpoint == PAGEndpoint.DIRECTED_UV:
            final_dg.add_edge(e.source_id, e.target_id)
        elif e.pag_endpoint == PAGEndpoint.DIRECTED_VU:
            final_dg.add_edge(e.target_id, e.source_id)
    cycles = list(nx.simple_cycles(final_dg))

    new_state = state.model_copy(update={"edges": edges})
    return new_state, MeekPropagationReport(
        oriented_steps=steps,
        cycles_detected=cycles,
        tier_violations=tier_violations,
    )


def is_d_separated(dg: nx.DiGraph, x: str, y: str, z: Set[str]) -> bool:
    """Exact d-separation test on a DAG using the Bayes-Ball reachability algorithm."""
    if x not in dg or y not in dg:
        return True
    if x == y:
        return False

    # Precompute ancestors of conditioning set Z
    ancestors_of_z: Set[str] = set(z)
    for node in list(z):
        if node in dg:
            ancestors_of_z |= nx.ancestors(dg, node)

    # Queue holds (node, direction_arrived): "up" (arrived from child) or "down" (arrived from parent)
    visited: Set[Tuple[str, str]] = set()
    queue: List[Tuple[str, str]] = [(x, "up"), (x, "down")]
    while queue:
        curr, direction = queue.pop()
        if (curr, direction) in visited:
            continue
        visited.add((curr, direction))
        if curr == y:
            return False

        in_z = curr in z
        if direction == "up" and not in_z:
            # Can travel up to parents and down to children
            for p in dg.predecessors(curr):
                queue.append((p, "up"))
            for ch in dg.successors(curr):
                queue.append((ch, "down"))
        elif direction == "down":
            if not in_z:
                # Non-collider chain: continue down to children
                for ch in dg.successors(curr):
                    queue.append((ch, "down"))
            if curr in ancestors_of_z:
                # Collider activated because curr or its descendant is in Z: travel up to parents
                for p in dg.predecessors(curr):
                    queue.append((p, "up"))
    return True


def identify_causal_effect(
    state: WorldGraphState,
    treatment_id: str,
    outcome_id: str,
) -> CausalIdentificationResult:
    """Pearl graphical identification for P(outcome | do(treatment)): Backdoor, Collider Warnings & Frontdoor."""
    dg, bidirected, _ = _build_directed_and_bidirected(state)
    if treatment_id not in dg or outcome_id not in dg:
        return CausalIdentificationResult(
            treatment_id=treatment_id,
            outcome_id=outcome_id,
            identifiable=False,
            method="unidentifiable",
            explanation="Treatment or outcome node is missing from active WorldGraphState.",
        )

    # Check direct unobserved confounding (bidirected edge X <-> Y)
    pair_xy = (min(treatment_id, outcome_id), max(treatment_id, outcome_id))
    unobs_paths: List[List[str]] = []
    if pair_xy in bidirected:
        unobs_paths.append([treatment_id, "<->", outcome_id])

    # Expand bidirected edges into explicit latent nodes for exact d-separation
    aug_dg = dg.copy()
    latent_nodes: Set[str] = set()
    for idx, (u, v) in enumerate(sorted(bidirected)):
        ln = f"__latent_conf_{idx}"
        latent_nodes.add(ln)
        aug_dg.add_node(ln, observable=False)
        aug_dg.add_edge(ln, u)
        aug_dg.add_edge(ln, v)
    for v in state.active_variables():
        if v.observability == Observability.LATENT or v.category == VariableCategory.CONFOUNDER_LATENT:
            latent_nodes.add(v.node_id)

    # Identify descendants of treatment (forbidden to adjust on!) and mediators on causal paths
    descendants_x = nx.descendants(dg, treatment_id) if treatment_id in dg else set()
    mediators: Set[str] = set()
    for path in nx.all_simple_paths(dg, treatment_id, outcome_id, cutoff=6):
        for mid in path[1:-1]:
            mediators.add(mid)

    # Identify colliders on undirected paths between X and Y (warnings against selection bias!)
    forbidden_colliders: Set[str] = set()
    ug = aug_dg.to_undirected()
    for path in nx.all_simple_paths(ug, treatment_id, outcome_id, cutoff=6):
        for i in range(1, len(path) - 1):
            prev_n, curr_n, next_n = path[i - 1], path[i], path[i + 1]
            if aug_dg.has_edge(prev_n, curr_n) and aug_dg.has_edge(next_n, curr_n):
                if curr_n not in latent_nodes:
                    forbidden_colliders.add(curr_n)

    # Build backdoor graph G_{\underline{X}} (remove all outgoing edges from treatment X)
    bd_graph = aug_dg.copy()
    bd_graph.remove_edges_from(list(bd_graph.out_edges(treatment_id)))

    # Candidate observable non-descendant adjustment variables
    candidates = sorted(
        n
        for n in dg.nodes()
        if n not in {treatment_id, outcome_id}
        and n not in descendants_x
        and n not in latent_nodes
    )

    # Check empty set first (no confounding!)
    if is_d_separated(bd_graph, treatment_id, outcome_id, set()):
        return CausalIdentificationResult(
            treatment_id=treatment_id,
            outcome_id=outcome_id,
            identifiable=True,
            method="no_confounding",
            minimal_adjustment_set=[],
            all_adjustment_sets=[[]],
            forbidden_colliders=sorted(forbidden_colliders | (descendants_x - {outcome_id})),
            mediators=sorted(mediators),
            unobserved_confounder_paths=unobs_paths,
            explanation="No open backdoor paths exist between treatment and outcome; direct interventional/observational estimate is unconfounded.",
        )

    # Enumerate valid backdoor adjustment sets (up to size 4 for speed, preferring minimal sets)
    valid_sets: List[List[str]] = []
    max_size = min(4, len(candidates))
    for k in range(1, max_size + 1):
        for combo in itertools.combinations(candidates, k):
            z_set = set(combo)
            if is_d_separated(bd_graph, treatment_id, outcome_id, z_set):
                valid_sets.append(list(combo))
        if valid_sets and len(valid_sets) >= 8:
            break

    if valid_sets:
        valid_sets.sort(key=lambda s: (len(s), s))
        return CausalIdentificationResult(
            treatment_id=treatment_id,
            outcome_id=outcome_id,
            identifiable=True,
            method="backdoor",
            minimal_adjustment_set=valid_sets[0],
            all_adjustment_sets=valid_sets[:8],
            forbidden_colliders=sorted(forbidden_colliders | (descendants_x - {outcome_id})),
            mediators=sorted(mediators),
            unobserved_confounder_paths=unobs_paths,
            explanation=(
                f"Identifiable via Pearl Backdoor Criterion by controlling for {valid_sets[0]}. "
                f"Do NOT condition on mediators/descendants/colliders: {sorted(forbidden_colliders | mediators)}."
            ),
        )

    # Check Pearl Frontdoor Criterion via observable mediators M
    obs_mediators = sorted(m for m in mediators if m not in latent_nodes)
    if obs_mediators:
        # 1. All directed paths X -> Y intercepted by M
        g_no_m = dg.copy()
        g_no_m.remove_nodes_from(obs_mediators)
        intercepts_all = not nx.has_path(g_no_m, treatment_id, outcome_id)
        # 2. No unblocked backdoor path from X to M
        no_bd_xm = all(is_d_separated(bd_graph, treatment_id, m, set()) for m in obs_mediators)
        # 3. X blocks all backdoor paths from M to Y
        bd_my_ok = True
        for m in obs_mediators:
            bd_m = aug_dg.copy()
            bd_m.remove_edges_from(list(bd_m.out_edges(m)))
            if not is_d_separated(bd_m, m, outcome_id, {treatment_id}):
                bd_my_ok = False
                break
        if intercepts_all and no_bd_xm and bd_my_ok:
            return CausalIdentificationResult(
                treatment_id=treatment_id,
                outcome_id=outcome_id,
                identifiable=True,
                method="frontdoor",
                minimal_adjustment_set=obs_mediators,
                all_adjustment_sets=[obs_mediators],
                forbidden_colliders=sorted(forbidden_colliders),
                mediators=obs_mediators,
                unobserved_confounder_paths=unobs_paths,
                explanation=f"Backdoor blocked by unobserved confounding, but identifiable via Pearl Frontdoor Criterion through mediators {obs_mediators}.",
            )

    return CausalIdentificationResult(
        treatment_id=treatment_id,
        outcome_id=outcome_id,
        identifiable=False,
        method="unidentifiable",
        forbidden_colliders=sorted(forbidden_colliders),
        mediators=sorted(mediators),
        unobserved_confounder_paths=unobs_paths or [["Unobserved common cause blocks backdoor adjustment"]],
        explanation="Not identifiable from observational data alone due to unblocked confounding; controlled intervention do(X) or instrumental variable is required.",
    )


def rank_interventions_by_eig(state: WorldGraphState, top_k: int = 5) -> List[InterventionInfoGain]:
    """Graph-level Causal BOED: rank interventions do(X) by expected uncertainty & MEC disambiguation."""
    active_edges = state.active_edges()
    scores: List[InterventionInfoGain] = []

    for var in state.active_variables():
        if var.category not in (VariableCategory.INTERVENTION_DESIGN, VariableCategory.MECHANISM_STATE):
            continue
        if var.observability == Observability.LATENT:
            continue
        incident = [e for e in active_edges if e.source_id == var.node_id or e.target_id == var.node_id]
        if not incident:
            continue
        uncertain_cnt = sum(1 for e in incident if e.opinion_u >= 0.35)
        conflict_cnt = sum(1 for e in incident if e.conflict_score >= 0.25 or e.recommend_regime_split)
        mec_cnt = sum(
            1
            for e in incident
            if e.pag_endpoint in (PAGEndpoint.CIRCLE, PAGEndpoint.PARTIAL_UV, PAGEndpoint.PARTIAL_VU)
        )
        # Information gain proxy combining Shannon-like epistemic uncertainty, conflict tension, and MEC orientation bits
        eig = sum(0.45 * e.opinion_u + 0.35 * e.conflict_score + (0.25 if e.pag_endpoint in (PAGEndpoint.CIRCLE, PAGEndpoint.PARTIAL_UV, PAGEndpoint.PARTIAL_VU) else 0.0) for e in incident)
        if var.category == VariableCategory.INTERVENTION_DESIGN:
            eig *= 1.15  # Directly manipulable variables carry lower experimental friction
        scores.append(
            InterventionInfoGain(
                node_id=var.node_id,
                node_name=var.name,
                eig_score=round(float(eig), 4),
                uncertain_incident_edges=uncertain_cnt,
                conflicted_incident_edges=conflict_cnt,
                resolvable_mec_edges=mec_cnt,
                rationale=(
                    f"Intervening on '{var.name}' targets {uncertain_cnt} uncertain edges, "
                    f"{conflict_cnt} conflicted/regime-split edges, and {mec_cnt} unoriented PAG endpoints."
                ),
            )
        )
    scores.sort(key=lambda item: item.eig_score, reverse=True)
    return scores[: max(1, top_k)]


# ============================================================
# Layer B: Continuous Bayesian Meta-Analysis, Hybrid PC & SCM Simulator
# ============================================================
def bayesian_continuous_meta_update(
    prior_mean: float,
    prior_sd: float,
    observations: Sequence[Tuple[float, float]],
    w_vague: float = 0.30,
    vague_sd: float = 5.0,
    unit: str = "standardized",
) -> EffectSizeSummary:
    """Continuous DerSimonian-Laird random-effects meta-analysis + rMAP robust literature discounting.

    Each observation is (effect_estimate, standard_error). Computes heterogeneity variance tau^2
    and automatically discounts a biased literature prior when empirical observations conflict.
    """
    if prior_sd <= 0 or vague_sd <= 0:
        raise ValueError("prior_sd and vague_sd must be > 0")
    if not (0.0 < w_vague < 1.0):
        raise ValueError("w_vague must be in (0, 1)")

    valid_obs = [(float(y), max(1e-6, float(se))) for y, se in observations]
    if not valid_obs:
        return EffectSizeSummary(
            mean=round(prior_mean, 6),
            sd=round(prior_sd, 6),
            tau_sq=0.0,
            ci_low=round(prior_mean - 1.96 * prior_sd, 6),
            ci_high=round(prior_mean + 1.96 * prior_sd, 6),
            n_studies=0,
            unit=unit,
            w_lit_post=round(1.0 - w_vague, 6),
            bf_conflict=1.0,
        )

    ys = np.array([o[0] for o in valid_obs], dtype=float)
    vars_i = np.array([o[1] ** 2 for o in valid_obs], dtype=float)
    weights = 1.0 / vars_i
    sum_w = float(np.sum(weights))
    y_fe = float(np.sum(weights * ys) / sum_w)

    # DerSimonian-Laird between-study heterogeneity variance tau^2
    if len(valid_obs) >= 2:
        q_stat = float(np.sum(weights * ((ys - y_fe) ** 2)))
        c_denom = sum_w - float(np.sum(weights ** 2)) / sum_w
        tau_sq = max(0.0, (q_stat - (len(valid_obs) - 1)) / max(c_denom, 1e-9))
    else:
        tau_sq = 0.0

    re_weights = 1.0 / (vars_i + tau_sq)
    y_bar = float(np.sum(re_weights * ys) / np.sum(re_weights))
    se_bar_sq = 1.0 / float(np.sum(re_weights))

    # Two-component rMAP Normal-Normal conjugate mixture (Literature prior vs Vague prior)
    def _normal_conj(mu0: float, var0: float) -> Tuple[float, float, float]:
        log_ml = float(norm.logpdf(y_bar, loc=mu0, scale=math.sqrt(var0 + se_bar_sq)))
        post_prec = (1.0 / var0) + (1.0 / se_bar_sq)
        post_var = 1.0 / post_prec
        post_mu = post_var * ((mu0 / var0) + (y_bar / se_bar_sq))
        return log_ml, post_mu, post_var

    log_ml_lit, mu1, var1 = _normal_conj(prior_mean, prior_sd ** 2)
    log_ml_v, mu2, var2 = _normal_conj(0.0, vague_sd ** 2)

    log_bf = float(np.clip(log_ml_v - log_ml_lit, -50.0, 50.0))
    bf_conflict = math.exp(log_bf)
    # Posterior weight on informative literature prior
    log_num = math.log(1.0 - w_vague) + log_ml_lit
    log_v = math.log(w_vague) + log_ml_v
    m = max(log_num, log_v)
    w_lit_post = math.exp(log_num - (m + math.log(math.exp(log_num - m) + math.exp(log_v - m))))

    mu_mix = w_lit_post * mu1 + (1.0 - w_lit_post) * mu2
    var_mix = (
        w_lit_post * (var1 + (mu1 - mu_mix) ** 2)
        + (1.0 - w_lit_post) * (var2 + (mu2 - mu_mix) ** 2)
    )
    sd_mix = math.sqrt(max(1e-12, var_mix))
    return EffectSizeSummary(
        mean=round(mu_mix, 6),
        sd=round(sd_mix, 6),
        tau_sq=round(tau_sq, 6),
        ci_low=round(mu_mix - 1.96 * sd_mix, 6),
        ci_high=round(mu_mix + 1.96 * sd_mix, 6),
        n_studies=len(valid_obs),
        unit=unit,
        w_lit_post=round(w_lit_post, 6),
        bf_conflict=round(bf_conflict, 6),
    )


def _fisher_z_pvalue(corr_mat: np.ndarray, i: int, j: int, cond_set: Sequence[int], n: int) -> float:
    """Partial correlation Fisher-Z conditional independence test p-value."""
    if not cond_set:
        r = float(corr_mat[i, j])
    else:
        idx = [i, j, *cond_set]
        sub = corr_mat[np.ix_(idx, idx)]
        try:
            prec = np.linalg.pinv(sub)
            denom = math.sqrt(max(1e-12, float(prec[0, 0] * prec[1, 1])))
            r = -float(prec[0, 1]) / denom
        except np.linalg.LinAlgError:
            r = 0.0
    r = max(-0.999999, min(0.999999, r))
    dof = max(1, n - len(cond_set) - 3)
    z_stat = 0.5 * math.log((1.0 + r) / (1.0 - r)) * math.sqrt(dof)
    return float(2.0 * (1.0 - norm.cdf(abs(z_stat))))


def hybrid_pc_discover(
    data: np.ndarray,
    column_names: Sequence[str],
    alpha: float = 0.05,
    max_cond_size: int = 2,
    tier_map: Optional[Dict[str, int]] = None,
    forbidden_edges: Optional[Set[Tuple[str, str]]] = None,
    prior_edges: Optional[Set[Tuple[str, str]]] = None,
) -> DataDiscoveryReport:
    """Constraint-based PC (Fisher-Z) causal discovery constrained by LLM tier/forbidden priors."""
    mat = np.asarray(data, dtype=float)
    if mat.ndim != 2 or mat.shape[1] != len(column_names):
        raise ValueError("data must be 2D with columns matching column_names")
    n, p = mat.shape
    if n < 15 or p < 2:
        raise ValueError("Need at least 15 samples and 2 variables for statistical causal discovery")

    corr_mat = np.corrcoef(mat, rowvar=False)
    corr_mat = np.nan_to_num(corr_mat, nan=0.0)
    forbidden = forbidden_edges or set()
    tiers = tier_map or {}

    adj: Dict[int, Set[int]] = {i: set(range(p)) - {i} for i in range(p)}
    sepsets: Dict[Tuple[int, int], Set[int]] = {}

    # Remove pairs that are forbidden in both directions
    for i in range(p):
        for j in range(i + 1, p):
            ni, nj = column_names[i], column_names[j]
            if (ni, nj) in forbidden and (nj, ni) in forbidden:
                adj[i].discard(j)
                adj[j].discard(i)
                sepsets[(i, j)] = set()

    # PC skeleton discovery
    for cond_k in range(0, min(max_cond_size, p - 2) + 1):
        for i in range(p):
            for j in list(adj[i]):
                if i >= j or j not in adj[i]:
                    continue
                nbrs = sorted(adj[i] - {j})
                if len(nbrs) < cond_k:
                    continue
                removed = False
                for cond in itertools.combinations(nbrs, cond_k):
                    pval = _fisher_z_pvalue(corr_mat, i, j, cond, n)
                    if pval > alpha:
                        adj[i].discard(j)
                        adj[j].discard(i)
                        sepsets[(i, j)] = set(cond)
                        sepsets[(j, i)] = set(cond)
                        removed = True
                        break
                if removed:
                    continue

    # Orient unshielded v-structures (i - k - j with i,j non-adjacent and k not in sepset(i, j))
    directed: Set[Tuple[int, int]] = set()
    v_structs: List[Tuple[str, str, str]] = []
    for k in range(p):
        nbrs = sorted(adj[k])
        for i, j in itertools.combinations(nbrs, 2):
            if j in adj[i]:
                continue
            sep = sepsets.get((i, j), set())
            if k not in sep:
                ni, nj, nk = column_names[i], column_names[j], column_names[k]
                if (ni, nk) not in forbidden and (nj, nk) not in forbidden:
                    directed.add((i, k))
                    directed.add((j, k))
                    v_structs.append((ni, nk, nj))

    # Apply tier constraints to remaining undirected edges
    discovered_edges: List[Tuple[str, str, str]] = []
    for i in range(p):
        for j in range(i + 1, p):
            if j not in adj[i]:
                continue
            ni, nj = column_names[i], column_names[j]
            ij_dir = (i, j) in directed
            ji_dir = (j, i) in directed
            if ij_dir and not ji_dir:
                discovered_edges.append((ni, nj, PAGEndpoint.DIRECTED_UV.value))
            elif ji_dir and not ij_dir:
                discovered_edges.append((nj, ni, PAGEndpoint.DIRECTED_UV.value))
            elif ni in tiers and nj in tiers and tiers[ni] != tiers[nj]:
                if tiers[ni] < tiers[nj] and (ni, nj) not in forbidden:
                    discovered_edges.append((ni, nj, PAGEndpoint.DIRECTED_UV.value))
                elif tiers[nj] < tiers[ni] and (nj, ni) not in forbidden:
                    discovered_edges.append((nj, ni, PAGEndpoint.DIRECTED_UV.value))
                else:
                    discovered_edges.append((ni, nj, PAGEndpoint.CIRCLE.value))
            else:
                discovered_edges.append((ni, nj, PAGEndpoint.CIRCLE.value))

    pruned_prior: List[Tuple[str, str]] = []
    if prior_edges:
        col_idx = {name: idx for idx, name in enumerate(column_names)}
        for u, v in sorted(prior_edges):
            if u in col_idx and v in col_idx and col_idx[v] not in adj[col_idx[u]]:
                pruned_prior.append((u, v))

    return DataDiscoveryReport(
        n_samples=n,
        alpha=alpha,
        discovered_edges=discovered_edges,
        pruned_prior_edges=pruned_prior,
        confirmed_v_structures=v_structs,
    )


_SAFE_MATH_FUNCS = {
    "abs": abs,
    "min": min,
    "max": max,
    "exp": math.exp,
    "log": math.log,
    "sqrt": math.sqrt,
    "sin": math.sin,
    "cos": math.cos,
    "tanh": math.tanh,
}


def _safe_eval_numeric_expr(expr: str, env: Dict[str, float]) -> float:
    """Safely evaluate an arithmetic SCM formula AST without exec/eval arbitrary code."""
    tree = ast.parse(expr, mode="eval")

    def _eval(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return float(node.value)
        if isinstance(node, ast.Name):
            if node.id in env:
                return float(env[node.id])
            raise ValueError(f"Unknown SCM symbol '{node.id}' in expression '{expr}'")
        if isinstance(node, ast.UnaryOp):
            val = _eval(node.operand)
            if isinstance(node.op, ast.UAdd):
                return +val
            if isinstance(node.op, ast.USub):
                return -val
        if isinstance(node, ast.BinOp):
            left, right = _eval(node.left), _eval(node.right)
            if isinstance(node.op, ast.Add):
                return left + right
            if isinstance(node.op, ast.Sub):
                return left - right
            if isinstance(node.op, ast.Mult):
                return left * right
            if isinstance(node.op, ast.Div):
                return left / right
            if isinstance(node.op, ast.Pow):
                return left ** right
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _SAFE_MATH_FUNCS:
            args = [_eval(a) for a in node.args]
            return float(_SAFE_MATH_FUNCS[node.func.id](*args))
        raise ValueError(f"Unsupported AST node {type(node).__name__} in SCM expression '{expr}'")

    return _eval(tree)


def simulate_scm_intervention(
    equations: Sequence[StructuralEquationSpec],
    baseline_inputs: Dict[str, float],
    treatment_id: str,
    outcome_id: str,
    do_low: float = 0.0,
    do_high: float = 1.0,
    mediator_ids: Optional[Sequence[str]] = None,
) -> SCMInterventionResult:
    """Deterministic Pearl do(X=x) forward simulation with optional Direct vs Mediated effect decomposition."""
    eq_map = {eq.target_node_id: eq for eq in equations}
    dg = nx.DiGraph()
    for eq in equations:
        dg.add_node(eq.target_node_id)
        for p in eq.parent_ids:
            dg.add_edge(p, eq.target_node_id)
    if not nx.is_directed_acyclic_graph(dg):
        raise ValueError("SCM structural equations contain a directed cycle")
    topo = list(nx.topological_sort(dg))

    def _run(overrides: Dict[str, float]) -> Dict[str, float]:
        vals = {k: float(v) for k, v in baseline_inputs.items()}
        vals.update(overrides)
        for nid in topo:
            if nid in overrides:
                vals[nid] = float(overrides[nid])
                continue
            eq = eq_map.get(nid)
            if eq is None:
                vals.setdefault(nid, 0.0)
                continue
            env = {**eq.parameters, **vals}
            vals[nid] = _safe_eval_numeric_expr(eq.formula_expr, env)
        return vals

    base_vals = _run({treatment_id: do_low})
    high_vals = _run({treatment_id: do_high})
    total_eff = high_vals[outcome_id] - base_vals[outcome_id]

    direct_eff: Optional[float] = None
    mediated_eff: Optional[float] = None
    if mediator_ids:
        # Natural Direct Effect: set X=do_high while holding mediators fixed at their do_low values
        hold_m = {treatment_id: do_high, **{m: base_vals[m] for m in mediator_ids if m in base_vals}}
        direct_vals = _run(hold_m)
        direct_eff = round(direct_vals[outcome_id] - base_vals[outcome_id], 6)
        mediated_eff = round(total_eff - direct_eff, 6)

    return SCMInterventionResult(
        treatment_id=treatment_id,
        outcome_id=outcome_id,
        do_low=do_low,
        do_high=do_high,
        total_effect=round(total_eff, 6),
        direct_effect=direct_eff,
        mediated_effect=mediated_eff,
        baseline_values={k: round(v, 6) for k, v in base_vals.items()},
        intervened_values={k: round(v, 6) for k, v in high_vals.items()},
    )
