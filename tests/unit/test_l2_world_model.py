"""Unit tests for L2 Causal World Model: Meek Rules, Pearl ID, Continuous Meta-Bayes, Hybrid PC, SCM & BOED."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from rsi.kb import KnowledgeBase, PAGPatchProposal
from rsi.kb.world import (
    Observability,
    StructuralEquationSpec,
    VariableCategory,
    WorldCausalEdge,
    WorldGraphState,
    WorldVariable,
    bayesian_continuous_meta_update,
    hybrid_pc_discover,
    identify_causal_effect,
    propagate_meek_rules,
    rank_interventions_by_eig,
    simulate_scm_intervention,
)
from rsi.types import CallerContext, ModuleRole, PAGEndpoint


def _var(nid: str, cat: VariableCategory = VariableCategory.MECHANISM_STATE, obs: Observability = Observability.OBSERVABLE) -> WorldVariable:
    return WorldVariable(node_id=nid, name=nid, category=cat, observability=obs)


def _edge(u: str, v: str, ep: PAGEndpoint, u_val: float = 0.6, c_val: float = 0.2) -> WorldCausalEdge:
    return WorldCausalEdge(
        edge_id=f"e_{u}_{v}", source_id=u, target_id=v, pag_endpoint=ep, opinion_u=u_val, conflict_score=c_val
    )


def test_meek_r1_collider_avoidance_and_r2_acyclicity() -> None:
    # R1: a -> b o-o c (a and c non-adjacent) => must orient b -> c
    # R2 (isolated triangle with no parent on x): x -> y -> z and x o-o z => must orient x -> z
    state = WorldGraphState(
        variables={k: _var(k) for k in ("a", "b", "c", "x", "y", "z")},
        edges={
            "e_a_b": _edge("a", "b", PAGEndpoint.DIRECTED_UV),
            "e_b_c": _edge("b", "c", PAGEndpoint.CIRCLE),
            "e_x_y": _edge("x", "y", PAGEndpoint.DIRECTED_UV),
            "e_y_z": _edge("y", "z", PAGEndpoint.DIRECTED_UV),
            "e_x_z": _edge("x", "z", PAGEndpoint.CIRCLE),
        },
    )
    new_state, report = propagate_meek_rules(state, enforce_tier_order=False)
    assert new_state.edges["e_b_c"].pag_endpoint == PAGEndpoint.DIRECTED_UV
    assert new_state.edges["e_x_z"].pag_endpoint == PAGEndpoint.DIRECTED_UV
    rules_used = {s.rule for s in report.oriented_steps}
    assert "R1_COLLIDER_AVOIDANCE" in rules_used
    assert "R2_ACYCLICITY" in rules_used
    assert report.cycles_detected == []


def test_pearl_backdoor_collider_trap_and_frontdoor_identification() -> None:
    # Case 1: Classic confounder Z -> X, Z -> Y, X -> M -> Y, and collider X -> C <- Y
    state_bd = WorldGraphState(
        variables={
            "Z": _var("Z", VariableCategory.REGIME_CONTEXT),
            "X": _var("X", VariableCategory.INTERVENTION_DESIGN),
            "M": _var("M", VariableCategory.MECHANISM_STATE),
            "Y": _var("Y", VariableCategory.OUTCOME_METRIC),
            "C": _var("C", VariableCategory.OUTCOME_METRIC),
        },
        edges={
            "e_zx": _edge("Z", "X", PAGEndpoint.DIRECTED_UV),
            "e_zy": _edge("Z", "Y", PAGEndpoint.DIRECTED_UV),
            "e_xm": _edge("X", "M", PAGEndpoint.DIRECTED_UV),
            "e_my": _edge("M", "Y", PAGEndpoint.DIRECTED_UV),
            "e_xc": _edge("X", "C", PAGEndpoint.DIRECTED_UV),
            "e_yc": _edge("Y", "C", PAGEndpoint.DIRECTED_UV),
        },
    )
    res_bd = identify_causal_effect(state_bd, treatment_id="X", outcome_id="Y")
    assert res_bd.identifiable is True
    assert res_bd.method == "backdoor"
    assert res_bd.minimal_adjustment_set == ["Z"]
    assert "C" in res_bd.forbidden_colliders
    assert "M" in res_bd.mediators

    # Case 2: Frontdoor Criterion — unobserved confounder X <-> Y, mediated exclusively through M (X -> M -> Y)
    state_fd = WorldGraphState(
        variables={
            "X": _var("X", VariableCategory.INTERVENTION_DESIGN),
            "M": _var("M", VariableCategory.MECHANISM_STATE),
            "Y": _var("Y", VariableCategory.OUTCOME_METRIC),
        },
        edges={
            "e_xy_conf": _edge("X", "Y", PAGEndpoint.BIDIRECTED),
            "e_xm": _edge("X", "M", PAGEndpoint.DIRECTED_UV),
            "e_my": _edge("M", "Y", PAGEndpoint.DIRECTED_UV),
        },
    )
    res_fd = identify_causal_effect(state_fd, treatment_id="X", outcome_id="Y")
    assert res_fd.identifiable is True
    assert res_fd.method == "frontdoor"
    assert res_fd.minimal_adjustment_set == ["M"]


def test_continuous_bayesian_meta_analysis_heterogeneity_and_rmap_discounting() -> None:
    # Biased literature prior says +2.0 (sd=0.2), empirical studies measure strongly negative & heterogeneous effects
    meta = bayesian_continuous_meta_update(
        prior_mean=2.0,
        prior_sd=0.2,
        observations=[(-1.2, 0.1), (-0.4, 0.1), (-1.5, 0.1)],
        w_vague=0.30,
        unit="delta_ratio",
    )
    assert meta.tau_sq > 0.10  # High between-study heterogeneity detected
    assert meta.bf_conflict > 20.0  # Strong prior-data conflict
    assert meta.w_lit_post < 0.05  # Biased literature prior automatically discounted!
    assert meta.mean < -0.5  # Posterior tracks real empirical data, not biased prior


def test_hybrid_pc_discovers_v_structure_and_prunes_spurious_prior() -> None:
    rng = np.random.default_rng(42)
    n = 600
    a = rng.normal(size=n)
    b = rng.normal(size=n)
    c = 0.8 * a - 0.7 * b + rng.normal(scale=0.3, size=n)
    d = rng.normal(size=n)  # Completely independent noise variable
    data = np.column_stack([a, b, c, d])
    cols = ["A", "B", "C", "D"]

    rep = hybrid_pc_discover(
        data=data,
        column_names=cols,
        alpha=0.01,
        prior_edges={("A", "D"), ("A", "C")},
    )
    # Must discover v-structure A -> C <- B and prune spurious prior edge A -> D
    assert ("A", "C", "B") in rep.confirmed_v_structures or ("B", "C", "A") in rep.confirmed_v_structures
    assert ("A", "D") in rep.pruned_prior_edges


def test_scm_do_intervention_and_mediation_decomposition() -> None:
    # X -> M (coef 2.0), X -> Y (direct coef 0.5), M -> Y (coef 1.5) => Total = 0.5 + 2.0*1.5 = 3.5
    eqs = [
        StructuralEquationSpec(target_node_id="M", parent_ids=["X"], formula_expr="2.0 * X + 1.0"),
        StructuralEquationSpec(target_node_id="Y", parent_ids=["X", "M"], formula_expr="0.5 * X + 1.5 * M"),
    ]
    res = simulate_scm_intervention(
        equations=eqs,
        baseline_inputs={"X": 0.0},
        treatment_id="X",
        outcome_id="Y",
        do_low=0.0,
        do_high=1.0,
        mediator_ids=["M"],
    )
    assert res.total_effect == pytest.approx(3.5, abs=1e-5)
    assert res.direct_effect == pytest.approx(0.5, abs=1e-5)
    assert res.mediated_effect == pytest.approx(3.0, abs=1e-5)


def test_world_facade_persistence_boed_and_l3_patch_application(tmp_path: Path) -> None:
    kb = KnowledgeBase("proj_l2", tmp_path / "proj_l2")
    ctx = CallerContext(role=ModuleRole.M0)

    kb.world.store.upsert_variable(ctx, _var("dose", VariableCategory.INTERVENTION_DESIGN))
    kb.world.store.upsert_variable(ctx, _var("yield", VariableCategory.OUTCOME_METRIC))
    kb.world.store.upsert_edge(ctx, _edge("dose", "yield", PAGEndpoint.PARTIAL_UV, u_val=0.75, c_val=0.40))

    boed = kb.world.rank_interventions(ctx, top_k=3)
    assert boed and boed[0].node_id == "dose"
    assert boed[0].eig_score > 0.5

    # Apply L3 spiral patches (add mediator + split regime)
    kb.world.apply_patch_proposal(
        ctx,
        PAGPatchProposal(
            patch_type="ADD_MECHANISM_NODE",
            new_node_name="Catalyst Dispersion",
            summary="Proposed intermediate mechanism from L3",
        ),
    )
    state_after = kb.world.apply_patch_proposal(
        ctx,
        PAGPatchProposal(
            patch_type="SPLIT_REGIME",
            target_edge_id="e_dose_yield",
            split_conditions=["low_temp", "high_temp"],
        ),
    )
    assert "catalyst_dispersion" in state_after.variables
    active_eids = {e.edge_id for e in state_after.active_edges()}
    assert "e_dose_yield__low_temp" in active_eids
    assert "e_dose_yield__high_temp" in active_eids
    assert "e_dose_yield" not in active_eids
    assert kb.ledger.verify_chain_integrity().ok is True
