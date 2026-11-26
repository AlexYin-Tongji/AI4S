"""Unit and property-based tests for Frozen External Anchor (Step 1)."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import numpy as np
import pytest
from hypothesis import given, strategies as st

from rsi.anchor import (
    AnchorViolationError,
    CaMeLGuard,
    CitationVerifier,
    ImmutableEventLedger,
    MultinomialCausalOpinion,
    PermissionDeniedError,
    RMAPBinaryEdgeState,
    ReadOnlyDataVault,
    SubjectiveOpinion,
    canonical_hash,
    cap_total_literature_ess,
    compute_grade_power_prior_ess,
    compute_m0_init_ess_cap,
    compute_relative_importance_hdi,
    compute_subgraph_priority,
    dce_choice_set_eig_bits,
    decide_five_state_verdict,
    dirichlet_rmap_update,
)
from rsi.types import (
    ActionKind,
    CallerContext,
    EvidenceGrade,
    HypothesisRole,
    ModuleRole,
    PAGEndpoint,
    ResourceKind,
    VerdictCode,
    VerificationStatus,
)


@given(
    r=st.floats(min_value=0.0, max_value=500.0, allow_nan=False, allow_infinity=False),
    s=st.floats(min_value=0.0, max_value=500.0, allow_nan=False, allow_infinity=False),
    a=st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False),
)
def test_subjective_opinion_invariants(r: float, s: float, a: float) -> None:
    op = SubjectiveOpinion.from_evidence(r=r, s=s, W=2.0, a=a)
    assert abs((op.belief + op.disbelief + op.uncertainty) - 1.0) < 1e-9
    assert 0.0 <= op.expected_prob <= 1.0
    assert 0.0 <= op.conflict <= 1.0


def test_grade_power_prior_ess_and_m0_uncertainty_floor() -> None:
    g, gamma, ess = compute_grade_power_prior_ess(
        grade=EvidenceGrade.SYSTEMATIC_REVIEW_RCT_DCE,
        pub_year=2025,
        current_year=2026,
        sample_size=10000,
        domain_match=1.0,
    )
    assert g == pytest.approx(0.85)
    assert gamma == pytest.approx(1.0)
    assert ess == pytest.approx(2.0)  # capped at ess_max_single=2.0

    # Older cross-domain opinion piece should have very low ESS
    g2, gamma2, ess2 = compute_grade_power_prior_ess(
        grade=EvidenceGrade.MEDIA_OPINION,
        pub_year=2018,
        current_year=2026,
        sample_size=0,
        domain_match=0.4,
    )
    assert g2 == pytest.approx(0.15)
    assert gamma2 < 0.15
    assert ess2 < 0.05

    # Total cap across many sources
    assert cap_total_literature_ess([2.0, 2.0, 2.0, 2.0], ess_max_total=5.0) == pytest.approx(5.0)

    # M0 init cap guarantees u >= 0.50
    init_cap = compute_m0_init_ess_cap(u_min=0.50, W=2.0)
    assert init_cap == pytest.approx(2.0)
    op = SubjectiveOpinion.from_evidence(r=init_cap, s=0.0, W=2.0)
    assert op.uncertainty >= 0.50 - 1e-9


def test_multinomial_causal_pag_projection() -> None:
    # Low evidence -> high u -> o-o
    op_init = MultinomialCausalOpinion(evidence_r=(1.0, 0.2, 0.2, 0.2, 0.2))
    assert op_init.project_to_pag_endpoint() == PAGEndpoint.CIRCLE

    # Strong evidence for u->v (s1) -> ->
    op_dir = MultinomialCausalOpinion(evidence_r=(40.0, 0.0, 0.0, 0.0, 0.0))
    assert op_dir.project_to_pag_endpoint() == PAGEndpoint.DIRECTED_UV

    # Strong evidence for s1 + s3 + s4 with low s2 -> o->
    op_partial = MultinomialCausalOpinion(evidence_r=(8.0, 0.0, 8.0, 8.0, 0.0))
    assert op_partial.project_to_pag_endpoint() == PAGEndpoint.PARTIAL_UV

    # Strong evidence for independence s5 -> none
    op_none = MultinomialCausalOpinion(evidence_r=(0.0, 0.0, 0.0, 0.0, 30.0))
    assert op_none.project_to_pag_endpoint() == PAGEndpoint.NONE


def test_rmap_no_double_counting_and_toxic_literature_rejection() -> None:
    # Toxic literature strongly claims p ~ 0.90 (alpha=9, beta=1)
    state = RMAPBinaryEdgeState(alpha_lit=9.0, beta_lit=1.0, w_vague=0.30)
    p0_a = state.compute_posterior()
    p0_b = state.compute_posterior()
    # Idempotence: repeated evaluation never double-counts literature
    assert p0_a == p0_b

    # Moderate conflict inflates variance
    state.add_empirical_evidence(k=1, n=5)
    p_mid = state.compute_posterior()
    assert p_mid["bf_conflict"] > 1.0

    # Strong falsifying empirical evidence (0/15 more -> total 1/20) drives w_lit_post < 0.10
    state.add_empirical_evidence(k=0, n=15)
    p_strong = state.compute_posterior()
    assert p_strong["w_lit_post"] < 0.10
    assert p_strong["posterior_mean"] < 0.20


def test_dirichlet_rmap_and_dce_eig_and_ri_hdi() -> None:
    res = dirichlet_rmap_update(
        alpha_lit=[4.0, 1.0, 1.0],
        emp_counts=[2.0, 20.0, 18.0],
        w_vague=0.30,
    )
    assert res["w_lit_post"] < 0.05  # type: ignore[operator]
    props = res["posterior_proportions"]
    assert isinstance(props, np.ndarray)
    assert abs(float(np.sum(props)) - 1.0) < 1e-9
    assert props[1] > props[0]

    rng = np.random.default_rng(42)
    X = np.array([[1.0, 0.2, -0.5], [0.2, 1.0, 0.3], [0.6, 0.5, 0.8]])
    beta_samples = rng.normal(loc=[-1.2, 0.8, 0.5], scale=[0.1, 0.1, 0.1], size=(200, 3))
    cov_post = np.cov(beta_samples, rowvar=False)
    eig = dce_choice_set_eig_bits(X, beta_samples, cov_post)
    assert eig > 0.0

    ris = compute_relative_importance_hdi(beta_samples, np.array([1.0, 1.0, 1.0]))
    assert len(ris) == 3
    assert abs(sum(r["mean_ri"] for r in ris) - 1.0) < 1e-6
    assert all(r["hdi_low"] <= r["mean_ri"] <= r["hdi_high"] for r in ris)


def test_five_state_verdict_priorities() -> None:
    # Priority 1: H0 must not swallow paradigm anomaly when all mechanisms fail PPC + structured residual
    v1 = decide_five_state_verdict(
        paradigm="PROPORTION_ESTIMATION",
        posterior_probs={"H0": 0.99, "H1": 0.005, "H2": 0.005},
        bf_best_vs_second=1.0,
        bf_best_vs_null=0.01,
        ppc_pvals_mechanistic={"H1": 0.001, "H2": 0.002},
        has_structured_residual=True,
        bf_conflict_rmap=5.0,
        budget_remaining=100.0,
        min_next_cost=10.0,
        audit_passed=True,
    )
    assert v1 == VerdictCode.PARADIGM_ANOMALY

    # Priority 3 blocked if audit_passed=False -> falls through to budget or continue
    v_no_audit = decide_five_state_verdict(
        paradigm="PROPORTION_ESTIMATION",
        posterior_probs={"H0": 0.01, "H1": 0.99},
        bf_best_vs_second=50.0,
        bf_best_vs_null=50.0,
        ppc_pvals_mechanistic={"H1": 0.45},
        has_structured_residual=False,
        bf_conflict_rmap=1.0,
        budget_remaining=5.0,
        min_next_cost=10.0,
        audit_passed=False,
        max_ri_hdi_width=0.04,
    )
    assert v_no_audit == VerdictCode.BUDGET_EXHAUSTED_PARTIAL

    # Priority 3 succeeds when audit_passed=True and width <= 0.06
    v_ok = decide_five_state_verdict(
        paradigm="PROPORTION_ESTIMATION",
        posterior_probs={"H0": 0.01, "H1": 0.99},
        bf_best_vs_second=50.0,
        bf_best_vs_null=50.0,
        ppc_pvals_mechanistic={"H1": 0.45},
        has_structured_residual=False,
        bf_conflict_rmap=1.0,
        budget_remaining=5.0,
        min_next_cost=10.0,
        audit_passed=True,
        max_ri_hdi_width=0.04,
    )
    assert v_ok == VerdictCode.CONVERGED_SUPPORT

    # Subgraph priority reaches 0 if unreachable
    assert compute_subgraph_priority(False, 0.9, 0.9, True) == 0.0
    assert compute_subgraph_priority(True, 0.8, 0.5, False, n_stagnant=0) > compute_subgraph_priority(
        True, 0.8, 0.5, False, n_stagnant=3
    )


def test_camel_guard_permissions_and_invariants() -> None:
    m0 = CallerContext(role=ModuleRole.M0)
    m4 = CallerContext(role=ModuleRole.M4)

    # M0 allowed to write T0 draft, denied locking T0 or executing code
    CaMeLGuard.assert_allowed(m0, ResourceKind.T0_HARDCORE, ActionKind.WRITE_DRAFT)
    with pytest.raises(PermissionDeniedError):
        CaMeLGuard.assert_allowed(m0, ResourceKind.T0_HARDCORE, ActionKind.LOCK)
    with pytest.raises(PermissionDeniedError):
        CaMeLGuard.assert_allowed(m0, ResourceKind.CODE_EXECUTION, ActionKind.EXECUTE_SANDBOX)

    # M4 has zero KB access
    with pytest.raises(PermissionDeniedError):
        CaMeLGuard.assert_allowed(m4, ResourceKind.T1_CAUSAL_GRAPH, ActionKind.READ)

    # M0 skeleton invariants reject confirmed edges and low uncertainty
    CaMeLGuard.assert_m0_t1_skeleton_invariants(PAGEndpoint.PARTIAL_UV, 0.55)
    with pytest.raises(AnchorViolationError):
        CaMeLGuard.assert_m0_t1_skeleton_invariants(PAGEndpoint.DIRECTED_UV, 0.60)
    with pytest.raises(AnchorViolationError):
        CaMeLGuard.assert_m0_t1_skeleton_invariants(PAGEndpoint.CIRCLE, 0.30)

    # T2 preregistration requires independent H0 + >=2 competing + sum=1 + p>=0.05
    with pytest.raises(AnchorViolationError):
        CaMeLGuard.assert_t2_preregistration_invariants(
            [
                {"hid": "H1", "role": HypothesisRole.COMPETING_MECHANISM, "prior_weight": 0.5},
                {"hid": "H2", "role": HypothesisRole.COMPETING_MECHANISM, "prior_weight": 0.5},
            ]
        )
    CaMeLGuard.assert_t2_preregistration_invariants(
        [
            {"hid": "H0", "role": HypothesisRole.NULL_BASELINE, "prior_weight": 0.15},
            {"hid": "H1", "role": HypothesisRole.COMPETING_MECHANISM, "prior_weight": 0.40},
            {"hid": "H2", "role": HypothesisRole.COMPETING_MECHANISM, "prior_weight": 0.45},
        ]
    )


def test_immutable_ledger_hash_chain_and_tamper_detection(tmp_path: Path) -> None:
    db = tmp_path / "ledger.sqlite3"
    ledger = ImmutableEventLedger(db)
    e1 = ledger.append("T1", "M0", "ADD_NODE", {"node": "price"})
    e2 = ledger.append("T1", "M0", "ADD_NODE", {"node": "power"})
    assert e2.prev_hash == e1.event_hash

    report = ledger.verify_chain_integrity()
    assert report.ok and report.total_events == 2

    snap = ledger.freeze_snapshot("KB_v0", {"nodes": ["price", "power"]})
    assert snap.content_hash == canonical_hash({"nodes": ["price", "power"]})

    # Tamper directly with SQLite row -> detected immediately
    with sqlite3.connect(db) as conn:
        conn.execute("UPDATE immutable_events SET payload_json = ? WHERE seq = 1", (json.dumps({"node": "hacked"}),))
    bad = ledger.verify_chain_integrity()
    assert not bad.ok
    assert bad.broken_seq == 1


@pytest.mark.asyncio
async def test_citation_verifier_and_data_vault(tmp_path: Path) -> None:
    verifier = CitationVerifier(online=False)
    ok = await verifier.verify(
        title="Discrete Choice Modeling of EV Charging Station Selection",
        pub_year=2025,
        doi="10.1016/j.trd.2025.104001",
        arxiv_id="2503.01234",
        current_year=2026,
    )
    assert ok.status == VerificationStatus.FORMAT_VALID_UNCHECKED

    bad_arxiv = await verifier.verify(
        title="Fabricated Future Paper",
        pub_year=2025,
        arxiv_id="2999.99999",
        current_year=2026,
    )
    assert bad_arxiv.status == VerificationStatus.FAILED

    # Data vault mount & tamper check
    csv_path = tmp_path / "ev_survey.csv"
    csv_path.write_text("respondent_id,price,power,choice\n1,1.2,120,A\n2,1.5,,B\n", encoding="utf-8")
    vault = ReadOnlyDataVault(tmp_path / "vault")
    m0 = CallerContext(role=ModuleRole.M0)
    m4 = CallerContext(role=ModuleRole.M4)

    entry = vault.mount_file(m0, csv_path, description="EV survey pilot")
    assert entry.row_count == 2
    assert entry.columns == ["respondent_id", "price", "power", "choice"]
    assert entry.missing_rates["power"] == pytest.approx(0.5)

    verified = vault.get_verified_path(m4, entry.dataset_id)
    assert verified.exists()

    # Tampering with stored file raises integrity error
    verified.write_text("tampered", encoding="utf-8")
    with pytest.raises(RuntimeError, match="integrity violation"):
        vault.get_verified_path(m4, entry.dataset_id)
