"""Unit tests for M2 PriorSyntaxSandbox (AST + subprocess timeout) and PriorShiftDeduplicator."""

from __future__ import annotations

import pytest

from rsi.anchor import PermissionDeniedError
from rsi.kb.models import CompetingHypothesis, HypothesisSet
from rsi.m2 import (
    HypothesisDraftItem,
    PriorShiftDeduplicator,
    PriorSyntaxSandbox,
    audit_model_ast,
    jensen_shannon_divergence_bits,
)
from rsi.types import CallerContext, HypothesisRole, ModuleRole, ResearchParadigm


def test_ast_and_subprocess_sandbox_blocks_unsafe_code_and_timeout() -> None:
    sandbox = PriorSyntaxSandbox(timeout_seconds=2.0)
    m2 = CallerContext(role=ModuleRole.M2)

    # 1. Disallowed OS/file/network imports & builtins are rejected by static AST audit
    for bad_code in [
        "import os\ndef sample_prior_predictive(p, n_samples=10, seed=1): return [0.5, 0.5]\n",
        "def sample_prior_predictive(p, n_samples=10, seed=1):\n    open('vault/secret.csv')\n    return [0.5, 0.5]\n",
        "def sample_prior_predictive(p, n_samples=10, seed=1):\n    eval('1+1')\n    return [0.5, 0.5]\n",
        "import socket\ndef sample_prior_predictive(p, n_samples=10, seed=1): return [0.5, 0.5]\n",
    ]:
        ok, _ = audit_model_ast(bad_code)
        assert ok is False
        res = sandbox.check_model(m2, "H_bad", bad_code)
        assert res.passed is False and res.ast_ok is False

    # 2. Infinite loop hits OS subprocess hard timeout
    loop_code = (
        "def sample_prior_predictive(p, n_samples=10, seed=1):\n"
        "    while True:\n"
        "        pass\n"
    )
    res_to = sandbox.check_model(m2, "H_loop", loop_code)
    assert res_to.passed is False
    assert "Timeout" in res_to.error

    # 3. Valid numpy MNL model passes and returns normalized probe distribution
    good_code = (
        "import numpy as np\n"
        "def sample_prior_predictive(probe_design, n_samples=100, seed=42):\n"
        "    X = np.asarray(probe_design, dtype=float)\n"
        "    logits = X @ np.array([-1.0, 1.0, 0.5, 0.2])\n"
        "    logits -= np.max(logits)\n"
        "    p = np.exp(logits)\n"
        "    return (p / np.sum(p)).tolist()\n"
    )
    res_ok = sandbox.check_model(m2, "H_good", good_code)
    assert res_ok.passed is True
    assert len(res_ok.probe_predictive_dist) == 3
    assert abs(sum(res_ok.probe_predictive_dist) - 1.0) < 1e-4
    assert res_ok.program_sha256.startswith("sha256:")

    # 4. M1 has zero code execution privilege
    with pytest.raises(PermissionDeniedError):
        sandbox.check_model(CallerContext(role=ModuleRole.M1), "H_good", good_code)


def test_prior_shift_deduplicator_dual_condition_and_js_divergence() -> None:
    assert jensen_shannon_divergence_bits([0.5, 0.5], [0.5, 0.5]) == pytest.approx(0.0, abs=1e-9)
    assert jensen_shannon_divergence_bits([1.0, 0.0], [0.0, 1.0]) == pytest.approx(1.0, abs=1e-6)

    hist_set = HypothesisSet(
        hypothesis_set_id="hset_hist_1",
        paradigm=ResearchParadigm.OBSERVATIONAL_ATTRIBUTION,
        competing_hypotheses=[
            CompetingHypothesis(
                hid="H1_prev",
                role=HypothesisRole.COMPETING_MECHANISM,
                summary="一二线私家车主体同质：综合费用、快充功率与空闲率呈固定线性效用权重",
                model_program_ref="models/h1.py",
                prior_weight=0.5,
                probe_predictive_dist=[0.70, 0.15, 0.15],
            )
        ],
    )
    dedup = PriorShiftDeduplicator(tau_sim=0.88, tau_pred=0.05)

    # Case A: Same text AND nearly identical probe distribution -> REJECTED
    dup_cand = HypothesisDraftItem(
        hid="H1_dup",
        role=HypothesisRole.COMPETING_MECHANISM,
        summary="一二线私家车主体同质：综合费用、快充功率与空闲率呈固定线性效用权重",
        prior_weight=0.45,
        model_program_code="def sample_prior_predictive(p, n_samples=10, seed=1): return [0.7, 0.15, 0.15]",
    )
    rep_dup = dedup.evaluate([dup_cand], {"H1_dup": [0.71, 0.14, 0.15]}, [hist_set])
    assert rep_dup.all_passed is False
    assert "DUPLICATE_REJECTED" in rep_dup.candidate_checks[0].reason

    # Case B: Same text BUT sharply distinct probe distribution (JS > 0.05) -> PASSED by OR rule
    rep_shift = dedup.evaluate([dup_cand], {"H1_dup": [0.10, 0.80, 0.10]}, [hist_set])
    assert rep_shift.all_passed is True
    assert rep_shift.candidate_checks[0].min_probe_js_bits is not None
    assert rep_shift.candidate_checks[0].min_probe_js_bits > 0.05


def test_conditional_probe_preserves_absolute_probabilities_and_rejects_internal_normalization():
    from rsi.m2.prior_sandbox import PriorSyntaxSandbox
    from rsi.types import CallerContext, ModuleRole
    sandbox = PriorSyntaxSandbox()
    ctx = CallerContext(role=ModuleRole.M2)
    header = "def sample_prior_predictive(probe_design,n_samples=200,seed=42):\n    return "
    def check(expression, mode="conditional_binary"):
        return sandbox.check_model(ctx, "H", header+expression, [[0],[1],[2]], response_mode=mode)
    assert check("[min(1,r[0]/2) for r in probe_design]").probe_predictive_dist == [0,0.5,1]
    assert check("[0 for r in probe_design]").passed and check("[1 for r in probe_design]").passed
    assert not check("[1.01 for r in probe_design]").passed
    assert not check("[-0.01 for r in probe_design]").passed
    assert not check("[1/len(probe_design) for r in probe_design]").passed
    assert check("[1/len(probe_design) for r in probe_design]", "categorical").passed
    assert not check("[1,0]").passed
