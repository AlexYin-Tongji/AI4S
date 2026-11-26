"""Deterministic Dual-Track BOED Engine (Track A: Model Discrimination EIG, Track B: Parameter/DCE Fisher-Laplace EIG)."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.special import logsumexp

from rsi.anchor.math_engine import dce_choice_set_eig_bits
from rsi.kb.models import HypothesisSet
from rsi.m1.schemas import ConvergenceTrack
from rsi.m2.prior_sandbox import PriorSyntaxSandbox
from rsi.m3.schemas import EmpiricalDesignCandidate, ScoredDesignCandidate
from rsi.types import CallerContext


def compute_discrete_model_eig_bits(
    prior_weights: Dict[str, float],
    per_model_probs: Dict[str, List[float]],
) -> float:
    """Exact Track A mutual information I(M; Y_xi | D) in bits using log-sum-exp."""
    hids = [h for h in prior_weights if h in per_model_probs and prior_weights[h] > 0]
    if len(hids) < 2:
        return 0.0
    w_sum = sum(prior_weights[h] for h in hids)
    weights = {h: prior_weights[h] / w_sum for h in hids}

    n_outcomes = len(per_model_probs[hids[0]])
    if n_outcomes == 0 or any(len(per_model_probs[h]) != n_outcomes for h in hids):
        return 0.0

    eps = 1e-12
    # Normalize each model's predictive distribution safely
    norm_p: Dict[str, List[float]] = {}
    for h in hids:
        raw = [max(eps, float(x)) for x in per_model_probs[h]]
        s = sum(raw)
        norm_p[h] = [x / s for x in raw]

    eig_nats = 0.0
    for m in hids:
        w_m = weights[m]
        for y_idx in range(n_outcomes):
            p_y_m = norm_p[m][y_idx]
            log_terms = [math.log(weights[j]) + math.log(norm_p[j][y_idx]) for j in hids]
            log_marginal = float(logsumexp(log_terms))
            eig_nats += w_m * p_y_m * (math.log(p_y_m) - log_marginal)

    return max(0.0, float(eig_nats / math.log(2.0)))


def _default_beta_posterior_particles(k_dim: int, seed: int = 101) -> Tuple[np.ndarray, np.ndarray]:
    """Generate prior/current parameter posterior particles for Track B Laplace-Fisher EIG."""
    rng = np.random.default_rng(seed)
    loc = np.zeros(k_dim, dtype=float)
    if k_dim >= 1:
        loc[0] = -1.0  # typical negative cost slope
    if k_dim >= 2:
        loc[1:] = 0.7  # positive utility attributes
    samples = rng.normal(loc=loc, scale=0.45, size=(120, k_dim))
    cov = np.cov(samples, rowvar=False)
    if cov.ndim == 0:
        cov = np.array([[float(cov)]])
    return samples, cov


class DualTrackBOEDEngine:
    """Deterministic safety filter & dual-track EIG utility scorer for M3."""

    def __init__(self, project_dir: Path, sandbox_timeout: float = 5.0) -> None:
        self.project_dir = project_dir
        self.sandbox = PriorSyntaxSandbox(timeout_seconds=sandbox_timeout)

    def _validate_safety(
        self,
        cand: EmpiricalDesignCandidate,
        allowed_channels: List[str],
        budget_remaining: float,
    ) -> Tuple[bool, str]:
        if cand.channel not in allowed_channels:
            return False, f"Channel '{cand.channel}' not in M1 allowed_empirical_channels {allowed_channels}"
        if cand.cost > budget_remaining + 1e-9:
            return False, f"Cost {cand.cost:.2f} exceeds remaining budget {budget_remaining:.2f}"
        if len(cand.design_matrix) < 2 or not cand.design_matrix[0]:
            return False, "design_matrix must have at least J>=2 rows and K>=1 columns"
        k_len = len(cand.design_matrix[0])
        if any(len(row) != k_len for row in cand.design_matrix):
            return False, "design_matrix rows must have consistent column length K"
        return True, "OK"

    def score_candidates(
        self,
        ctx: CallerContext,
        hset: HypothesisSet,
        candidates: List[EmpiricalDesignCandidate],
        allowed_channels: List[str],
        convergence_track: ConvergenceTrack,
        budget_remaining: float,
        cost_beta: float = 0.5,
        lambda_prag: float = 0.0,
        prior_weights_override: Optional[Dict[str, float]] = None,
        beta_samples: Optional[np.ndarray] = None,
        cov_post: Optional[np.ndarray] = None,
    ) -> List[ScoredDesignCandidate]:
        weights = {
            h.hid: float(prior_weights_override.get(h.hid, h.prior_weight))
            if prior_weights_override
            else float(h.prior_weight)
            for h in hset.competing_hypotheses
        }

        # Load verified model program sources from disk
        model_sources: Dict[str, str] = {}
        for h in hset.competing_hypotheses:
            p = (self.project_dir / h.model_program_ref).resolve()
            if p.exists():
                model_sources[h.hid] = p.read_text(encoding="utf-8")

        scored: List[ScoredDesignCandidate] = []
        for cand in candidates:
            safe, reason = self._validate_safety(cand, allowed_channels, budget_remaining)
            if not safe:
                scored.append(
                    ScoredDesignCandidate(candidate=cand, safe=False, safety_reason=reason)
                )
                continue

            # Track A: Model Discrimination EIG via read-only forward simulation of each preregistered model
            per_probs: Dict[str, List[float]] = {}
            for h in hset.competing_hypotheses:
                code = model_sources.get(h.hid)
                if code:
                    res = self.sandbox.check_model(
                        ctx, hid=h.hid, code=code, probe_design=cand.design_matrix, n_samples=200, seed=42
                    )
                    if res.passed:
                        per_probs[h.hid] = res.probe_predictive_dist
                elif h.probe_predictive_dist and len(h.probe_predictive_dist) == len(cand.design_matrix):
                    per_probs[h.hid] = list(h.probe_predictive_dist)

            eig_model = compute_discrete_model_eig_bits(weights, per_probs)

            # Track B: Parameter / Proportion Estimation EIG (Laplace-Fisher D-Optimal)
            X = np.asarray(cand.design_matrix, dtype=float)
            if beta_samples is None or cov_post is None or beta_samples.shape[1] != X.shape[1]:
                b_samp, c_post = _default_beta_posterior_particles(X.shape[1])
            else:
                b_samp, c_post = beta_samples, cov_post
            eig_param_single = dce_choice_set_eig_bits(X, b_samp, c_post)
            # Scale gently by log2(1 + sample_size / 50) to reflect effective information from batch sample size
            eig_param = eig_param_single * math.log2(1.0 + cand.sample_size / 50.0)

            if convergence_track == ConvergenceTrack.PROPORTION_ESTIMATION:
                # Combined proportion-first EIG (retains model discrimination weight so H1 vs H2 also separates)
                eig_total = 0.65 * eig_param + 0.35 * eig_model
            else:
                eig_total = eig_model

            utility = (eig_total / (cand.cost ** cost_beta)) + lambda_prag * cand.pragmatic_utility
            scored.append(
                ScoredDesignCandidate(
                    candidate=cand,
                    safe=True,
                    safety_reason="OK",
                    eig_model_bits=round(eig_model, 6),
                    eig_param_bits=round(eig_param, 6),
                    eig_total_bits=round(eig_total, 6),
                    normalized_utility=round(utility, 6),
                    per_hypothesis_probs=per_probs,
                )
            )

        scored.sort(
            key=lambda s: (1 if s.safe else 0, s.normalized_utility, s.eig_total_bits),
            reverse=True,
        )
        return scored
