"""Frozen deterministic probability, causal projection, rMAP, BOED, and verdict engine.

Implements the exact mathematical specifications in 科研RSI架构实现细节.md (V2.0).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Iterable, List, Literal, Optional, Sequence, Tuple

import numpy as np
from scipy.special import betaln, gammaln, logsumexp

from rsi.types import (
    CausalAtomicState,
    EvidenceGrade,
    EvidenceScope,
    PAGEndpoint,
    ReadingDepth,
    SourceTier,
    StudyDesign,
    VerdictCode,
)

# ============================================================
# 0. GRADE -> Power Prior & ESS Capping (Section 1.2)
# ============================================================
GRADE_WEIGHTS: Dict[EvidenceGrade, float] = {
    EvidenceGrade.SYSTEMATIC_REVIEW_RCT_DCE: 0.85,
    EvidenceGrade.LARGE_OBSERVATIONAL_ECONOMETRIC: 0.65,
    EvidenceGrade.SURVEY_INDUSTRY_REPORT: 0.40,
    EvidenceGrade.MEDIA_OPINION: 0.15,
}


def compute_grade_power_prior_ess(
    grade: EvidenceGrade,
    pub_year: int,
    current_year: int,
    sample_size: int,
    domain_match: float = 1.0,
    tau0: float = 2.0,
    lambda_time: float = 0.25,
    ess_max_single: float = 2.0,
) -> Tuple[float, float, float]:
    """Compute (g_j, gamma_j, ESS_j) for an external literature record.

    gamma_j = exp(-lambda_time * max(0, delta_t - tau0)) * rho_domain
    ESS_j = min(ess_max_single, g_j * gamma_j * log2(1 + N_j))
    """
    if not (0.0 < domain_match <= 1.0):
        raise ValueError(f"domain_match must be in (0, 1], got {domain_match}")
    if sample_size < 0:
        raise ValueError(f"sample_size must be >= 0, got {sample_size}")
    if ess_max_single <= 0:
        raise ValueError(f"ess_max_single must be > 0, got {ess_max_single}")

    g_j = GRADE_WEIGHTS[grade]
    delta_t = max(0, current_year - pub_year)
    gamma_j = math.exp(-lambda_time * max(0.0, float(delta_t) - tau0)) * domain_match
    effective_n = max(1, sample_size)  # floor at 1 so log2(1 + N) >= 1.0 when N unknown/small
    raw_ess = g_j * gamma_j * math.log2(1.0 + effective_n) if sample_size > 0 else g_j * gamma_j
    ess_j = min(ess_max_single, raw_ess)
    return g_j, gamma_j, ess_j


def cap_total_literature_ess(
    ess_values: Iterable[float],
    ess_max_total: float = 5.0,
) -> float:
    """Cap aggregated literature ESS across all sources for a single parameter/edge."""
    if ess_max_total <= 0:
        raise ValueError(f"ess_max_total must be > 0, got {ess_max_total}")
    total = sum(max(0.0, float(v)) for v in ess_values)
    return min(ess_max_total, total)


def compute_m0_init_ess_cap(u_min: float = 0.50, W: float = 2.0) -> float:
    """Upper bound on initial T1 skeleton ESS so that u_x = W / (W + ESS) >= u_min."""
    if not (0.0 < u_min < 1.0):
        raise ValueError(f"u_min must be in (0, 1), got {u_min}")
    if W <= 0:
        raise ValueError(f"W must be > 0, got {W}")
    return W * (1.0 - u_min) / u_min


# ============================================================
# 1. Binomial & Multinomial Subjective Logic + PAG Projection
# ============================================================
@dataclass(frozen=True)
class SubjectiveOpinion:
    """Binomial Subjective Logic opinion tuple (b, d, u, a) bijective to Beta(alpha, beta)."""

    belief: float
    disbelief: float
    uncertainty: float
    base_rate: float = 0.5

    def __post_init__(self) -> None:
        if any(x < -1e-9 for x in (self.belief, self.disbelief, self.uncertainty)):
            raise ValueError(
                f"Opinion components must be non-negative: "
                f"b={self.belief}, d={self.disbelief}, u={self.uncertainty}"
            )
        if not (0.0 <= self.base_rate <= 1.0):
            raise ValueError(f"base_rate must be in [0, 1], got {self.base_rate}")
        total = self.belief + self.disbelief + self.uncertainty
        if abs(total - 1.0) > 1e-6:
            raise ValueError(f"b + d + u must equal 1.0, got {total}")

    @classmethod
    def from_evidence(
        cls,
        r: float,
        s: float,
        W: float = 2.0,
        a: float = 0.5,
    ) -> "SubjectiveOpinion":
        if r < 0 or s < 0 or W <= 0:
            raise ValueError(f"Invalid evidence parameters: r={r}, s={s}, W={W}")
        total = r + s + W
        return cls(
            belief=r / total,
            disbelief=s / total,
            uncertainty=W / total,
            base_rate=a,
        )

    def to_beta_params(self, W: float = 2.0) -> Tuple[float, float]:
        if self.uncertainty <= 1e-12:
            raise ValueError("Cannot invert dogmatic opinion (u=0) to finite Beta parameters")
        total_evidence = W * (1.0 - self.uncertainty) / self.uncertainty
        r = self.belief * (total_evidence + W)
        s = self.disbelief * (total_evidence + W)
        return r + W * self.base_rate, s + W * (1.0 - self.base_rate)

    @property
    def expected_prob(self) -> float:
        return self.belief + self.base_rate * self.uncertainty

    @property
    def conflict(self) -> float:
        """2 * min(b, d) in [0, 1]; high values signal hidden moderators / confounders."""
        return 2.0 * min(self.belief, self.disbelief)


CAUSAL_STATES_ORDER: Tuple[CausalAtomicState, ...] = (
    CausalAtomicState.U_TO_V,
    CausalAtomicState.V_TO_U,
    CausalAtomicState.BIDIRECTED_CONFOUNDED,
    CausalAtomicState.CAUSAL_AND_CONFOUNDED,
    CausalAtomicState.NONE,
)


@dataclass(frozen=True)
class MultinomialCausalOpinion:
    """5-state Dirichlet Subjective Logic opinion over S_uv = {u->v, v->u, u<->v, u<=>_conf v, none}."""

    evidence_r: Tuple[float, float, float, float, float]
    base_rates: Tuple[float, float, float, float, float] = (0.2, 0.2, 0.2, 0.2, 0.2)
    W: float = 5.0

    def __post_init__(self) -> None:
        if len(self.evidence_r) != 5 or len(self.base_rates) != 5:
            raise ValueError("MultinomialCausalOpinion requires exactly 5 states")
        if any(r < 0 for r in self.evidence_r):
            raise ValueError("Evidence counts must be non-negative")
        if any(a < 0 for a in self.base_rates) or abs(sum(self.base_rates) - 1.0) > 1e-6:
            raise ValueError("base_rates must be non-negative and sum to 1.0")
        if self.W <= 0:
            raise ValueError("W must be > 0")

    @property
    def total_mass(self) -> float:
        return self.W + sum(self.evidence_r)

    @property
    def beliefs(self) -> Dict[CausalAtomicState, float]:
        denom = self.total_mass
        return {st: r / denom for st, r in zip(CAUSAL_STATES_ORDER, self.evidence_r)}

    @property
    def uncertainty(self) -> float:
        return self.W / self.total_mass

    @property
    def expected_probs(self) -> Dict[CausalAtomicState, float]:
        b = self.beliefs
        u = self.uncertainty
        return {
            st: b[st] + a * u
            for st, a in zip(CAUSAL_STATES_ORDER, self.base_rates)
        }

    @property
    def dirichlet_alphas(self) -> Tuple[float, float, float, float, float]:
        return tuple(r + self.W * a for r, a in zip(self.evidence_r, self.base_rates))

    def project_to_pag_endpoint(
        self,
        tau_edge: float = 0.75,
        u_max: float = 0.25,
        reverse_max: float = 0.10,
    ) -> PAGEndpoint:
        """Deterministic projection from 5-state posterior to PAG endpoint (Section 2.1)."""
        p = self.expected_probs
        u = self.uncertainty
        s1 = p[CausalAtomicState.U_TO_V]
        s2 = p[CausalAtomicState.V_TO_U]
        s3 = p[CausalAtomicState.BIDIRECTED_CONFOUNDED]
        s4 = p[CausalAtomicState.CAUSAL_AND_CONFOUNDED]
        s5 = p[CausalAtomicState.NONE]

        if u < u_max:
            if s5 > tau_edge:
                return PAGEndpoint.NONE
            if s1 > tau_edge:
                return PAGEndpoint.DIRECTED_UV
            if s2 > tau_edge:
                return PAGEndpoint.DIRECTED_VU
            if s3 > tau_edge:
                return PAGEndpoint.BIDIRECTED

        if (s1 + s3 + s4) > tau_edge and s2 < reverse_max:
            return PAGEndpoint.PARTIAL_UV
        if (s2 + s3 + s4) > tau_edge and s1 < reverse_max:
            return PAGEndpoint.PARTIAL_VU

        return PAGEndpoint.CIRCLE


# ============================================================
# 2. rMAP Separate Prior-Likelihood Storage & Moment Matching
# ============================================================
@dataclass
class RMAPBinaryEdgeState:
    """Exact two-component rMAP Beta-Binomial updater with moment-matched Subjective Logic view."""

    alpha_lit: float
    beta_lit: float
    w_vague: float = 0.30
    alpha_vague: float = 1.0
    beta_vague: float = 1.0
    W: float = 2.0
    base_rate: float = 0.5
    emp_k: float = 0.0
    emp_n: float = 0.0

    def __post_init__(self) -> None:
        if self.alpha_lit <= 0 or self.beta_lit <= 0:
            raise ValueError("alpha_lit and beta_lit must be > 0")
        if self.alpha_vague <= 0 or self.beta_vague <= 0:
            raise ValueError("alpha_vague and beta_vague must be > 0")
        if not (0.0 < self.w_vague < 1.0):
            raise ValueError("w_vague must be strictly in (0, 1)")
        if self.emp_k < 0 or self.emp_n < 0 or self.emp_k > self.emp_n + 1e-9:
            raise ValueError("Invalid empirical sufficient statistics: require 0 <= emp_k <= emp_n")

    def add_empirical_evidence(self, k: float, n: float, grade_weight: float = 1.0) -> None:
        if k < 0 or n < 0 or k > n + 1e-9 or grade_weight <= 0:
            raise ValueError(f"Invalid empirical evidence: k={k}, n={n}, grade_weight={grade_weight}")
        self.emp_k += k * grade_weight
        self.emp_n += n * grade_weight

    def compute_posterior(self) -> Dict[str, float]:
        k, n = self.emp_k, self.emp_n
        log_ml_lit = float(
            betaln(self.alpha_lit + k, self.beta_lit + n - k)
            - betaln(self.alpha_lit, self.beta_lit)
        )
        log_ml_v = float(
            betaln(self.alpha_vague + k, self.beta_vague + n - k)
            - betaln(self.alpha_vague, self.beta_vague)
        )

        log_bf_conflict = log_ml_v - log_ml_lit
        bf_conflict = float(np.exp(np.clip(log_bf_conflict, -50.0, 50.0)))

        log_num = math.log(1.0 - self.w_vague) + log_ml_lit
        log_den = float(logsumexp([log_num, math.log(self.w_vague) + log_ml_v]))
        w_lit_post = math.exp(log_num - log_den)

        a1, b1 = self.alpha_lit + k, self.beta_lit + n - k
        a2, b2 = self.alpha_vague + k, self.beta_vague + n - k
        mu1 = a1 / (a1 + b1)
        var1 = (a1 * b1) / (((a1 + b1) ** 2) * (a1 + b1 + 1.0))
        mu2 = a2 / (a2 + b2)
        var2 = (a2 * b2) / (((a2 + b2) ** 2) * (a2 + b2 + 1.0))

        mu_mix = w_lit_post * mu1 + (1.0 - w_lit_post) * mu2
        var_mix = (
            w_lit_post * (var1 + (mu1 - mu_mix) ** 2)
            + (1.0 - w_lit_post) * (var2 + (mu2 - mu_mix) ** 2)
        )

        # Moment-matching projection to equivalent Beta -> Subjective Opinion (view only)
        kappa = max(self.W, (mu_mix * (1.0 - mu_mix) / max(var_mix, 1e-12)) - 1.0)
        a_hat = max(self.W * self.base_rate, mu_mix * kappa)
        b_hat = max(self.W * (1.0 - self.base_rate), (1.0 - mu_mix) * kappa)
        r_hat = max(0.0, a_hat - self.W * self.base_rate)
        s_hat = max(0.0, b_hat - self.W * (1.0 - self.base_rate))
        opinion = SubjectiveOpinion.from_evidence(r_hat, s_hat, W=self.W, a=self.base_rate)

        return {
            "w_lit_post": w_lit_post,
            "bf_conflict": bf_conflict,
            "posterior_mean": mu_mix,
            "posterior_var": var_mix,
            "posterior_sd": math.sqrt(max(0.0, var_mix)),
            "opinion_b": opinion.belief,
            "opinion_d": opinion.disbelief,
            "opinion_u": opinion.uncertainty,
            "opinion_a": opinion.base_rate,
            "conflict_score": opinion.conflict,
        }


# ============================================================
# 3. Dirichlet-Multinomial rMAP (Multi-Factor Proportions)
# ============================================================
def dirichlet_rmap_update(
    alpha_lit: Sequence[float] | np.ndarray,
    emp_counts: Sequence[float] | np.ndarray,
    w_vague: float = 0.30,
    alpha_vague: Optional[Sequence[float] | np.ndarray] = None,
) -> Dict[str, object]:
    """Exact two-component Dirichlet-Multinomial rMAP update for simplex proportions."""
    a_lit = np.asarray(alpha_lit, dtype=float)
    counts = np.asarray(emp_counts, dtype=float)
    if a_lit.ndim != 1 or counts.ndim != 1 or a_lit.shape != counts.shape or a_lit.size < 2:
        raise ValueError("alpha_lit and emp_counts must be 1D arrays of equal length >= 2")
    if np.any(a_lit <= 0) or np.any(counts < 0):
        raise ValueError("alpha_lit must be > 0 and emp_counts must be >= 0")
    if not (0.0 < w_vague < 1.0):
        raise ValueError("w_vague must be strictly in (0, 1)")

    a_v = np.ones_like(a_lit, dtype=float) if alpha_vague is None else np.asarray(alpha_vague, dtype=float)
    if a_v.shape != a_lit.shape or np.any(a_v <= 0):
        raise ValueError("alpha_vague must match shape of alpha_lit and be > 0")

    def log_mbeta(a: np.ndarray) -> float:
        return float(np.sum(gammaln(a)) - gammaln(np.sum(a)))

    log_ml_lit = log_mbeta(a_lit + counts) - log_mbeta(a_lit)
    log_ml_v = log_mbeta(a_v + counts) - log_mbeta(a_v)
    bf_conflict = float(np.exp(np.clip(log_ml_v - log_ml_lit, -50.0, 50.0)))

    log_num = math.log(1.0 - w_vague) + log_ml_lit
    log_den = float(logsumexp([log_num, math.log(w_vague) + log_ml_v]))
    w_lit_post = math.exp(log_num - log_den)

    post_lit = a_lit + counts
    post_v = a_v + counts
    s1, s2 = float(np.sum(post_lit)), float(np.sum(post_v))
    mean_lit = post_lit / s1
    mean_v = post_v / s2
    mean_mix = w_lit_post * mean_lit + (1.0 - w_lit_post) * mean_v

    var_lit = (mean_lit * (1.0 - mean_lit)) / (s1 + 1.0)
    var_v = (mean_v * (1.0 - mean_v)) / (s2 + 1.0)
    var_mix = (
        w_lit_post * (var_lit + (mean_lit - mean_mix) ** 2)
        + (1.0 - w_lit_post) * (var_v + (mean_v - mean_mix) ** 2)
    )

    return {
        "w_lit_post": w_lit_post,
        "bf_conflict": bf_conflict,
        "posterior_proportions": mean_mix,
        "posterior_sd": np.sqrt(np.maximum(0.0, var_mix)),
    }


# ============================================================
# 4. M1 Priority, M3 BOED (Track B), and M5 Five-State Verdict
# ============================================================
def compute_subgraph_priority(
    is_reachable: bool,
    mean_u: float,
    mean_conflict: float,
    has_anomaly: bool,
    n_stagnant: int = 0,
    eta_u: float = 0.45,
    eta_c: float = 0.35,
    eta_a: float = 0.20,
    gamma_sat: float = 0.35,
) -> float:
    """M1 cognitive tension priority score (Section 3.1)."""
    if not is_reachable:
        return 0.0
    anom = 1.0 if has_anomaly else 0.0
    base = eta_u * mean_u + eta_c * mean_conflict + eta_a * anom
    return float(base * math.exp(-gamma_sat * max(0, n_stagnant)))


def dce_choice_set_eig_bits(
    X_design: np.ndarray,
    beta_samples: np.ndarray,
    cov_post: np.ndarray,
) -> float:
    """Track B Laplace-Fisher EIG (bits) for a DCE choice set X_design (J x K)."""
    K = X_design.shape[1]
    eye_K = np.eye(K)
    eig_vals: List[float] = []
    for beta in beta_samples:
        logits = X_design @ beta
        logits = logits - np.max(logits)
        probs = np.exp(logits)
        probs = probs / np.sum(probs)
        W_mat = np.diag(probs) - np.outer(probs, probs)
        fisher = X_design.T @ W_mat @ X_design
        sign, logdet = np.linalg.slogdet(eye_K + cov_post @ fisher)
        if sign > 0:
            eig_vals.append(0.5 * float(logdet) / math.log(2.0))
    return float(np.mean(eig_vals)) if eig_vals else 0.0


def compute_relative_importance_hdi(
    beta_samples: np.ndarray,
    attr_ranges: np.ndarray,
    credible_mass: float = 0.95,
) -> List[Dict[str, float]]:
    """Convert MNL/Mixed Logit posterior samples into deterministic RI proportions + 95% HDI."""
    part_worths = np.abs(beta_samples) * attr_ranges[None, :]
    row_sums = np.sum(part_worths, axis=1, keepdims=True)
    if np.any(row_sums <= 0):
        raise ValueError("All part-worth rows must have strictly positive sum")
    ri_samples = part_worths / row_sums
    results: List[Dict[str, float]] = []
    for k in range(ri_samples.shape[1]):
        vals = np.sort(ri_samples[:, k])
        n = len(vals)
        win = max(1, min(n - 1, int(math.floor(credible_mass * n))))
        widths = vals[win:] - vals[: n - win]
        idx = int(np.argmin(widths))
        lo, hi = float(vals[idx]), float(vals[idx + win])
        results.append(
            {
                "mean_ri": float(np.mean(vals)),
                "hdi_low": lo,
                "hdi_high": hi,
                "hdi_width": hi - lo,
            }
        )
    return results


def compute_ri_ranking_stability(
    beta_samples: np.ndarray,
    attr_ranges: np.ndarray,
    top_k: int = 3,
    rope_margin: float = 0.03,
) -> Dict[str, object]:
    """Compute posterior stability probability for Top-k factor ranking (Section 3.5 Track B).

    Two adjacent factors whose posterior mean RI difference falls within ``rope_margin``
    are treated as tied (practically equivalent importance), so swaps between them do not
    penalize ranking stability.
    """
    part_worths = np.abs(beta_samples) * attr_ranges[None, :]
    row_sums = np.sum(part_worths, axis=1, keepdims=True)
    if np.any(row_sums <= 0):
        raise ValueError("All part-worth rows must have strictly positive sum")
    ri_samples = part_worths / row_sums
    k_dim = ri_samples.shape[1]
    eff_top = min(top_k, k_dim)

    mean_ri = np.mean(ri_samples, axis=0)
    modal_order = list(np.argsort(-mean_ri))
    top_indices = modal_order[:eff_top]

    # Identify pairs among top_k that are clearly separated beyond rope_margin
    strict_pairs: List[Tuple[int, int]] = []
    for pos in range(eff_top):
        higher = top_indices[pos]
        # Must beat next top factor if gap > rope_margin
        for lower in modal_order[pos + 1 :]:
            if float(mean_ri[higher] - mean_ri[lower]) > rope_margin:
                strict_pairs.append((int(higher), int(lower)))

    if not strict_pairs:
        # All factors practically tied within ROPE -> rank stability satisfied as tie
        prob = 1.0
    else:
        holds = np.ones(ri_samples.shape[0], dtype=bool)
        for hi, lo in strict_pairs:
            holds &= ri_samples[:, hi] > ri_samples[:, lo]
        prob = float(np.mean(holds))

    return {
        "top_k": eff_top,
        "modal_order": [int(i) for i in modal_order],
        "rank_stability_prob": round(prob, 4),
        "rank_stability_passed": prob >= 0.90,
        "rope_margin": rope_margin,
    }


def decide_five_state_verdict(
    paradigm: Literal["STRUCTURAL_CAUSAL", "PROPORTION_ESTIMATION"],
    posterior_probs: Dict[str, float],
    bf_best_vs_second: float,
    bf_best_vs_null: float,
    ppc_pvals_mechanistic: Dict[str, float],
    has_structured_residual: bool,
    bf_conflict_rmap: float,
    budget_remaining: float,
    min_next_cost: float,
    audit_passed: bool,
    max_ri_hdi_width: Optional[float] = None,
    effect_hdi: Optional[Tuple[float, float]] = None,
    rope: Tuple[float, float] = (-0.05, 0.05),
    alpha_anom: float = 0.01,
    tau_acc: float = 10.0,
    tau_rej: float = 10.0,
    eps: float = 0.05,
    target_ri_width: float = 0.06,
    rank_stability_ok: bool = True,
    iterations_remaining: Optional[int] = None,
) -> VerdictCode:
    """M5 Five-State Cognitive Verdict Machine (strict priority order, Section 3.5)."""
    # Priority 1: Paradigm Anomaly (prevents H0 from swallowing structured misfit)
    all_mech_fail_ppc = bool(ppc_pvals_mechanistic) and all(
        p < alpha_anom for p in ppc_pvals_mechanistic.values()
    )
    if (all_mech_fail_ppc and has_structured_residual) or (
        all_mech_fail_ppc and bf_conflict_rmap > 30.0
    ):
        return VerdictCode.PARADIGM_ANOMALY

    # Priority 2: Strict Falsification Convergence
    in_rope = effect_hdi is not None and (effect_hdi[0] >= rope[0] and effect_hdi[1] <= rope[1])
    null_wins = posterior_probs.get("H0", 0.0) > (1.0 - eps) and bf_best_vs_null < (1.0 / tau_rej)
    if in_rope or null_wins:
        return VerdictCode.CONVERGED_FALSIFIED

    # Priority 3: Support Convergence (requires independent blind audit_passed)
    non_null_keys = [k for k in posterior_probs if k != "H0"]
    if audit_passed and non_null_keys:
        best_non_null = max(non_null_keys, key=lambda k: posterior_probs[k])
        ppc_ok = ppc_pvals_mechanistic.get(best_non_null, 0.0) >= alpha_anom
        if paradigm == "STRUCTURAL_CAUSAL":
            out_of_rope = effect_hdi is None or (effect_hdi[1] < rope[0] or effect_hdi[0] > rope[1])
            if (
                posterior_probs[best_non_null] > (1.0 - eps)
                and bf_best_vs_second > tau_acc
                and ppc_ok
                and out_of_rope
            ):
                return VerdictCode.CONVERGED_SUPPORT
        elif paradigm == "PROPORTION_ESTIMATION":
            width_ok = max_ri_hdi_width is not None and max_ri_hdi_width <= target_ri_width
            if bf_best_vs_null > tau_acc and ppc_ok and width_ok and rank_stability_ok:
                return VerdictCode.CONVERGED_SUPPORT

    # Priority 4: Budget or Iteration Limit Exhausted Partial Delivery (prevents infinite loops)
    if budget_remaining <= 0 or budget_remaining < min_next_cost or (iterations_remaining is not None and iterations_remaining <= 0):
        return VerdictCode.BUDGET_EXHAUSTED_PARTIAL

    # Priority 5: Inconclusive -> Continue to M3
    return VerdictCode.INCONCLUSIVE_CONTINUE


# ============================================================
# 5. V3 CS-Native Literature Evidence, Empirical Strength & PAG Math Judge
# ============================================================
SOURCE_TIER_WEIGHTS: Dict[SourceTier, float] = {
    SourceTier.PEER_REVIEWED: 0.85,
    SourceTier.PREPRINT: 0.65,
    SourceTier.GREY_LITERATURE: 0.35,
}

READING_DEPTH_WEIGHTS: Dict[ReadingDepth, float] = {
    ReadingDepth.FULL_TEXT_CHUNKED: 1.00,
    ReadingDepth.FULL_TEXT: 1.00,
    ReadingDepth.SECTION_SELECTIVE: 0.75,
    ReadingDepth.ABSTRACT_ONLY: 0.35,
}

STUDY_DESIGN_WEIGHTS: Dict[StudyDesign, float] = {
    StudyDesign.META_ANALYSIS_SYSTEMATIC_REVIEW: 0.95,
    StudyDesign.CONTROLLED_EXPERIMENT: 0.85,
    StudyDesign.QUASI_EXPERIMENTAL: 0.75,
    StudyDesign.THEORETICAL_FORMAL: 0.75,
    StudyDesign.OBSERVATIONAL_EMPIRICAL: 0.65,
    StudyDesign.SIMULATION_COMPUTATIONAL: 0.55,
    StudyDesign.SURVEY_REVIEW_OPINION: 0.35,
}


def compute_universal_literature_ess(
    source_tier: SourceTier,
    study_design: StudyDesign,
    reading_depth: ReadingDepth,
    pub_year: int,
    current_year: int,
    sample_size: int = 0,
    domain_match: float = 0.8,
    tau0: float = 2.0,
    lambda_time: float = 0.18,
    ess_max_single: float = 2.0,
) -> Tuple[float, float, float, float]:
    """Cross-disciplinary deterministic literature evidence weight (tier × design × depth × recency).

    Returns (combined_quality_weight, depth_weight, gamma_discount, ess_single).
    """
    if not (0.0 < domain_match <= 1.0):
        raise ValueError(f"domain_match must be in (0, 1], got {domain_match}")
    if sample_size < 0:
        raise ValueError(f"sample_size must be >= 0, got {sample_size}")
    if ess_max_single <= 0:
        raise ValueError(f"ess_max_single must be > 0, got {ess_max_single}")

    tier_w = SOURCE_TIER_WEIGHTS[source_tier]
    design_w = STUDY_DESIGN_WEIGHTS[study_design]
    quality_w = 0.45 * tier_w + 0.55 * design_w
    depth_w = READING_DEPTH_WEIGHTS[reading_depth]
    delta_t = max(0, current_year - pub_year)
    gamma = math.exp(-lambda_time * max(0.0, float(delta_t) - tau0)) * domain_match
    n_boost = min(1.35, 1.0 + 0.05 * math.log2(1.0 + sample_size)) if sample_size > 0 else 1.0
    ess = min(ess_max_single, quality_w * depth_w * gamma * 1.8 * n_boost)
    return quality_w, depth_w, gamma, ess


def compute_cs_literature_evidence(
    source_tier: SourceTier,
    reading_depth: ReadingDepth,
    pub_year: int,
    current_year: int,
    domain_match: float = 0.8,
    tau0: float = 2.0,
    lambda_time: float = 0.18,
    ess_max_single: float = 1.5,
) -> Tuple[float, float, float, float]:
    """Compute (tier_weight, depth_weight, gamma_discount, ess_single) for CS literature.

    Full-text distilled papers carry full reading weight (1.0); abstract-only items are
    explicitly discounted (0.35) so shallow skimming can never masquerade as deep reading.
    """
    if not (0.0 < domain_match <= 1.0):
        raise ValueError(f"domain_match must be in (0, 1], got {domain_match}")
    tier_w = SOURCE_TIER_WEIGHTS[source_tier]
    depth_w = READING_DEPTH_WEIGHTS[reading_depth]
    delta_t = max(0, current_year - pub_year)
    gamma = math.exp(-lambda_time * max(0.0, float(delta_t) - tau0)) * domain_match
    ess = min(ess_max_single, tier_w * depth_w * gamma * 1.6)
    return tier_w, depth_w, gamma, ess


def compute_cs_empirical_evidence_strength(
    effect_delta: float,
    stability_score: float = 0.85,
    n_replicates: int = 3,
    supported: bool = True,
    is_in_silico: bool = False,
) -> Tuple[float, float, Tuple[float, float, float, float, float]]:
    """Deterministically map CS experimental measurement into standardized (delta_r, delta_s, causal_r_delta).

    Controlled empirical experiments naturally scale above the cold-start literature cap (2.0),
    whereas in-silico/proxy simulations are bounded lower and kept strictly in the proxy ledger.
    """
    if not (0.0 <= stability_score <= 1.0):
        raise ValueError(f"stability_score must be in [0, 1], got {stability_score}")
    if n_replicates < 1:
        raise ValueError(f"n_replicates must be >= 1, got {n_replicates}")

    mag = min(2.0, abs(float(effect_delta)) * 4.0) if abs(effect_delta) > 0 else 0.5
    rep_factor = math.log2(1.0 + float(n_replicates))
    base_strength = max(0.25, mag * max(0.15, stability_score) * rep_factor)
    if is_in_silico:
        strength = min(4.0, base_strength * 0.65)
    else:
        strength = min(16.0, base_strength * 1.5)

    if supported:
        delta_r = round(strength, 6)
        delta_s = round(strength * (1.0 - stability_score) * 0.25, 6)
        r_vec = (round(strength, 6), 0.0, 0.0, round(delta_s * 0.5, 6), 0.0)
    else:
        delta_r = round(strength * (1.0 - stability_score) * 0.25, 6)
        delta_s = round(strength, 6)
        r_vec = (0.0, 0.0, round(delta_r * 0.5, 6), 0.0, round(strength, 6))
    return delta_r, delta_s, r_vec


def evaluate_pag_edge_math(
    alpha_lit: float,
    beta_lit: float,
    emp_k: float,
    emp_n: float,
    sim_k: float = 0.0,
    sim_n: float = 0.0,
    w_vague: float = 0.30,
    alpha_vague: float = 1.0,
    beta_vague: float = 1.0,
    causal_r_vec: Tuple[float, float, float, float, float] = (0.8, 0.0, 0.4, 0.4, 0.2),
    current_endpoint: PAGEndpoint = PAGEndpoint.PARTIAL_UV,
    force_m0_skeleton: bool = False,
    u_min_m0: float = 0.50,
    u_confirm_max: float = 0.25,
    b_confirm_min: float = 0.70,
    c_confirm_max: float = 0.20,
    c_split_min: float = 0.35,
    bf_conflict_tag_min: float = 20.0,
) -> Dict[str, object]:
    """Frozen deterministic math judge for T1 PAG edges (no LLM or manual override).

    Authority order: EMPIRICAL (emp_n > 0) > IN_SILICO (sim_n > 0) > LITERATURE_ONLY.
    In-silico/literature evidence can never promote a PAG endpoint to confirmed '->' or refuted 'x'.
    """
    if not force_m0_skeleton and emp_n > 0:
        active_k, active_n = emp_k, emp_n
        scope = EvidenceScope.EMPIRICAL
    elif not force_m0_skeleton and sim_n > 0:
        active_k, active_n = sim_k, sim_n
        scope = EvidenceScope.IN_SILICO
    else:
        active_k, active_n = 0.0, 0.0
        scope = EvidenceScope.LITERATURE_ONLY

    rmap = RMAPBinaryEdgeState(
        alpha_lit=alpha_lit,
        beta_lit=beta_lit,
        w_vague=w_vague,
        alpha_vague=alpha_vague,
        beta_vague=beta_vague,
        emp_k=active_k,
        emp_n=active_n,
    )
    post = rmap.compute_posterior()

    if force_m0_skeleton or scope == EvidenceScope.LITERATURE_ONLY:
        ess_cap = compute_m0_init_ess_cap(u_min=u_min_m0, W=2.0)
        lit_r = max(0.0, alpha_lit - 1.0)
        lit_s = max(0.0, beta_lit - 1.0)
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

    # Deterministic PAG endpoint verdict
    if force_m0_skeleton or scope == EvidenceScope.LITERATURE_ONLY:
        projected = (
            current_endpoint
            if current_endpoint in (PAGEndpoint.PARTIAL_UV, PAGEndpoint.PARTIAL_VU, PAGEndpoint.CIRCLE)
            else PAGEndpoint.PARTIAL_UV
        )
    elif scope == EvidenceScope.IN_SILICO:
        # Simulation can tighten orientation uncertainty up to PARTIAL_UV/PARTIAL_VU/CIRCLE, never confirmed '->'
        multi = MultinomialCausalOpinion(evidence_r=causal_r_vec)
        raw_proj = multi.project_to_pag_endpoint()
        if raw_proj == PAGEndpoint.DIRECTED_UV:
            projected = PAGEndpoint.PARTIAL_UV
        elif raw_proj == PAGEndpoint.DIRECTED_VU:
            projected = PAGEndpoint.PARTIAL_VU
        elif raw_proj in (PAGEndpoint.NONE, PAGEndpoint.REFUTED):
            projected = PAGEndpoint.CIRCLE
        else:
            projected = raw_proj
    else:
        # Real EMPIRICAL authority: frozen math decides confirmation, refutation, or confounding
        multi = MultinomialCausalOpinion(evidence_r=causal_r_vec)
        raw_proj = multi.project_to_pag_endpoint()
        if opinion_u < u_confirm_max and opinion_d > b_confirm_min and conflict_score < c_confirm_max:
            projected = PAGEndpoint.REFUTED
        elif opinion_u < u_confirm_max and opinion_b > b_confirm_min and conflict_score < c_confirm_max:
            projected = raw_proj if raw_proj in (PAGEndpoint.DIRECTED_UV, PAGEndpoint.DIRECTED_VU, PAGEndpoint.BIDIRECTED) else PAGEndpoint.DIRECTED_UV
        else:
            projected = raw_proj

    recommend_regime_split = bool(conflict_score >= c_split_min)
    conflicts_local_literature = bool(post["bf_conflict"] > bf_conflict_tag_min)

    return {
        "pag_endpoint": projected,
        "evidence_scope": scope,
        "opinion_b": round(float(opinion_b), 6),
        "opinion_d": round(float(opinion_d), 6),
        "opinion_u": round(float(opinion_u), 6),
        "opinion_a": round(float(post["opinion_a"]), 6),
        "conflict_score": round(float(conflict_score), 6),
        "bf_conflict": round(float(post["bf_conflict"]), 6),
        "w_lit_post": round(float(post["w_lit_post"]), 6),
        "recommend_regime_split": recommend_regime_split,
        "conflicts_local_literature": conflicts_local_literature,
    }
