"""Context-aware Prior-Shift Deduplication Gate (Section 3.2: Cosine < tau_sim OR JS > tau_pred)."""

from __future__ import annotations

import math
from collections import Counter
from typing import Dict, List, Optional, Sequence

from rsi.kb.models import HypothesisSet
from rsi.anchor.probe_response import joint_probe_distribution
from rsi.kb.t3_cold_pool import _cosine_counter, _tokenize_bilingual
from rsi.m2.schemas import CandidateDedupCheck, DedupReport, HypothesisDraftItem, PriorProbeDesign
from rsi.types import HypothesisRole


def semantic_cosine_bilingual(text_a: str, text_b: str) -> float:
    va = Counter(_tokenize_bilingual(text_a))
    vb = Counter(_tokenize_bilingual(text_b))
    return float(_cosine_counter(va, vb))


def jensen_shannon_divergence_bits(p: Sequence[float], q: Sequence[float]) -> float:
    """Base-2 Jensen-Shannon divergence in [0, 1] bits between two discrete distributions."""
    if not p or not q or len(p) != len(q):
        return 1.0
    eps = 1e-12
    sp = sum(max(0.0, float(x)) for x in p) or 1.0
    sq = sum(max(0.0, float(x)) for x in q) or 1.0
    pn = [max(eps, float(x) / sp) for x in p]
    qn = [max(eps, float(x) / sq) for x in q]
    # Re-normalize after eps floor
    spn, sqn = sum(pn), sum(qn)
    pn = [x / spn for x in pn]
    qn = [x / sqn for x in qn]
    m = [0.5 * (a + b) for a, b in zip(pn, qn)]

    kl_pm = sum(a * math.log2(a / c) for a, c in zip(pn, m) if a > 0)
    kl_qm = sum(b * math.log2(b / c) for b, c in zip(qn, m) if b > 0)
    return max(0.0, min(1.0, 0.5 * (kl_pm + kl_qm)))


def _hypothesis_text(summary: str, assumptions: List[str], predictions: List[str]) -> str:
    return " ".join([summary, *assumptions, *predictions])


class PriorShiftDeduplicator:
    """Enforces Section 3.2 dual novelty criterion against historical T2 hypotheses + intra-set check."""

    def __init__(self, tau_sim: float = 0.88, tau_pred: float = 0.05) -> None:
        self.tau_sim = tau_sim
        self.tau_pred = tau_pred

    def evaluate(
        self,
        candidates: List[HypothesisDraftItem],
        probe_dists: Dict[str, List[float]],
        historical_sets: List[HypothesisSet],
        probe: Optional[PriorProbeDesign] = None,
    ) -> DedupReport:
        # Flatten historical competing mechanism hypotheses (skip NULL_BASELINE)
        hist_mechs = []
        for hs in historical_sets:
            saved = hs.dedup_summary.get("probe")
            same_probe = (probe is None or bool(saved) and PriorProbeDesign.model_validate(saved) == probe)
            hist_mechs.extend((h, same_probe) for h in hs.competing_hypotheses
                              if h.role == HypothesisRole.COMPETING_MECHANISM)
        mode = probe.response_mode if probe else "categorical"

        def distance(left, right):
            return jensen_shannon_divergence_bits(joint_probe_distribution(left,mode),
                                                  joint_probe_distribution(right,mode))

        checks: List[CandidateDedupCheck] = []
        warnings: List[str] = []
        all_passed = True

        for cand in candidates:
            if cand.role == HypothesisRole.NULL_BASELINE:
                checks.append(
                    CandidateDedupCheck(
                        hid=cand.hid,
                        role=cand.role,
                        passed=True,
                        reason="NULL_BASELINE (H0) exempt from historical novelty dedup",
                    )
                )
                continue

            if not hist_mechs:
                checks.append(
                    CandidateDedupCheck(
                        hid=cand.hid,
                        role=cand.role,
                        max_semantic_cosine=0.0,
                        min_probe_js_bits=None,
                        passed=True,
                        reason="No historical mechanisms in T2; first-round novel",
                    )
                )
                continue

            cand_text = _hypothesis_text(
                cand.summary,
                cand.auxiliary_assumptions,
                [f"{p.metric} {p.severe_falsification_rule}" for p in cand.falsifiable_predictions],
            )
            cand_dist = probe_dists.get(cand.hid, [])

            max_cos = 0.0
            closest_hid: Optional[str] = None
            min_js: Optional[float] = None

            matches = []
            for hist, same_probe in hist_mechs:
                hist_text = _hypothesis_text(
                    hist.summary,
                    hist.auxiliary_assumptions,
                    [f"{p.metric} {p.severe_falsification_rule}" for p in hist.falsifiable_predictions],
                )
                cos_val = semantic_cosine_bilingual(cand_text, hist_text)
                if cos_val >= max_cos:
                    max_cos = cos_val
                    closest_hid = hist.hid

                js_val = None
                if same_probe and cand_dist and hist.probe_predictive_dist and len(cand_dist) == len(hist.probe_predictive_dist):
                    js_val = distance(cand_dist, hist.probe_predictive_dist)
                    min_js = js_val if min_js is None else min(min_js, js_val)
                if cos_val >= self.tau_sim and (js_val is None or js_val <= self.tau_pred):
                    matches.append(hist.hid)

            semantically_novel = max_cos < self.tau_sim
            passed = not matches

            if not passed:
                all_passed = False
                reason = (
                    f"DUPLICATE_REJECTED: max_cos={max_cos:.3f} (>= {self.tau_sim}) "
                    f"AND min_js={min_js if min_js is not None else 0.0:.4f} (<= {self.tau_pred}) "
                    f"vs historical {', '.join(matches)} (only identical probes are comparable)"
                )
            elif semantically_novel:
                reason = f"Passed: semantically novel (max_cos={max_cos:.3f} < {self.tau_sim})"
            else:
                reason = (
                    "Passed: each semantically similar historical mechanism is predictively distinct "
                    "under the same probe"
                )

            checks.append(
                CandidateDedupCheck(
                    hid=cand.hid,
                    role=cand.role,
                    max_semantic_cosine=round(max_cos, 4),
                    closest_hist_hid=closest_hid,
                    min_probe_js_bits=round(min_js, 4) if min_js is not None else None,
                    passed=passed,
                    reason=reason,
                )
            )

        # Intra-set pairwise JS matrix (diagnostics for M3 distinguishability)
        matrix: Dict[str, Dict[str, float]] = {}
        hids = [c.hid for c in candidates]
        for hi in hids:
            matrix[hi] = {}
            for hj in hids:
                if hi == hj:
                    matrix[hi][hj] = 0.0
                else:
                    pi = probe_dists.get(hi, [])
                    pj = probe_dists.get(hj, [])
                    js = distance(pi,pj) if pi and pj else 0.0
                    matrix[hi][hj] = round(js, 4)
                    if hi < hj and js < 0.005:
                        warnings.append(
                            f"Low probe distinguishability between '{hi}' and '{hj}' (JS={js:.4f} bits)"
                        )

        return DedupReport(
            probe=probe,
            all_passed=all_passed,
            tau_sim=self.tau_sim,
            tau_pred=self.tau_pred,
            candidate_checks=checks,
            pairwise_js_matrix=matrix,
            warnings=warnings,
        )
