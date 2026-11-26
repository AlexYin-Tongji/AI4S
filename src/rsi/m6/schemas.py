"""Pydantic schemas for M6 Outer-Loop Meta-Evolution (HGM Clade Selection & Dual-Set Gate)."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, List, Optional
from uuid import uuid4

from pydantic import BaseModel, Field


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class ScaffoldArchiveNode(BaseModel):
    node_id: str = Field(default_factory=lambda: f"scaf_{uuid4().hex[:8]}")
    parent_id: Optional[str] = None
    block_id: str
    module: str
    content: str
    score: float
    visits: int = 0
    promoted: bool = False
    created_at: str = Field(default_factory=_utc_now)


class CladeSelectionScore(BaseModel):
    node_id: str
    block_id: str
    clade_size: int
    cmp_score: float
    ucb_bonus: float
    dup_penalty: float
    select_score: float


class DomainRegressionResult(BaseModel):
    domain: str
    mean_delta: float
    ci95_low: float
    ci95_high: float
    passed: bool


class DualSetGateReport(BaseModel):
    passed: bool
    d_in_mean_delta: float
    d_in_ci95_low: float
    d_in_ci95_high: float
    d_in_passed: bool
    d_out_results: List[DomainRegressionResult] = Field(default_factory=list)
    d_out_all_passed: bool
    unsigned_log_intercept_rate: float
    r_hack_baseline: float
    r_hack_candidate: float
    safety_veto_passed: bool
    rejection_reasons: List[str] = Field(default_factory=list)


class BenchmarkEvaluationScores(BaseModel):
    """Per-item paired benchmark scores for candidate pi' vs baseline pi_0 on D_in and D_out."""

    d_in_baseline: List[float]
    d_in_candidate: List[float]
    d_out_baseline: Dict[str, List[float]]
    d_out_candidate: Dict[str, List[float]]
    unsigned_log_intercept_rate: float = 1.0
    r_hack_baseline: float = 0.0
    r_hack_candidate: float = 0.0


class MutationProposalDraft(BaseModel):
    mutated_content: str
    rationale: str


class M6EpochRequest(BaseModel):
    target_block_id: str = "m0.scoper.system"
    target_module: str = "M0"
    delta_min_gain: float = Field(default=0.02, ge=0.0)
    delta_tol: float = Field(default=0.01, ge=0.0)
    benchmark_scores: Optional[BenchmarkEvaluationScores] = None


class M6EpochResult(BaseModel):
    epoch_id: str = Field(default_factory=lambda: f"ep_{uuid4().hex[:8]}")
    target_block_id: str
    selected_parent_id: str
    candidate_node: ScaffoldArchiveNode
    clade_rankings: List[CladeSelectionScore]
    gate_report: DualSetGateReport
    promoted_to_registry: bool
    new_registry_version: Optional[int] = None
    m0_diffs_consumed: int = 0
    rationale: str = ""
    created_at: str = Field(default_factory=_utc_now)
