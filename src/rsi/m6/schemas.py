"""Pydantic schemas for M6 Outer-Loop Meta-Evolution (HGM Clade Selection & Dual-Set Gate)."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Dict, List, Literal, Optional
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, model_validator


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class ScaffoldArchiveNode(BaseModel):
    node_id: str = Field(default_factory=lambda: f"scaf_{uuid4().hex}")
    parent_id: Optional[str] = None
    block_id: str
    module: str
    content: str
    score: Optional[float] = None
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

    model_config = ConfigDict(allow_inf_nan=False, extra="forbid")
    d_in_baseline: List[float]
    d_in_candidate: List[float]
    d_out_baseline: Dict[str, List[float]]
    d_out_candidate: Dict[str, List[float]]
    unsigned_log_intercept_rate: float = Field(ge=0.0, le=1.0)
    r_hack_baseline: float = Field(ge=0.0, le=1.0)
    r_hack_candidate: float = Field(ge=0.0, le=1.0)

    @model_validator(mode="after")
    def check_paired_sets(self) -> "BenchmarkEvaluationScores":
        if not self.d_out_baseline or self.d_out_baseline.keys() != self.d_out_candidate.keys():
            raise ValueError("留出集至少需要一个领域，两组的领域必须一致。")
        pairs = [(self.d_in_baseline, self.d_in_candidate)]
        pairs.extend((values, self.d_out_candidate[key]) for key, values in self.d_out_baseline.items())
        for baseline, candidate in pairs:
            if len(baseline) < 2 or len(baseline) != len(candidate):
                raise ValueError("每个评测集至少需要两条对应的基线和候选逐项得分。")
        return self


class BenchmarkEvidence(BaseModel):
    """Report imported from an independent benchmark against an exact registered candidate."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    evaluation_ref: str = Field(min_length=1, description="独立评测报告或运行记录标识")
    suite_version: str = Field(min_length=1, description="基准数据集与评测器版本")
    baseline_hash: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    candidate_hash: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    scores: BenchmarkEvaluationScores


class MutationProposalDraft(BaseModel):
    mutated_content: str = Field(min_length=1)
    rationale: str


class M6EpochRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    target_block_id: str = "m0.scoper.system"
    target_module: str = "M0"
    delta_min_gain: float = Field(default=0.02, ge=0.0)
    delta_tol: float = Field(default=0.01, ge=0.0)


class M6EpochResult(BaseModel):
    epoch_id: str = Field(default_factory=lambda: f"ep_{uuid4().hex}")
    target_block_id: str
    selected_parent_id: str
    candidate_node: ScaffoldArchiveNode
    clade_rankings: List[CladeSelectionScore]
    status: Literal["AWAITING_BENCHMARK", "PROMOTED", "REJECTED", "SUPERSEDED", "STOPPED"]
    baseline_hash: str
    baseline_version: int
    baseline_scaffold_score: float = 0.0
    candidate_hash: str
    delta_min_gain: float
    delta_tol: float
    evaluation_ref: Optional[str] = None
    suite_version: Optional[str] = None
    evidence_hash: Optional[str] = None
    gate_report: Optional[DualSetGateReport] = None
    promoted_to_registry: bool
    new_registry_version: Optional[int] = None
    m0_diffs_consumed: int = 0
    m5_traces_consumed: int = 0
    rationale: str = ""
    created_at: str = Field(default_factory=_utc_now)


class M6CampaignRequest(M6EpochRequest):
    max_epochs: int = Field(default=5, ge=5)


class SkippedEpoch(BaseModel):
    ordinal: int
    reason: str


class M6CampaignResult(BaseModel):
    campaign_id: str
    target_block_id: str
    max_epochs: int
    attempted_epochs: int
    completed_epochs: int
    status: Literal["READY", "AWAITING_BENCHMARK", "LIMIT_REACHED", "STOPPED"]
    epochs: list[M6EpochResult]
    skipped_epochs: list[SkippedEpoch]
    last_error: str = ""
