"""Pydantic schemas for M4 Isolated Empirical Execution & Host-Signed Telemetry."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, List, Literal, Optional, Tuple
from uuid import uuid4

from pydantic import BaseModel, Field

from rsi.m3.schemas import EmpiricalChannelType
from rsi.types import EvidenceScope


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class GuardCheckOutcome(BaseModel):
    check_name: str
    passed: bool
    detail: str = ""


class RIEstimateItem(BaseModel):
    factor_name: str
    mean_ri: float
    hdi_low: float
    hdi_high: float
    hdi_width: float


class SignedEmpiricalTelemetry(BaseModel):
    """Tamper-proof host-signed empirical execution telemetry written directly by Anchor layer."""

    telemetry_id: str = Field(default_factory=lambda: f"tel_{uuid4().hex[:10]}")
    project_id: str
    protocol_id: str
    protocol_hash: str
    hypothesis_set_id: str
    preregistration_hash: str
    channel: EmpiricalChannelType
    evidence_scope: EvidenceScope = EvidenceScope.EMPIRICAL
    status: Literal["EXECUTED", "PROTOCOL_INFEASIBLE"]
    infeasible_reason: Optional[str] = None
    dataset_id: Optional[str] = None
    dataset_sha256: Optional[str] = None
    n_train: int = 0
    n_holdout: int = 0
    seeds_used: List[int] = Field(default_factory=list)
    guard_checks: List[GuardCheckOutcome] = Field(default_factory=list)
    cost_spent: float = 0.0
    # Deterministic statistical outputs on holdout/out-of-sample split
    per_hypothesis_log_likelihoods: Dict[str, float] = Field(default_factory=dict)
    ppc_pvals_mechanistic: Dict[str, float] = Field(default_factory=dict)
    has_structured_residual: bool = False
    ri_estimates: List[RIEstimateItem] = Field(default_factory=list)
    max_ri_hdi_width: Optional[float] = None
    top3_rank_stability_prob: Optional[float] = None
    rank_stability_passed: bool = True
    effect_hdi: Optional[Tuple[float, float]] = None
    empirical_edge_updates: Dict[str, Dict[str, Any]] = Field(default_factory=dict)
    empirical_proportion_counts: List[float] = Field(default_factory=list)
    metrics: Dict[str, Any] = Field(default_factory=dict)
    executed_at: str = Field(default_factory=_utc_now)
    host_signature_hash: str = ""


class M4RunRequest(BaseModel):
    protocol_id: Optional[str] = None
    dataset_id: Optional[str] = None
    seeds: List[int] = Field(default_factory=lambda: [42, 43, 44, 45, 46], min_length=1, max_length=16)
