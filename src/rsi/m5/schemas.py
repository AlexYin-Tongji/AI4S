"""Pydantic schemas for M5 Independent Audit, Single-Claim Blind Verifier & Five-State Verdict."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Literal, Optional
from uuid import uuid4

from pydantic import BaseModel, Field

from rsi.types import VerdictCode


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class AtomicClaim(BaseModel):
    claim_id: str
    text: str
    is_quantitative: bool = True


class ExplanationDraft(BaseModel):
    summary_markdown: str
    atomic_claims: List[AtomicClaim] = Field(default_factory=list)


class SingleClaimAuditOutput(BaseModel):
    status: Literal["SUPPORTED", "UNSUPPORTED", "CONTRADICTED"]
    cited_metric_key: str = ""
    reason: str = ""


class ClaimAuditVerdict(BaseModel):
    claim_id: str
    claim_text: str
    status: Literal["SUPPORTED", "UNSUPPORTED", "CONTRADICTED"]
    cited_metric_key: str = ""
    reason: str = ""


class BlindAuditReport(BaseModel):
    all_passed: bool
    total_claims: int
    supported_count: int
    unsupported_count: int
    contradicted_count: int
    verdicts: List[ClaimAuditVerdict] = Field(default_factory=list)
    rewrite_rounds_used: int = 0


class NextRouteAction(str, Enum):
    DELIVER_CONVERGED_SUPPORT = "DELIVER_CONVERGED_SUPPORT"
    DELIVER_FALSIFIED_OR_REFRAME = "DELIVER_FALSIFIED_OR_REFRAME"
    CONTINUE_TO_M3 = "CONTINUE_TO_M3"
    REENTER_M1_ANOMALY = "REENTER_M1_ANOMALY"
    DELIVER_BUDGET_EXHAUSTED = "DELIVER_BUDGET_EXHAUSTED"
    FALLBACK_M3_INFEASIBLE = "FALLBACK_M3_INFEASIBLE"
    FALLBACK_M1_CHANNEL = "FALLBACK_M1_CHANNEL"


class M5RunRequest(BaseModel):
    telemetry_id: Optional[str] = None
    budget_remaining: float = Field(default=80.0, ge=0.0)
    min_next_cost: float = Field(default=10.0, gt=0.0)
    max_audit_rewrites: int = Field(default=1, ge=0, le=2)
    target_ri_width: float = Field(default=0.10, gt=0.0, lt=1.0)
    prior_weights_override: Optional[Dict[str, float]] = None


class M5AuditOutcome(BaseModel):
    audit_id: str = Field(default_factory=lambda: f"aud_{uuid4().hex[:10]}")
    project_id: str
    telemetry_id: str
    hypothesis_set_id: str
    verdict: VerdictCode
    next_route: NextRouteAction
    posterior_probs: Dict[str, float] = Field(default_factory=dict)
    bf_best_vs_second: float = 1.0
    bf_best_vs_null: float = 1.0
    realized_kl_bits: float = 0.0
    max_bf_conflict_rmap: float = 1.0
    blind_audit: BlindAuditReport
    explanation_markdown: str = ""
    ace_ops_applied_count: int = 0
    anomaly_recorded_id: Optional[str] = None
    remaining_uncertainty_summary: Dict[str, Any] = Field(default_factory=dict)
    created_at: str = Field(default_factory=_utc_now)
    audit_hash: str = ""
