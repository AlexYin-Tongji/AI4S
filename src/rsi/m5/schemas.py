"""Pydantic schemas for M5 Independent Audit, Single-Claim Blind Verifier & Five-State Verdict."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Literal, Optional
from uuid import uuid4

from pydantic import BaseModel, Field
from rsi.limits import MIN_AGENT_ROUNDS

from rsi.types import EvidenceScope, VerdictCode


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
    DELIVER_SIMULATION_COMPARISON = "DELIVER_SIMULATION_COMPARISON"
    REQUEST_NEW_OBSERVATIONS = "REQUEST_NEW_OBSERVATIONS"
    DELIVER_CONVERGED_SUPPORT = "DELIVER_CONVERGED_SUPPORT"
    DELIVER_FALSIFIED_OR_REFRAME = "DELIVER_FALSIFIED_OR_REFRAME"
    CONTINUE_TO_M3 = "CONTINUE_TO_M3"
    REENTER_M1_ANOMALY = "REENTER_M1_ANOMALY"
    DELIVER_BUDGET_EXHAUSTED = "DELIVER_BUDGET_EXHAUSTED"
    FALLBACK_M3_INFEASIBLE = "FALLBACK_M3_INFEASIBLE"
    FALLBACK_M1_CHANNEL = "FALLBACK_M1_CHANNEL"
    REQUEST_HUMAN_REVIEW = "REQUEST_HUMAN_REVIEW"
    DELIVER_DESIGN_EXHAUSTED = "DELIVER_DESIGN_EXHAUSTED"
    DELIVER_ITERATION_LIMIT = "DELIVER_ITERATION_LIMIT"


class M5RunRequest(BaseModel):
    telemetry_id: Optional[str] = None
    budget_remaining: float = Field(default=80.0, ge=0.0, allow_inf_nan=False)
    min_next_cost: float = Field(default=0.0, ge=0.0, allow_inf_nan=False)
    max_audit_rewrites: int = Field(default=MIN_AGENT_ROUNDS, ge=MIN_AGENT_ROUNDS, le=20)
    target_ri_width: float = Field(default=0.10, gt=0.0, lt=1.0)
    prior_weights_override: Optional[Dict[str, float]] = None
    iterations_remaining: Optional[int] = Field(default=None, ge=0)


class M5AuditOutcome(BaseModel):
    audit_id: str = Field(default_factory=lambda: f"aud_{uuid4().hex[:10]}")
    project_id: str
    telemetry_id: str
    hypothesis_set_id: str
    verdict: VerdictCode
    evidence_scope: EvidenceScope = EvidenceScope.EMPIRICAL
    next_route: NextRouteAction
    posterior_probs: Dict[str, float] = Field(default_factory=dict)
    bf_best_vs_second: Optional[float] = None
    bf_best_vs_null: Optional[float] = None
    realized_kl_bits: float = 0.0
    max_bf_conflict_rmap: float = 1.0
    blind_audit: BlindAuditReport
    explanation_markdown: str = ""
    ace_ops_applied_count: int = 0
    anomaly_recorded_id: Optional[str] = None
    remaining_uncertainty_summary: Dict[str, Any] = Field(default_factory=dict)
    created_at: str = Field(default_factory=_utc_now)
    audit_hash: str = ""
