"""Module 5 (M5): Independent Audit, Single-Claim Blind Verifier & Five-State Verdict Machine."""

from rsi.m5.auditor import SingleClaimBlindAuditor
from rsi.m5.pipeline import (
    AuditStore,
    M5AuditRefinementPipeline,
    UnsignedTelemetryError,
    compute_bayesian_model_update,
)
from rsi.m5.schemas import (
    AtomicClaim,
    BlindAuditReport,
    ClaimAuditVerdict,
    ExplanationDraft,
    M5AuditOutcome,
    M5RunRequest,
    NextRouteAction,
)

__all__ = [
    "AtomicClaim",
    "AuditStore",
    "BlindAuditReport",
    "ClaimAuditVerdict",
    "ExplanationDraft",
    "M5AuditOutcome",
    "M5AuditRefinementPipeline",
    "M5RunRequest",
    "NextRouteAction",
    "SingleClaimBlindAuditor",
    "UnsignedTelemetryError",
    "compute_bayesian_model_update",
]
