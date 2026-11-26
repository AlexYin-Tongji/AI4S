"""Pydantic schemas for M2 Candidate Hypothesis Generation, Sandbox Check, Dedup, and Preregistration."""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field

from rsi.kb.models import FalsifiablePrediction, HypothesisSet
from rsi.types import HypothesisRole


class HypothesisDraftItem(BaseModel):
    """Single candidate hypothesis produced by M2 generator before T2 SHA-256 locking."""

    hid: str
    role: HypothesisRole
    summary: str
    prior_weight: float = Field(ge=0.05, le=0.90)
    falsifiable_predictions: List[FalsifiablePrediction] = Field(default_factory=list)
    auxiliary_assumptions: List[str] = Field(default_factory=list)
    baseline_marginals: Dict[str, Any] = Field(default_factory=dict)
    model_program_code: str


class HypothesisSetDraft(BaseModel):
    """Structured P-LLM output proposing H0 + >=2 mutually exclusive competing mechanisms."""

    competing_hypotheses: List[HypothesisDraftItem]
    design_notes: str = ""


class SandboxCheckResult(BaseModel):
    """Outcome of network-free, data-free AST & prior predictive self-check sandbox."""

    hid: str
    passed: bool
    ast_ok: bool
    runtime_ok: bool
    error: str = ""
    probe_predictive_dist: List[float] = Field(default_factory=list)
    program_sha256: str = ""


class CandidateDedupCheck(BaseModel):
    hid: str
    role: HypothesisRole
    max_semantic_cosine: float = 0.0
    closest_hist_hid: Optional[str] = None
    min_probe_js_bits: Optional[float] = None
    passed: bool = True
    reason: str = ""


class DedupReport(BaseModel):
    """Prior-shift deduplication gate & intra-set distinguishability report (Section 3.2)."""

    all_passed: bool
    tau_sim: float = 0.88
    tau_pred: float = 0.05
    candidate_checks: List[CandidateDedupCheck] = Field(default_factory=list)
    pairwise_js_matrix: Dict[str, Dict[str, float]] = Field(default_factory=dict)
    warnings: List[str] = Field(default_factory=list)


class CritiqueFinding(BaseModel):
    candidate_alias: str
    severity: Literal["LOW", "MEDIUM", "HIGH"]
    category: Literal[
        "UNFALSIFIABLE",
        "STRAWMAN_H0",
        "MISSING_MODERATOR",
        "HIDDEN_ASSUMPTION",
        "NON_DISTINGUISHABLE",
    ]
    message: str
    suggestion: str


class AdversarialCritiqueDraft(BaseModel):
    verdict: Literal["PASS", "MINOR_NOTES", "MAJOR_REVISION_REQUIRED"]
    findings: List[CritiqueFinding] = Field(default_factory=list)
    summary: str = ""


class AdversarialCritiqueReport(BaseModel):
    """Clean-context anonymous adversarial critique archived with preregistration."""

    verdict: Literal["PASS", "MINOR_NOTES", "MAJOR_REVISION_REQUIRED"]
    findings: List[CritiqueFinding] = Field(default_factory=list)
    alias_map: Dict[str, str] = Field(default_factory=dict)
    summary: str = ""


class M2RunRequest(BaseModel):
    objective_id: Optional[str] = None
    supersedes_id: Optional[str] = None
    tau_sim: float = Field(default=0.88, gt=0.0, lt=1.0)
    tau_pred: float = Field(default=0.05, ge=0.0, le=1.0)
    enable_adversary: bool = True
    max_revision_rounds: int = Field(default=1, ge=0, le=3)
    notes: str = ""


class PreregisteredHypothesisPackage(BaseModel):
    """Frozen M2 -> M3 handoff contract containing locked SHA-256 HypothesisSet & audit reports."""

    project_id: str
    parent_objective_id: str
    parent_objective_hash: str
    hypothesis_set: HypothesisSet
    sandbox_results: List[SandboxCheckResult]
    dedup_report: DedupReport
    critique_report: AdversarialCritiqueReport
    revision_rounds_used: int = 0
    model_files: Dict[str, str] = Field(default_factory=dict)
