"""Pydantic schemas for M3 Empirical Design Selection & Dual-Track BOED."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, List, Literal, Optional
from uuid import uuid4

from pydantic import BaseModel, Field

from rsi.m1.schemas import ConvergenceTrack


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


EmpiricalChannelType = Literal[
    "CODE_SIM_SANDBOX",
    "OFFLINE_DATA_QUERY",
    "SURVEY_DCE_DISPATCH",
]


class EmpiricalDesignCandidate(BaseModel):
    """Candidate experimental / survey / econometric protocol proposed by M3 LLM."""

    design_id: str = Field(default_factory=lambda: f"des_{uuid4().hex[:8]}")
    title: str
    channel: EmpiricalChannelType
    description: str
    cost: float = Field(gt=0.0)
    sample_size: int = Field(gt=0)
    # J x K design matrix used by deterministic BOED EIG engine (DCE choice set or intervention probes)
    design_matrix: List[List[float]]
    pragmatic_utility: float = Field(default=0.0, ge=0.0, le=1.0)
    execution_spec: Dict[str, Any] = Field(default_factory=dict)
    rationale: str = ""


class DesignCandidateBatch(BaseModel):
    candidates: List[EmpiricalDesignCandidate]


class ScoredDesignCandidate(BaseModel):
    candidate: EmpiricalDesignCandidate
    safe: bool
    safety_reason: str = "OK"
    eig_model_bits: float = 0.0
    eig_param_bits: float = 0.0
    eig_total_bits: float = 0.0
    normalized_utility: float = 0.0
    per_hypothesis_probs: Dict[str, List[float]] = Field(default_factory=dict)


class M3RunRequest(BaseModel):
    hypothesis_set_id: Optional[str] = None
    budget_remaining: float = Field(default=100.0, gt=0.0)
    cost_beta: float = Field(default=0.5, gt=0.0, le=1.0)
    lambda_prag: float = Field(default=0.0, ge=0.0)
    prior_weights_override: Optional[Dict[str, float]] = None
    notes: str = ""


class RejectedExperimentDesigns(BaseModel):
    hypothesis_set_id: str
    all_scored_candidates: List[ScoredDesignCandidate]
    reason: str


class SignedEmpiricalProtocol(BaseModel):
    """Frozen M3 -> M4 handoff contract selected strictly by deterministic BOED engine."""

    protocol_id: str = Field(default_factory=lambda: f"proto_{uuid4().hex[:10]}")
    project_id: str
    parent_objective_id: str
    hypothesis_set_id: str
    preregistration_hash: str
    convergence_track: ConvergenceTrack
    selected_design: EmpiricalDesignCandidate
    selected_score: ScoredDesignCandidate
    all_scored_candidates: List[ScoredDesignCandidate]
    budget_remaining_before: float
    cost_beta: float = 0.5
    lambda_prag: float = 0.0
    created_at: str = Field(default_factory=_utc_now)
    protocol_hash: str = ""
