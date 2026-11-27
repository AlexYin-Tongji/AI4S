"""Pydantic schemas for M1 Problem Framing & Local Subgraph Activation (M1 -> M2 contract)."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Dict, List, Literal, Optional
from uuid import uuid4

from pydantic import BaseModel, Field

from rsi.types import ResearchParadigm


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class M1EntryReason(str, Enum):
    NORMAL_ADVANCE = "NORMAL_ADVANCE"
    ANOMALY_REENTRY = "ANOMALY_REENTRY"
    FALSIFIED_REFRAME = "FALSIFIED_REFRAME"
    CHANNEL_FALLBACK = "CHANNEL_FALLBACK"


class TriggerMode(str, Enum):
    HIGH_UNCERTAINTY_BLIND_SPOT = "HIGH_UNCERTAINTY_BLIND_SPOT"
    HIGH_CONFLICT_MODERATOR_SPLIT = "HIGH_CONFLICT_MODERATOR_SPLIT"
    PARADIGM_ANOMALY_RECOVERY = "PARADIGM_ANOMALY_RECOVERY"
    GENERAL_REFINEMENT = "GENERAL_REFINEMENT"


class ConvergenceTrack(str, Enum):
    STRUCTURAL_CAUSAL = "STRUCTURAL_CAUSAL"
    PROPORTION_ESTIMATION = "PROPORTION_ESTIMATION"


class TensionBreakdown(BaseModel):
    """Deterministic cognitive tension score components (Section 3.1)."""

    is_reachable: bool
    mean_u: float
    mean_conflict: float
    has_anomaly: bool
    n_stagnant: int
    priority_score: float


class CandidateSubgraph(BaseModel):
    """Candidate local subgraph or parameter cluster extracted deterministically from T1/T2."""

    subgraph_id: str
    title: str
    kind: Literal["PARAMETER_CLUSTER", "MECHANISM_CLUSTER", "CONFLICT_MODERATOR", "ANOMALY_SUBGRAPH", "CAUSAL_LOCAL"]
    node_ids: List[str]
    edge_ids: List[str] = Field(default_factory=list)
    target_cluster_id: Optional[str] = None
    related_conflict_ids: List[str] = Field(default_factory=list)
    related_anomaly_ids: List[str] = Field(default_factory=list)
    suspected_moderators: List[str] = Field(default_factory=list)
    trigger_mode: TriggerMode
    tension: TensionBreakdown


class T3EvidenceBrief(BaseModel):
    """Compact quarantined T3 evidence summary passed from M1 to M2 (M2 has no direct T3 access)."""

    source_id: str
    title: str
    pub_year: int
    grade: str
    ess_single: float
    recall_score: float
    ppr_score: float
    matched_triples: List[str] = Field(default_factory=list)
    boundary_tags: Dict[str, str] = Field(default_factory=dict)


class T3AwakeningReport(BaseModel):
    """Audit trail of on-demand sparse T3 awakening (hard-capped to 3-5 items)."""

    awakened: bool
    reason: str
    query_used: str = ""
    top_k_requested: int = 0
    briefs: List[T3EvidenceBrief] = Field(default_factory=list)


class LLMProblemFrameDraft(BaseModel):
    """Structured framing proposal produced by P-LLM before deterministic anchor validation."""

    problem_statement: str
    minimal_sufficient_node_ids: List[str] = Field(default_factory=list)
    minimal_sufficient_edge_ids: List[str] = Field(default_factory=list)
    suspected_latent_moderators: List[str] = Field(default_factory=list)
    recommended_channel: str = ""
    framing_rationale: str = ""


class HumanDataRequest(BaseModel):
    """Raised when M4 channel fallbacks exhaust all currently available empirical channels."""

    reason: str
    exhausted_channels: List[str]
    requested_data_description: str


class M1RunRequest(BaseModel):
    """Input configuration for executing one M1 Problem Framing pass."""

    entry_reason: M1EntryReason = M1EntryReason.NORMAL_ADVANCE
    infeasible_channels: List[str] = Field(default_factory=list)
    force_subgraph_id: Optional[str] = None
    t3_top_k: int = Field(default=4, ge=1, le=5)
    notes: str = ""


class InquiryObjective(BaseModel):
    """Frozen M1 -> M2 handoff contract defining the exact scoped local scientific sub-problem."""

    objective_id: str = Field(default_factory=lambda: f"obj_{uuid4().hex[:10]}")
    project_id: str
    round_index: int
    entry_reason: M1EntryReason
    research_paradigm: ResearchParadigm
    convergence_track: ConvergenceTrack
    selected_subgraph_id: str
    selected_subgraph_title: str
    trigger_mode: TriggerMode
    tension_breakdown: TensionBreakdown
    problem_statement: str
    framing_rationale: str
    minimal_sufficient_node_ids: List[str]
    minimal_sufficient_edge_ids: List[str]
    minimal_subgraph_mermaid: str
    target_parameter_cluster_id: Optional[str] = None
    suspected_latent_moderators: List[str] = Field(default_factory=list)
    allowed_empirical_channels: List[str] = Field(default_factory=list)
    recommended_channel: Optional[str] = None
    attached_dataset_ids: List[str] = Field(default_factory=list)
    precision_targets: Dict[str, float] = Field(default_factory=dict)
    t3_awakening: T3AwakeningReport
    t3_evidence_briefs: List[T3EvidenceBrief] = Field(default_factory=list)
    t0_review_alert: bool = False
    t0_review_reason: Optional[str] = None
    human_data_request: Optional[HumanDataRequest] = None
    candidate_rankings: List[CandidateSubgraph] = Field(default_factory=list)
    created_at: str = Field(default_factory=_utc_now)
    objective_hash: str = ""
