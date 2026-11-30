"""Domain models for L3 Research Question Discovery & Co-Scientist Hypothesis Evolution Layer."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Dict, List, Literal, Optional
from uuid import uuid4

from pydantic import BaseModel, Field

from rsi.kb.info.models import KnowledgeGap
from rsi.kb.models import ClaimRef, PAGPatchProposal, ProvenanceBundle
from rsi.types import HypothesisStatus, IssueStatus


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class QuestionTaxonomy(str, Enum):
    """Six cross-disciplinary scientific question patterns mined from L4 + L2."""

    CONTRADICTION = "CONTRADICTION"                              # Conflicting findings across papers/regimes
    MISSING_MEDIATOR = "MISSING_MEDIATOR"                        # Black-box X -> Y needing intermediate mechanism
    BOUNDARY_ASSUMPTION_FAILURE = "BOUNDARY_ASSUMPTION_FAILURE"  # Fragile assumption or failure regime
    CROSS_CLUSTER_BRIDGE = "CROSS_CLUSTER_BRIDGE"                # Mechanism in cluster A untested in cluster B
    TRADEOFF_FRONTIER = "TRADEOFF_FRONTIER"                      # Potential breakthrough on known Pareto trade-off
    CAUSAL_IDENTIFICATION_GAP = "CAUSAL_IDENTIFICATION_GAP"      # Confounded / unoriented PAG edge needing do(X)


class HypothesisRoleV3(str, Enum):
    BASELINE_NULL = "BASELINE_NULL"
    EXISTING_EXPLANATION = "EXISTING_EXPLANATION"
    NOVEL_MECHANISM = "NOVEL_MECHANISM"
    BOUNDARY_MODERATOR = "BOUNDARY_MODERATOR"


class ResearchQuestion(BaseModel):
    """Deep, evidence- and graph-anchored scientific question mined by L3."""

    question_id: str = Field(default_factory=lambda: f"rq_{uuid4().hex[:8]}")
    taxonomy: QuestionTaxonomy
    title: str
    question_statement: str
    rationale: str
    target_node_ids: List[str] = Field(default_factory=list)
    target_edge_ids: List[str] = Field(default_factory=list)
    claim_refs: List[ClaimRef] = Field(default_factory=list)
    suspected_moderators: List[str] = Field(default_factory=list)
    needs_l4_followup: bool = False
    followup_gap_hint: str = ""
    scientific_significance: float = Field(default=0.7, ge=0.0, le=1.0)
    testability_score: float = Field(default=0.7, ge=0.0, le=1.0)
    novelty_score: float = Field(default=0.7, ge=0.0, le=1.0)
    priority_score: float = Field(default=0.7, ge=0.0, le=1.0)
    status: IssueStatus = IssueStatus.OPEN
    created_at: str = Field(default_factory=_utc_now)


class HypothesisCritique(BaseModel):
    """Literature- and causal-graph-grounded peer critique of a candidate hypothesis."""

    critique_id: str = Field(default_factory=lambda: f"crt_{uuid4().hex[:8]}")
    hypothesis_id: str
    verdict: Literal["PASS", "REVISE", "REJECT"] = "PASS"
    novelty_score: float = Field(default=0.75, ge=0.0, le=1.0)
    falsifiability_score: float = Field(default=0.75, ge=0.0, le=1.0)
    methodological_rigor: float = Field(default=0.75, ge=0.0, le=1.0)
    already_tested_in_literature: bool = False
    overlapping_claim_ids: List[str] = Field(default_factory=list)
    confounder_warnings: List[str] = Field(default_factory=list)
    revision_suggestions: List[str] = Field(default_factory=list)
    summary: str = ""


class DebateMatchResult(BaseModel):
    """Single pairwise tournament debate comparing two competing hypotheses (Co-Scientist Elo)."""

    match_id: str = Field(default_factory=lambda: f"deb_{uuid4().hex[:8]}")
    question_id: str
    hypothesis_a_id: str
    hypothesis_b_id: str
    winner_id: str
    margin: Literal["clear", "narrow", "tie"] = "narrow"
    elo_delta_a: float = 0.0
    elo_delta_b: float = 0.0
    reasoning: str = ""


class EvolvedHypothesis(BaseModel):
    """Graph-anchored, critiqued, Elo-ranked, SHA-256 preregisterable scientific hypothesis."""

    hypothesis_id: str = Field(default_factory=lambda: f"hyp_{uuid4().hex[:8]}")
    question_id: str
    parent_id: Optional[str] = None
    competing_group_id: str = ""
    role: HypothesisRoleV3 = HypothesisRoleV3.NOVEL_MECHANISM
    title: str
    mechanism_statement: str
    baseline_ref: str
    formal_prediction: str = ""
    falsifiable_criteria: str
    proposed_world_patch: PAGPatchProposal
    # Auto-populated by L2 Pearl Backdoor/Collider engine when treatment & outcome are specified
    treatment_node_id: Optional[str] = None
    outcome_node_id: Optional[str] = None
    required_adjustment_set: List[str] = Field(default_factory=list)
    forbidden_colliders: List[str] = Field(default_factory=list)
    identification_method: str = ""
    # Co-Scientist tournament & proximity tracking
    elo_rating: float = 1200.0
    proximity_cluster_id: Optional[str] = None
    duplicate_of_id: Optional[str] = None
    critiques: List[HypothesisCritique] = Field(default_factory=list)
    grounded_in: ProvenanceBundle = Field(default_factory=ProvenanceBundle)
    status: HypothesisStatus = HypothesisStatus.DRAFT
    preregistration_hash: Optional[str] = None
    created_at: str = Field(default_factory=_utc_now)


class QuestionMiningReport(BaseModel):
    questions: List[ResearchQuestion] = Field(default_factory=list)
    suggested_l4_gaps: List[KnowledgeGap] = Field(default_factory=list)


class HypothesisEvolutionReport(BaseModel):
    question_ids: List[str] = Field(default_factory=list)
    generated_count: int = 0
    deduplicated_count: int = 0
    rejected_count: int = 0
    debate_matches: List[DebateMatchResult] = Field(default_factory=list)
    surviving_hypotheses: List[EvolvedHypothesis] = Field(default_factory=list)


# ============================================================
# LLM Structured Schemas for Question Mining, Critique & Debate
# ============================================================
class MinedQuestionProposal(BaseModel):
    taxonomy: QuestionTaxonomy
    title: str
    question_statement: str
    rationale: str
    target_node_ids: List[str] = Field(default_factory=list)
    target_edge_ids: List[str] = Field(default_factory=list)
    supporting_claim_ids: List[str] = Field(default_factory=list)
    suspected_moderators: List[str] = Field(default_factory=list)
    needs_l4_followup: bool = False
    followup_gap_hint: str = ""
    scientific_significance: float = Field(default=0.75, ge=0.0, le=1.0)
    testability_score: float = Field(default=0.75, ge=0.0, le=1.0)
    novelty_score: float = Field(default=0.75, ge=0.0, le=1.0)


class MinedQuestionBatch(BaseModel):
    questions: List[MinedQuestionProposal] = Field(default_factory=list)


class CompetingHypothesisDraft(BaseModel):
    role: HypothesisRoleV3
    title: str
    mechanism_statement: str
    baseline_ref: str
    formal_prediction: str = ""
    falsifiable_criteria: str
    proposed_world_patch: PAGPatchProposal
    treatment_node_id: Optional[str] = None
    outcome_node_id: Optional[str] = None
    supporting_claim_ids: List[str] = Field(default_factory=list)


class CompetingHypothesisBatch(BaseModel):
    hypotheses: List[CompetingHypothesisDraft] = Field(default_factory=list)


class CritiqueOutput(BaseModel):
    verdict: Literal["PASS", "REVISE", "REJECT"]
    novelty_score: float = Field(ge=0.0, le=1.0)
    falsifiability_score: float = Field(ge=0.0, le=1.0)
    methodological_rigor: float = Field(ge=0.0, le=1.0)
    already_tested_in_literature: bool = False
    overlapping_claim_ids: List[str] = Field(default_factory=list)
    confounder_warnings: List[str] = Field(default_factory=list)
    revision_suggestions: List[str] = Field(default_factory=list)
    summary: str = ""


class PairwiseDebateOutput(BaseModel):
    winner: Literal["A", "B", "TIE"]
    margin: Literal["clear", "narrow", "tie"] = "narrow"
    reasoning: str = ""
