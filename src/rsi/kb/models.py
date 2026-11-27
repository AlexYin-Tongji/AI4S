"""Domain models for the Four-Tier Lakatosian Knowledge Base (T0-T3) and ACE operations."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple
from uuid import uuid4

from pydantic import BaseModel, Field

from rsi.types import (
    EvidenceGrade,
    EvidenceScope,
    HardCoreStatus,
    HypothesisRole,
    PAGEndpoint,
    ResearchParadigm,
    VariableRole,
    VerificationStatus,
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


# ============================================================
# T0: Hard Core Invariants, Research Scope & Charter
# ============================================================
class HardCoreAxiom(BaseModel):
    axiom_id: str = Field(default_factory=lambda: f"ax_{uuid4().hex[:8]}")
    name: str
    expression: str
    description: str
    status: HardCoreStatus = HardCoreStatus.DRAFT_PENDING_HUMAN
    version: int = 1


class CalibratedChoice(BaseModel):
    question: str
    value: str
    purpose: str = "other"


class ResearchScope(BaseModel):
    population: str
    scenario: str
    time_window: str = "unspecified"
    region: str = "unspecified"
    exclusions: List[str] = Field(default_factory=list)
    calibrated_choices: Dict[str, CalibratedChoice] = Field(default_factory=dict)
    status: HardCoreStatus = HardCoreStatus.DRAFT_PENDING_HUMAN


class OperationalDefinition(BaseModel):
    def_id: str = Field(default_factory=lambda: f"opdef_{uuid4().hex[:8]}")
    target_construct: str
    metric_name: str
    mathematical_formula: str
    empirical_channel: str
    status: HardCoreStatus = HardCoreStatus.DRAFT_PENDING_HUMAN


class ResearchProgramCharter(BaseModel):
    charter_id: str = Field(default_factory=lambda: f"ch_{uuid4().hex[:10]}")
    project_id: str
    query_raw: str
    research_paradigm: ResearchParadigm
    scope: ResearchScope
    operational_definitions: List[OperationalDefinition]
    axioms: List[HardCoreAxiom]
    attached_dataset_ids: List[str] = Field(default_factory=list)
    locked_at: str = Field(default_factory=_utc_now)
    charter_hash: str
    kb_v0_hash: str


# ============================================================
# T1: Empirical Causal & Parameter Graph + ACE Atomic Ops
# ============================================================
class VariableNode(BaseModel):
    node_id: str
    name: str
    role: VariableRole
    description: str = ""
    unit: Optional[str] = None
    value_range: Optional[Tuple[float, float]] = None
    aliases: List[str] = Field(default_factory=list)
    origin: str = "M0_LIT_SKELETON"
    active: bool = True
    merged_from: List[str] = Field(default_factory=list)
    valid_from: str = Field(default_factory=_utc_now)
    valid_to: Optional[str] = None


class CausalEdgeRecord(BaseModel):
    edge_id: str
    source_id: str
    target_id: str
    origin: str = "M0_LIT_SKELETON"
    # Prior-likelihood separated storage (never double-counted)
    alpha_lit: float = 1.5
    beta_lit: float = 1.0
    w_vague: float = 0.30
    alpha_vague: float = 1.0
    beta_vague: float = 1.0
    emp_k: float = 0.0
    emp_n: float = 0.0
    # Separated in-silico computational sufficient statistics (never mixed into emp_k/emp_n)
    sim_k: float = 0.0
    sim_n: float = 0.0
    evidence_scope: EvidenceScope = EvidenceScope.LITERATURE_ONLY
    # 5-state underlying Dirichlet evidence vector (u->v, v->u, u<->v, u<=>_conf v, none)
    causal_r_vec: Tuple[float, float, float, float, float] = (0.8, 0.0, 0.4, 0.4, 0.2)
    # Materialized view fields (moment-matched / projected)
    pag_endpoint: PAGEndpoint = PAGEndpoint.PARTIAL_UV
    opinion_b: float = 0.25
    opinion_d: float = 0.15
    opinion_u: float = 0.60
    opinion_a: float = 0.50
    conflict_score: float = 0.30
    bf_conflict: float = 1.0
    w_lit_post: float = 0.70
    condition_context: str = "global"
    supporting_source_ids: List[str] = Field(default_factory=list)
    active: bool = True
    valid_from: str = Field(default_factory=_utc_now)
    valid_to: Optional[str] = None


class ParameterCluster(BaseModel):
    """Multi-factor proportion / relative-importance cluster backed by Dirichlet-Multinomial rMAP."""

    cluster_id: str
    name: str
    target_node_id: str
    factor_node_ids: List[str]
    operationalization: str
    alpha_lit: List[float]
    emp_counts: List[float]
    w_vague: float = 0.30
    posterior_proportions: List[float] = Field(default_factory=list)
    posterior_sd: List[float] = Field(default_factory=list)
    w_lit_post: float = 0.70
    bf_conflict: float = 1.0
    evidence_scope: EvidenceScope = EvidenceScope.LITERATURE_ONLY
    active: bool = True
    valid_from: str = Field(default_factory=_utc_now)


class ACEOperationType(str, Enum):
    ADD_NODE = "ADD_NODE"
    UPDATE_NODE = "UPDATE_NODE"
    REMOVE_NODE = "REMOVE_NODE"
    MERGE_NODES = "MERGE_NODES"
    UPSERT_EDGE_SKELETON = "UPSERT_EDGE_SKELETON"
    FIX_EDGE_DIRECTION = "FIX_EDGE_DIRECTION"
    APPLY_EMPIRICAL_EDGE_UPDATE = "APPLY_EMPIRICAL_EDGE_UPDATE"
    SPLIT_CONDITION = "SPLIT_CONDITION"
    DEPRECATE_EDGE = "DEPRECATE_EDGE"
    UPSERT_PARAMETER_CLUSTER = "UPSERT_PARAMETER_CLUSTER"
    APPLY_EMPIRICAL_PROPORTION_UPDATE = "APPLY_EMPIRICAL_PROPORTION_UPDATE"


class ACEOperation(BaseModel):
    op_id: str = Field(default_factory=lambda: f"ace_{uuid4().hex[:12]}")
    op_type: ACEOperationType
    payload: Dict[str, Any]
    reason: str = ""
    valid_from: str = Field(default_factory=_utc_now)
    recorded_at: str = Field(default_factory=_utc_now)


# ============================================================
# T2: Hypothesis & Preregistration Ledger
# ============================================================
class OpenConflict(BaseModel):
    conflict_id: str = Field(default_factory=lambda: f"conf_{uuid4().hex[:8]}")
    factor_or_edge: str
    summary: str
    min_estimate: Optional[float] = None
    max_estimate: Optional[float] = None
    spread: Optional[float] = None
    source_ids: List[str] = Field(default_factory=list)
    suspected_moderators: List[str] = Field(default_factory=list)
    resolved: bool = False


class ModelingRouteDraft(BaseModel):
    route_id: str = Field(default_factory=lambda: f"route_{uuid4().hex[:8]}")
    title: str
    paradigm: ResearchParadigm
    model_family: str
    required_channel: str
    description: str
    pros: List[str] = Field(default_factory=list)
    cons: List[str] = Field(default_factory=list)
    preregistration_hash: Optional[str] = None


class FalsifiablePrediction(BaseModel):
    metric: str
    severe_falsification_rule: str


class CompetingHypothesis(BaseModel):
    hid: str
    role: HypothesisRole
    summary: str
    model_program_ref: str
    prior_weight: float
    falsifiable_predictions: List[FalsifiablePrediction] = Field(default_factory=list)
    auxiliary_assumptions: List[str] = Field(default_factory=list)
    baseline_marginals: Dict[str, Any] = Field(default_factory=dict)
    program_sha256: Optional[str] = None
    probe_predictive_dist: List[float] = Field(default_factory=list)


class HypothesisSet(BaseModel):
    hypothesis_set_id: str = Field(default_factory=lambda: f"hset_{uuid4().hex[:8]}")
    paradigm: ResearchParadigm
    competing_hypotheses: List[CompetingHypothesis]
    preregistration_hash: Optional[str] = None
    supersedes_id: Optional[str] = None
    parent_objective_id: Optional[str] = None
    parent_objective_hash: Optional[str] = None
    dedup_summary: Dict[str, Any] = Field(default_factory=dict)
    critique_summary: Dict[str, Any] = Field(default_factory=dict)
    created_at: str = Field(default_factory=_utc_now)
    audit_scores: List[Dict[str, Any]] = Field(default_factory=list)


class AnomalyResidual(BaseModel):
    anomaly_id: str = Field(default_factory=lambda: f"anom_{uuid4().hex[:8]}")
    hypothesis_set_id: str
    description: str
    ppc_pvalue: float
    bf_conflict: float
    resolved: bool = False
    created_at: str = Field(default_factory=_utc_now)


# ============================================================
# T3: External Literature & Public Dataset Cold Pool
# ============================================================
class EvidenceClaimTriple(BaseModel):
    triple_id: str = Field(default_factory=lambda: f"trp_{uuid4().hex[:10]}")
    source_id: str
    subject: str
    predicate: str
    obj: str
    quote: str = ""
    quantitative_value: Optional[float] = None
    quantitative_unit: Optional[str] = None
    boundary_tags: Dict[str, str] = Field(default_factory=dict)


class LiteratureSource(BaseModel):
    source_id: str = Field(default_factory=lambda: f"src_{uuid4().hex[:10]}")
    title: str
    authors: List[str] = Field(default_factory=list)
    pub_year: int
    venue: str = ""
    doi: Optional[str] = None
    arxiv_id: Optional[str] = None
    url: Optional[str] = None
    sample_size: int = 0
    grade: EvidenceGrade = EvidenceGrade.SURVEY_INDUSTRY_REPORT
    domain_match: float = 0.8
    g_weight: float = 0.40
    gamma_discount: float = 1.0
    ess_single: float = 0.50
    verification_status: VerificationStatus = VerificationStatus.FORMAT_VALID_UNCHECKED
    verification_reason: str = ""
    abstract_summary: str = ""
    quarantine_verified: bool = False
    tags: List[str] = Field(default_factory=list)
    triples: List[EvidenceClaimTriple] = Field(default_factory=list)


class PublicDatasetMeta(BaseModel):
    dataset_id: str = Field(default_factory=lambda: f"pubds_{uuid4().hex[:8]}")
    name: str
    url: Optional[str] = None
    description: str
    sample_size: Optional[int] = None
    variables: List[str] = Field(default_factory=list)
    license: str = "unknown"
    access_mode: str = "public_download"
    source_id: Optional[str] = None


class T3RecallResult(BaseModel):
    source: LiteratureSource
    score: float
    matched_triples: List[EvidenceClaimTriple]
    score_breakdown: Dict[str, float] = Field(default_factory=dict)
