"""Domain models for the V3 CS-First Four-Tier Knowledge Base (T0-T3), Spatial Provenance, and ACE Ops."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Literal, Optional, Tuple
from uuid import uuid4

from pydantic import BaseModel, Field

from rsi.types import (
    ClaimType,
    EffectSign,
    EvidenceGrade,
    EvidenceScope,
    HardCoreStatus,
    HypothesisRole,
    HypothesisStatus,
    IssueKind,
    IssueStatus,
    PAGEndpoint,
    PremiseType,
    ReadingDepth,
    RelationKind,
    ResearchParadigm,
    SourceTier,
    VariableRole,
    VerificationStatus,
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


# ============================================================
# Unified Spatial Provenance Primitives (Bidirectional Lineage)
# ============================================================
class ClaimRef(BaseModel):
    """Fine-grained pointer to a specific paper + distilled atomic claim + verbatim anchor."""

    paper_id: str
    claim_id: str
    quote: str = ""
    evidence_loc: str = ""


class ExperimentRef(BaseModel):
    """Structured pointer to a host-signed experimental run and independent audit verdict."""

    hypothesis_id: str = ""
    telemetry_id: str
    audit_id: str = ""
    evidence_scope: EvidenceScope = EvidenceScope.EMPIRICAL
    effect_summary: str = ""


class ProvenanceBundle(BaseModel):
    """First-class spatial lineage container attached to T1 elements and T2 hypotheses."""

    pag_edge_ids: List[str] = Field(default_factory=list)
    pag_node_ids: List[str] = Field(default_factory=list)
    claim_refs: List[ClaimRef] = Field(default_factory=list)
    experiment_refs: List[ExperimentRef] = Field(default_factory=list)
    issue_ids: List[str] = Field(default_factory=list)
    human_notes: List[str] = Field(default_factory=list)


# ============================================================
# T0: Starting Premises, Unified Glossary, Scope & Versioned Charter
# ============================================================
class CanonicalTerm(BaseModel):
    """Unified notation & terminology entry eliminating symbol conflicts across papers."""

    term_id: str = Field(default_factory=lambda: f"term_{uuid4().hex[:8]}")
    canonical_name: str
    symbol: str = ""
    definition: str
    aliases: List[str] = Field(default_factory=list)


class HardCoreAxiom(BaseModel):
    """Accepted starting premise or invariant for this research (declarative or formulaic)."""

    axiom_id: str = Field(default_factory=lambda: f"ax_{uuid4().hex[:8]}")
    name: str
    expression: str = ""
    description: str
    premise_type: PremiseType = PremiseType.DOMAIN_CONSENSUS
    source: str = "T3_SYNTHESIS"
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


class EvalAnchor(BaseModel):
    """Compact evaluation anchor specifying primary metric, guardrails, and fair-comparison baselines."""

    primary_metric: str
    guardrail_metrics: List[str] = Field(default_factory=list)
    baseline_definition: str = ""
    allowed_channels: List[str] = Field(default_factory=list)


class ResearchProgramCharter(BaseModel):
    """Human-signed T0 Constitution; compiled_prompt_block is injected directly into downstream LLMs."""

    charter_id: str = Field(default_factory=lambda: f"ch_{uuid4().hex[:10]}")
    project_id: str
    version: int = 1
    supersedes_charter_id: Optional[str] = None
    revision_reason: str = ""
    query_raw: str
    research_paradigm: ResearchParadigm
    scope: ResearchScope
    glossary: List[CanonicalTerm] = Field(default_factory=list)
    operational_definitions: List[OperationalDefinition] = Field(default_factory=list)
    axioms: List[HardCoreAxiom] = Field(default_factory=list)
    eval_anchor: Optional[EvalAnchor] = None
    attached_dataset_ids: List[str] = Field(default_factory=list)
    compiled_prompt_block: str = ""
    locked_at: str = Field(default_factory=_utc_now)
    charter_hash: str
    kb_v0_hash: str


# ============================================================
# T1: Mechanism PAG (Causal Graph) + ACE Atomic Operations
# ============================================================
class VariableNode(BaseModel):
    node_id: str
    name: str
    symbol: str = ""
    role: VariableRole
    description: str = ""
    unit: Optional[str] = None
    value_range: Optional[Tuple[float, float]] = None
    aliases: List[str] = Field(default_factory=list)
    origin: str = "M0_LIT_SKELETON"
    provenance_refs: List[ClaimRef] = Field(default_factory=list)
    active: bool = True
    merged_from: List[str] = Field(default_factory=list)
    valid_regime: str = "global"
    valid_era: str = "current"
    valid_from: str = Field(default_factory=_utc_now)
    valid_to: Optional[str] = None


class CausalEdgeRecord(BaseModel):
    edge_id: str
    source_id: str
    target_id: str
    origin: str = "M0_LIT_SKELETON"
    relation_kind: RelationKind = RelationKind.CAUSAL_EFFECT
    effect_sign: EffectSign = EffectSign.UNKNOWN
    effect_summary: str = ""
    # Physically separated three-ledger storage (Literature vs Proxy/In-Silico vs Empirical)
    alpha_lit: float = 1.5
    beta_lit: float = 1.0
    w_vague: float = 0.30
    alpha_vague: float = 1.0
    beta_vague: float = 1.0
    emp_k: float = 0.0
    emp_n: float = 0.0
    sim_k: float = 0.0
    sim_n: float = 0.0
    evidence_scope: EvidenceScope = EvidenceScope.LITERATURE_ONLY
    # 5-state underlying Dirichlet evidence vector (u->v, v->u, u<->v, u<=>_conf v, none)
    causal_r_vec: Tuple[float, float, float, float, float] = (0.8, 0.0, 0.4, 0.4, 0.2)
    # Materialized deterministic view fields (computed exclusively by Frozen Math Engine)
    pag_endpoint: PAGEndpoint = PAGEndpoint.PARTIAL_UV
    opinion_b: float = 0.25
    opinion_d: float = 0.15
    opinion_u: float = 0.60
    opinion_a: float = 0.50
    conflict_score: float = 0.30
    bf_conflict: float = 1.0
    w_lit_post: float = 0.70
    recommend_regime_split: bool = False
    condition_context: str = "global"
    valid_era: str = "current"
    # Fine-grained spatial provenance (paper-level + claim-level + experiment-level)
    supporting_source_ids: List[str] = Field(default_factory=list)
    claim_refs: List[ClaimRef] = Field(default_factory=list)
    experiment_refs: List[ExperimentRef] = Field(default_factory=list)
    active: bool = True
    valid_from: str = Field(default_factory=_utc_now)
    valid_to: Optional[str] = None


class ParameterCluster(BaseModel):
    """Legacy multi-factor proportion cluster (retained for compatibility; fixed sim/emp separation)."""

    cluster_id: str
    name: str
    target_node_id: str
    factor_node_ids: List[str]
    operationalization: str
    alpha_lit: List[float]
    emp_counts: List[float]
    sim_counts: List[float] = Field(default_factory=list)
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
    valid_era: str = "current"
    valid_from: str = Field(default_factory=_utc_now)
    recorded_at: str = Field(default_factory=_utc_now)


class T1StateDiff(BaseModel):
    """Structured temporal diff between two T1 graph states or epoch checkpoints."""

    from_seq: int
    to_seq: int
    added_nodes: List[str] = Field(default_factory=list)
    removed_nodes: List[str] = Field(default_factory=list)
    added_edges: List[str] = Field(default_factory=list)
    deprecated_edges: List[str] = Field(default_factory=list)
    endpoint_transitions: List[Dict[str, Any]] = Field(default_factory=list)
    uncertainty_deltas: List[Dict[str, Any]] = Field(default_factory=list)
    regime_splits: List[Dict[str, Any]] = Field(default_factory=list)
    discounted_literature_edges: List[Dict[str, Any]] = Field(default_factory=list)


# ============================================================
# T2: Simplified Graph-Anchored Issues & Hypothesis Ledger
# ============================================================
class ResearchIssue(BaseModel):
    """Unified T2 tension pool (literature conflict, PAG blind spot, or empirical paradigm anomaly)."""

    issue_id: str = Field(default_factory=lambda: f"iss_{uuid4().hex[:8]}")
    kind: IssueKind
    title: str
    summary: str
    target_node_ids: List[str] = Field(default_factory=list)
    target_edge_ids: List[str] = Field(default_factory=list)
    claim_refs: List[ClaimRef] = Field(default_factory=list)
    run_ids: List[str] = Field(default_factory=list)
    suspected_moderators: List[str] = Field(default_factory=list)
    status: IssueStatus = IssueStatus.OPEN
    resolved_by_hypothesis_id: Optional[str] = None
    resolved_by_audit_id: Optional[str] = None
    created_at: str = Field(default_factory=_utc_now)
    resolved_at: Optional[str] = None


class PAGPatchProposal(BaseModel):
    """Explicit PAG graph mutation proposed by a hypothesis if empirically confirmed."""

    patch_type: Literal[
        "CONFIRM_EDGE",
        "REFUTE_EDGE",
        "ADD_MECHANISM_NODE",
        "ADD_EDGE",
        "SPLIT_REGIME",
        "REPLACE_MECHANISM",
    ]
    target_edge_id: Optional[str] = None
    target_node_ids: List[str] = Field(default_factory=list)
    new_node_name: Optional[str] = None
    new_node_role: Optional[VariableRole] = None
    split_conditions: List[str] = Field(default_factory=list)
    summary: str = ""


class HypothesisCard(BaseModel):
    """V3 minimal, graph-anchored hypothesis with SHA-256 preregistered falsifiable contract."""

    hypothesis_id: str = Field(default_factory=lambda: f"hyp_{uuid4().hex[:8]}")
    parent_id: Optional[str] = None
    competing_group_id: Optional[str] = None
    target_issue_id: Optional[str] = None
    title: str
    mechanism_statement: str
    baseline_ref: str
    falsifiable_criteria: str
    proposed_pag_patch: PAGPatchProposal
    grounded_in: ProvenanceBundle = Field(default_factory=ProvenanceBundle)
    status: HypothesisStatus = HypothesisStatus.DRAFT
    preregistration_hash: Optional[str] = None
    linked_hypothesis_set_id: Optional[str] = None
    audit_records: List[Dict[str, Any]] = Field(default_factory=list)
    created_at: str = Field(default_factory=_utc_now)


# Legacy / multi-hypothesis execution models (enhanced with V3 spatial provenance)
class OpenConflict(BaseModel):
    conflict_id: str = Field(default_factory=lambda: f"conf_{uuid4().hex[:8]}")
    factor_or_edge: str
    summary: str
    min_estimate: Optional[float] = None
    max_estimate: Optional[float] = None
    spread: Optional[float] = None
    source_ids: List[str] = Field(default_factory=list)
    claim_refs: List[ClaimRef] = Field(default_factory=list)
    suspected_moderators: List[str] = Field(default_factory=list)
    resolved: bool = False
    resolved_by_audit_id: Optional[str] = None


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
    grounded_in: ProvenanceBundle = Field(default_factory=ProvenanceBundle)
    proposed_pag_patch: Optional[PAGPatchProposal] = None


class HypothesisSet(BaseModel):
    hypothesis_set_id: str = Field(default_factory=lambda: f"hset_{uuid4().hex[:8]}")
    paradigm: ResearchParadigm
    competing_hypotheses: List[CompetingHypothesis]
    preregistration_hash: Optional[str] = None
    supersedes_id: Optional[str] = None
    parent_objective_id: Optional[str] = None
    parent_objective_hash: Optional[str] = None
    target_issue_id: Optional[str] = None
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
    resolved_by_audit_id: Optional[str] = None
    created_at: str = Field(default_factory=_utc_now)


# ============================================================
# T3: External Literature (PaperCard + AtomicClaim) & Asset Cold Pool
# ============================================================
class EvidenceClaimTriple(BaseModel):
    """Distilled AtomicClaim with exact section/table/quote location anchor."""

    triple_id: str = Field(default_factory=lambda: f"clm_{uuid4().hex[:10]}")
    source_id: str
    subject: str
    predicate: str
    obj: str
    claim_type: ClaimType = ClaimType.CAUSAL_MECHANISM
    statement: str = ""
    section: str = ""
    evidence_loc: str = ""
    effect_direction: EffectSign = EffectSign.UNKNOWN
    quote: str = ""
    quantitative_value: Optional[float] = None
    quantitative_unit: Optional[str] = None
    quantitative_summary: str = ""
    boundary_tags: Dict[str, str] = Field(default_factory=dict)


class LiteratureSource(BaseModel):
    """Distilled PaperCard containing full-text reading depth, assumptions, limitations, and AtomicClaims."""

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
    source_tier: SourceTier = SourceTier.PREPRINT
    reading_depth: ReadingDepth = ReadingDepth.ABSTRACT_ONLY
    domain_match: float = 0.8
    g_weight: float = 0.40
    depth_weight: float = 0.35
    gamma_discount: float = 1.0
    ess_single: float = 0.50
    verification_status: VerificationStatus = VerificationStatus.FORMAT_VALID_UNCHECKED
    verification_reason: str = ""
    abstract_summary: str = ""
    problem_summary: str = ""
    method_summary: str = ""
    key_results_summary: str = ""
    assumptions: List[str] = Field(default_factory=list)
    limitations: List[str] = Field(default_factory=list)
    citation_count: int = 0
    references_ids: List[str] = Field(default_factory=list)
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
