"""Domain models for L2 Cross-Disciplinary Causal World Model Layer."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Literal, Optional, Tuple
from uuid import uuid4

from pydantic import BaseModel, Field

from rsi.kb.models import ClaimRef, ExperimentRef
from rsi.types import EffectSign, EvidenceScope, PAGEndpoint, RelationKind, VariableRole


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class VariableCategory(str, Enum):
    """Cross-disciplinary causal tier taxonomy enforcing topological ordering."""

    INTERVENTION_DESIGN = "INTERVENTION_DESIGN"  # Controllable action / treatment / design knob
    MECHANISM_STATE = "MECHANISM_STATE"          # Intermediate physical / biological / algorithmic state
    REGIME_CONTEXT = "REGIME_CONTEXT"            # Environmental / institutional / boundary moderator
    OUTCOME_METRIC = "OUTCOME_METRIC"            # Target measurable response / objective metric
    CONFOUNDER_LATENT = "CONFOUNDER_LATENT"      # Unobserved or shared upstream confounder

    def to_legacy_role(self) -> VariableRole:
        return {
            VariableCategory.INTERVENTION_DESIGN: VariableRole.DESIGN,
            VariableCategory.MECHANISM_STATE: VariableRole.MECHANISM,
            VariableCategory.REGIME_CONTEXT: VariableRole.REGIME,
            VariableCategory.OUTCOME_METRIC: VariableRole.METRIC,
            VariableCategory.CONFOUNDER_LATENT: VariableRole.LATENT_MODERATOR,
        }[self]

    @property
    def causal_tier(self) -> int:
        """Coarse topological rank: upstream causes cannot be targeted by downstream metrics."""
        return {
            VariableCategory.CONFOUNDER_LATENT: 0,
            VariableCategory.REGIME_CONTEXT: 0,
            VariableCategory.INTERVENTION_DESIGN: 1,
            VariableCategory.MECHANISM_STATE: 2,
            VariableCategory.OUTCOME_METRIC: 3,
        }[self]


class Observability(str, Enum):
    OBSERVABLE = "OBSERVABLE"
    LATENT = "LATENT"
    DERIVED = "DERIVED"


class FunctionalFormHint(str, Enum):
    LINEAR = "LINEAR"
    MONOTONIC = "MONOTONIC"
    THRESHOLD = "THRESHOLD"
    NONLINEAR = "NONLINEAR"
    INTERACTION = "INTERACTION"
    UNKNOWN = "UNKNOWN"


class EffectSizeSummary(BaseModel):
    """Continuous Bayesian random-effects meta-analysis summary for a causal edge."""

    mean: float = 0.0
    sd: float = 1.0
    tau_sq: float = 0.0                # Between-study / between-regime heterogeneity variance
    ci_low: float = -1.96
    ci_high: float = 1.96
    n_studies: int = 0
    unit: str = "standardized"
    w_lit_post: float = 0.70
    bf_conflict: float = 1.0


class StructuralEquationSpec(BaseModel):
    """Optional quantitative SCM functional assignment V_i = f_i(Pa(V_i)) + eps_i."""

    eq_id: str = Field(default_factory=lambda: f"scm_{uuid4().hex[:8]}")
    target_node_id: str
    parent_ids: List[str] = Field(default_factory=list)
    formula_expr: str                  # Safe numeric expression referencing parent_ids
    parameters: Dict[str, float] = Field(default_factory=dict)
    noise_sd: float = Field(default=0.0, ge=0.0)
    regime_context: str = "global"
    description: str = ""


class WorldVariable(BaseModel):
    """Canonicalized cross-disciplinary variable node in L2 World Model."""

    node_id: str
    name: str
    symbol: str = ""
    symbol_id: Optional[str] = None    # Linked L1 TypedSymbol ID once formalized
    category: VariableCategory
    observability: Observability = Observability.OBSERVABLE
    description: str = ""
    unit: Optional[str] = None
    value_range: Optional[Tuple[float, float]] = None
    aliases: List[str] = Field(default_factory=list)
    origin: str = "L4_EXTRACTION"
    claim_refs: List[ClaimRef] = Field(default_factory=list)
    active: bool = True
    valid_regime: str = "global"
    created_at: str = Field(default_factory=_utc_now)


class WorldCausalEdge(BaseModel):
    """Rich causal/moderating/trade-off edge combining PAG epistemic logic and continuous effect size."""

    edge_id: str
    source_id: str
    target_id: str
    relation_kind: RelationKind = RelationKind.CAUSAL_EFFECT
    effect_sign: EffectSign = EffectSign.UNKNOWN
    functional_hint: FunctionalFormHint = FunctionalFormHint.UNKNOWN
    effect_summary: str = ""
    condition_context: str = "global"
    # Epistemic PAG + Subjective Logic + rMAP state
    pag_endpoint: PAGEndpoint = PAGEndpoint.PARTIAL_UV
    alpha_lit: float = 1.5
    beta_lit: float = 1.0
    w_vague: float = 0.30
    emp_k: float = 0.0
    emp_n: float = 0.0
    sim_k: float = 0.0
    sim_n: float = 0.0
    causal_r_vec: Tuple[float, float, float, float, float] = (0.8, 0.0, 0.4, 0.4, 0.2)
    opinion_b: float = 0.25
    opinion_d: float = 0.15
    opinion_u: float = 0.60
    opinion_a: float = 0.50
    conflict_score: float = 0.30
    bf_conflict: float = 1.0
    w_lit_post: float = 0.70
    recommend_regime_split: bool = False
    evidence_scope: EvidenceScope = EvidenceScope.LITERATURE_ONLY
    # Continuous Bayesian effect size summary (when quantitative studies/experiments exist)
    effect_size: Optional[EffectSizeSummary] = None
    supporting_source_ids: List[str] = Field(default_factory=list)
    claim_refs: List[ClaimRef] = Field(default_factory=list)
    experiment_refs: List[ExperimentRef] = Field(default_factory=list)
    active: bool = True
    created_at: str = Field(default_factory=_utc_now)


class MeekPropagationStep(BaseModel):
    rule: Literal["R1_COLLIDER_AVOIDANCE", "R2_ACYCLICITY", "R3_DIAMOND", "TIER_CONSTRAINT"]
    edge_id: str
    old_endpoint: PAGEndpoint
    new_endpoint: PAGEndpoint
    reason: str


class MeekPropagationReport(BaseModel):
    oriented_steps: List[MeekPropagationStep] = Field(default_factory=list)
    cycles_detected: List[List[str]] = Field(default_factory=list)
    tier_violations: List[str] = Field(default_factory=list)


class CausalIdentificationResult(BaseModel):
    """Pearl graphical identification report for P(outcome | do(treatment))."""

    treatment_id: str
    outcome_id: str
    identifiable: bool
    method: Literal["backdoor", "frontdoor", "no_confounding", "unidentifiable"]
    minimal_adjustment_set: List[str] = Field(default_factory=list)
    all_adjustment_sets: List[List[str]] = Field(default_factory=list)
    forbidden_colliders: List[str] = Field(default_factory=list)
    mediators: List[str] = Field(default_factory=list)
    unobserved_confounder_paths: List[List[str]] = Field(default_factory=list)
    explanation: str = ""


class InterventionInfoGain(BaseModel):
    """Graph-level Causal BOED score ranking which intervention do(X) best disambiguates the PAG."""

    node_id: str
    node_name: str
    eig_score: float
    uncertain_incident_edges: int
    conflicted_incident_edges: int
    resolvable_mec_edges: int
    rationale: str


class SCMInterventionResult(BaseModel):
    """Counterfactual / interventional simulation output from mounted SCM equations."""

    treatment_id: str
    outcome_id: str
    do_low: float
    do_high: float
    total_effect: float
    direct_effect: Optional[float] = None
    mediated_effect: Optional[float] = None
    baseline_values: Dict[str, float] = Field(default_factory=dict)
    intervened_values: Dict[str, float] = Field(default_factory=dict)


class DataDiscoveryReport(BaseModel):
    """Result of hybrid PC Fisher-Z statistical discovery constrained by L2 LLM priors."""

    algorithm: str = "PC_FISHER_Z_HYBRID"
    n_samples: int
    alpha: float
    discovered_edges: List[Tuple[str, str, str]] = Field(default_factory=list)  # (u, v, endpoint)
    pruned_prior_edges: List[Tuple[str, str]] = Field(default_factory=list)
    confirmed_v_structures: List[Tuple[str, str, str]] = Field(default_factory=list)


class WorldGraphState(BaseModel):
    variables: Dict[str, WorldVariable] = Field(default_factory=dict)
    edges: Dict[str, WorldCausalEdge] = Field(default_factory=dict)
    equations: Dict[str, StructuralEquationSpec] = Field(default_factory=dict)
    last_seq: int = 0

    def active_variables(self) -> List[WorldVariable]:
        return [v for v in self.variables.values() if v.active]

    def active_edges(self) -> List[WorldCausalEdge]:
        return [e for e in self.edges.values() if e.active]


class WorldBuildReport(BaseModel):
    variables_created: int
    edges_created: int
    meek_report: MeekPropagationReport
    top_interventions: List[InterventionInfoGain] = Field(default_factory=list)
    high_tension_edge_ids: List[str] = Field(default_factory=list)
    state: WorldGraphState


# ============================================================
# LLM Structured Extraction Schemas (4-Stage Extractor)
# ============================================================
class CanonicalVariableProposal(BaseModel):
    node_id: str
    name: str
    symbol: str = ""
    category: VariableCategory
    observability: Observability = Observability.OBSERVABLE
    description: str = ""
    unit: Optional[str] = None
    value_range: Optional[Tuple[float, float]] = None
    aliases: List[str] = Field(default_factory=list)
    supporting_claim_ids: List[str] = Field(default_factory=list)


class CanonicalVariableBatch(BaseModel):
    variables: List[CanonicalVariableProposal] = Field(default_factory=list)
    discarded_vague_mentions: List[str] = Field(default_factory=list)


class BFSNeighborEdgeProposal(BaseModel):
    target_id: str
    relation_kind: RelationKind = RelationKind.CAUSAL_EFFECT
    effect_sign: EffectSign = EffectSign.UNKNOWN
    functional_hint: FunctionalFormHint = FunctionalFormHint.UNKNOWN
    effect_summary: str = ""
    condition_context: str = "global"
    suspected_endpoint: PAGEndpoint = PAGEndpoint.PARTIAL_UV
    prior_support_ratio: float = Field(default=0.65, ge=0.05, le=0.95)
    supporting_claim_ids: List[str] = Field(default_factory=list)


class BFSNeighborhoodExpansion(BaseModel):
    source_id: str
    outgoing_edges: List[BFSNeighborEdgeProposal] = Field(default_factory=list)
    suspected_latent_confounders: List[str] = Field(default_factory=list)
