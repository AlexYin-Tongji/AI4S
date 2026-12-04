"""Domain models for the L4 Cross-Disciplinary Information Layer."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, List, Literal, Optional
from uuid import uuid4

from pydantic import BaseModel, Field

from rsi.kb.models import EvidenceClaimTriple, LiteratureSource, PublicDatasetMeta
from rsi.types import (
    ClaimType,
    EffectSign,
    EvidenceGrade,
    ReadingDepth,
    SectionRole,
    SourceTier,
    StudyDesign,
    VerificationStatus,
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


# ============================================================
# 1. Acquisition & Search Models
# ============================================================
class SearchFilter(BaseModel):
    """Cross-disciplinary query filters passed to SearchConnectors."""

    year_from: Optional[int] = None
    year_to: Optional[int] = None
    disciplines: List[str] = Field(default_factory=list)
    source_kinds: List[Literal["academic", "preprint", "web", "dataset", "local"]] = Field(
        default_factory=list
    )


class RawSearchHit(BaseModel):
    """Untrusted external search hit prior to CitationVerifier & CaMeL Q-LLM quarantine."""

    provider: str
    title: str
    authors: List[str] = Field(default_factory=list)
    pub_year: Optional[int] = None
    venue: str = ""
    doi: Optional[str] = None
    arxiv_id: Optional[str] = None
    pmcid: Optional[str] = None
    url: Optional[str] = None
    oa_pdf_url: Optional[str] = None
    candidate_urls: List[str] = Field(default_factory=list)
    local_path: Optional[str] = None
    raw_text: str = ""
    full_text: str = ""
    citation_count: int = 0
    references_ids: List[str] = Field(default_factory=list)
    is_dataset_candidate: bool = False
    search_round: int = 1


# ============================================================
# 2. L4.0 Document Chunks, Atomic Claims & Unified InfoSource
# ============================================================
class DocumentChunk(BaseModel):
    """Structure-aware text chunk preserving scientific section role and exact character offsets."""

    chunk_id: str
    source_id: str
    section_role: SectionRole = SectionRole.OTHER
    heading_path: str = ""
    order_index: int = 0
    text: str
    token_estimate: int = 0
    char_start: int = 0
    char_end: int = 0
    has_table: bool = False
    has_equation: bool = False
    content_hash: str = ""


class AtomicClaim(BaseModel):
    """Distilled, chunk-anchored scientific claim extracted strictly by tool-free Q-LLM."""

    claim_id: str = Field(default_factory=lambda: f"clm_{uuid4().hex[:10]}")
    source_id: str
    chunk_id: str = ""
    section_role: SectionRole = SectionRole.OTHER
    claim_type: ClaimType = ClaimType.EMPIRICAL_FINDING
    subject: str
    predicate: str
    obj: str
    statement: str = ""
    effect_direction: EffectSign = EffectSign.UNKNOWN
    verbatim_quote: str = ""
    evidence_loc: str = ""
    quantitative_value: Optional[float] = None
    quantitative_unit: Optional[str] = None
    quantitative_summary: str = ""
    regime_conditions: Dict[str, str] = Field(default_factory=dict)
    extracted_entities: List[str] = Field(default_factory=list)
    confidence: float = Field(default=0.7, ge=0.0, le=1.0)

    def to_legacy_triple(self) -> EvidenceClaimTriple:
        return EvidenceClaimTriple(
            triple_id=self.claim_id,
            source_id=self.source_id,
            subject=self.subject,
            predicate=self.predicate,
            obj=self.obj,
            claim_type=self.claim_type,
            statement=self.statement or f"{self.subject} {self.predicate} {self.obj}",
            section=self.section_role.value,
            evidence_loc=self.evidence_loc or self.chunk_id,
            effect_direction=self.effect_direction,
            quote=self.verbatim_quote,
            quantitative_value=self.quantitative_value,
            quantitative_unit=self.quantitative_unit,
            quantitative_summary=self.quantitative_summary,
            boundary_tags=self.regime_conditions,
        )


def _study_design_to_legacy_grade(design: StudyDesign) -> EvidenceGrade:
    mapping = {
        StudyDesign.META_ANALYSIS_SYSTEMATIC_REVIEW: EvidenceGrade.SYSTEMATIC_REVIEW_RCT_DCE,
        StudyDesign.CONTROLLED_EXPERIMENT: EvidenceGrade.SYSTEMATIC_REVIEW_RCT_DCE,
        StudyDesign.QUASI_EXPERIMENTAL: EvidenceGrade.LARGE_OBSERVATIONAL_ECONOMETRIC,
        StudyDesign.OBSERVATIONAL_EMPIRICAL: EvidenceGrade.LARGE_OBSERVATIONAL_ECONOMETRIC,
        StudyDesign.THEORETICAL_FORMAL: EvidenceGrade.LARGE_OBSERVATIONAL_ECONOMETRIC,
        StudyDesign.SIMULATION_COMPUTATIONAL: EvidenceGrade.SURVEY_INDUSTRY_REPORT,
        StudyDesign.SURVEY_REVIEW_OPINION: EvidenceGrade.SURVEY_INDUSTRY_REPORT,
    }
    return mapping.get(design, EvidenceGrade.SURVEY_INDUSTRY_REPORT)


class InfoSource(BaseModel):
    """Cross-disciplinary PaperCard with unified credibility profile and chunk-anchored claims."""

    source_id: str = Field(default_factory=lambda: f"src_{uuid4().hex[:10]}")
    title: str
    authors: List[str] = Field(default_factory=list)
    pub_year: int
    venue: str = ""
    doi: Optional[str] = None
    arxiv_id: Optional[str] = None
    pmcid: Optional[str] = None
    url: Optional[str] = None
    raw_doc_path: Optional[str] = None
    original_file_path: Optional[str] = None
    fulltext_origin: str = ""
    sample_size: int = 0
    source_tier: SourceTier = SourceTier.PREPRINT
    study_design: StudyDesign = StudyDesign.OBSERVATIONAL_EMPIRICAL
    reading_depth: ReadingDepth = ReadingDepth.ABSTRACT_ONLY
    domain_match: float = Field(default=0.8, gt=0.0, le=1.0)
    quality_weight: float = 0.65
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
    claims: List[AtomicClaim] = Field(default_factory=list)
    created_at: str = Field(default_factory=_utc_now)

    def to_legacy_literature_source(self) -> LiteratureSource:
        return LiteratureSource(
            source_id=self.source_id,
            title=self.title,
            authors=self.authors,
            pub_year=self.pub_year,
            venue=self.venue,
            doi=self.doi,
            arxiv_id=self.arxiv_id,
            url=self.url,
            sample_size=self.sample_size,
            grade=_study_design_to_legacy_grade(self.study_design),
            source_tier=self.source_tier,
            reading_depth=self.reading_depth,
            domain_match=self.domain_match,
            g_weight=self.quality_weight,
            depth_weight=self.depth_weight,
            gamma_discount=self.gamma_discount,
            ess_single=self.ess_single,
            verification_status=self.verification_status,
            verification_reason=self.verification_reason,
            abstract_summary=self.abstract_summary,
            problem_summary=self.problem_summary,
            method_summary=self.method_summary,
            key_results_summary=self.key_results_summary,
            assumptions=self.assumptions,
            limitations=self.limitations,
            citation_count=self.citation_count,
            references_ids=self.references_ids,
            quarantine_verified=self.quarantine_verified,
            tags=self.tags,
            triples=[c.to_legacy_triple() for c in self.claims],
        )


class PublicDatasetRecord(BaseModel):
    dataset_id: str = Field(default_factory=lambda: f"pubds_{uuid4().hex[:8]}")
    name: str
    url: Optional[str] = None
    description: str
    sample_size: Optional[int] = None
    variables: List[str] = Field(default_factory=list)
    license: str = "unknown"
    access_mode: str = "metadata_only"
    source_id: Optional[str] = None

    def to_legacy(self) -> PublicDatasetMeta:
        return PublicDatasetMeta(
            dataset_id=self.dataset_id,
            name=self.name,
            url=self.url,
            description=self.description,
            sample_size=self.sample_size,
            variables=self.variables,
            license=self.license,
            access_mode=self.access_mode,
            source_id=self.source_id,
        )


class CitationEdge(BaseModel):
    citing_source_id: str
    cited_key: str
    cited_source_id: Optional[str] = None
    direction: Literal["backward", "forward"] = "backward"


class CitationNeighborhood(BaseModel):
    source_id: str
    references: List[CitationEdge] = Field(default_factory=list)
    cited_by: List[CitationEdge] = Field(default_factory=list)


# ============================================================
# 3. L4.1 Hybrid Recall & L4.2 RAPTOR Topic Tree Models
# ============================================================
class ChunkRecallResult(BaseModel):
    chunk: DocumentChunk
    source: InfoSource
    score: float
    score_breakdown: Dict[str, float] = Field(default_factory=dict)


class ClaimRecallResult(BaseModel):
    claim: AtomicClaim
    source: InfoSource
    score: float
    score_breakdown: Dict[str, float] = Field(default_factory=dict)


class TopicTreeNode(BaseModel):
    """Hierarchical RAPTOR-lite summary node (level 0=source, 1=facet/cluster, 2=global landscape)."""

    node_id: str = Field(default_factory=lambda: f"top_{uuid4().hex[:10]}")
    level: int = Field(ge=0, le=3)
    parent_id: Optional[str] = None
    facet_id: Optional[str] = None
    title: str
    summary: str
    consensus_points: List[str] = Field(default_factory=list)
    open_tensions: List[str] = Field(default_factory=list)
    member_source_ids: List[str] = Field(default_factory=list)
    key_claim_ids: List[str] = Field(default_factory=list)
    child_node_ids: List[str] = Field(default_factory=list)
    created_at: str = Field(default_factory=_utc_now)


class TopicLandscapeView(BaseModel):
    """Macro overview delivered to L2 (World Model) and L3 (Question/Hypothesis) layers."""

    root: Optional[TopicTreeNode] = None
    clusters: List[TopicTreeNode] = Field(default_factory=list)
    source_count: int = 0
    chunk_count: int = 0
    claim_count: int = 0
    contradictions: List["ContradictionNote"] = Field(default_factory=list)


# ============================================================
# 4. L4.2 Quarantined Distiller Schemas (Q-LLM Output Contracts)
# ============================================================
class TriageVerdict(BaseModel):
    """Fast Stage-A Q-LLM screening verdict deciding relevance and full-text deep-read priority."""

    is_relevant: bool = True
    domain_match: float = Field(default=0.8, ge=0.0, le=1.0)
    matched_facet_ids: List[str] = Field(default_factory=list)
    recommend_full_text: bool = True
    target_sections: List[SectionRole] = Field(default_factory=list)
    brief_rationale: str = ""


class DistilledClaimExtraction(BaseModel):
    chunk_id: str = ""
    section_role: SectionRole = SectionRole.OTHER
    claim_type: ClaimType = ClaimType.EMPIRICAL_FINDING
    subject: str
    predicate: str
    obj: str
    statement: str = ""
    effect_direction: EffectSign = EffectSign.UNKNOWN
    verbatim_quote: str = ""
    evidence_loc: str = ""
    quantitative_value: Optional[float] = None
    quantitative_unit: Optional[str] = None
    quantitative_summary: str = ""
    regime_conditions: Dict[str, str] = Field(default_factory=dict)
    extracted_entities: List[str] = Field(default_factory=list)
    confidence: float = Field(default=0.7, ge=0.0, le=1.0)


class GapReadingNote(BaseModel):
    gap_id: str
    source_id: str = ""
    chunk_ids: List[str] = Field(default_factory=list)
    answer_summary: str
    supports_or_contradicts: Literal["supports", "contradicts", "qualifies", "insufficient"] = "supports"


class DistilledPaperBundle(BaseModel):
    """Structured PaperCard + chunk-anchored claims + gap notes returned by tool-free Q-LLM."""

    title: str
    pub_year: int = 2025
    venue: str = ""
    sample_size: int = 0
    study_design: StudyDesign = StudyDesign.OBSERVATIONAL_EMPIRICAL
    is_topic_relevant: bool = True
    domain_match: float = Field(default=0.8, gt=0.0, le=1.0)
    abstract_summary: str = ""
    problem_summary: str = ""
    method_summary: str = ""
    key_results_summary: str = ""
    assumptions: List[str] = Field(default_factory=list)
    limitations: List[str] = Field(default_factory=list)
    claims: List[DistilledClaimExtraction] = Field(default_factory=list)
    gap_notes: List[GapReadingNote] = Field(default_factory=list)
    is_public_dataset: bool = False
    dataset_name: Optional[str] = None
    dataset_url: Optional[str] = None
    dataset_description: Optional[str] = None
    dataset_variables: List[str] = Field(default_factory=list)


# ============================================================
# 5. L4.3 Deep Research Working Memory & Planner Schemas
# ============================================================
class ResearchFacet(BaseModel):
    """STORM-inspired research perspective/sub-dimension tracked across deep research rounds."""

    facet_id: str
    title: str
    perspective: str
    coverage_score: float = Field(default=0.0, ge=0.0, le=1.0)
    synthesized_findings: List[str] = Field(default_factory=list)
    open_subquestions: List[str] = Field(default_factory=list)


class KnowledgeGap(BaseModel):
    """Explicit gap item driving follow-up queries, citation snowballing, or targeted deep reads."""

    gap_id: str = Field(default_factory=lambda: f"gap_{uuid4().hex[:8]}")
    facet_id: str = "general"
    kind: Literal[
        "missing_mechanism",
        "contradiction",
        "weak_evidence",
        "missing_counterexample",
        "missing_dataset",
        "terminology_ambiguity",
    ] = "missing_mechanism"
    description: str
    priority: float = Field(default=0.7, ge=0.0, le=1.0)
    status: Literal["open", "investigating", "resolved", "unresolvable"] = "open"
    evidence_notes: List[str] = Field(default_factory=list)
    follow_up_hint: str = ""


class ContradictionNote(BaseModel):
    contradiction_id: str = Field(default_factory=lambda: f"ctr_{uuid4().hex[:8]}")
    topic: str
    side_a_summary: str
    side_a_claim_ids: List[str] = Field(default_factory=list)
    side_b_summary: str
    side_b_claim_ids: List[str] = Field(default_factory=list)
    suspected_boundary_factor: str = ""


class DeepReadCandidate(BaseModel):
    source_id: str
    title: str
    reason: str
    target_sections: List[SectionRole] = Field(default_factory=list)


class ResearchWorkingMemory(BaseModel):
    """Persistent cross-round notebook read and evolved by the P-LLM Planner & Reflector."""

    session_id: str = Field(default_factory=lambda: f"drs_{uuid4().hex[:10]}")
    research_topic: str
    round_num: int = 0
    facets: List[ResearchFacet] = Field(default_factory=list)
    gaps: List[KnowledgeGap] = Field(default_factory=list)
    contradictions: List[ContradictionNote] = Field(default_factory=list)
    discovered_terms: List[str] = Field(default_factory=list)
    deep_read_queue: List[DeepReadCandidate] = Field(default_factory=list)
    queries_executed: List[str] = Field(default_factory=list)
    ingested_source_ids: List[str] = Field(default_factory=list)
    marginal_gain_history: List[float] = Field(default_factory=list)
    stop_reason: str = ""
    updated_at: str = Field(default_factory=_utc_now)


class InitialFacetDecomposition(BaseModel):
    """Round 0 P-LLM output decomposing a topic into multi-perspective facets & initial gaps."""

    facets: List[ResearchFacet] = Field(default_factory=list)
    initial_gaps: List[KnowledgeGap] = Field(default_factory=list)
    seed_terms: List[str] = Field(default_factory=list)


class PlannedQuery(BaseModel):
    query: str
    target_gap_id: str = ""
    source_kind: Literal["academic", "preprint", "web", "dataset", "local"] = "academic"
    rationale: str = ""


class PlannedSnowball(BaseModel):
    seed_source_id: str
    direction: Literal["backward", "forward", "both"] = "both"
    target_gap_id: str = ""
    rationale: str = ""


class PlannedDeepRead(BaseModel):
    source_id: str
    target_sections: List[SectionRole] = Field(default_factory=list)
    target_gap_id: str = ""
    rationale: str = ""


class ResearchStepPlan(BaseModel):
    """Structured multi-action plan chosen by P-LLM after reading ResearchWorkingMemory."""

    should_stop: bool = False
    stop_rationale: str = ""
    queries: List[PlannedQuery] = Field(default_factory=list, max_length=4)
    snowballs: List[PlannedSnowball] = Field(default_factory=list, max_length=3)
    deep_reads: List[PlannedDeepRead] = Field(default_factory=list, max_length=3)
    round_strategy_summary: str = ""


class ReflectionUpdate(BaseModel):
    """Structured reflection produced by P-LLM after reading sanitized evidence from the round."""

    updated_facets: List[ResearchFacet] = Field(default_factory=list)
    resolved_gap_ids: List[str] = Field(default_factory=list)
    gap_note_updates: Dict[str, str] = Field(default_factory=dict)
    new_gaps: List[KnowledgeGap] = Field(default_factory=list)
    new_contradictions: List[ContradictionNote] = Field(default_factory=list)
    new_discovered_terms: List[str] = Field(default_factory=list)
    new_deep_read_candidates: List[DeepReadCandidate] = Field(default_factory=list)
    reflection_summary: str = ""


class DeepResearchBudget(BaseModel):
    min_rounds: int = Field(default=2, ge=1, le=100)
    max_rounds: int = Field(default=5, ge=1, le=1000)
    max_sources_total: int = Field(default=24, ge=1, le=5000)
    max_fulltext_per_round: int = Field(default=4, ge=1, le=50)
    max_hits_per_query: int = Field(default=5, ge=1, le=25)
    min_marginal_new_claims: int = Field(default=2, ge=0, le=50)
    enable_triage: bool = True


class DeepResearchRoundSummary(BaseModel):
    round_num: int
    strategy_summary: str = ""
    queries_run: List[str] = Field(default_factory=list)
    snowball_seeds: List[str] = Field(default_factory=list)
    deep_read_sources: List[str] = Field(default_factory=list)
    new_sources_ingested: int = 0
    new_chunks_stored: int = 0
    new_claims_extracted: int = 0
    rejected_hits: int = 0
    reflection_summary: str = ""


class DeepResearchReport(BaseModel):
    session_id: str
    research_topic: str
    rounds_executed: int
    total_sources: int
    total_chunks: int
    total_claims: int
    stop_reason: str
    working_memory: ResearchWorkingMemory
    round_summaries: List[DeepResearchRoundSummary] = Field(default_factory=list)
    landscape: Optional[TopicLandscapeView] = None
    extra: Dict[str, Any] = Field(default_factory=dict)
