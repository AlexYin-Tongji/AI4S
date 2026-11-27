"""Pydantic schemas for M0 Cold-Start, Snowball Retrieval, HAG 5-Card Calibration Package, and Revisions."""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional, Tuple

from pydantic import BaseModel, Field

from rsi.anchor.data_vault import DataVaultEntry
from rsi.anchor.ledger import SnapshotRecord
from rsi.evolve.trace_store import M0AlignmentDiff
from rsi.kb.models import (
    CanonicalTerm,
    EvalAnchor,
    HardCoreAxiom,
    ModelingRouteDraft,
    OpenConflict,
    OperationalDefinition,
    PublicDatasetMeta,
    ResearchIssue,
    ResearchProgramCharter,
    ResearchScope,
    VariableNode,
)
from rsi.types import (
    ClaimType,
    EffectSign,
    EvidenceGrade,
    HAGDecision,
    PAGEndpoint,
    RelationKind,
    ResearchParadigm,
    VariableRole,
)


# ============================================================
# M0-1: Intent Decomposition
# ============================================================
class TargetConstruct(BaseModel):
    subject: str
    outcome_variable: str
    inquiry_goals: List[str] = Field(default_factory=list)
    estimates_factor_shares: Optional[bool] = Field(
        default=None,
        description="True only when the target quantity is a set of relative factor shares or relative importance values. A proportion used as an input is not a target share.",
    )


class AmbiguitySlot(BaseModel):
    slot_id: str
    question: str
    candidate_options: List[str]
    default_for_draft: str
    purpose: Literal["population", "scenario", "region", "time_window", "empirical_channel", "proportion_metric", "other"] = "other"

    def effective_purpose(self) -> str:
        if self.purpose != "other":
            return self.purpose
        return {
            "population_scope": "population", "population_boundary": "population",
            "scenario_boundary": "scenario", "scenario_scope": "scenario",
            "geographic_scope": "region", "time_window": "time_window",
            "empirical_channel": "empirical_channel",
            "proportion_operationalization": "proportion_metric",
        }.get(self.slot_id, "other")


class IntentDecomposition(BaseModel):
    query_raw: str
    research_paradigm: ResearchParadigm
    target_construct: TargetConstruct
    ambiguity_slots: List[AmbiguitySlot] = Field(default_factory=list)
    initial_keywords: List[str] = Field(default_factory=list)

    def estimates_proportions(self) -> bool:
        if self.target_construct.estimates_factor_shares is not None:
            return self.target_construct.estimates_factor_shares
        text = " ".join([self.query_raw, self.target_construct.outcome_variable]).lower()
        return any(term in text for term in (
            "占比", "贡献率", "相对重要性", "相对贡献", "提及比例", "proportion",
            "relative importance", "relative contribution", "factor shares",
        ))


# ============================================================
# M0-2: Search & Quarantined Extraction
# ============================================================
class SearchQueryPlan(BaseModel):
    round_1_breadth: List[str] = Field(default_factory=list)
    round_2_quantitative_and_counterexample: List[str] = Field(default_factory=list)
    round_3_datasets_and_channels: List[str] = Field(default_factory=list)


class RawSearchHit(BaseModel):
    provider: str
    title: str
    authors: List[str] = Field(default_factory=list)
    pub_year: Optional[int] = None
    venue: str = ""
    doi: Optional[str] = None
    arxiv_id: Optional[str] = None
    url: Optional[str] = None
    oa_pdf_url: Optional[str] = None
    raw_text: str = ""
    full_text: str = ""
    citation_count: int = 0
    references_ids: List[str] = Field(default_factory=list)
    is_dataset_candidate: bool = False
    search_round: int = 1


class QuarantinedTripleExtraction(BaseModel):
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


class QuarantinedEvidenceCard(BaseModel):
    """Structured PaperCard produced ONLY by tool-free Q-LLM from untrusted external text."""

    title: str
    pub_year: int = 2025
    venue: str = ""
    sample_size: int = 0
    grade: EvidenceGrade = EvidenceGrade.SURVEY_INDUSTRY_REPORT
    is_topic_relevant: bool = True
    domain_match: float = Field(default=0.8, gt=0.0, le=1.0)
    abstract_summary: str = ""
    problem_summary: str = ""
    method_summary: str = ""
    key_results_summary: str = ""
    assumptions: List[str] = Field(default_factory=list)
    limitations: List[str] = Field(default_factory=list)
    triples: List[QuarantinedTripleExtraction] = Field(default_factory=list)
    is_public_dataset: bool = False
    dataset_name: Optional[str] = None
    dataset_url: Optional[str] = Field(default=None, description="URL for accessing the actual dataset, copied verbatim from the source. Leave null if only a publication is linked.")
    dataset_description: Optional[str] = None
    dataset_variables: List[str] = Field(default_factory=list)


# ============================================================
# M0-3: Bottom-Up Four-Tier KB Bootstrap Plan (T3 -> T1 -> T0 -> T2)
# ============================================================
class BootstrapFactorProposal(BaseModel):
    node_id: str
    name: str
    symbol: str = ""
    role: VariableRole
    description: str = ""
    aliases: List[str] = Field(default_factory=list)
    unit: Optional[str] = None
    value_range: Optional[Tuple[float, float]] = None
    prior_support_ratio: float = Field(default=0.65, ge=0.05, le=0.95)
    prior_proportion_guess: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    suspected_endpoint: PAGEndpoint = PAGEndpoint.PARTIAL_UV
    supporting_source_ids: List[str] = Field(default_factory=list)
    supporting_claim_ids: List[str] = Field(default_factory=list)


class BootstrapEdgeProposal(BaseModel):
    """Multi-hop PAG mechanism / trade-off / regime edge proposal grounded in T3 claims."""

    source_id: str
    target_id: str
    relation_kind: RelationKind = RelationKind.CAUSAL_EFFECT
    effect_sign: EffectSign = EffectSign.UNKNOWN
    effect_summary: str = ""
    condition_context: str = "global"
    prior_support_ratio: float = Field(default=0.65, ge=0.05, le=0.95)
    suspected_endpoint: PAGEndpoint = PAGEndpoint.PARTIAL_UV
    supporting_source_ids: List[str] = Field(default_factory=list)
    supporting_claim_ids: List[str] = Field(default_factory=list)


class BootstrapPlan(BaseModel):
    scope: ResearchScope
    glossary: List[CanonicalTerm] = Field(default_factory=list)
    axioms: List[HardCoreAxiom]
    operational_definitions: List[OperationalDefinition] = Field(default_factory=list)
    eval_anchor: Optional[EvalAnchor] = None
    outcome_node_id: str
    outcome_node_name: str
    factors: List[BootstrapFactorProposal]
    proposed_edges: List[BootstrapEdgeProposal] = Field(default_factory=list)
    modeling_routes: List[ModelingRouteDraft] = Field(default_factory=list)


# ============================================================
# M0-4: 5-Card Calibration Package & Human Revision Patch
# ============================================================
class Card1ScopeAndSlots(BaseModel):
    query_raw: str
    research_paradigm: ResearchParadigm
    ambiguity_slots: List[AmbiguitySlot]
    current_slot_selections: Dict[str, str] = Field(default_factory=dict)
    draft_scope: Optional[ResearchScope] = None


class Card2T0Constraints(BaseModel):
    glossary: List[CanonicalTerm] = Field(default_factory=list)
    axioms: List[HardCoreAxiom]
    operational_definitions: List[OperationalDefinition]
    eval_anchor: Optional[EvalAnchor] = None


class EdgeHeatmapRow(BaseModel):
    edge_id: str
    source_name: str
    target_name: str
    pag_endpoint: str
    relation_kind: str = "CAUSAL_EFFECT"
    condition_context: str = "global"
    uncertainty_u: float
    conflict_score: float
    w_lit_post: float
    supporting_source_ids: List[str] = Field(default_factory=list)
    claim_count: int = 0


class Card3T1Skeleton(BaseModel):
    nodes: List[VariableNode]
    edges: List[EdgeHeatmapRow]
    mermaid_graph: str
    proportion_prior_preview: Dict[str, float] = Field(default_factory=dict)


class Card4T2ConflictsAndRoutes(BaseModel):
    open_issues: List[ResearchIssue] = Field(default_factory=list)
    open_conflicts: List[OpenConflict]
    modeling_routes: List[ModelingRouteDraft]


class SourceBrief(BaseModel):
    source_id: str
    title: str
    pub_year: int
    grade: str
    source_tier: str = "PREPRINT"
    reading_depth: str = "ABSTRACT_ONLY"
    ess_single: float
    verification_status: str
    tags: List[str] = Field(default_factory=list)


class Card5T3SourcesAndVault(BaseModel):
    total_active_sources: int
    grade_distribution: Dict[str, int]
    top_sources: List[SourceBrief]
    public_datasets: List[PublicDatasetMeta]
    mounted_private_datasets: List[DataVaultEntry]


class CalibrationPackage(BaseModel):
    """One-screen, 5-card structured decision package delivered at M0-4 HAG."""

    project_id: str
    revision_round: int
    card1_scope: Card1ScopeAndSlots
    card2_t0: Card2T0Constraints
    card3_t1: Card3T1Skeleton
    card4_t2: Card4T2ConflictsAndRoutes
    card5_t3: Card5T3SourcesAndVault

    def to_markdown(self) -> str:
        lines: List[str] = [
            f"# M0 冷启动校准包（项目：{self.project_id} · 第 {self.revision_round} 轮）",
            "",
            "## 卡片 1：研究口径与边界确认卡",
            f"- **原始需求**：{self.card1_scope.query_raw}",
            f"- **判定范式**：`{self.card1_scope.research_paradigm.value}`",
        ]
        if self.card1_scope.draft_scope:
            sc = self.card1_scope.draft_scope
            lines.append(
                f"- **草案范围**：人群=`{sc.population}` | 场景=`{sc.scenario}` | 地域=`{sc.region}` | 时间=`{sc.time_window}`"
            )
        lines.append("- **待确认歧义槽位**：")
        for slot in self.card1_scope.ambiguity_slots:
            sel = self.card1_scope.current_slot_selections.get(slot.slot_id, slot.default_for_draft)
            lines.append(f"  - `{slot.slot_id}`（{slot.question}）：当前选择 = **{sel}**")
            for idx, opt in enumerate(slot.candidate_options, 1):
                lines.append(f"    - [{idx}] {opt}")

        lines.extend(["", "## 卡片 2：T0 硬核约束与口径卡（DRAFT_PENDING_HUMAN）"])
        for ax in self.card2_t0.axioms:
            lines.append(f"- **{ax.name}**：`{ax.expression}` — {ax.description}")
        for opd in self.card2_t0.operational_definitions:
            lines.append(
                f"- **口径定义 [{opd.target_construct}]**：`{opd.metric_name}` = `{opd.mathematical_formula}`（通道：`{opd.empirical_channel}`）"
            )

        lines.extend(["", "## 卡片 3：T1 初始因素图谱与无知/冲突热力图"])
        lines.append("| 变量ID | 变量名 | 角色 | 来源 |")
        lines.append("| :--- | :--- | :--- | :--- |")
        for n in self.card3_t1.nodes:
            lines.append(f"| `{n.node_id}` | {n.name} | `{n.role.value}` | `{n.origin}` |")
        lines.extend(["", "| 边 | PAG端点 | 无知度 u | 冲突度 | 文献先验权重 |", "| :--- | :---: | :---: | :---: | :---: |"])
        for e in self.card3_t1.edges:
            lines.append(
                f"| {e.source_name} → {e.target_name} | `{e.pag_endpoint}` | {e.uncertainty_u:.2f} | {e.conflict_score:.2f} | {e.w_lit_post:.2f} |"
            )
        if self.card3_t1.proportion_prior_preview:
            lines.extend(["", "- **文献先验占比初估（未经实证，高无知度）**："])
            for k, v in self.card3_t1.proportion_prior_preview.items():
                lines.append(f"  - {k}: {v * 100:.1f}%")
        lines.extend(["", "```mermaid", self.card3_t1.mermaid_graph, "```"])

        lines.extend(["", "## 卡片 4：T2 文献分歧与可选实证路线卡（未锁预注册哈希）"])
        if self.card4_t2.open_conflicts:
            lines.append("### 识别到的关键文献分歧")
            for c in self.card4_t2.open_conflicts:
                spread_str = f"（极差 {c.spread * 100:.1f}%）" if c.spread is not None else ""
                mods = ", ".join(c.suspected_moderators) if c.suspected_moderators else "待探索"
                lines.append(f"- **{c.factor_or_edge}**{spread_str}：{c.summary} | 疑似调节/混杂：`{mods}`")
        else:
            lines.append("- 暂未检测到显著定量分歧。")
        lines.append("### 可选实证建模路线草案")
        for r in self.card4_t2.modeling_routes:
            lines.append(f"- **{r.title}**（`{r.model_family}` / 通道：`{r.required_channel}`）：{r.description}")

        lines.extend(["", "## 卡片 5：T3 信源分级清单与私有数据挂载"])
        lines.append(f"- 有效文献信源数：**{self.card5_t3.total_active_sources}** | GRADE 分布：`{self.card5_t3.grade_distribution}`")
        for s in self.card5_t3.top_sources:
            lines.append(
                f"  - `[{s.source_id}]` ({s.pub_year}) {s.title} | GRADE=`{s.grade}` | ESS={s.ess_single:.2f} | 校验=`{s.verification_status}`"
            )
        if self.card5_t3.public_datasets:
            lines.append("- **发现的公开数据集**：")
            for ds in self.card5_t3.public_datasets:
                lines.append(f"  - {ds.name}（样本量：{ds.sample_size or '未知'}）：{ds.description}")
        if self.card5_t3.mounted_private_datasets:
            lines.append("- **已挂载只读私有数据卷**：")
            for entry in self.card5_t3.mounted_private_datasets:
                lines.append(
                    f"  - `{entry.dataset_id}`: {entry.original_filename}（{entry.row_count} 行，哈希 `{entry.sha256[:22]}...`）"
                )
        return "\n".join(lines)


class NodeMergeInstruction(BaseModel):
    source_node_ids: List[str]
    new_node_id: str
    new_name: str
    description: str = ""


class EdgeDirectionFix(BaseModel):
    edge_id: str
    pag_endpoint: PAGEndpoint


class HumanRevisionPatch(BaseModel):
    """Structured human feedback submitted at M0-4 Human Alignment Gate (HAG)."""

    decision: HAGDecision
    selected_slots: Dict[str, str] = Field(default_factory=dict)
    scope_overrides: Dict[str, Any] = Field(default_factory=dict)
    add_variables: List[VariableNode] = Field(default_factory=list)
    remove_variable_ids: List[str] = Field(default_factory=list)
    merge_instructions: List[NodeMergeInstruction] = Field(default_factory=list)
    edge_direction_fixes: List[EdgeDirectionFix] = Field(default_factory=list)
    ban_source_ids: List[str] = Field(default_factory=list)
    upload_dataset_paths: List[str] = Field(default_factory=list)
    delta_search_queries: List[str] = Field(default_factory=list)
    freeform_notes: str = ""


class M0RunResult(BaseModel):
    project_id: str
    status: Literal["AWAITING_HAG", "APPROVED_READY_FOR_M1", "STOPPED_WITH_REPORT"]
    revision_rounds: int
    intent: IntentDecomposition
    calibration_package: CalibrationPackage
    charter: Optional[ResearchProgramCharter] = None
    kb_v0_snapshot: Optional[SnapshotRecord] = None
    alignment_diff: Optional[M0AlignmentDiff] = None
    exploratory_report_md: Optional[str] = None
