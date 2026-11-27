"""Pydantic schemas for M2 Candidate Hypothesis Generation, Sandbox Check, Dedup, and Preregistration."""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, field_validator, model_validator

from rsi.kb.models import FalsifiablePrediction, HypothesisSet
from rsi.anchor.probe_response import ProbeResponseMode
from rsi.limits import MIN_AGENT_ROUNDS, MIN_INNER_ITERATIONS
from rsi.types import HypothesisRole


class HypothesisDraftItem(BaseModel):
    """Single candidate hypothesis produced by M2 generator before T2 SHA-256 locking."""

    hid: str = Field(min_length=1, max_length=100, pattern=r"^[\w-]+$")
    role: HypothesisRole
    summary: str
    prior_weight: float = Field(ge=0.05, le=0.90)
    falsifiable_predictions: List[FalsifiablePrediction] = Field(default_factory=list)
    auxiliary_assumptions: List[str] = Field(default_factory=list)
    baseline_marginals: Dict[str, Any] = Field(default_factory=dict)
    model_program_code: str


MAX_ANCHOR_PROBE_ROWS = 12


class ParameterSpec(BaseModel):
    """Single shared control or context parameter in the M2 -> M3 -> M4 contract."""

    name: str = Field(min_length=1, max_length=64, pattern=r"^[A-Za-z][A-Za-z0-9_]*$")
    label: str = Field(default="", max_length=120)
    low: FiniteFloat = 0.0
    high: FiniteFloat = 1.0
    default: FiniteFloat = 0.5
    unit: str = Field(default="", max_length=64)

    @model_validator(mode="after")
    def validate_bounds(self) -> "ParameterSpec":
        if self.high <= self.low:
            raise ValueError(f"参数 {self.name} 的上限必须大于下限。")
        if not (self.low <= self.default <= self.high):
            self.default = round(0.5 * (self.low + self.high), 6)
        return self


class SharedParameterSpace(BaseModel):
    """Shared numerical parameter space bridging M2 preregistered hypotheses and M3/M4 experiments."""

    parameters: List[ParameterSpec] = Field(min_length=1, max_length=12)
    primary_metric_name: str = Field(default="", max_length=120)
    primary_metric_units: str = Field(default="", max_length=80)

    @field_validator("parameters")
    @classmethod
    def validate_unique_names(cls, params: List[ParameterSpec]) -> List[ParameterSpec]:
        if len({p.name for p in params}) != len(params):
            raise ValueError("SharedParameterSpace 中参数名必须互不重复。")
        return params


class PriorProbeDesign(BaseModel):
    """Compact canonical anchor probe (2-12 rows) for M2 prior self-check & deduplication only.

    Full experimental / factorial design belongs to M3 BOED, never M2.
    """

    columns: List[str] = Field(min_length=1, max_length=16)
    column_labels: List[str] = Field(default_factory=list, max_length=16,
        description="供研究者阅读的列名（含单位），与 columns 按顺序一一对应。例如：电网容量指数。")
    rows: List[List[FiniteFloat]] = Field(min_length=2, max_length=MAX_ANCHOR_PROBE_ROWS)
    row_labels: List[str] = Field(min_length=2, max_length=MAX_ANCHOR_PROBE_ROWS)
    response_mode: ProbeResponseMode = "categorical"
    # Index 1 names the event whose P(event | this row) is returned by the model.
    binary_outcome_labels: tuple[str,str] = ("未发生", "发生")

    @model_validator(mode="after")
    def validate_coordinates(self) -> "PriorProbeDesign":
        if len(self.rows) != len(self.row_labels) or any(len(row) != len(self.columns) for row in self.rows):
            raise ValueError("探针行、情境名称和变量列的维度必须一致。")
        if self.column_labels and (len(self.column_labels) != len(self.columns)
                                   or any(not label.strip() for label in self.column_labels)):
            raise ValueError("探针的显示名称应逐列填写。")
        if len({tuple(row) for row in self.rows}) < 2:
            raise ValueError("探针至少需要两种不同的实验条件。")
        if self.response_mode == "conditional_binary" and (
            not all(x.strip() for x in self.binary_outcome_labels)
            or len(set(x.strip() for x in self.binary_outcome_labels)) != 2
        ):
            raise ValueError("二元探针需明确区分事件未发生与发生的标签。")
        return self


class HypothesisSetDraft(BaseModel):
    """Structured P-LLM output proposing H0 + >=2 mutually exclusive competing mechanisms."""

    competing_hypotheses: List[HypothesisDraftItem]
    parameter_space: Optional[SharedParameterSpace] = Field(
        default=None,
        description="M2 与 M3/M4 共用的精炼参数空间（3-8 个核心参数及上下界）。",
    )
    probe: Optional[PriorProbeDesign] = Field(
        default=None,
        description="仅用于 M2 自检与去重的轻量锚定探针（建议 4-8 行，硬上限 12 行；完整实验矩阵由 M3 设计）。",
    )
    design_notes: str = ""

    @field_validator("competing_hypotheses")
    @classmethod
    def validate_distinct_ids(cls, hypotheses: List[HypothesisDraftItem]) -> List[HypothesisDraftItem]:
        if len({h.hid.casefold() for h in hypotheses}) != len(hypotheses):
            raise ValueError("同一候选组中每个假设必须使用独立的标识符。")
        return hypotheses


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
    probe: Optional[PriorProbeDesign] = None


class FindingDraft(BaseModel):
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
    scope: Literal["candidate", "shared_contract"] = "candidate"
    contract_change: Literal["none", "input_columns", "response_mode", "candidate_roles", "prior_allocation"] = "none"


class CritiqueFinding(FindingDraft):
    issue_id: str = ""
    changed_evidence: str = ""
    changed_rows: List[int] = Field(default_factory=list)
    changed_field: str = ""


class IssueCheck(BaseModel):
    issue_id: str
    status: Literal["RESOLVED", "OPEN"]
    evidence: str = Field(min_length=1, max_length=1000)


class NewReviewFinding(FindingDraft):
    changed_evidence: str = Field(min_length=1, max_length=1000,
                                  description="引用本次改变的程序、判据或具体探针，说明新发现如何影响证伪。")
    changed_rows: List[int] = Field(default_factory=list, description="对未修改的候选新增硬伤，须列出实际发生变化的探针行号（1 起）。")
    changed_field: str = Field(default="", description="新增硬伤若来自候选改动，填写变化清单中的字段名。")


class FollowupCritique(BaseModel):
    checks: List[IssueCheck]
    new_findings: List[NewReviewFinding] = Field(default_factory=list)
    summary: str = Field(min_length=1, max_length=1200)


class AdversarialCritiqueDraft(BaseModel):
    verdict: Literal["PASS", "MINOR_NOTES", "MAJOR_REVISION_REQUIRED"]
    findings: List[FindingDraft] = Field(default_factory=list)
    summary: str = ""

    @model_validator(mode="after")
    def require_consistent_verdict(self):
        serious = any(f.severity == "HIGH" for f in self.findings)
        if serious != (self.verdict == "MAJOR_REVISION_REQUIRED"):
            raise ValueError("重大修订必须有具体 HIGH 硬伤；HIGH 硬伤必须处理。")
        return self


class AdversarialCritiqueReport(BaseModel):
    """Clean-context anonymous adversarial critique archived with preregistration."""

    verdict: Literal["PASS", "MINOR_NOTES", "MAJOR_REVISION_REQUIRED"]
    findings: List[CritiqueFinding] = Field(default_factory=list)
    alias_map: Dict[str, str] = Field(default_factory=dict)
    summary: str = ""
    checks: List[IssueCheck] = Field(default_factory=list)


class ProbeRowEdit(BaseModel):
    row_number: Optional[int] = Field(default=None, ge=1, description="更新已有行用从 1 开始的行号，新增行留空。")
    values: List[FiniteFloat]
    label: str = Field(min_length=1)


class HypothesisRevisionPatch(BaseModel):
    model_config = ConfigDict(extra="forbid")
    candidate_updates: List[HypothesisDraftItem]
    probe_edits: List[ProbeRowEdit] = Field(default_factory=list, max_length=8)
    prior_weights: Dict[str, FiniteFloat] = Field(default_factory=dict, description="有具体先验硬伤时才返回所有候选修订后的权重。")


class M2RunRequest(BaseModel):
    objective_id: Optional[str] = None
    supersedes_id: Optional[str] = None
    tau_sim: float = Field(default=0.88, gt=0.0, lt=1.0)
    tau_pred: float = Field(default=0.05, ge=0.0, le=1.0)
    enable_adversary: Literal[True] = True
    max_revision_rounds: int = Field(default=2, ge=1, le=10)
    max_critique_revisions: int = Field(default=1, ge=0, le=2)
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
