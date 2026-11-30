"""Domain models for L1 Typed Symbol Registry & Cross-Disciplinary Formal Problem Specification."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Dict, List, Literal, Optional
from uuid import uuid4

from pydantic import BaseModel, Field

from rsi.types import HardCoreStatus


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class ValueType(str, Enum):
    CONTINUOUS_SCALAR = "CONTINUOUS_SCALAR"
    DISCRETE_INT = "DISCRETE_INT"
    CATEGORICAL = "CATEGORICAL"
    BINARY = "BINARY"
    PROBABILITY_SIMPLEX = "PROBABILITY_SIMPLEX"
    DISTRIBUTION = "DISTRIBUTION"
    VECTOR_TENSOR = "VECTOR_TENSOR"
    GRAPH_STRUCTURE = "GRAPH_STRUCTURE"


class DimensionVector(BaseModel):
    """Cross-disciplinary physical, computational, biological & economic dimension exponent vector."""

    mass: float = 0.0        # M (kg)
    length: float = 0.0      # L (m)
    time: float = 0.0        # T (s)
    current: float = 0.0     # I (A)
    temperature: float = 0.0 # Theta (K)
    amount: float = 0.0      # N (mol)
    info: float = 0.0        # Information (bit / byte / token)
    currency: float = 0.0    # Monetary value (USD / CNY)
    count: float = 0.0       # Discrete entity count (ops, samples, vehicles, cells)

    def is_dimensionless(self, tol: float = 1e-6) -> bool:
        return all(
            abs(v) <= tol
            for v in (
                self.mass, self.length, self.time, self.current,
                self.temperature, self.amount, self.info, self.currency, self.count,
            )
        )

    def equals(self, other: "DimensionVector", tol: float = 1e-6) -> bool:
        return (
            abs(self.mass - other.mass) <= tol
            and abs(self.length - other.length) <= tol
            and abs(self.time - other.time) <= tol
            and abs(self.current - other.current) <= tol
            and abs(self.temperature - other.temperature) <= tol
            and abs(self.amount - other.amount) <= tol
            and abs(self.info - other.info) <= tol
            and abs(self.currency - other.currency) <= tol
            and abs(self.count - other.count) <= tol
        )

    def mul(self, other: "DimensionVector") -> "DimensionVector":
        return DimensionVector(
            mass=self.mass + other.mass,
            length=self.length + other.length,
            time=self.time + other.time,
            current=self.current + other.current,
            temperature=self.temperature + other.temperature,
            amount=self.amount + other.amount,
            info=self.info + other.info,
            currency=self.currency + other.currency,
            count=self.count + other.count,
        )

    def div(self, other: "DimensionVector") -> "DimensionVector":
        return DimensionVector(
            mass=self.mass - other.mass,
            length=self.length - other.length,
            time=self.time - other.time,
            current=self.current - other.current,
            temperature=self.temperature - other.temperature,
            amount=self.amount - other.amount,
            info=self.info - other.info,
            currency=self.currency - other.currency,
            count=self.count - other.count,
        )

    def power(self, exp: float) -> "DimensionVector":
        return DimensionVector(
            mass=self.mass * exp,
            length=self.length * exp,
            time=self.time * exp,
            current=self.current * exp,
            temperature=self.temperature * exp,
            amount=self.amount * exp,
            info=self.info * exp,
            currency=self.currency * exp,
            count=self.count * exp,
        )

    def short_label(self) -> str:
        parts = []
        for name, val in (
            ("M", self.mass),
            ("L", self.length),
            ("T", self.time),
            ("I", self.current),
            ("Θ", self.temperature),
            ("N", self.amount),
            ("Bit", self.info),
            ("$", self.currency),
            ("#", self.count),
        ):
            if abs(val) > 1e-6:
                if abs(val - 1.0) <= 1e-6:
                    parts.append(name)
                elif abs(val - round(val)) <= 1e-6:
                    parts.append(f"{name}^{int(round(val))}")
                else:
                    parts.append(f"{name}^{val:g}")
        return "·".join(parts) if parts else "1"


class TypedSymbol(BaseModel):
    """Canonical L1 symbol table entry binding scientific concept, notation, unit, dimension & bounds."""

    symbol_id: str = Field(default_factory=lambda: f"sym_{uuid4().hex[:8]}")
    canonical_name: str
    latex_symbol: str = ""
    code_identifier: str             # Valid Python identifier used in formulas & L2/L3 checks
    value_type: ValueType = ValueType.CONTINUOUS_SCALAR
    unit: str = "1"
    dimension: Optional[DimensionVector] = None
    domain_min: Optional[float] = None
    domain_max: Optional[float] = None
    aliases: List[str] = Field(default_factory=list)
    linked_world_node_id: Optional[str] = None
    definition: str = ""


class OperationalContract(BaseModel):
    """Formal mapping from abstract scientific construct to computable metric formula & measurement protocol."""

    contract_id: str = Field(default_factory=lambda: f"opc_{uuid4().hex[:8]}")
    construct_name: str
    target_symbol_id: str
    formula_expr: str = ""
    measurement_protocol: str
    preconditions: List[str] = Field(default_factory=list)
    empirical_channel: str = "controlled_experiment"


class ConstraintKind(str, Enum):
    CONSERVATION_LAW = "CONSERVATION_LAW"
    BOUNDS = "BOUNDS"
    MONOTONICITY = "MONOTONICITY"
    DIMENSIONAL_HOMOGENEITY = "DIMENSIONAL_HOMOGENEITY"
    FAIR_BASELINE = "FAIR_BASELINE"
    GUARDRAIL_THRESHOLD = "GUARDRAIL_THRESHOLD"
    DOMAIN_INVARIANT = "DOMAIN_INVARIANT"


class FormalConstraint(BaseModel):
    """Machine-checkable Hard Invariant (is_hard_invariant=True) or revisable Working Assumption."""

    constraint_id: str = Field(default_factory=lambda: f"cst_{uuid4().hex[:8]}")
    name: str
    kind: ConstraintKind = ConstraintKind.DOMAIN_INVARIANT
    expression: str = ""
    is_hard_invariant: bool = True
    description: str
    referenced_symbol_ids: List[str] = Field(default_factory=list)
    status: HardCoreStatus = HardCoreStatus.DRAFT_PENDING_HUMAN


class ProblemParadigmType(str, Enum):
    CAUSAL_EFFECT_IDENTIFICATION = "CAUSAL_EFFECT_IDENTIFICATION"
    MECHANISM_DISCOVERY = "MECHANISM_DISCOVERY"
    SCALING_LAW_MODELING = "SCALING_LAW_MODELING"
    PARETO_OPTIMIZATION = "PARETO_OPTIMIZATION"
    BOUNDARY_FALSIFICATION = "BOUNDARY_FALSIFICATION"
    ATTRIBUTION_ESTIMATION = "ATTRIBUTION_ESTIMATION"


class DomainSpace(BaseModel):
    """Applicable domain D: target system/population, environmental regimes, and explicit exclusions."""

    system_or_population: str
    scenario: str
    regime_bounds: Dict[str, str] = Field(default_factory=dict)
    time_window: str = "unspecified"
    region_or_environment: str = "unspecified"
    exclusions: List[str] = Field(default_factory=list)


class GuardrailSpec(BaseModel):
    symbol_id: str
    requirement: str
    threshold_expr: str = ""


class FormalProblemSpec(BaseModel):
    """Canonical L1 mathematical problem tuple P = (D, X, Y, C, O) + Typed Symbol Registry."""

    spec_id: str = Field(default_factory=lambda: f"spec_{uuid4().hex[:10]}")
    project_id: str
    version: int = 1
    supersedes_spec_id: Optional[str] = None
    revision_reason: str = ""
    query_raw: str
    # O: Paradigm
    paradigm: ProblemParadigmType = ProblemParadigmType.MECHANISM_DISCOVERY
    # D: Domain & Regime Space
    domain_space: DomainSpace
    # Typed Symbol Registry
    symbols: List[TypedSymbol] = Field(default_factory=list)
    # Operationalization Contracts
    operational_contracts: List[OperationalContract] = Field(default_factory=list)
    # X: Intervention / Design Symbol IDs
    intervention_symbol_ids: List[str] = Field(default_factory=list)
    # Y: Primary Objective Metric & Guardrails
    primary_metric_symbol_id: str = ""
    objective_direction: Literal["maximize", "minimize", "identify_effect", "discover_law"] = "identify_effect"
    guardrails: List[GuardrailSpec] = Field(default_factory=list)
    baseline_definition: str = ""
    # C: Hard Invariants & Working Assumptions
    constraints: List[FormalConstraint] = Field(default_factory=list)
    status: HardCoreStatus = HardCoreStatus.DRAFT_PENDING_HUMAN
    compiled_prompt_block: str = ""
    spec_hash: str = ""
    created_at: str = Field(default_factory=_utc_now)


class ValidationIssue(BaseModel):
    severity: Literal["ERROR", "WARNING"]
    layer: Literal["L1", "L2", "L3"]
    code: str
    entity_id: str
    message: str


class FormalValidationReport(BaseModel):
    ok: bool
    errors: List[ValidationIssue] = Field(default_factory=list)
    warnings: List[ValidationIssue] = Field(default_factory=list)


class FormalizationRevisionAlert(BaseModel):
    constraint_id: str
    constraint_name: str
    challenging_evidence_count: int
    challenging_ids: List[str] = Field(default_factory=list)
    recommendation: str


# ============================================================
# LLM Synthesis Output Schema
# ============================================================
class FormalSpecDraftOutput(BaseModel):
    paradigm: ProblemParadigmType
    domain_space: DomainSpace
    symbols: List[TypedSymbol]
    operational_contracts: List[OperationalContract] = Field(default_factory=list)
    intervention_symbol_ids: List[str] = Field(default_factory=list)
    primary_metric_symbol_id: str = ""
    objective_direction: Literal["maximize", "minimize", "identify_effect", "discover_law"] = "identify_effect"
    guardrails: List[GuardrailSpec] = Field(default_factory=list)
    baseline_definition: str = ""
    constraints: List[FormalConstraint] = Field(default_factory=list)
