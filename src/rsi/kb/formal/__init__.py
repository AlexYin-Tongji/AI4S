"""L1 Typed Symbol Registry & Problem Formalization Layer exports."""

from rsi.kb.formal.compiler import compile_formal_prompt_block, export_machine_contract
from rsi.kb.formal.dimensions import (
    DimensionalCheckResult,
    check_formula_dimensions,
    parse_unit_to_dimension,
)
from rsi.kb.formal.facade import FormalLayerFacade, FormalLayerStore
from rsi.kb.formal.models import (
    ConstraintKind,
    DimensionVector,
    DomainSpace,
    FormalConstraint,
    FormalProblemSpec,
    FormalSpecDraftOutput,
    FormalValidationReport,
    FormalizationRevisionAlert,
    GuardrailSpec,
    OperationalContract,
    ProblemParadigmType,
    TypedSymbol,
    ValidationIssue,
    ValueType,
)
from rsi.kb.formal.validator import (
    check_assumption_pressure,
    validate_formal_spec,
    validate_hypothesis,
    validate_world_graph,
)

__all__ = [
    "ConstraintKind",
    "DimensionVector",
    "DimensionalCheckResult",
    "DomainSpace",
    "FormalConstraint",
    "FormalLayerFacade",
    "FormalLayerStore",
    "FormalProblemSpec",
    "FormalSpecDraftOutput",
    "FormalValidationReport",
    "FormalizationRevisionAlert",
    "GuardrailSpec",
    "OperationalContract",
    "ProblemParadigmType",
    "TypedSymbol",
    "ValidationIssue",
    "ValueType",
    "check_assumption_pressure",
    "check_formula_dimensions",
    "compile_formal_prompt_block",
    "export_machine_contract",
    "parse_unit_to_dimension",
    "validate_formal_spec",
    "validate_hypothesis",
    "validate_world_graph",
]
