"""Cross-Layer Compiler Validator auditing L1 FormalProblemSpec, L2 WorldModel, and L3 Hypotheses."""

from __future__ import annotations

from typing import Dict, List, Sequence

from rsi.kb.formal.dimensions import check_formula_dimensions, parse_unit_to_dimension
from rsi.kb.formal.models import (
    DimensionVector,
    FormalProblemSpec,
    FormalValidationReport,
    FormalizationRevisionAlert,
    ValidationIssue,
)
from rsi.kb.hypothesis.models import EvolvedHypothesis, QuestionTaxonomy, ResearchQuestion
from rsi.kb.world.models import WorldGraphState


def _build_symbol_dim_map(spec: FormalProblemSpec) -> Dict[str, DimensionVector]:
    out: Dict[str, DimensionVector] = {}
    for sym in spec.symbols:
        dim = sym.dimension if sym.dimension is not None else parse_unit_to_dimension(sym.unit)
        if dim is not None:
            out[sym.code_identifier] = dim
            out[sym.symbol_id] = dim
            if sym.linked_world_node_id:
                out[sym.linked_world_node_id] = dim
    return out


def validate_formal_spec(spec: FormalProblemSpec) -> FormalValidationReport:
    """Validate internal type, alias, bound, and dimensional consistency of an L1 FormalProblemSpec."""
    errors: List[ValidationIssue] = []
    warnings: List[ValidationIssue] = []

    seen_ids: set[str] = set()
    seen_codes: set[str] = set()
    seen_aliases: Dict[str, str] = {}
    sym_dims = _build_symbol_dim_map(spec)

    for sym in spec.symbols:
        if sym.symbol_id in seen_ids:
            errors.append(
                ValidationIssue(
                    severity="ERROR", layer="L1", code="DUPLICATE_SYMBOL_ID",
                    entity_id=sym.symbol_id, message=f"Duplicate symbol_id '{sym.symbol_id}'",
                )
            )
        seen_ids.add(sym.symbol_id)

        if not sym.code_identifier.isidentifier():
            errors.append(
                ValidationIssue(
                    severity="ERROR", layer="L1", code="INVALID_IDENTIFIER",
                    entity_id=sym.symbol_id, message=f"code_identifier '{sym.code_identifier}' is not a valid identifier",
                )
            )
        elif sym.code_identifier in seen_codes:
            errors.append(
                ValidationIssue(
                    severity="ERROR", layer="L1", code="DUPLICATE_IDENTIFIER",
                    entity_id=sym.symbol_id, message=f"Duplicate code_identifier '{sym.code_identifier}'",
                )
            )
        seen_codes.add(sym.code_identifier)

        if sym.domain_min is not None and sym.domain_max is not None and sym.domain_min > sym.domain_max:
            errors.append(
                ValidationIssue(
                    severity="ERROR", layer="L1", code="INVALID_DOMAIN_BOUNDS",
                    entity_id=sym.symbol_id, message=f"domain_min ({sym.domain_min}) > domain_max ({sym.domain_max})",
                )
            )

        if sym.dimension is None and parse_unit_to_dimension(sym.unit) is None:
            warnings.append(
                ValidationIssue(
                    severity="WARNING", layer="L1", code="UNRECOGNIZED_UNIT",
                    entity_id=sym.symbol_id, message=f"Unit '{sym.unit}' could not be parsed into a standard DimensionVector",
                )
            )

        for al in sym.aliases:
            key = al.strip().lower()
            if not key:
                continue
            if key in seen_aliases and seen_aliases[key] != sym.symbol_id:
                warnings.append(
                    ValidationIssue(
                        severity="WARNING", layer="L1", code="ALIAS_COLLISION",
                        entity_id=sym.symbol_id,
                        message=f"Alias '{al}' collides with symbol '{seen_aliases[key]}'",
                    )
                )
            seen_aliases[key] = sym.symbol_id

    if spec.primary_metric_symbol_id and spec.primary_metric_symbol_id not in seen_ids:
        errors.append(
            ValidationIssue(
                severity="ERROR", layer="L1", code="UNKNOWN_PRIMARY_METRIC",
                entity_id=spec.primary_metric_symbol_id,
                message=f"primary_metric_symbol_id '{spec.primary_metric_symbol_id}' is not registered in symbols",
            )
        )

    for iid in spec.intervention_symbol_ids:
        if iid not in seen_ids:
            errors.append(
                ValidationIssue(
                    severity="ERROR", layer="L1", code="UNKNOWN_INTERVENTION_SYMBOL",
                    entity_id=iid, message=f"intervention_symbol_id '{iid}' is not registered in symbols",
                )
            )

    # Check OperationalContracts
    for opc in spec.operational_contracts:
        if opc.target_symbol_id not in seen_ids:
            errors.append(
                ValidationIssue(
                    severity="ERROR", layer="L1", code="UNKNOWN_CONTRACT_SYMBOL",
                    entity_id=opc.contract_id,
                    message=f"OperationalContract targets unregistered symbol '{opc.target_symbol_id}'",
                )
            )
        if opc.formula_expr.strip():
            chk = check_formula_dimensions(opc.formula_expr, sym_dims)
            for err in chk.errors:
                errors.append(
                    ValidationIssue(
                        severity="ERROR", layer="L1", code="FORMULA_DIMENSIONAL_ERROR",
                        entity_id=opc.contract_id, message=err,
                    )
                )

    # Check FormalConstraints expressions
    for cst in spec.constraints:
        if cst.expression.strip():
            chk = check_formula_dimensions(cst.expression, sym_dims)
            for err in chk.errors:
                errors.append(
                    ValidationIssue(
                        severity="ERROR", layer="L1", code="CONSTRAINT_DIMENSIONAL_ERROR",
                        entity_id=cst.constraint_id, message=err,
                    )
                )

    return FormalValidationReport(ok=(len(errors) == 0), errors=errors, warnings=warnings)


def validate_world_graph(spec: FormalProblemSpec, world_state: WorldGraphState) -> FormalValidationReport:
    """Audit L2 Causal World Model variables and mounted SCM equations against L1 Typed Symbols."""
    errors: List[ValidationIssue] = []
    warnings: List[ValidationIssue] = []

    sym_by_node = {s.linked_world_node_id: s for s in spec.symbols if s.linked_world_node_id}
    sym_by_code = {s.code_identifier: s for s in spec.symbols}
    sym_dims = _build_symbol_dim_map(spec)

    for var in world_state.active_variables():
        sym = sym_by_node.get(var.node_id) or sym_by_code.get(var.node_id)
        if sym is None:
            warnings.append(
                ValidationIssue(
                    severity="WARNING", layer="L2", code="UNREGISTERED_WORLD_VARIABLE",
                    entity_id=var.node_id,
                    message=f"L2 variable '{var.node_id}' ({var.name}) is not yet bound to an L1 TypedSymbol",
                )
            )
            continue
        if var.unit and sym.unit:
            d_var = parse_unit_to_dimension(var.unit)
            d_sym = sym.dimension or parse_unit_to_dimension(sym.unit)
            if d_var is not None and d_sym is not None and not d_var.equals(d_sym):
                errors.append(
                    ValidationIssue(
                        severity="ERROR", layer="L2", code="WORLD_UNIT_MISMATCH",
                        entity_id=var.node_id,
                        message=f"L2 unit '{var.unit}' [{d_var.short_label()}] conflicts with L1 symbol '{sym.code_identifier}' unit '{sym.unit}' [{d_sym.short_label()}]",
                    )
                )

    # Validate mounted SCM equations dimensionally
    for eq in world_state.equations.values():
        chk = check_formula_dimensions(eq.formula_expr, sym_dims, allow_assignment_or_comparison=False)
        for err in chk.errors:
            errors.append(
                ValidationIssue(
                    severity="ERROR", layer="L2", code="SCM_DIMENSIONAL_ERROR",
                    entity_id=eq.eq_id, message=err,
                )
            )

    return FormalValidationReport(ok=(len(errors) == 0), errors=errors, warnings=warnings)


def validate_hypothesis(spec: FormalProblemSpec, hyp: EvolvedHypothesis) -> FormalValidationReport:
    """Audit L3 Hypothesis against L1 symbol registry and formal prediction consistency."""
    errors: List[ValidationIssue] = []
    warnings: List[ValidationIssue] = []
    sym_dims = _build_symbol_dim_map(spec)

    if hyp.formal_prediction.strip():
        chk = check_formula_dimensions(hyp.formal_prediction, sym_dims)
        for err in chk.errors:
            errors.append(
                ValidationIssue(
                    severity="ERROR", layer="L3", code="HYPOTHESIS_FORMULA_ERROR",
                    entity_id=hyp.hypothesis_id, message=err,
                )
            )
    if not hyp.falsifiable_criteria.strip():
        errors.append(
            ValidationIssue(
                severity="ERROR", layer="L3", code="MISSING_FALSIFIABLE_CRITERIA",
                entity_id=hyp.hypothesis_id, message="Hypothesis lacks falsifiable_criteria",
            )
        )
    if spec.guardrails and not any(
        g.symbol_id in hyp.falsifiable_criteria or g.requirement[:12] in hyp.falsifiable_criteria
        for g in spec.guardrails
    ):
        warnings.append(
            ValidationIssue(
                severity="WARNING", layer="L3", code="GUARDRAIL_NOT_MENTIONED",
                entity_id=hyp.hypothesis_id,
                message="Hypothesis falsifiable_criteria does not explicitly reference L1 guardrail metrics.",
            )
        )
    return FormalValidationReport(ok=(len(errors) == 0), errors=errors, warnings=warnings)


def check_assumption_pressure(
    spec: FormalProblemSpec,
    world_state: WorldGraphState,
    questions: Sequence[ResearchQuestion],
) -> List[FormalizationRevisionAlert]:
    """Detect when accumulated L2 conflicts & L3 boundary-failure questions challenge a Working Assumption."""
    alerts: List[FormalizationRevisionAlert] = []
    working_assumptions = [c for c in spec.constraints if not c.is_hard_invariant]
    if not working_assumptions:
        return alerts

    boundary_qs = [
        q
        for q in questions
        if q.taxonomy in (QuestionTaxonomy.BOUNDARY_ASSUMPTION_FAILURE, QuestionTaxonomy.CONTRADICTION)
    ]
    conflicted_edges = [e for e in world_state.active_edges() if e.recommend_regime_split or e.conflict_score >= 0.35]

    for wa in working_assumptions:
        tokens = {tok.lower() for tok in wa.name.split() if len(tok) >= 3} | {
            sid.lower() for sid in wa.referenced_symbol_ids
        }
        challenging: List[str] = []
        for q in boundary_qs:
            hay = f"{q.title} {q.question_statement} {q.rationale}".lower()
            if not tokens or any(t in hay for t in tokens):
                challenging.append(q.question_id)
        for e in conflicted_edges:
            if any(sid in (e.source_id, e.target_id) for sid in wa.referenced_symbol_ids):
                challenging.append(e.edge_id)
        if len(challenging) >= 2:
            alerts.append(
                FormalizationRevisionAlert(
                    constraint_id=wa.constraint_id,
                    constraint_name=wa.name,
                    challenging_evidence_count=len(challenging),
                    challenging_ids=challenging[:8],
                    recommendation=(
                        f"Working assumption '{wa.name}' is challenged by {len(challenging)} L2/L3 conflicts; "
                        "consider issuing a human-approved FormalProblemSpec v(k+1) revision."
                    ),
                )
            )
    return alerts
