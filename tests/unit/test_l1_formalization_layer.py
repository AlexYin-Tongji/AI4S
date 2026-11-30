"""Unit tests for L1 Typed Symbols, Cross-Disciplinary Dimensional Checker, Cross-Layer Validator & Versioning."""

from __future__ import annotations

from pathlib import Path

import pytest

from rsi.anchor import AnchorViolationError
from rsi.kb import KnowledgeBase, PAGPatchProposal
from rsi.kb.formal import (
    ConstraintKind,
    DomainSpace,
    FormalConstraint,
    FormalProblemSpec,
    GuardrailSpec,
    OperationalContract,
    ProblemParadigmType,
    TypedSymbol,
    ValueType,
    check_formula_dimensions,
    parse_unit_to_dimension,
    validate_formal_spec,
)
from rsi.kb.hypothesis import EvolvedHypothesis, QuestionTaxonomy, ResearchQuestion
from rsi.kb.world import (
    StructuralEquationSpec,
    VariableCategory,
    WorldCausalEdge,
    WorldGraphState,
    WorldVariable,
)
from rsi.types import CallerContext, HardCoreStatus, ModuleRole, PAGEndpoint


def test_cross_disciplinary_unit_parser_and_dimensional_ast_checker() -> None:
    d_bw = parse_unit_to_dimension("GB/s")
    assert d_bw is not None and d_bw.info == 1 and d_bw.time == -1
    d_acc = parse_unit_to_dimension("m/s^2")
    assert d_acc is not None and d_acc.length == 1 and d_acc.time == -2
    d_conc = parse_unit_to_dimension("mg/L")
    assert d_conc is not None and d_conc.mass == 1 and d_conc.length == -3
    d_molar = parse_unit_to_dimension("mM")
    assert d_molar is not None and d_molar.amount == 1 and d_molar.length == -3

    sym_dims = {
        "power_w": parse_unit_to_dimension("W"),
        "voltage_v": parse_unit_to_dimension("V"),
        "current_a": parse_unit_to_dimension("A"),
        "t_prefill": parse_unit_to_dimension("ms"),
        "t_decode": parse_unit_to_dimension("ms"),
        "mem_gb": parse_unit_to_dimension("GB"),
        "ratio_x": parse_unit_to_dimension("ratio"),
    }
    # Valid physics identity: W == V * A
    ok_phys = check_formula_dimensions("power_w == voltage_v * current_a", sym_dims)
    assert ok_phys.ok is True

    # Valid latency addition: ms + ms
    ok_lat = check_formula_dimensions("t_prefill + t_decode <= 200", sym_dims)
    assert ok_lat.ok is True

    # Invalid dimensional addition: ms + GB MUST FAIL!
    bad_add = check_formula_dimensions("t_prefill + mem_gb", sym_dims)
    assert bad_add.ok is False
    assert any("Dimensional mismatch" in e for e in bad_add.errors)

    # Invalid non-dimensionless argument inside exp(): exp(t_prefill) MUST FAIL!
    bad_exp = check_formula_dimensions("exp(t_prefill)", sym_dims)
    assert bad_exp.ok is False
    assert any("dimensionless" in e for e in bad_exp.errors)

    # Valid dimensionless exp(ratio_x)
    assert check_formula_dimensions("exp(ratio_x)", sym_dims).ok is True

    # Undeclared variable MUST FAIL!
    bad_sym = check_formula_dimensions("unknown_var + t_prefill", sym_dims)
    assert bad_sym.ok is False
    assert any("Undeclared symbol" in e for e in bad_sym.errors)


def test_l1_cross_layer_validation_assumption_pressure_and_versioning(tmp_path: Path) -> None:
    kb = KnowledgeBase("proj_l1", tmp_path / "proj_l1")
    ctx_m0 = CallerContext(role=ModuleRole.M0)
    ctx_anchor = CallerContext(role=ModuleRole.ANCHOR, hag_approval_token="hag_signed_01")

    spec = FormalProblemSpec(
        project_id="proj_l1",
        version=1,
        query_raw="Evaluate KV-cache quantization impact on LLM serving throughput under latency guardrails",
        paradigm=ProblemParadigmType.PARETO_OPTIMIZATION,
        domain_space=DomainSpace(
            system_or_population="70B Transformer inference server",
            scenario="Long-context batched serving",
            regime_bounds={"context_len": "8k-64k"},
            exclusions=["Training workloads"],
        ),
        symbols=[
            TypedSymbol(
                symbol_id="sym_qbits",
                canonical_name="KV Quantization Bitwidth",
                latex_symbol="b_{kv}",
                code_identifier="kv_bits",
                value_type=ValueType.DISCRETE_INT,
                unit="bit",
                domain_min=2,
                domain_max=16,
                linked_world_node_id="kv_bits",
                definition="Bitwidth of quantized KV cache tensors",
            ),
            TypedSymbol(
                symbol_id="sym_t_base",
                canonical_name="Baseline Latency",
                code_identifier="t_base",
                unit="ms",
                domain_min=0.0,
                definition="FP16 baseline end-to-end latency",
            ),
            TypedSymbol(
                symbol_id="sym_t_new",
                canonical_name="Quantized Latency",
                code_identifier="t_new",
                unit="ms",
                domain_min=0.0,
                linked_world_node_id="latency_ms",
                definition="Quantized serving latency",
            ),
            TypedSymbol(
                symbol_id="sym_speedup",
                canonical_name="Serving Speedup",
                code_identifier="speedup",
                unit="ratio",
                domain_min=0.0,
                definition="Ratio of baseline to quantized latency",
            ),
        ],
        operational_contracts=[
            OperationalContract(
                construct_name="Inference Speedup",
                target_symbol_id="sym_speedup",
                formula_expr="speedup = t_base / t_new",
                measurement_protocol="Measure p50 wall-clock latency over 500 fixed prompts",
            )
        ],
        intervention_symbol_ids=["sym_qbits"],
        primary_metric_symbol_id="sym_speedup",
        objective_direction="maximize",
        guardrails=[GuardrailSpec(symbol_id="sym_t_new", requirement="Keep p99 latency under SLA", threshold_expr="t_new <= 250")],
        baseline_definition="FP16 unquantized KV cache on identical GPU",
        constraints=[
            FormalConstraint(
                constraint_id="cst_hard_pos",
                name="Positive latency bound",
                kind=ConstraintKind.BOUNDS,
                expression="t_new > 0",
                is_hard_invariant=True,
                description="Latency must be strictly positive",
                referenced_symbol_ids=["sym_t_new"],
            ),
            FormalConstraint(
                constraint_id="cst_soft_uniform",
                name="Uniform quantization error assumption",
                kind=ConstraintKind.DOMAIN_INVARIANT,
                is_hard_invariant=False,
                description="Assumes outlier channels do not dominate quantization error",
                referenced_symbol_ids=["kv_bits"],
            ),
        ],
    )

    # 1. Spec validates cleanly & compiles prompt block + machine contract
    assert validate_formal_spec(spec).ok is True
    saved = kb.formal.save_draft(ctx_m0, spec)
    assert "L1 形式化问题规范" in saved.compiled_prompt_block
    assert "kv_bits" in saved.compiled_prompt_block
    contract = kb.formal.export_contract(ctx_m0)
    assert contract is not None and contract["spec_hash"] == saved.spec_hash

    # 2. Cross-layer validator catches L2 unit mismatch and L3 bad formula
    bad_world = WorldGraphState(
        variables={
            "kv_bits": WorldVariable(node_id="kv_bits", name="KV Bits", category=VariableCategory.INTERVENTION_DESIGN, unit="bit"),
            "latency_ms": WorldVariable(node_id="latency_ms", name="Latency", category=VariableCategory.OUTCOME_METRIC, unit="GB"),  # WRONG UNIT!
        },
        edges={
            "e_kv_lat": WorldCausalEdge(
                edge_id="e_kv_lat", source_id="kv_bits", target_id="latency_ms",
                pag_endpoint=PAGEndpoint.PARTIAL_UV, conflict_score=0.55, recommend_regime_split=True,
            )
        },
        equations={
            "eq1": StructuralEquationSpec(target_node_id="latency_ms", parent_ids=["kv_bits"], formula_expr="kv_bits + t_base")  # bit + ms!
        },
    )
    bad_hyp = EvolvedHypothesis(
        question_id="rq_1",
        title="Bad Formula Hyp",
        mechanism_statement="Adds bits directly to milliseconds.",
        baseline_ref="FP16",
        formal_prediction="kv_bits + t_new <= 10",
        falsifiable_criteria="Check throughput.",
        proposed_world_patch=PAGPatchProposal(patch_type="CONFIRM_EDGE", target_edge_id="e_kv_lat"),
    )
    val_rep = kb.formal.validate_all(saved, world_state=bad_world, hypotheses=[bad_hyp])
    assert val_rep.ok is False
    err_codes = {e.code for e in val_rep.errors}
    assert "WORLD_UNIT_MISMATCH" in err_codes
    assert "SCM_DIMENSIONAL_ERROR" in err_codes
    assert "HYPOTHESIS_FORMULA_ERROR" in err_codes

    # 3. Assumption pressure triggers FormalizationRevisionAlert
    qs = [
        ResearchQuestion(
            taxonomy=QuestionTaxonomy.BOUNDARY_ASSUMPTION_FAILURE,
            title="Outlier channel breakdown of Uniform quantization error assumption",
            question_statement="Does uniform quantization fail when kv_bits=4?",
            rationale="Outlier channels break assumption.",
        )
    ]
    alerts = kb.formal.check_assumption_pressure(ctx_m0, bad_world, qs)
    assert len(alerts) == 1
    assert alerts[0].constraint_id == "cst_soft_uniform"

    # 4. Lock v1 -> blocks mutation -> ANCHOR revises to v2 cleanly
    locked_v1 = kb.formal.lock_spec(ctx_anchor)
    assert locked_v1.status == HardCoreStatus.LOCKED
    with pytest.raises(AnchorViolationError):
        kb.formal.save_draft(ctx_m0, saved)

    v2 = kb.formal.revise_spec(ctx_anchor, revision_reason="Split outlier channel regime per L2/L3 pressure")
    assert v2.version == 2
    assert v2.supersedes_spec_id == locked_v1.spec_id
    assert len(kb.formal.list_versions(ctx_m0)) == 2
    assert kb.ledger.verify_chain_integrity().ok is True
