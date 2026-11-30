"""End-to-end Scheme-B Four-Tier KB Spiral Builder test (L4 -> L2 <-> L3 -> L1 -> Merkle Snapshot)."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Sequence

import pytest

from rsi.anchor.citation_verifier import CitationVerifier
from rsi.kb import FourTierKBBuilder, KnowledgeBase, SpiralBuildConfig
from rsi.kb.info import DeepResearchBudget, MockCorpusConnector, MultiSourceRouter
from rsi.llm.gateway import LLMGateway, PrivilegedLLM, QuarantinedLLM
from rsi.llm.providers import LLMMessage, MockLLMProvider
from rsi.types import CallerContext, ModuleRole


def _build_full_spiral_corpus():
    return [
        {
            "id": "p1",
            "title": "Urban Tree Canopy Lowers Peak Surface Heat Island Intensity",
            "authors": ["A. Gomez"],
            "pub_year": 2024,
            "venue": "Urban Climate",
            "doi": "10.1016/j.uclim.2024.101",
            "citation_count": 64,
            "references_ids": [],
            "match_keywords": ["canopy", "heat", "urban", "cooling"],
            "raw_text": "Remote sensing panel showing 10% canopy increase lowers surface temperature by 1.4 K.",
            "full_text": (
                "# Abstract\n\nIncreasing urban tree canopy cover by 10% lowers daytime surface temperature by 1.4 K.\n\n"
                "# Results\n\nEvapotranspiration drives 65% of the cooling effect across temperate cities.\n\n"
                "# Limitations\n\nUnder severe soil drought, stomatal closure may sharply suppress evapotranspiration cooling."
            ),
        },
        {
            "id": "p2",
            "title": "Severe Soil Drought Triggers Stomatal Closure and Suppresses Transpiration Flux",
            "authors": ["M. Chen"],
            "pub_year": 2025,
            "venue": "Nature Cities",
            "doi": "10.1038/s44284-025-202",
            "citation_count": 31,
            "references_ids": ["10.1016/j.uclim.2024.101"],
            "match_keywords": ["drought", "stomatal", "soil", "moisture"],
            "raw_text": "When soil moisture drops below 15%, delta-T falls from 1.4 K to 0.3 K.",
            "full_text": (
                "# Abstract\n\nBelow 15% volumetric soil moisture, stomatal closure cuts daytime delta-T attenuation by 78%.\n\n"
                "# Results\n\nSurface delta-T dropped from 1.4 K (moist regime) to 0.3 K (drought regime)."
            ),
        },
    ]


def _extract_chunk_id(msg: str) -> str:
    m = re.search(r"\[chunk_id=(chk_[A-Za-z0-9_]+)", msg)
    return m.group(1) if m else "chk_001"


def _build_full_spiral_gateway() -> LLMGateway:
    def p_handler(messages: Sequence[LLMMessage], call_tag: str | None) -> str:
        text = messages[-1].content
        if call_tag == "l4_decompose_facets":
            return json.dumps(
                {
                    "facets": [
                        {"facet_id": "f_cool", "title": "植被降温机理", "perspective": "物理微气候视角"},
                        {"facet_id": "f_drought", "title": "干旱边界条件", "perspective": "极端气候反例视角"},
                    ],
                    "initial_gaps": [
                        {
                            "gap_id": "gap_1",
                            "facet_id": "f_cool",
                            "kind": "missing_mechanism",
                            "description": "明确城市树冠覆盖率降低热岛温度的定量幅度与机理",
                            "priority": 0.9,
                        }
                    ],
                    "seed_terms": ["urban tree canopy", "heat island", "evapotranspiration"],
                },
                ensure_ascii=False,
            )
        if call_tag == "l4_plan_r1":
            return json.dumps(
                {
                    "should_stop": False,
                    "queries": [{"query": "urban tree canopy heat cooling", "target_gap_id": "gap_1", "source_kind": "academic"}],
                    "round_strategy_summary": "首轮检索城市冠层降温机制",
                },
                ensure_ascii=False,
            )
        if call_tag == "l4_reflect_r1":
            return json.dumps(
                {
                    "updated_facets": [
                        {
                            "facet_id": "f_cool",
                            "title": "植被降温机理",
                            "perspective": "物理微气候视角",
                            "coverage_score": 0.9,
                            "synthesized_findings": ["冠层覆盖提升 10% 带来 1.4 K 降温，蒸散贡献 65%，但干旱下可能受阻。"],
                        }
                    ],
                    "resolved_gap_ids": ["gap_1"],
                    "new_gaps": [],
                    "reflection_summary": "主干降温机制已清晰，留待 L2/L3 追问干旱边界。",
                },
                ensure_ascii=False,
            )
        if call_tag == "l4_plan_r2":
            # Triggered by L3->L4 spiral follow-up gap!
            return json.dumps(
                {
                    "should_stop": False,
                    "queries": [{"query": "severe soil drought stomatal moisture", "target_gap_id": "gap_l3", "source_kind": "academic"}],
                    "round_strategy_summary": "L3 驱动的螺旋追搜：干旱土壤水分阈值",
                },
                ensure_ascii=False,
            )
        if call_tag == "l4_reflect_r2":
            gap_ids = re.findall(r"\[(gap_l3_[A-Za-z0-9_]+)\]", text)
            return json.dumps(
                {
                    "resolved_gap_ids": gap_ids,
                    "new_contradictions": [
                        {
                            "topic": "城市树冠降温幅度",
                            "side_a_summary": "湿润条件下降温 1.4 K",
                            "side_b_summary": "干旱条件（土壤含水率 < 15%）下降温衰减至 0.3 K",
                            "suspected_boundary_factor": "土壤含水率与气孔导度",
                        }
                    ],
                    "reflection_summary": "螺旋追搜补齐干旱阈值反例。",
                },
                ensure_ascii=False,
            )
        if call_tag in ("l4_topic_cluster_synth", "l4_topic_root_synth"):
            return json.dumps(
                {
                    "title": "城市植被冠层热岛缓解机制与干旱边界",
                    "summary": "城市冠层通过蒸散显著缓解热岛效应（1.4 K），但在土壤干旱阈值以下受气孔关闭显著衰减。",
                    "consensus_points": ["树冠蒸散是温带城市降温主力"],
                    "open_tensions": ["干旱状态下蒸散降温是否失效"],
                    "key_claim_ids": [],
                },
                ensure_ascii=False,
            )
        if call_tag == "l2_canonicalize_variables":
            cids = re.findall(r"\[(clm_[a-z0-9]+)\]", text)
            c0 = cids[:1]
            return json.dumps(
                {
                    "variables": [
                        {
                            "node_id": "soil_moisture",
                            "name": "Soil Moisture",
                            "symbol": "theta_s",
                            "category": "REGIME_CONTEXT",
                            "observability": "OBSERVABLE",
                            "unit": "ratio",
                            "value_range": [0.0, 1.0],
                            "supporting_claim_ids": c0,
                        },
                        {
                            "node_id": "canopy_cover",
                            "name": "Urban Tree Canopy Cover",
                            "symbol": "C_tree",
                            "category": "INTERVENTION_DESIGN",
                            "observability": "OBSERVABLE",
                            "unit": "ratio",
                            "value_range": [0.0, 1.0],
                            "supporting_claim_ids": c0,
                        },
                        {
                            "node_id": "evapotranspiration",
                            "name": "Evapotranspiration Flux",
                            "symbol": "ET",
                            "category": "MECHANISM_STATE",
                            "observability": "OBSERVABLE",
                            "unit": "W",
                            "supporting_claim_ids": c0,
                        },
                        {
                            "node_id": "surface_temp_drop",
                            "name": "Surface Cooling Delta",
                            "symbol": "dT",
                            "category": "OUTCOME_METRIC",
                            "observability": "OBSERVABLE",
                            "unit": "K",
                            "supporting_claim_ids": c0,
                        },
                    ]
                },
                ensure_ascii=False,
            )
        if call_tag == "l2_bfs_soil_moisture":
            return json.dumps(
                {
                    "source_id": "soil_moisture",
                    "outgoing_edges": [
                        {
                            "target_id": "evapotranspiration",
                            "relation_kind": "MODERATES",
                            "effect_sign": "+",
                            "effect_summary": "土壤含水率调节蒸散通量上限",
                            "suspected_endpoint": "o->",
                        }
                    ],
                },
                ensure_ascii=False,
            )
        if call_tag == "l2_bfs_canopy_cover":
            return json.dumps(
                {
                    "source_id": "canopy_cover",
                    "outgoing_edges": [
                        {
                            "target_id": "evapotranspiration",
                            "relation_kind": "CAUSAL_EFFECT",
                            "effect_sign": "+",
                            "effect_summary": "树冠覆盖提升蒸散",
                            "suspected_endpoint": "o->",
                        },
                        {
                            "target_id": "surface_temp_drop",
                            "relation_kind": "CAUSAL_EFFECT",
                            "effect_sign": "+",
                            "effect_summary": "遮阴直接带来部分地表降温",
                            "suspected_endpoint": "o->",
                        },
                    ],
                },
                ensure_ascii=False,
            )
        if call_tag == "l2_bfs_evapotranspiration":
            return json.dumps(
                {
                    "source_id": "evapotranspiration",
                    "outgoing_edges": [
                        {
                            "target_id": "surface_temp_drop",
                            "relation_kind": "CAUSAL_EFFECT",
                            "effect_sign": "+",
                            "effect_summary": "潜热蒸散驱动 65% 地表降温",
                            "suspected_endpoint": "o->",
                        }
                    ],
                },
                ensure_ascii=False,
            )
        if call_tag == "l3_mine_questions":
            return json.dumps(
                {
                    "questions": [
                        {
                            "taxonomy": "BOUNDARY_ASSUMPTION_FAILURE",
                            "title": "土壤干旱条件下城市冠层蒸散降温失效阈值",
                            "question_statement": "当土壤含水率低于临界阈值时，气孔关闭是否使冠层降温效应断崖式衰减？",
                            "rationale": "L4 Limitations 警示干旱可能抑制蒸散。",
                            "target_node_ids": ["soil_moisture", "evapotranspiration", "surface_temp_drop"],
                            "target_edge_ids": ["e_evapotranspiration_to_surface_temp_drop"],
                            "suspected_moderators": ["soil_moisture"],
                            "needs_l4_followup": True,
                            "followup_gap_hint": "检索严重土壤干旱与气孔关闭对城市冠层降温的实证阈值",
                            "scientific_significance": 0.9,
                            "testability_score": 0.85,
                            "novelty_score": 0.85,
                        }
                    ]
                },
                ensure_ascii=False,
            )
        if call_tag and call_tag.startswith("l3_generate_"):
            return json.dumps(
                {
                    "hypotheses": [
                        {
                            "role": "BASELINE_NULL",
                            "title": "H0：水分无关的恒定降温基线",
                            "mechanism_statement": "树冠降温主要来自物理遮阴，不受土壤含水率变化影响。",
                            "baseline_ref": "纯辐射遮阴模型",
                            "formal_prediction": "surface_temp_drop >= 1.0",
                            "falsifiable_criteria": "干旱区降温低于 0.5 K 即证伪",
                            "proposed_world_patch": {
                                "patch_type": "CONFIRM_EDGE",
                                "target_edge_id": "e_canopy_cover_to_surface_temp_drop",
                                "summary": "确认遮阴主导",
                            },
                            "treatment_node_id": "canopy_cover",
                            "outcome_node_id": "surface_temp_drop",
                        },
                        {
                            "role": "BOUNDARY_MODERATOR",
                            "title": "H1：土壤含水率 15% 阈值驱动的双模态降温机制",
                            "mechanism_statement": "含水率 >= 15% 时蒸散与遮阴协同实现 ~1.4 K 降温；< 15% 时气孔关闭仅剩 ~0.3 K 遮阴降温。",
                            "baseline_ref": "H0 恒定降温基线",
                            "formal_prediction": "surface_temp_drop >= 0",
                            "falsifiable_criteria": "比较 soil_moisture < 0.15 与 >= 0.15 两组降温差，若无显著跳变则证伪",
                            "proposed_world_patch": {
                                "patch_type": "SPLIT_REGIME",
                                "target_edge_id": "e_evapotranspiration_to_surface_temp_drop",
                                "split_conditions": ["moist_soil_ge_15pct", "drought_soil_lt_15pct"],
                                "summary": "按土壤含水率 15% 阈值拆分蒸散降温边",
                            },
                            "treatment_node_id": "canopy_cover",
                            "outcome_node_id": "surface_temp_drop",
                        },
                    ]
                },
                ensure_ascii=False,
            )
        if call_tag and call_tag.startswith("l3_critique_"):
            return json.dumps(
                {
                    "verdict": "PASS",
                    "novelty_score": 0.85,
                    "falsifiability_score": 0.9,
                    "methodological_rigor": 0.85,
                    "summary": "机制清晰、与 L4 追搜结果高度对齐。",
                },
                ensure_ascii=False,
            )
        if call_tag and call_tag.startswith("l3_debate_"):
            return json.dumps(
                {"winner": "B", "margin": "clear", "reasoning": "H1 精准刻画干旱阈值机制。"},
                ensure_ascii=False,
            )
        if call_tag == "l1_synthesize_formal_spec":
            return json.dumps(
                {
                    "paradigm": "BOUNDARY_FALSIFICATION",
                    "domain_space": {
                        "system_or_population": "Temperate urban neighborhoods",
                        "scenario": "Daytime summer heatwaves",
                        "regime_bounds": {"soil_moisture": "0.05-0.45"},
                        "exclusions": ["Arid desert xeriscape without trees"],
                    },
                    "symbols": [
                        {
                            "symbol_id": "sym_canopy",
                            "canonical_name": "Urban Tree Canopy Cover",
                            "latex_symbol": "C_{tree}",
                            "code_identifier": "canopy_cover",
                            "value_type": "CONTINUOUS_SCALAR",
                            "unit": "ratio",
                            "domain_min": 0.0,
                            "domain_max": 1.0,
                            "linked_world_node_id": "canopy_cover",
                            "definition": "Fractional urban area covered by tree canopy",
                        },
                        {
                            "symbol_id": "sym_moist",
                            "canonical_name": "Volumetric Soil Moisture",
                            "latex_symbol": "\\theta_s",
                            "code_identifier": "soil_moisture",
                            "value_type": "CONTINUOUS_SCALAR",
                            "unit": "ratio",
                            "domain_min": 0.0,
                            "domain_max": 1.0,
                            "linked_world_node_id": "soil_moisture",
                            "definition": "Volumetric water content in root zone",
                        },
                        {
                            "symbol_id": "sym_et",
                            "canonical_name": "Evapotranspiration Flux",
                            "latex_symbol": "ET",
                            "code_identifier": "evapotranspiration",
                            "value_type": "CONTINUOUS_SCALAR",
                            "unit": "W",
                            "domain_min": 0.0,
                            "linked_world_node_id": "evapotranspiration",
                            "definition": "Latent heat flux from canopy transpiration",
                        },
                        {
                            "symbol_id": "sym_dt",
                            "canonical_name": "Surface Cooling Delta",
                            "latex_symbol": "\\Delta T",
                            "code_identifier": "surface_temp_drop",
                            "value_type": "CONTINUOUS_SCALAR",
                            "unit": "K",
                            "domain_min": 0.0,
                            "linked_world_node_id": "surface_temp_drop",
                            "definition": "Reduction in daytime land surface temperature",
                        },
                    ],
                    "operational_contracts": [
                        {
                            "construct_name": "Canopy Cooling Response",
                            "target_symbol_id": "sym_dt",
                            "formula_expr": "surface_temp_drop >= 0",
                            "measurement_protocol": "Satellite thermal infrared minus matched paved control",
                            "empirical_channel": "observational_remote_sensing",
                        }
                    ],
                    "intervention_symbol_ids": ["sym_canopy"],
                    "primary_metric_symbol_id": "sym_dt",
                    "objective_direction": "maximize",
                    "baseline_definition": "Matched zero-canopy paved urban block under identical solar insolation",
                    "constraints": [
                        {
                            "name": "Canopy fraction bounds",
                            "kind": "BOUNDS",
                            "expression": "canopy_cover <= 1",
                            "is_hard_invariant": True,
                            "description": "Canopy cover fraction cannot exceed 100%",
                            "referenced_symbol_ids": ["sym_canopy"],
                        }
                    ],
                },
                ensure_ascii=False,
            )
        return "{}"

    def q_handler(messages: Sequence[LLMMessage], call_tag: str | None) -> str:
        msg = messages[-1].content
        if call_tag and call_tag.startswith("l4_triage"):
            return json.dumps({"is_relevant": True, "domain_match": 0.92, "recommend_full_text": True})
        cid = _extract_chunk_id(msg)
        if "Severe Soil Drought" in msg:
            return json.dumps(
                {
                    "title": "Severe Soil Drought Suppresses Urban Canopy Cooling via Stomatal Closure",
                    "pub_year": 2025,
                    "venue": "Nature Cities",
                    "study_design": "OBSERVATIONAL_EMPIRICAL",
                    "is_topic_relevant": True,
                    "domain_match": 0.95,
                    "abstract_summary": "Below 15% soil moisture, stomatal closure cuts canopy cooling by 78%.",
                    "key_results_summary": "Cooling dropped from 1.4 K to 0.3 K under drought.",
                    "claims": [
                        {
                            "chunk_id": cid,
                            "section_role": "RESULTS",
                            "claim_type": "FAILURE_MODE",
                            "subject": "severe soil drought (<15% moisture)",
                            "predicate": "suppresses",
                            "obj": "urban canopy cooling",
                            "statement": "Under soil moisture < 15%, canopy cooling drops from 1.4 K to 0.3 K.",
                            "effect_direction": "-",
                            "quantitative_value": 0.3,
                            "quantitative_unit": "K",
                            "extracted_entities": ["soil moisture", "stomatal closure", "surface cooling"],
                        }
                    ],
                },
                ensure_ascii=False,
            )
        return json.dumps(
            {
                "title": "Urban Tree Canopy Lowers Peak Surface Heat Island Intensity",
                "pub_year": 2024,
                "venue": "Urban Climate",
                "study_design": "OBSERVATIONAL_EMPIRICAL",
                "is_topic_relevant": True,
                "domain_match": 0.94,
                "abstract_summary": "10% canopy increase lowers daytime surface temperature by 1.4 K.",
                "key_results_summary": "Evapotranspiration drives 65% of cooling in temperate cities.",
                "limitations": ["Under severe soil drought, stomatal closure may suppress evapotranspiration cooling."],
                "claims": [
                    {
                        "chunk_id": cid,
                        "section_role": "RESULTS",
                        "claim_type": "CAUSAL_MECHANISM",
                        "subject": "urban tree canopy",
                        "predicate": "increases",
                        "obj": "surface cooling",
                        "statement": "10% urban tree canopy increase lowers surface temperature by 1.4 K via evapotranspiration.",
                        "effect_direction": "+",
                        "quantitative_value": 1.4,
                        "quantitative_unit": "K",
                        "extracted_entities": ["urban tree canopy", "evapotranspiration", "surface cooling"],
                    }
                ],
            },
            ensure_ascii=False,
        )

    p_mock = MockLLMProvider(default_handler=p_handler, model_name="mock-spiral-p")
    q_mock = MockLLMProvider(default_handler=q_handler, model_name="mock-spiral-q")
    return LLMGateway(privileged=PrivilegedLLM(p_mock), quarantined=QuarantinedLLM(q_mock))


@pytest.mark.asyncio
async def test_four_tier_scheme_b_spiral_build_end_to_end(tmp_path: Path) -> None:
    kb = KnowledgeBase("proj_urban_heat", tmp_path / "proj_urban_heat")
    gw = _build_full_spiral_gateway()
    router = MultiSourceRouter([MockCorpusConnector(_build_full_spiral_corpus())])
    verifier = CitationVerifier(online=False)
    builder = FourTierKBBuilder(kb=kb, llm=gw, router=router, verifier=verifier)

    cfg = SpiralBuildConfig(
        l4_budget=DeepResearchBudget(min_rounds=1, max_rounds=2, max_sources_total=8),
        enable_l3_l4_followup=True,
        max_followup_rounds=1,
        apply_top_l3_world_patches=True,
        freeze_snapshot=True,
    )
    events = []
    report = await builder.build(
        topic="城市树冠覆盖如何通过蒸散缓解地表热岛效应及其土壤干旱失效边界？",
        config=cfg,
        current_year=2026,
        on_progress=events.append,
    )

    # 1. L4 ran initial Deep Research AND L3-triggered spiral follow-up fetching the drought paper!
    assert report.l4_report.total_sources == 1
    assert report.l4_followup_report is not None
    assert report.l4_followup_report.total_sources == 2

    # 2. L2 built canonical variables + edges AND applied top L3 SPLIT_REGIME patch!
    assert report.l2_report.variables_created == 4
    active_eids = {e.edge_id for e in report.l2_report.state.active_edges()}
    assert "e_evapotranspiration_to_surface_temp_drop__moist_soil_ge_15pct" in active_eids
    assert "e_evapotranspiration_to_surface_temp_drop__drought_soil_lt_15pct" in active_eids

    # 3. L3 mined grounded questions, ran Elo tournament, and produced ranked hypotheses
    assert len(report.l3_questions_report.questions) == 1
    assert len(report.l3_hypotheses_report.surviving_hypotheses) == 2
    assert report.l3_hypotheses_report.surviving_hypotheses[0].elo_rating > 1200.0

    # 4. L1 synthesized TypedSymbols + P=(D,X,Y,C,O), passed cross-layer compiler validation, and froze Merkle snapshot
    assert report.l1_spec.version == 1
    assert len(report.l1_spec.symbols) == 4
    assert report.l1_validation.ok is True
    assert "L1 形式化问题规范" in report.l1_spec.compiled_prompt_block
    assert report.snapshot is not None
    assert report.snapshot.label == "KB_4TIER_SPIRAL_V1"

    # 5. Full audit chain integrity across all 4 layers (L4, L2, L3, L1 + Snapshot)
    assert kb.ledger.verify_chain_integrity().ok is True
    ctx = CallerContext(role=ModuleRole.M0)
    exported = kb.export_state_dict(ctx)
    assert exported["t0"]["l1_formal_spec"] is not None
    assert len(exported["t1"]["l2_world"]["variables"]) == 4
    assert len(exported["t2"]["l3_hypotheses"]) == 2
    assert len(exported["t3"]["l4_sources"]) == 2
