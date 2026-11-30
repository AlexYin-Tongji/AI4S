"""End-to-end offline tests for L4.3 DeepResearchEngine, CaMeL isolation, RAPTOR topic tree, and follow-up spiral."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Dict, List, Sequence

import pytest

from rsi.anchor.citation_verifier import CitationVerifier
from rsi.kb import KnowledgeBase
from rsi.kb.info import (
    DeepResearchBudget,
    KnowledgeGap,
    MockCorpusConnector,
    MultiSourceRouter,
)
from rsi.llm.gateway import LLMGateway, PrivilegedLLM, QuarantinedLLM
from rsi.llm.providers import LLMMessage, MockLLMProvider
from rsi.types import CallerContext, ModuleRole, SectionRole


def _build_cross_disciplinary_corpus() -> List[Dict]:
    return [
        {
            "id": "paper_core_1",
            "title": "Microplastic Bioaccumulation Inhibits Marine Phytoplankton Photosynthesis",
            "authors": ["Elena Rossi", "Kenji Sato"],
            "pub_year": 2024,
            "venue": "Environmental Science & Technology",
            "doi": "10.1021/acs.est.2024.00101",
            "citation_count": 88,
            "references_ids": ["10.1038/s41558-2022-00099-x"],
            "match_keywords": ["microplastic", "phytoplankton", "photosynthesis", "mechanism"],
            "raw_text": "Controlled mesocosm study showing nanoplastics impair chlorophyll-a synthesis.",
            "full_text": (
                "# Abstract\n\nPolystyrene microplastics reduce marine phytoplankton chlorophyll-a synthesis by 31%.\n\n"
                "# Methodology\n\nWe exposed Skeletonema costatum to 50 nm and 5 um polystyrene beads for 14 days.\n\n"
                "# Results\n\n50 nm nanoplastics triggered reactive oxygen species (ROS) spikes and lowered Fv/Fm by 31%.\n\n"
                "# Limitations\n\nTests used pristine laboratory beads; natural biofilm-coated weathered plastics may behave differently."
            ),
        },
        {
            "id": "paper_counter_2",
            "title": "Biofilm-Coated Weathered Polymers Show Attenuated Toxicity in Coastal Diatoms",
            "authors": ["Lin Wei", "Sarah Okafor"],
            "pub_year": 2025,
            "venue": "Nature Communications",
            "doi": "10.1038/s41467-2025-00202-1",
            "citation_count": 42,
            "references_ids": ["10.1021/acs.est.2024.00101"],
            "match_keywords": ["biofilm", "weathered", "attenuated", "diatoms", "contradiction"],
            "raw_text": "Field-aged biofilm-coated polymers show minimal Fv/Fm inhibition.",
            "full_text": (
                "# Abstract\n\nNatural eco-corona biofilm coating reduces polymer toxicity to coastal diatoms by 78%.\n\n"
                "# Results\n\nWeathered biofilm-coated particles caused only 6% Fv/Fm reduction versus 31% for pristine beads.\n\n"
                "# Limitations\n\nEffect reverses under ocean acidification (pH < 7.7) when biofilm detaches."
            ),
        },
        {
            "id": "paper_foundational_3",
            "title": "Eco-Corona Formation Dynamics on Marine Polymer Surfaces",
            "authors": ["Marcus Lindholm"],
            "pub_year": 2022,
            "venue": "Nature Climate Change",
            "doi": "10.1038/s41558-2022-00099-x",
            "citation_count": 210,
            "references_ids": [],
            "match_keywords": ["eco-corona", "zeta"],
            "raw_text": "Foundational analysis of extracellular polymeric substance (EPS) corona adsorption.",
            "full_text": (
                "# Abstract\n\nEPS eco-corona alters surface zeta potential of marine polymers within 48 hours.\n\n"
                "# Results\n\nSurface charge neutralization prevents direct cell membrane piercing."
            ),
        },
        {
            "id": "paper_acid_4",
            "title": "Ocean Acidification Destabilizes Polymer Eco-Coronas and Restores Oxidative Stress",
            "authors": ["Priya Nair"],
            "pub_year": 2025,
            "venue": "Global Change Biology",
            "doi": "10.1111/gcb.2025.00404",
            "citation_count": 19,
            "references_ids": ["10.1038/s41467-2025-00202-1"],
            "match_keywords": ["acidification", "detaches", "oxidative"],
            "raw_text": "At pH 7.6, extracellular coatings detach and ROS toxicity rebounds.",
            "full_text": (
                "# Abstract\n\nLowering seawater pH to 7.6 strips eco-corona layers and restores 29% Fv/Fm loss.\n\n"
                "# Results\n\nCombined acidification and nanoplastic exposure produced synergistic oxidative stress."
            ),
        },
    ]


def _extract_first_chunk_id(user_text: str) -> str:
    m = re.search(r"\[chunk_id=(chk_[A-Za-z0-9_]+)", user_text)
    return m.group(1) if m else "chk_fallback_001"


def _build_spy_gateway() -> tuple[LLMGateway, MockLLMProvider, MockLLMProvider]:
    """Build P-LLM + Q-LLM mock providers that simulate realistic content-driven multi-round reasoning."""
    captured_source_ids: List[str] = []

    def p_handler(messages: Sequence[LLMMessage], call_tag: str | None) -> str:
        user_msg = messages[-1].content
        if call_tag == "l4_decompose_facets":
            return json.dumps(
                {
                    "facets": [
                        {
                            "facet_id": "f_mech",
                            "title": "微观毒性机理",
                            "perspective": "生理与分子机制视角",
                            "coverage_score": 0.0,
                            "synthesized_findings": [],
                            "open_subquestions": ["纳米塑料如何影响叶绿素合成？"],
                        },
                        {
                            "facet_id": "f_boundary",
                            "title": "真实海洋环境边界条件",
                            "perspective": "反例与环境调节视角",
                            "coverage_score": 0.0,
                            "synthesized_findings": [],
                            "open_subquestions": ["实验室纯颗粒结论在真实海域是否成立？"],
                        },
                    ],
                    "initial_gaps": [
                        {
                            "gap_id": "gap_mech_1",
                            "facet_id": "f_mech",
                            "kind": "missing_mechanism",
                            "description": "明确微塑料抑制海洋浮游植物光合作用的核心机制与定量幅度",
                            "priority": 0.9,
                            "status": "open",
                        }
                    ],
                    "seed_terms": ["microplastic", "phytoplankton", "photosynthesis"],
                },
                ensure_ascii=False,
            )

        if call_tag == "l4_plan_r1":
            return json.dumps(
                {
                    "should_stop": False,
                    "queries": [
                        {
                            "query": "microplastic phytoplankton photosynthesis mechanism",
                            "target_gap_id": "gap_mech_1",
                            "source_kind": "academic",
                            "rationale": "先获取核心机理与受控实验基准",
                        }
                    ],
                    "snowballs": [],
                    "deep_reads": [],
                    "round_strategy_summary": "第 1 轮探索核心机理文献",
                },
                ensure_ascii=False,
            )

        if call_tag == "l4_reflect_r1":
            # Extract newly ingested source_id from sanitized evidence fed to Reflector
            m = re.search(r"### \[(src_[a-z0-9]+)\]", user_msg)
            if m:
                captured_source_ids.append(m.group(1))
            sid = captured_source_ids[0] if captured_source_ids else "src_unknown"
            return json.dumps(
                {
                    "updated_facets": [
                        {
                            "facet_id": "f_mech",
                            "title": "微观毒性机理",
                            "perspective": "生理与分子机制视角",
                            "coverage_score": 0.85,
                            "synthesized_findings": [
                                f"[{sid}] 50 nm 原始聚苯乙烯纳米塑料通过诱发 ROS 氧化应激使 Fv/Fm 下降 31%，但论文局限明确指出未考虑自然生物膜老化颗粒。"
                            ],
                            "open_subquestions": [],
                        }
                    ],
                    "resolved_gap_ids": ["gap_mech_1"],
                    "gap_note_updates": {"gap_mech_1": "已确认 ROS 机制与 31% Fv/Fm 降幅"},
                    "new_gaps": [
                        {
                            "gap_id": "gap_biofilm_2",
                            "facet_id": "f_boundary",
                            "kind": "missing_counterexample",
                            "description": "第一轮文献局限提到自然生物膜老化（biofilm-coated weathered）微塑料可能行为不同，需检索反例并回溯 eco-corona 奠基文献",
                            "priority": 0.95,
                            "status": "open",
                        }
                    ],
                    "new_contradictions": [],
                    "new_discovered_terms": ["biofilm-coated", "weathered microplastics", "eco-corona"],
                    "new_deep_read_candidates": [
                        {
                            "source_id": sid,
                            "title": "Microplastic Bioaccumulation",
                            "reason": "复核 Limitations 细节",
                            "target_sections": ["LIMITATIONS"],
                        }
                    ],
                    "reflection_summary": "第 1 轮已建立 ROS 机理基线，并从原论文 Limitations 发现关键缺口 gap_biofilm_2（生物膜老化反例）。",
                },
                ensure_ascii=False,
            )

        if call_tag == "l4_plan_r2":
            # Verify planner genuinely sees Round 1 finding & newly spawned gap!
            assert "gap_biofilm_2" in user_msg
            assert "biofilm-coated" in user_msg
            seed_id = captured_source_ids[0] if captured_source_ids else ""
            return json.dumps(
                {
                    "should_stop": False,
                    "queries": [
                        {
                            "query": "biofilm weathered diatoms attenuated contradiction",
                            "target_gap_id": "gap_biofilm_2",
                            "source_kind": "academic",
                            "rationale": "针对第 1 轮 Limitations 暴露的生物膜老化盲区检索反例",
                        }
                    ],
                    "snowballs": (
                        [
                            {
                                "seed_source_id": seed_id,
                                "direction": "backward",
                                "target_gap_id": "gap_biofilm_2",
                                "rationale": "向后追引文获取 eco-corona 奠基机理",
                            }
                        ]
                        if seed_id
                        else []
                    ),
                    "deep_reads": (
                        [
                            {
                                "source_id": seed_id,
                                "target_sections": ["LIMITATIONS"],
                                "target_gap_id": "gap_biofilm_2",
                                "rationale": "定向复读局限章节确认边界假设",
                            }
                        ]
                        if seed_id
                        else []
                    ),
                    "round_strategy_summary": "第 2 轮基于第 1 轮局限定向搜反例 + 追引文 + 精读局限",
                },
                ensure_ascii=False,
            )

        if call_tag == "l4_reflect_r2":
            return json.dumps(
                {
                    "updated_facets": [
                        {
                            "facet_id": "f_boundary",
                            "title": "真实海洋环境边界条件",
                            "perspective": "反例与环境调节视角",
                            "coverage_score": 0.9,
                            "synthesized_findings": [
                                "自然生物膜（eco-corona）可中和颗粒表面电荷，使 Fv/Fm 抑制幅度从 31% 降至 6%。"
                            ],
                            "open_subquestions": ["海洋酸化 pH < 7.7 时是否逆转？"],
                        }
                    ],
                    "resolved_gap_ids": ["gap_biofilm_2"],
                    "gap_note_updates": {},
                    "new_gaps": [],
                    "new_contradictions": [
                        {
                            "contradiction_id": "ctr_pristine_vs_biofilm",
                            "topic": "微塑料对浮游植物光合作用抑制强度",
                            "side_a_summary": "原始洁净纳米塑料使 Fv/Fm 下降 31%",
                            "side_a_claim_ids": [],
                            "side_b_summary": "自然生物膜老化颗粒仅造成 6% 下降（毒性衰减 78%）",
                            "side_b_claim_ids": [],
                            "suspected_boundary_factor": "颗粒表面 eco-corona 生物膜覆盖度与海水 pH",
                        }
                    ],
                    "new_discovered_terms": ["ocean acidification", "zeta potential"],
                    "new_deep_read_candidates": [],
                    "reflection_summary": "第 2 轮成功捕获原始颗粒与生物膜老化颗粒的显著矛盾，所有当前缺口已闭合。",
                },
                ensure_ascii=False,
            )

        if call_tag == "l4_plan_r3":
            # Follow-up round triggered by L2/L3 spiral gap on ocean acidification
            assert "gap_acid_spiral" in user_msg
            return json.dumps(
                {
                    "should_stop": False,
                    "queries": [
                        {
                            "query": "ocean acidification pH biofilm detaches oxidative",
                            "target_gap_id": "gap_acid_spiral",
                            "source_kind": "academic",
                            "rationale": "响应 L2/L3 螺旋追问，检索海水酸化边界证据",
                        }
                    ],
                    "snowballs": [],
                    "deep_reads": [],
                    "round_strategy_summary": "增量追搜：海洋酸化对生物膜稳定性的逆转效应",
                },
                ensure_ascii=False,
            )

        if call_tag == "l4_reflect_r3":
            return json.dumps(
                {
                    "updated_facets": [],
                    "resolved_gap_ids": ["gap_acid_spiral"],
                    "gap_note_updates": {"gap_acid_spiral": "已证实 pH=7.6 导致生物膜脱落并恢复 29% 抑制"},
                    "new_gaps": [],
                    "new_contradictions": [],
                    "new_discovered_terms": ["pH 7.6 threshold"],
                    "new_deep_read_candidates": [],
                    "reflection_summary": "增量追搜闭合海洋酸化边界缺口。",
                },
                ensure_ascii=False,
            )

        if call_tag in ("l4_topic_cluster_synth", "l4_topic_root_synth"):
            return json.dumps(
                {
                    "title": "微塑料与海洋浮游植物光合机制研究景观",
                    "summary": "现有受控与野外老化实验揭示了原始颗粒 ROS 毒性、自然 eco-corona 生物膜缓冲及海洋酸化逆转的三元边界格局。",
                    "consensus_points": ["纳米尺度原始塑料可触发 ROS 氧化应激"],
                    "open_tensions": ["实验室洁净颗粒与自然生物膜颗粒毒性差异达 5 倍，且受海水 pH 强调节"],
                    "key_claim_ids": [],
                },
                ensure_ascii=False,
            )
        return "{}"

    def q_handler(messages: Sequence[LLMMessage], call_tag: str | None) -> str:
        user_msg = messages[-1].content
        if call_tag and call_tag.startswith("l4_triage"):
            return json.dumps(
                {
                    "is_relevant": True,
                    "domain_match": 0.92,
                    "matched_facet_ids": ["f_mech", "f_boundary"],
                    "recommend_full_text": True,
                    "target_sections": [],
                    "brief_rationale": "核心机制或关键边界反例文献，值得全文精读",
                },
                ensure_ascii=False,
            )

        chunk_id = _extract_first_chunk_id(user_msg)
        if "Biofilm-Coated Weathered" in user_msg:
            return json.dumps(
                {
                    "title": "Biofilm-Coated Weathered Polymers Show Attenuated Toxicity in Coastal Diatoms",
                    "pub_year": 2025,
                    "venue": "Nature Communications",
                    "sample_size": 90,
                    "study_design": "CONTROLLED_EXPERIMENT",
                    "is_topic_relevant": True,
                    "domain_match": 0.95,
                    "abstract_summary": "Biofilm coating reduces microplastic toxicity to diatoms by 78%.",
                    "method_summary": "Comparison of field-aged biofilm-coated vs pristine polystyrene particles.",
                    "key_results_summary": "Weathered biofilm particles reduced Fv/Fm by only 6% vs 31% for pristine beads.",
                    "assumptions": ["Ambient coastal pH around 8.1"],
                    "limitations": ["Effect reverses under ocean acidification (pH < 7.7) when biofilm detaches."],
                    "claims": [
                        {
                            "chunk_id": chunk_id,
                            "section_role": "RESULTS",
                            "claim_type": "CAUSAL_MECHANISM",
                            "subject": "eco-corona biofilm",
                            "predicate": "attenuates",
                            "obj": "microplastic photosynthetic inhibition",
                            "statement": "Biofilm-coated weathered microplastics reduce Fv/Fm loss from 31% to 6%.",
                            "effect_direction": "-",
                            "verbatim_quote": "only 6% Fv/Fm reduction versus 31% for pristine beads.",
                            "quantitative_value": 0.06,
                            "quantitative_unit": "ratio",
                            "regime_conditions": {"particle_state": "biofilm_weathered", "pH": "8.1"},
                            "extracted_entities": ["eco-corona biofilm", "microplastic", "Fv/Fm"],
                        }
                    ],
                    "gap_notes": [
                        {
                            "gap_id": "gap_biofilm_2",
                            "chunk_ids": [chunk_id],
                            "answer_summary": "证实自然生物膜将光合抑制由 31% 降至 6%，构成关键反例。",
                            "supports_or_contradicts": "contradicts",
                        }
                    ],
                },
                ensure_ascii=False,
            )
        if "Eco-Corona Formation Dynamics" in user_msg:
            return json.dumps(
                {
                    "title": "Eco-Corona Formation Dynamics on Marine Polymer Surfaces",
                    "pub_year": 2022,
                    "venue": "Nature Climate Change",
                    "sample_size": 60,
                    "study_design": "CONTROLLED_EXPERIMENT",
                    "is_topic_relevant": True,
                    "domain_match": 0.88,
                    "abstract_summary": "EPS eco-corona neutralizes polymer surface charge within 48 hours.",
                    "key_results_summary": "Surface charge neutralization prevents direct cell membrane piercing.",
                    "claims": [
                        {
                            "chunk_id": chunk_id,
                            "section_role": "RESULTS",
                            "claim_type": "CAUSAL_MECHANISM",
                            "subject": "EPS eco-corona",
                            "predicate": "neutralizes",
                            "obj": "polymer surface zeta potential",
                            "statement": "EPS eco-corona neutralizes surface charge and prevents membrane piercing.",
                            "effect_direction": "+",
                            "extracted_entities": ["EPS eco-corona", "zeta potential", "cell membrane"],
                        }
                    ],
                    "gap_notes": [],
                },
                ensure_ascii=False,
            )
        if "Ocean Acidification Destabilizes" in user_msg:
            return json.dumps(
                {
                    "title": "Ocean Acidification Destabilizes Polymer Eco-Coronas and Restores Oxidative Stress",
                    "pub_year": 2025,
                    "venue": "Global Change Biology",
                    "sample_size": 75,
                    "study_design": "CONTROLLED_EXPERIMENT",
                    "is_topic_relevant": True,
                    "domain_match": 0.94,
                    "abstract_summary": "Seawater pH 7.6 strips biofilms and restores 29% Fv/Fm loss.",
                    "key_results_summary": "Acidification + nanoplastics synergistically restore oxidative stress.",
                    "claims": [
                        {
                            "chunk_id": chunk_id,
                            "section_role": "RESULTS",
                            "claim_type": "FAILURE_MODE",
                            "subject": "ocean acidification (pH 7.6)",
                            "predicate": "destabilizes",
                            "obj": "eco-corona biofilm",
                            "statement": "At pH 7.6, eco-corona detaches and restores 29% Fv/Fm loss.",
                            "effect_direction": "+",
                            "quantitative_value": 0.29,
                            "quantitative_unit": "ratio",
                            "regime_conditions": {"pH": "7.6"},
                            "extracted_entities": ["ocean acidification", "eco-corona biofilm", "Fv/Fm"],
                        }
                    ],
                    "gap_notes": [
                        {
                            "gap_id": "gap_acid_spiral",
                            "chunk_ids": [chunk_id],
                            "answer_summary": "pH 7.6 酸化条件下生物膜脱落，光合抑制反弹至 29%。",
                            "supports_or_contradicts": "qualifies",
                        }
                    ],
                },
                ensure_ascii=False,
            )
        # Default: Paper 1 (or local paper)
        return json.dumps(
            {
                "title": "Microplastic Bioaccumulation Inhibits Marine Phytoplankton Photosynthesis",
                "pub_year": 2024,
                "venue": "Environmental Science & Technology",
                "sample_size": 120,
                "study_design": "CONTROLLED_EXPERIMENT",
                "is_topic_relevant": True,
                "domain_match": 0.95,
                "abstract_summary": "50 nm polystyrene beads reduce phytoplankton chlorophyll-a and Fv/Fm by 31%.",
                "method_summary": "14-day controlled exposure of Skeletonema costatum to 50 nm and 5 um beads.",
                "key_results_summary": "50 nm nanoplastics triggered ROS spikes and lowered Fv/Fm by 31%.",
                "assumptions": ["Pristine laboratory polystyrene spheres"],
                "limitations": ["Natural biofilm-coated weathered plastics may behave differently."],
                "claims": [
                    {
                        "chunk_id": chunk_id,
                        "section_role": "RESULTS",
                        "claim_type": "CAUSAL_MECHANISM",
                        "subject": "50 nm polystyrene nanoplastics",
                        "predicate": "reduces",
                        "obj": "phytoplankton Fv/Fm",
                        "statement": "50 nm polystyrene nanoplastics trigger ROS and reduce Fv/Fm by 31%.",
                        "effect_direction": "-",
                        "verbatim_quote": "50 nm nanoplastics triggered reactive oxygen species (ROS) spikes",
                        "quantitative_value": 0.31,
                        "quantitative_unit": "ratio",
                        "regime_conditions": {"particle_state": "pristine"},
                        "extracted_entities": ["polystyrene nanoplastics", "ROS", "Fv/Fm"],
                    }
                ],
                "gap_notes": [
                    {
                        "gap_id": "gap_mech_1",
                        "chunk_ids": [chunk_id],
                        "answer_summary": "受控实验显示 50 nm 颗粒通过 ROS 抑制 Fv/Fm 达 31%。",
                        "supports_or_contradicts": "supports",
                    }
                ],
            },
            ensure_ascii=False,
        )

    p_mock = MockLLMProvider(default_handler=p_handler, model_name="mock-pllm")
    q_mock = MockLLMProvider(default_handler=q_handler, model_name="mock-qllm")
    gw = LLMGateway(
        privileged=PrivilegedLLM(p_mock, temperature=0.2),
        quarantined=QuarantinedLLM(q_mock, temperature=0.0),
    )
    return gw, p_mock, q_mock


@pytest.mark.asyncio
async def test_l4_multi_round_deep_research_camel_and_spiral_followup(tmp_path: Path) -> None:
    kb = KnowledgeBase("proj_marine_l4", tmp_path / "proj_marine_l4")
    ctx = CallerContext(role=ModuleRole.M0)
    gw, p_mock, q_mock = _build_spy_gateway()
    router = MultiSourceRouter([MockCorpusConnector(_build_cross_disciplinary_corpus())])
    verifier = CitationVerifier(online=False)

    # Also mount a local user note to verify LocalCorpusConnector integration
    local_note = tmp_path / "field_sampling_protocol.md"
    local_note.write_text(
        "# Abstract\n\nLocal coastal sampling protocol for diatom Fv/Fm fluorometry.\n\n"
        "# Methodology\n\nPulse-amplitude modulation (PAM) fluorometry under ambient irradiance.\n" * 6,
        encoding="utf-8",
    )

    progress_events: List[str] = []
    report = await kb.info.run_deep_research(
        ctx=ctx,
        topic="微塑料如何影响海洋浮游植物的光合作用及其真实海域边界条件？",
        llm=gw,
        router=router,
        verifier=verifier,
        budget=DeepResearchBudget(min_rounds=2, max_rounds=4, max_sources_total=12),
        local_paths=[local_note],
        current_year=2026,
        on_progress=progress_events.append,
    )

    # 1. Verify multi-round content-driven convergence
    assert report.rounds_executed == 2
    assert report.stop_reason == "all_gaps_resolved"
    assert report.total_sources >= 3  # Paper 1 + Paper 2 (counterexample) + Paper 3 (snowball) (+ local note)
    assert report.total_chunks >= 6
    assert report.total_claims >= 3
    assert len(report.working_memory.contradictions) == 1
    assert "biofilm-coated" in report.working_memory.discovered_terms

    # 2. Verify Round 2 ran search + backward citation snowball + targeted LIMITATIONS deep read
    r2 = report.round_summaries[1]
    assert len(r2.queries_run) == 1
    assert len(r2.snowball_seeds) == 1
    assert len(r2.deep_read_sources) == 1

    # 3. Verify CaMeL invariants across EVERY Q-LLM and P-LLM call
    assert len(q_mock.call_history) >= 4
    assert all(call["tools"] is None for call in q_mock.call_history)
    # P-LLM Planner/Reflector never receives raw <EXTERNAL_UNTRUSTED_TEXT> tags
    assert all(
        "<EXTERNAL_UNTRUSTED_TEXT>" not in call["messages"][-1]["content"]
        for call in p_mock.call_history
    )

    # 4. Verify RAPTOR Topic Tree persisted at Level 0, 1, 2
    landscape = kb.info.get_landscape(ctx)
    assert landscape.root is not None
    assert landscape.root.level == 2
    assert len(landscape.clusters) >= 1
    assert len(kb.info.list_topic_nodes(ctx, level=0)) == report.total_sources

    # 5. Verify Scheme-B targeted follow-up spiral (L2/L3 injects a new gap into the same session)
    followup_report = await kb.info.run_targeted_followup(
        ctx=ctx,
        session_id=report.session_id,
        gaps=[
            KnowledgeGap(
                gap_id="gap_acid_spiral",
                facet_id="f_boundary",
                kind="contradiction",
                description="L2/L3 追问：海洋酸化（pH < 7.7）下生物膜保护机制是否失效？",
                priority=0.98,
            )
        ],
        llm=gw,
        router=router,
        verifier=verifier,
        max_rounds=2,
        current_year=2026,
    )
    assert followup_report.rounds_executed == 1
    assert followup_report.total_sources == report.total_sources + 1
    assert followup_report.working_memory.round_num == 3
    assert any(g.gap_id == "gap_acid_spiral" and g.status == "resolved" for g in followup_report.working_memory.gaps)

    # 6. Hybrid retrieval immediately finds the newly acquired ocean-acidification claim
    acid_claims = await kb.info.retrieve_claims(ctx, query="ocean acidification pH 7.6 biofilm detaches", top_k=3)
    assert acid_claims
    assert "7.6" in acid_claims[0].claim.statement
    assert kb.ledger.verify_chain_integrity().ok is True
