"""Unit tests for L3 Question Miner, Co-Scientist Evolution Engine (Proximity Dedup, Critic, Elo) & Preregistration."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

import pytest

from rsi.anchor import AnchorViolationError
from rsi.kb import KnowledgeBase
from rsi.kb.info import AtomicClaim, InfoSource, StructureAwareChunker
from rsi.kb.world import Observability, VariableCategory, WorldCausalEdge, WorldVariable
from rsi.llm.gateway import LLMGateway, PrivilegedLLM, QuarantinedLLM
from rsi.llm.providers import LLMMessage, MockLLMProvider
from rsi.types import (
    CallerContext,
    ClaimType,
    HypothesisStatus,
    ModuleRole,
    PAGEndpoint,
    ReadingDepth,
    SectionRole,
    SourceTier,
    StudyDesign,
)


def _seed_l4_and_l2(kb: KnowledgeBase, ctx: CallerContext) -> None:
    md = (
        "# Abstract\n\nCarbon pricing reduces industrial emissions in EU plants.\n\n"
        "# Limitations\n\nLeakage to unregulated jurisdictions may offset domestic reductions when border tariffs are absent."
    )
    chunks = StructureAwareChunker().chunk("src_carb_1", md)
    lim_chunk = next(c for c in chunks if c.section_role == SectionRole.LIMITATIONS)
    kb.info.store.ingest_source_bundle(
        ctx,
        InfoSource(
            source_id="src_carb_1",
            title="Industrial Carbon Pricing and Leakage Dynamics",
            pub_year=2024,
            source_tier=SourceTier.PEER_REVIEWED,
            study_design=StudyDesign.QUASI_EXPERIMENTAL,
            reading_depth=ReadingDepth.FULL_TEXT_CHUNKED,
            quarantine_verified=True,
            limitations=["Carbon leakage may offset cuts without border adjustment tariffs."],
            claims=[
                AtomicClaim(
                    claim_id="clm_carb_01",
                    source_id="src_carb_1",
                    chunk_id=lim_chunk.chunk_id,
                    section_role=SectionRole.LIMITATIONS,
                    claim_type=ClaimType.FAILURE_MODE,
                    subject="carbon pricing",
                    predicate="triggers",
                    obj="emissions leakage",
                    statement="Without border tariffs, carbon pricing induces trade-channel emissions leakage.",
                    extracted_entities=["carbon pricing", "emissions leakage", "border tariffs"],
                )
            ],
        ),
        chunks=chunks,
        raw_markdown=md,
        current_year=2026,
    )
    # L2 World Model with confounder energy_price -> {carbon_price, emissions} & collider -> export_volume
    for nid, cat in (
        ("energy_price", VariableCategory.REGIME_CONTEXT),
        ("carbon_price", VariableCategory.INTERVENTION_DESIGN),
        ("emissions", VariableCategory.OUTCOME_METRIC),
        ("export_volume", VariableCategory.OUTCOME_METRIC),
    ):
        kb.world.store.upsert_variable(
            ctx, WorldVariable(node_id=nid, name=nid, category=cat, observability=Observability.OBSERVABLE)
        )
    for u, v in (
        ("energy_price", "carbon_price"),
        ("energy_price", "emissions"),
        ("carbon_price", "emissions"),
        ("carbon_price", "export_volume"),
        ("emissions", "export_volume"),
    ):
        kb.world.store.upsert_edge(
            ctx,
            WorldCausalEdge(
                edge_id=f"e_{u}_{v}",
                source_id=u,
                target_id=v,
                pag_endpoint=PAGEndpoint.DIRECTED_UV if u == "energy_price" or v == "export_volume" else PAGEndpoint.PARTIAL_UV,
                opinion_u=0.65,
                conflict_score=0.35,
            ),
        )


def _build_l3_mock_gateway() -> LLMGateway:
    def p_handler(messages: Sequence[LLMMessage], call_tag: str | None) -> str:
        if call_tag == "l3_mine_questions":
            return json.dumps(
                {
                    "questions": [
                        {
                            "taxonomy": "BOUNDARY_ASSUMPTION_FAILURE",
                            "title": "无边境碳关税条件下的碳泄漏逆转边界",
                            "question_statement": "在缺乏边境调节机制（CBAM）时，碳定价是否因贸易转移导致全球净减排失效？",
                            "rationale": "L4 Limitations 原文块指出缺乏边境关税会引发碳泄漏，且 L2 边 e_carbon_price_emissions 冲突度高。",
                            "target_node_ids": ["carbon_price", "emissions"],
                            "target_edge_ids": ["e_carbon_price_emissions"],
                            "supporting_claim_ids": ["clm_carb_01"],
                            "suspected_moderators": ["border_tariff_regime"],
                            "needs_l4_followup": True,
                            "followup_gap_hint": "检索 CBAM 边境调节机制下工业碳泄漏实证对比",
                            "scientific_significance": 0.92,
                            "testability_score": 0.85,
                            "novelty_score": 0.88,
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
                            "title": "H0：无碳泄漏的线性减排基线",
                            "mechanism_statement": "无论是否存在边境关税，碳定价均单调降低全球净排放。",
                            "baseline_ref": "标准封闭经济碳税模型",
                            "falsifiable_criteria": "高贸易敞口行业净排放下降幅度小于 2% 即证伪 H0",
                            "proposed_world_patch": {
                                "patch_type": "CONFIRM_EDGE",
                                "target_edge_id": "e_carbon_price_emissions",
                                "summary": "确认无条件单调负效应",
                            },
                            "treatment_node_id": "carbon_price",
                            "outcome_node_id": "emissions",
                            "supporting_claim_ids": ["clm_carb_01"],
                        },
                        {
                            "role": "BOUNDARY_MODERATOR",
                            "title": "H1：边境碳关税调节的双机制碳泄漏假说",
                            "mechanism_statement": "碳定价对净排放的效应受边境关税调节：无边境关税时引发贸易转移泄漏，实施 CBAM 后显著净减排。",
                            "baseline_ref": "H0 封闭经济基线",
                            "falsifiable_criteria": "比较实施与未实施 CBAM 贸易部门的净排放差异，若交互项不显著则证伪",
                            "proposed_world_patch": {
                                "patch_type": "SPLIT_REGIME",
                                "target_edge_id": "e_carbon_price_emissions",
                                "split_conditions": ["with_cbam", "without_cbam"],
                                "summary": "按边境碳关税状态拆分碳价对排放的因果边",
                            },
                            "treatment_node_id": "carbon_price",
                            "outcome_node_id": "emissions",
                            "supporting_claim_ids": ["clm_carb_01"],
                        },
                        {
                            # Deliberate near-duplicate of H1 (same role & almost identical wording) to test Proximity Dedup!
                            "role": "BOUNDARY_MODERATOR",
                            "title": "H1_dup：边境碳关税调节的双机制碳泄漏假说",
                            "mechanism_statement": "碳定价对净排放的效应受边境关税调节：无边境关税时引发贸易转移泄漏，实施 CBAM 后显著净减排。",
                            "baseline_ref": "H0 封闭经济基线",
                            "falsifiable_criteria": "比较实施与未实施 CBAM 贸易部门的净排放差异，若交互项不显著则证伪",
                            "proposed_world_patch": {
                                "patch_type": "SPLIT_REGIME",
                                "target_edge_id": "e_carbon_price_emissions",
                                "split_conditions": ["with_cbam", "without_cbam"],
                                "summary": "重复草案",
                            },
                            "treatment_node_id": "carbon_price",
                            "outcome_node_id": "emissions",
                            "supporting_claim_ids": ["clm_carb_01"],
                        },
                    ]
                },
                ensure_ascii=False,
            )
        if call_tag and call_tag.startswith("l3_critique_"):
            # Verify Pearl backdoor report was injected into critic prompt!
            assert "energy_price" in messages[-1].content
            assert "export_volume" in messages[-1].content
            return json.dumps(
                {
                    "verdict": "PASS",
                    "novelty_score": 0.86,
                    "falsifiability_score": 0.90,
                    "methodological_rigor": 0.88,
                    "already_tested_in_literature": False,
                    "overlapping_claim_ids": ["clm_carb_01"],
                    "confounder_warnings": ["需控制能源价格 energy_price"],
                    "revision_suggestions": [],
                    "summary": "假设可证伪性强且正确识别调节边界。",
                },
                ensure_ascii=False,
            )
        if call_tag and call_tag.startswith("l3_debate_"):
            return json.dumps(
                {
                    "winner": "B",
                    "margin": "clear",
                    "reasoning": "H1 显式解释了文献 Limitations 中的碳泄漏边界，较 H0 具有更高解释力。",
                },
                ensure_ascii=False,
            )
        return "{}"

    mock = MockLLMProvider(default_handler=p_handler, model_name="mock-l3")
    return LLMGateway(privileged=PrivilegedLLM(mock), quarantined=QuarantinedLLM(mock))


@pytest.mark.asyncio
async def test_l3_question_mining_dedup_pearl_critic_elo_and_preregistration(tmp_path: Path) -> None:
    kb = KnowledgeBase("proj_l3", tmp_path / "proj_l3")
    ctx_m0 = CallerContext(role=ModuleRole.M0)
    ctx_m2 = CallerContext(role=ModuleRole.M2)
    _seed_l4_and_l2(kb, ctx_m0)
    gw = _build_l3_mock_gateway()

    # 1. Mine grounded questions + suggested L4 spiral gaps
    q_rep = await kb.hypothesis.mine_questions(
        ctx=ctx_m0, research_topic="碳定价与工业减排", info=kb.info, world=kb.world, llm=gw
    )
    assert len(q_rep.questions) == 1
    assert len(q_rep.suggested_l4_gaps) == 1
    assert q_rep.questions[0].target_edge_ids == ["e_carbon_price_emissions"]

    # 2. Generate -> Proximity Dedup -> Critic + L2 Pearl Backdoor -> Elo Tournament
    evo_rep = await kb.hypothesis.generate_and_evolve(
        ctx=ctx_m0, info=kb.info, world=kb.world, llm=gw, questions=q_rep.questions
    )
    assert evo_rep.generated_count == 3
    assert evo_rep.deduplicated_count == 1  # H1_dup collapsed by Proximity Dedup!
    assert len(evo_rep.surviving_hypotheses) == 2
    assert len(evo_rep.debate_matches) == 1

    # Top Elo winner should be H1 with auto-attached L2 Pearl adjustment set & collider warning
    winner = evo_rep.surviving_hypotheses[0]
    assert winner.elo_rating > 1200.0
    assert winner.required_adjustment_set == ["energy_price"]
    assert "export_volume" in winner.forbidden_colliders
    assert winner.identification_method == "backdoor"

    # 3. Lock immutable SHA-256 preregistration hash (and block re-locking/mutation)
    locked = kb.hypothesis.preregister(ctx_m2, winner.hypothesis_id)
    assert locked.status == HypothesisStatus.PREREGISTERED
    assert locked.preregistration_hash and locked.preregistration_hash.startswith("sha256:")
    assert len(locked.preregistration_hash) == 71
    with pytest.raises(AnchorViolationError):
        kb.hypothesis.preregister(ctx_m2, winner.hypothesis_id)
    assert kb.ledger.verify_chain_integrity().ok is True
