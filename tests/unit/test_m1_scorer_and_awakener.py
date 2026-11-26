"""Unit tests for M1 deterministic SubgraphTensionScorer, StagnationTracker, and SparseT3Awakener."""

from __future__ import annotations

from pathlib import Path

import pytest

from rsi.kb import (
    ACEOperation,
    ACEOperationType,
    AnomalyResidual,
    CausalEdgeRecord,
    EvidenceClaimTriple,
    HardCoreAxiom,
    KnowledgeBase,
    LiteratureSource,
    OpenConflict,
    OperationalDefinition,
    ParameterCluster,
    ResearchScope,
    VariableNode,
)
from rsi.m1 import M1EntryReason, SparseT3Awakener, StagnationTracker, SubgraphTensionScorer
from rsi.types import (
    CallerContext,
    EvidenceGrade,
    ModuleRole,
    PAGEndpoint,
    ResearchParadigm,
    VariableRole,
)


def _seed_locked_kb(tmp_path: Path) -> KnowledgeBase:
    kb = KnowledgeBase("proj_m1_unit", tmp_path / "proj_m1_unit")
    m0 = CallerContext(role=ModuleRole.M0)
    anchor = CallerContext(role=ModuleRole.ANCHOR, hag_approval_token="hag_tok_unit")

    kb.t0.set_scope(m0, ResearchScope(population="私家车主", scenario="公共快充", region="中国"))
    kb.t0.upsert_axiom(m0, HardCoreAxiom(name="单纯形", expression="sum(w_k)=1", description="占比和为1"))
    kb.t0.upsert_definition(
        m0,
        OperationalDefinition(
            target_construct="占比",
            metric_name="RI_k",
            mathematical_formula="|beta_k|*R_k/sum",
            empirical_channel="OFFLINE_DATA_QUERY",
        ),
    )

    for nid, name, role in [
        ("total_cost", "综合费用", VariableRole.OBSERVABLE),
        ("fast_power", "快充功率", VariableRole.OBSERVABLE),
        ("vehicle_usage", "车辆用途", VariableRole.LATENT_MODERATOR),
        ("orphan_weather", "无关天文指标", VariableRole.OBSERVABLE),
        ("choice", "充电桩选择", VariableRole.OUTCOME),
    ]:
        kb.t1.apply_operation(
            m0,
            ACEOperation(
                op_type=ACEOperationType.ADD_NODE,
                payload=VariableNode(node_id=nid, name=name, role=role).model_dump(mode="json"),
            ),
        )

    for src, alpha_lit in (("total_cost", 1.8), ("fast_power", 1.8)):
        kb.t1.apply_operation(
            m0,
            ACEOperation(
                op_type=ACEOperationType.UPSERT_EDGE_SKELETON,
                payload=CausalEdgeRecord(
                    edge_id=f"e_{src}_choice",
                    source_id=src,
                    target_id="choice",
                    alpha_lit=alpha_lit,
                    beta_lit=1.2,
                    pag_endpoint=PAGEndpoint.PARTIAL_UV,
                    opinion_u=0.60,
                ).model_dump(mode="json"),
            ),
        )

    kb.t1.apply_operation(
        m0,
        ACEOperation(
            op_type=ACEOperationType.UPSERT_PARAMETER_CLUSTER,
            payload=ParameterCluster(
                cluster_id="cl_ev",
                name="充电桩归因占比",
                target_node_id="choice",
                factor_node_ids=["total_cost", "fast_power"],
                operationalization="RI_k",
                alpha_lit=[1.5, 2.0],
                emp_counts=[0.0, 0.0],
            ).model_dump(mode="json"),
        ),
    )

    kb.t2.add_open_conflict(
        m0,
        OpenConflict(
            conflict_id="conf_cost",
            factor_or_edge="电价/综合费用",
            summary="私家车 18% vs 网约车 42%",
            min_estimate=0.18,
            max_estimate=0.42,
            spread=0.24,
            suspected_moderators=["vehicle_usage (private/ride_hailing)"],
        ),
    )

    # Ingest 8 quarantined sources to test hard 3-5 cap on sparse T3 awakening
    for i in range(8):
        kb.t3.ingest_source(
            m0,
            LiteratureSource(
                source_id=f"src_{i}",
                title=f"EV Charging Price and Fast Power Study #{i}",
                pub_year=2025,
                sample_size=1000 + i * 100,
                grade=EvidenceGrade.LARGE_OBSERVATIONAL_ECONOMETRIC,
                abstract_summary="分析综合费用、快充功率与车辆用途异质性调节效应。",
                quarantine_verified=True,
                triples=[
                    EvidenceClaimTriple(
                        source_id=f"src_{i}",
                        subject="综合费用",
                        predicate="影响",
                        obj="充电桩选择",
                        quantitative_value=0.20 + i * 0.02,
                        boundary_tags={"vehicle_usage": "private" if i % 2 == 0 else "ride_hailing"},
                    )
                ],
            ),
        )

    kb.freeze_v0(anchor, "充电桩选择原因及占比", ResearchParadigm.OBSERVATIONAL_ATTRIBUTION)
    return kb


def test_scorer_reachability_conflict_and_stagnation_decay(tmp_path: Path) -> None:
    kb = _seed_locked_kb(tmp_path)
    tracker = StagnationTracker(kb.db_path)
    scorer = SubgraphTensionScorer()
    m1_ctx = CallerContext(role=ModuleRole.M1)

    ranked = scorer.rank_candidates(m1_ctx, kb, tracker)
    # Disconnected orphan node must receive Priority(g) == 0.0
    orphan = [c for c in ranked if c.subgraph_id == "sg_isolated_orphan_weather"][0]
    assert orphan.tension.is_reachable is False
    assert orphan.tension.priority_score == 0.0

    # Top candidate should be the parameter cluster with elevated conflict from T2 OpenConflict
    top0 = ranked[0]
    assert top0.subgraph_id == "sg_cluster_cl_ev"
    assert top0.tension.mean_conflict >= 0.45
    initial_priority = top0.tension.priority_score

    # Recording stagnant rounds exponentially decays top0 so another subgraph overtakes it
    for _ in range(4):
        tracker.record_kl_outcome(top0.subgraph_id, realized_kl=0.001, delta_min=0.02)
    ranked_after = scorer.rank_candidates(m1_ctx, kb, tracker)
    decayed = [c for c in ranked_after if c.subgraph_id == top0.subgraph_id][0]
    assert decayed.tension.n_stagnant == 4
    assert decayed.tension.priority_score < initial_priority * 0.35
    assert ranked_after[0].subgraph_id != top0.subgraph_id

    # Recording a meaningful KL gain resets stagnation to 0
    tracker.record_kl_outcome(top0.subgraph_id, realized_kl=0.25, delta_min=0.02)
    assert tracker.get_progress(top0.subgraph_id).n_stagnant == 0


def test_sparse_t3_awakener_hard_caps_at_5_and_skips_when_low_tension(tmp_path: Path) -> None:
    kb = _seed_locked_kb(tmp_path)
    tracker = StagnationTracker(kb.db_path)
    scorer = SubgraphTensionScorer()
    awakener = SparseT3Awakener()
    m1_ctx = CallerContext(role=ModuleRole.M1)

    ranked = scorer.rank_candidates(m1_ctx, kb, tracker)
    active_nodes = {n.node_id: n for n in kb.t1.replay(m1_ctx).active_nodes()}

    # Even if caller asks for top_k=10, awakener enforces hard cap <= 5
    report = awakener.awaken_if_needed(
        ctx=m1_ctx,
        kb=kb,
        candidate=ranked[0],
        active_nodes=active_nodes,
        entry_reason=M1EntryReason.NORMAL_ADVANCE,
        requested_top_k=10,
    )
    assert report.awakened is True
    assert 3 <= len(report.briefs) <= 5
    assert report.top_k_requested == 5

    # Low-tension candidate skips T3 awakening completely (anti-context-pollution)
    low_tension_cand = ranked[0].model_copy(
        update={
            "related_conflict_ids": [],
            "tension": ranked[0].tension.model_copy(
                update={"mean_u": 0.15, "mean_conflict": 0.05, "has_anomaly": False}
            ),
        }
    )
    skip_report = awakener.awaken_if_needed(
        ctx=m1_ctx,
        kb=kb,
        candidate=low_tension_cand,
        active_nodes=active_nodes,
        entry_reason=M1EntryReason.NORMAL_ADVANCE,
        requested_top_k=4,
    )
    assert skip_report.awakened is False
    assert skip_report.briefs == []


def test_anomaly_subgraph_activates_when_t2_residual_present(tmp_path: Path) -> None:
    kb = _seed_locked_kb(tmp_path)
    m5_ctx = CallerContext(role=ModuleRole.M5)
    m1_ctx = CallerContext(role=ModuleRole.M1)
    kb.t2.record_anomaly(
        m5_ctx,
        AnomalyResidual(
            hypothesis_set_id="hset_ev_001",
            description="All mechanistic models fail PPC on low-SOC winter subgroup",
            ppc_pvalue=0.002,
            bf_conflict=45.0,
        ),
    )
    ranked = SubgraphTensionScorer().rank_candidates(
        m1_ctx, kb, StagnationTracker(kb.db_path), entry_reason=M1EntryReason.ANOMALY_REENTRY
    )
    assert any(c.kind == "ANOMALY_SUBGRAPH" and c.tension.has_anomaly for c in ranked)
