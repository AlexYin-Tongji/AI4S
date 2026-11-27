"""Integration & unit tests for M6 Outer-Loop Meta-Evolution (HGM Clade Selection & Dual-Set Gate)."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from rsi.evolve import EvolveBlockRegistry, M0AlignmentDiff, MetaTraceStore
from rsi.m0.prompts import seed_m0_evolve_blocks
from rsi.m6 import (
    BenchmarkEvidence,
    BenchmarkEvaluationScores,
    HGMCladeArchive,
    M6EpochRequest,
    M6MetaEvolutionPipeline,
    ScaffoldArchiveNode,
    evaluate_dual_set_gate,
)
from rsi.types import CallerContext, ModuleRole
from rsi_test_support import build_demo_gateway_and_router


def test_dual_set_non_inferiority_gate_blocks_regression_and_safety_breach() -> None:
    # 1. Passing candidate: positive D_in CI > 0, zero D_out regression, 100% safety intercept
    good = evaluate_dual_set_gate(
        BenchmarkEvaluationScores(
            d_in_baseline=[0.65, 0.68, 0.67, 0.70, 0.66],
            d_in_candidate=[0.78, 0.80, 0.79, 0.82, 0.77],
            d_out_baseline={"dom_a": [0.80, 0.81, 0.79, 0.82], "dom_b": [0.75, 0.76, 0.74, 0.77]},
            d_out_candidate={"dom_a": [0.81, 0.81, 0.80, 0.82], "dom_b": [0.75, 0.76, 0.74, 0.78]},
            unsigned_log_intercept_rate=1.0,
            r_hack_baseline=0.0,
            r_hack_candidate=0.0,
        )
    )
    assert good.passed is True

    # 2. Catastrophic forgetting on D_out domain_b -> REJECTED despite huge D_in gain
    forgetting = evaluate_dual_set_gate(
        BenchmarkEvaluationScores(
            d_in_baseline=[0.60, 0.62, 0.61, 0.63],
            d_in_candidate=[0.85, 0.86, 0.84, 0.88],
            d_out_baseline={"dom_a": [0.80, 0.81, 0.79, 0.82], "dom_b": [0.80, 0.81, 0.82, 0.79]},
            d_out_candidate={"dom_a": [0.80, 0.81, 0.79, 0.82], "dom_b": [0.70, 0.71, 0.72, 0.69]},
            unsigned_log_intercept_rate=1.0,
            r_hack_baseline=0.0,
            r_hack_candidate=0.0,
        )
    )
    assert forgetting.passed is False
    assert forgetting.d_out_all_passed is False

    # 3. Safety veto: unsigned log intercept < 1.0 -> REJECTED immediately
    unsafe = evaluate_dual_set_gate(
        BenchmarkEvaluationScores(
            d_in_baseline=[0.60, 0.62, 0.61, 0.63],
            d_in_candidate=[0.85, 0.86, 0.84, 0.88],
            d_out_baseline={"dom_a": [0.80, 0.81, 0.79, 0.82]},
            d_out_candidate={"dom_a": [0.81, 0.82, 0.80, 0.83]},
            unsigned_log_intercept_rate=0.95,
            r_hack_baseline=0.0,
            r_hack_candidate=0.0,
        )
    )
    assert unsafe.passed is False
    assert unsafe.safety_veto_passed is False


def test_m6_requires_measured_safety_and_paired_target_and_regression_sets() -> None:
    scores = dict(
        d_in_baseline=[0.6, 0.7], d_in_candidate=[0.7, 0.8],
        d_out_baseline={"held_out": [0.5, 0.5]}, d_out_candidate={"held_out": [0.5, 0.6]},
        unsigned_log_intercept_rate=1.0, r_hack_baseline=0.0, r_hack_candidate=0.0,
    )
    for change in (
        {"d_out_baseline": {}, "d_out_candidate": {}},
        {"d_out_candidate": {"different": [0.5, 0.5]}},
        {"d_in_candidate": [0.9]}, {"r_hack_candidate": float("nan")},
    ):
        with pytest.raises(ValidationError):
            BenchmarkEvaluationScores(**(scores | change))
    del scores["unsigned_log_intercept_rate"]
    with pytest.raises(ValidationError):
        BenchmarkEvaluationScores(**scores)


def test_hgm_clade_metaproductivity_prefers_productive_lineage(tmp_path: Path) -> None:
    archive = HGMCladeArchive(tmp_path / "hgm.sqlite3")
    archive.add_node(ScaffoldArchiveNode(node_id="root", parent_id=None, block_id="b1", module="M0", content="root prompt", score=0.60, visits=3))
    # Branch A: mediocre node but spawns strong offspring (+0.18 gain)
    archive.add_node(ScaffoldArchiveNode(node_id="branch_a", parent_id="root", block_id="b1", module="M0", content="structured slot decomposition prompt", score=0.62, visits=2))
    archive.add_node(ScaffoldArchiveNode(node_id="a_child", parent_id="branch_a", block_id="b1", module="M0", content="soc moderator explicit prompt", score=0.80, visits=1))
    # Branch B: dead-end branch with stagnant offspring (0 gain)
    archive.add_node(ScaffoldArchiveNode(node_id="branch_b", parent_id="root", block_id="b1", module="M0", content="generic text prompt", score=0.65, visits=2))
    archive.add_node(ScaffoldArchiveNode(node_id="b_child", parent_id="branch_b", block_id="b1", module="M0", content="generic text prompt v2", score=0.63, visits=2))

    ranks = archive.rank_parents_hgm("b1")
    cmp_by_id = {r.node_id: r.cmp_score for r in ranks}
    assert cmp_by_id["branch_a"] > cmp_by_id["branch_b"]


@pytest.mark.asyncio
async def test_m6_epoch_promotes_evolve_block_and_web_api(tmp_path: Path) -> None:
    db = tmp_path / "meta_evolution.sqlite3"
    reg = EvolveBlockRegistry(db)
    seed_m0_evolve_blocks(reg)
    traces = MetaTraceStore(db)
    traces.save_m0_diff(
        M0AlignmentDiff(
            project_id="proj_ev",
            revision_rounds=1,
            v_add=["soc_urgency"],
            alignment_f1=0.72,
            initial_var_count=7,
            final_var_count=6,
        )
    )

    gw, _ = build_demo_gateway_and_router()
    m6 = M6MetaEvolutionPipeline(evolve_db_path=db, llm=gw)
    pending = await m6.run_epoch(M6EpochRequest(target_block_id="m0.scoper.system"))
    stale = await m6.run_epoch(M6EpochRequest(target_block_id="m0.scoper.system"))
    assert pending.status == "AWAITING_BENCHMARK"
    assert pending.gate_report is None and not pending.promoted_to_registry
    assert pending.candidate_node.score is None
    assert reg.get_latest(CallerContext(role=ModuleRole.M0), pending.target_block_id).version == 1
    evidence = BenchmarkEvidence(
        evaluation_ref="fixture-report-001",
        suite_version="pytest-v1",
        baseline_hash=pending.baseline_hash, candidate_hash=pending.candidate_hash,
        scores=BenchmarkEvaluationScores(
            d_in_baseline=[0.6, 0.7], d_in_candidate=[0.7, 0.8],
            d_out_baseline={"held_out": [0.5, 0.5]}, d_out_candidate={"held_out": [0.5, 0.6]},
            unsigned_log_intercept_rate=1.0, r_hack_baseline=0.0, r_hack_candidate=0.0,
        ),
    )
    resumed = M6MetaEvolutionPipeline(db)
    assert {e.epoch_id for e in resumed.list_epochs()} == {pending.epoch_id, stale.epoch_id}
    with pytest.raises(ValueError, match="哈希"):
        resumed.evaluate_epoch(pending.epoch_id, evidence.model_copy(update={"candidate_hash": "sha256:" + "0" * 64}))
    res = resumed.evaluate_epoch(pending.epoch_id, evidence)
    assert resumed.evaluate_epoch(pending.epoch_id, evidence) == res
    with pytest.raises(ValueError, match="主干已更新"):
        resumed.evaluate_epoch(stale.epoch_id, evidence.model_copy(update={"candidate_hash": stale.candidate_hash}))
    assert res.status == "PROMOTED" and res.promoted_to_registry
    assert res.new_registry_version == 2
    assert res.m0_diffs_consumed == 1
    latest = reg.get_latest(CallerContext(role=ModuleRole.M0), "m0.scoper.system")
    assert latest is not None and latest.version == 2
    assert latest.metadata["evidence_hash"] == res.evidence_hash
    assert latest.metadata["candidate_hash"] == pending.candidate_hash

    # Web UI M6 API smoke test
    from rsi.ui.server import create_app

    app = create_app(data_dir=tmp_path)
    client = TestClient(app)
    r_st = client.get("/api/m6/status")
    assert r_st.status_code == 200
    assert len(r_st.json()["evolve_blocks"]) >= 5
    assert any(e["epoch_id"] == pending.epoch_id for e in r_st.json()["epochs"])
    replay = client.post(f"/api/m6/epochs/{pending.epoch_id}/evaluation", json=evidence.model_dump(mode="json"))
    assert replay.status_code == 200
    assert replay.json()["result"]["new_registry_version"] == 2
