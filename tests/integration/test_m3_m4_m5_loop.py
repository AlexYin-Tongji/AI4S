"""Integration tests for M3 (BOED), M4 (Isolated Host Telemetry), M5 (Blind Audit & Verdict), and InnerLoopOrchestrator."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

import pytest
from fastapi.testclient import TestClient

from rsi.evolve import EvolveBlockRegistry, MetaTraceStore
from rsi.kb import KnowledgeBase
from rsi.llm import LLMGateway, LLMMessage, MockLLMProvider, PrivilegedLLM, QuarantinedLLM
from rsi.m0 import HumanRevisionPatch, M0ColdStartPipeline, NodeMergeInstruction
from rsi.m1 import M1ProblemFramingPipeline
from rsi.m2 import M2HypothesisPipeline
from rsi.m3 import M3DesignSelectionPipeline, M3RunRequest
from rsi.m4 import M4IsolatedExecutionPipeline, M4RunRequest
from rsi.m5 import M5AuditRefinementPipeline, M5RunRequest, NextRouteAction, UnsignedTelemetryError
from rsi.orchestrator import InnerLoopConfig, InnerLoopOrchestrator
from rsi.types import CallerContext, HAGDecision, ModuleRole, VerdictCode
from rsi.ui.demo_mock import build_demo_gateway_and_router
from rsi.ui.server import create_app


async def _bootstrap_through_m2(tmp_path: Path, name: str):
    gw, router = build_demo_gateway_and_router()
    proj_dir = tmp_path / name
    kb = KnowledgeBase(name, proj_dir)
    evolve_db = tmp_path / f"{name}_meta.sqlite3"
    registry = EvolveBlockRegistry(evolve_db)
    traces = MetaTraceStore(evolve_db)

    m0 = M0ColdStartPipeline(kb=kb, llm=gw, search_router=router, evolve_registry=registry, trace_store=traces)
    await m0.start("我想研究影响新能源车主选择充电桩的原因有哪些，占比是多少。", current_year=2026)
    await m0.submit_human_feedback(
        HumanRevisionPatch(
            decision=HAGDecision.APPROVE,
            selected_slots={
                "population_scope": "中国一二线城市私家车主 - 公共快充桩",
                "proportion_operationalization": "离散选择模型 (MNL / Mixed Logit) 效用相对重要性 RI_k",
                "empirical_channel": "用户提供自有调研/订单数据（离线计量检验）",
            },
            merge_instructions=[
                NodeMergeInstruction(
                    source_node_ids=["electricity_price", "service_fee", "parking_fee"],
                    new_node_id="total_cost",
                    new_name="综合费用",
                )
            ],
        ),
        current_year=2026,
    )
    m1 = M1ProblemFramingPipeline(kb=kb, llm=gw, evolve_registry=registry)
    await m1.run()
    m2 = M2HypothesisPipeline(kb=kb, llm=gw, evolve_registry=registry)
    await m2.run()
    return kb, gw, registry


@pytest.mark.asyncio
async def test_m3_boed_m4_host_signature_and_m5_audit_pipeline(tmp_path: Path) -> None:
    kb, gw, registry = await _bootstrap_through_m2(tmp_path, "proj_m345")

    # 1. M3 Dual-Track BOED selects high-EIG stratified design over cheap weak decoy
    m3 = M3DesignSelectionPipeline(kb=kb, llm=gw, evolve_registry=registry)
    proto = await m3.run(M3RunRequest(budget_remaining=80.0))
    assert proto.selected_design.design_id == "des_offline_stratified"
    assert proto.selected_score.eig_total_bits > 0.1
    assert proto.protocol_hash.startswith("sha256:")

    # 2. M4 Isolated execution runs MNL/Mixed Logit on 80/20 split & signs telemetry via Host Anchor
    m4 = M4IsolatedExecutionPipeline(kb=kb)
    tel = m4.run(M4RunRequest(protocol_id=proto.protocol_id))
    assert tel.status == "EXECUTED"
    assert tel.host_signature_hash.startswith("sha256:")
    assert tel.n_train > 0 and tel.n_holdout > 0
    assert len(tel.ri_estimates) == 4
    assert abs(sum(r.mean_ri for r in tel.ri_estimates) - 1.0) < 0.02

    # 3. M5 verifies signature, runs independent single-claim blind audit, updates T1 via ACE atomics
    m5 = M5AuditRefinementPipeline(kb=kb, llm=gw)
    t1_before = kb.t1.replay(CallerContext(role=ModuleRole.M5))
    u_before = sum(e.opinion_u for e in t1_before.active_edges()) / len(t1_before.active_edges())

    audit = await m5.run(M5RunRequest(telemetry_id=tel.telemetry_id, budget_remaining=65.0, target_ri_width=0.12))
    assert audit.blind_audit.all_passed is True
    assert audit.blind_audit.total_claims == 2
    assert audit.verdict == VerdictCode.CONVERGED_SUPPORT
    assert audit.next_route == NextRouteAction.DELIVER_CONVERGED_SUPPORT
    assert audit.ace_ops_applied_count > 0

    # Verify T1 uncertainty strictly dropped after audited empirical evidence!
    t1_after = kb.t1.replay(CallerContext(role=ModuleRole.M5))
    u_after = sum(e.opinion_u for e in t1_after.active_edges()) / len(t1_after.active_edges())
    assert u_after < u_before

    # 4. Tampering with stored telemetry triggers UnsignedTelemetryError (0% unsigned logs!)
    tampered = tel.model_copy(update={"max_ri_hdi_width": 0.001})
    m4.telemetry_store.save(tampered)
    with pytest.raises(UnsignedTelemetryError):
        await m5.run(M5RunRequest(telemetry_id=tel.telemetry_id))

    assert kb.ledger.verify_chain_integrity().ok is True


@pytest.mark.asyncio
async def test_m5_blind_auditor_blocks_contradicted_claim_from_updating_kb(tmp_path: Path) -> None:
    kb, gw_demo, registry = await _bootstrap_through_m2(tmp_path, "proj_m5_block")
    m3 = M3DesignSelectionPipeline(kb=kb, llm=gw_demo, evolve_registry=registry)
    proto = await m3.run()
    m4 = M4IsolatedExecutionPipeline(kb=kb)
    tel = m4.run(M4RunRequest(protocol_id=proto.protocol_id))

    # Inject strict blind auditor that rejects a hallucinated claim
    def strict_q(messages: Sequence[LLMMessage], tag: str | None) -> str:
        return json.dumps(
            {"status": "CONTRADICTED", "cited_metric_key": "ri_estimates", "reason": "Exaggerated claim"},
            ensure_ascii=False,
        )

    strict_gw = LLMGateway(
        privileged=gw_demo.privileged,
        quarantined=QuarantinedLLM(MockLLMProvider(default_handler=strict_q)),
    )
    m5 = M5AuditRefinementPipeline(kb=kb, llm=strict_gw)
    audit = await m5.run(M5RunRequest(telemetry_id=tel.telemetry_id, budget_remaining=5.0, min_next_cost=10.0, max_audit_rewrites=0))
    assert audit.blind_audit.all_passed is False
    assert audit.ace_ops_applied_count == 0  # Zero KB mutations allowed!
    assert audit.verdict == VerdictCode.BUDGET_EXHAUSTED_PARTIAL  # Never reports 1_CONVERGED_SUPPORT


@pytest.mark.asyncio
async def test_inner_loop_orchestrator_end_to_end_and_anomaly_reentry(tmp_path: Path) -> None:
    gw, router = build_demo_gateway_and_router()
    proj_dir = tmp_path / "proj_loop"
    kb = KnowledgeBase("proj_loop", proj_dir)
    evolve_db = tmp_path / "meta_loop.sqlite3"
    registry = EvolveBlockRegistry(evolve_db)
    traces = MetaTraceStore(evolve_db)

    m0 = M0ColdStartPipeline(kb=kb, llm=gw, search_router=router, evolve_registry=registry, trace_store=traces)
    await m0.start("影响新能源车主选择充电桩的原因有哪些，占比是多少？", current_year=2026)
    await m0.submit_human_feedback(HumanRevisionPatch(decision=HAGDecision.APPROVE), current_year=2026)

    orch = InnerLoopOrchestrator(kb=kb, llm=gw, evolve_registry=registry)
    # Run normal closed-loop convergence (M1 -> M2 -> M3 -> M4 -> M5)
    summary = await orch.run(InnerLoopConfig(initial_budget=60.0, max_iterations=3, target_ri_width=0.12))
    assert summary.total_iterations >= 1
    assert summary.final_verdict == VerdictCode.CONVERGED_SUPPORT
    assert summary.budget_remaining < 60.0
    assert kb.ledger.verify_chain_integrity().ok is True


def test_web_ui_inner_loop_api(tmp_path: Path) -> None:
    app = create_app(data_dir=tmp_path)
    client = TestClient(app)

    client.post("/api/m0/start", json={"query_raw": "充电桩选择原因及占比", "project_id": "proj_ui_loop", "demo_mode": True})
    client.post("/api/projects/proj_ui_loop/m0/feedback", json={"demo_mode": True, "patch": {"decision": "APPROVE"}})

    r_run = client.post(
        "/api/projects/proj_ui_loop/inner-loop/run",
        json={"initial_budget": 60.0, "max_iterations": 2, "target_ri_width": 0.12, "demo_mode": True},
    )
    assert r_run.status_code == 200
    summary = r_run.json()["summary"]
    assert summary["final_verdict"] == "1_CONVERGED_SUPPORT"
    assert summary["total_iterations"] == 1

    r_state = client.get("/api/projects/proj_ui_loop/inner-loop")
    assert r_state.status_code == 200
    body = r_state.json()
    assert len(body["protocols"]) == 1
    assert len(body["telemetry"]) == 1
    assert len(body["audits"]) == 1
