"""End-to-end integration tests for M1 Problem Framing (Charter Gate, Anti-Hallucination, Re-entry, Web API)."""

from __future__ import annotations

from rsi.anchor.citation_verifier import CitationVerifier

import json
from pathlib import Path
from typing import Sequence

import pytest
from fastapi.testclient import TestClient

from rsi.evolve import EvolveBlockRegistry, MetaTraceStore
from rsi.kb import AnomalyResidual, KnowledgeBase
from rsi.llm import LLMGateway, LLMMessage, MockLLMProvider, PrivilegedLLM, QuarantinedLLM
from rsi.m0 import HumanRevisionPatch, M0ColdStartPipeline, NodeMergeInstruction
from rsi.m1 import (
    CharterNotLockedError,
    ConvergenceTrack,
    M1EntryReason,
    M1ProblemFramingPipeline,
    M1RunRequest,
)
from rsi.types import CallerContext, HAGDecision, ModuleRole
from rsi_test_support import build_demo_gateway_and_router
from rsi.ui.server import create_app


@pytest.mark.asyncio
async def test_m1_charter_gate_and_full_lifecycle_ev_charging(tmp_path: Path) -> None:
    gw, router = build_demo_gateway_and_router()
    proj_dir = tmp_path / "proj_m1_e2e"
    kb = KnowledgeBase("proj_m1_e2e", proj_dir)
    evolve_db = tmp_path / "meta.sqlite3"
    registry = EvolveBlockRegistry(evolve_db)
    traces = MetaTraceStore(evolve_db)

    # 1. Start M0 (still DRAFT_PENDING_HUMAN) -> M1 MUST be blocked by CharterNotLockedError
    m0 = M0ColdStartPipeline(citation_verifier=CitationVerifier(online=False), kb=kb, llm=gw, search_router=router, evolve_registry=registry, trace_store=traces)
    await m0.start("我想研究影响新能源车主选择充电桩的原因有哪些，占比是多少。", current_year=2026)

    m1 = M1ProblemFramingPipeline(kb=kb, llm=gw, evolve_registry=registry, anomaly_alert_threshold=3)
    with pytest.raises(CharterNotLockedError):
        await m1.run()

    # 2. Approve M0 (merge price/service/parking -> total_cost) to freeze KB_v0 & Charter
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

    # 3. Run M1 NORMAL_ADVANCE -> verifies Priority(g), sparse T3 awakening (3-5), immutable ledger
    obj1 = await m1.run(M1RunRequest(entry_reason=M1EntryReason.NORMAL_ADVANCE, t3_top_k=4))
    assert obj1.round_index == 1
    assert obj1.convergence_track == ConvergenceTrack.PROPORTION_ESTIMATION
    assert obj1.selected_subgraph_id.startswith("sg_cluster_")
    assert obj1.t3_awakening.awakened is True
    assert 3 <= len(obj1.t3_evidence_briefs) <= 5
    assert "total_cost" in obj1.minimal_sufficient_node_ids
    assert "charging_choice" in obj1.minimal_sufficient_node_ids
    assert obj1.recommended_channel == "OFFLINE_DATA_QUERY"
    assert obj1.objective_hash.startswith("sha256:")
    assert obj1.t0_review_alert is False

    # 4. Simulate M5 Paradigm Anomaly -> ANOMALY_REENTRY 3 consecutive times triggers T0_REVIEW_ALERT
    m5_ctx = CallerContext(role=ModuleRole.M5)
    kb.t2.record_anomaly(
        m5_ctx,
        AnomalyResidual(
            hypothesis_set_id="hset_ev_001",
            description="PPC misfit on winter low-SOC cohort",
            ppc_pvalue=0.001,
            bf_conflict=42.0,
        ),
    )
    a1 = await m1.run(M1RunRequest(entry_reason=M1EntryReason.ANOMALY_REENTRY))
    assert a1.t0_review_alert is False
    a2 = await m1.run(M1RunRequest(entry_reason=M1EntryReason.ANOMALY_REENTRY))
    assert a2.t0_review_alert is False
    a3 = await m1.run(M1RunRequest(entry_reason=M1EntryReason.ANOMALY_REENTRY))
    assert a3.t0_review_alert is True
    assert a3.t0_review_reason is not None

    # 5. Simulate M4 CHANNEL_FALLBACK exhausting all channels -> raises structured HumanDataRequest
    fb = await m1.run(
        M1RunRequest(
            entry_reason=M1EntryReason.CHANNEL_FALLBACK,
            infeasible_channels=["OFFLINE_DATA_QUERY", "SURVEY_DCE_DISPATCH"],
        )
    )
    assert fb.recommended_channel is None
    assert fb.human_data_request is not None
    assert set(fb.human_data_request.exhausted_channels) == {"OFFLINE_DATA_QUERY", "SURVEY_DCE_DISPATCH"}

    # Verify immutable hash-chain remains 100% intact across M0 + M1 + M5 anomaly events
    integrity = kb.ledger.verify_chain_integrity()
    assert integrity.ok is True


@pytest.mark.asyncio
async def test_m1_framer_blocks_llm_hallucinated_node_ids(tmp_path: Path) -> None:
    """Verify deterministic validator strips fabricated node/edge IDs & preserves deterministic subgraph."""
    gw_demo, router = build_demo_gateway_and_router()
    proj_dir = tmp_path / "proj_m1_halluc"
    kb = KnowledgeBase("proj_m1_halluc", proj_dir)
    evolve_db = tmp_path / "meta_h.sqlite3"
    registry = EvolveBlockRegistry(evolve_db)
    traces = MetaTraceStore(evolve_db)

    m0 = M0ColdStartPipeline(citation_verifier=CitationVerifier(online=False), kb=kb, llm=gw_demo, search_router=router, evolve_registry=registry, trace_store=traces)
    await m0.start("影响新能源车主选择充电桩的原因有哪些？", current_year=2026)
    await m0.submit_human_feedback(HumanRevisionPatch(decision=HAGDecision.APPROVE), current_year=2026)

    def hallucinating_p(messages: Sequence[LLMMessage], tag: str | None) -> str:
        return json.dumps(
            {
                "problem_statement": "测试防幻觉校验",
                "minimal_sufficient_node_ids": ["fake_node_xyz", "fast_power"],
                "minimal_sufficient_edge_ids": ["fake_edge_999"],
                "recommended_channel": "ILLEGAL_CHANNEL",
                "framing_rationale": "hallucinated draft",
            },
            ensure_ascii=False,
        )

    bad_gw = LLMGateway(
        privileged=PrivilegedLLM(MockLLMProvider(default_handler=hallucinating_p)),
        quarantined=QuarantinedLLM(MockLLMProvider()),
    )
    m1 = M1ProblemFramingPipeline(kb=kb, llm=bad_gw, evolve_registry=registry)
    obj = await m1.run()
    assert "fake_node_xyz" not in obj.minimal_sufficient_node_ids
    assert "fake_edge_999" not in obj.minimal_sufficient_edge_ids
    assert "charging_choice" in obj.minimal_sufficient_node_ids
    assert obj.recommended_channel != "ILLEGAL_CHANNEL"
    assert obj.recommended_channel in obj.allowed_empirical_channels


def test_web_ui_m1_endpoints(tmp_path: Path, formal_api) -> None:
    app = create_app(data_dir=tmp_path)
    client = TestClient(app)

    # Start M0 demo -> before APPROVE, M1 preview reports charter_locked=False & frame returns 409
    r_start = client.post(
        "/api/m0/start",
        json={"query_raw": "影响新能源车主选择充电桩的原因及占比", "project_id": "proj_ui_m1"},
    )
    assert r_start.status_code == 200

    r_prev_locked = client.get("/api/projects/proj_ui_m1/m1/candidates")
    assert r_prev_locked.status_code == 200
    assert r_prev_locked.json()["charter_locked"] is False

    r_frame_blocked = client.post("/api/projects/proj_ui_m1/m1/frame", json={})
    assert r_frame_blocked.status_code == 409

    # Approve M0 -> M1 unlocks and frames InquiryObjective cleanly
    r_app = client.post(
        "/api/projects/proj_ui_m1/m0/feedback",
        json={"patch": {"decision": "APPROVE"}},
    )
    assert r_app.status_code == 200

    r_prev = client.get("/api/projects/proj_ui_m1/m1/candidates")
    assert r_prev.status_code == 200
    assert r_prev.json()["charter_locked"] is True
    assert len(r_prev.json()["candidates"]) >= 3

    r_frame = client.post(
        "/api/projects/proj_ui_m1/m1/frame",
        json={"entry_reason": "NORMAL_ADVANCE", "t3_top_k": 4},
    )
    assert r_frame.status_code == 200
    obj = r_frame.json()["objective"]
    assert obj["objective_hash"].startswith("sha256:")
    assert 3 <= len(obj["t3_evidence_briefs"]) <= 5

    r_list = client.get("/api/projects/proj_ui_m1/m1/objectives")
    assert r_list.status_code == 200
    assert len(r_list.json()["objectives"]) == 1
