"""End-to-end integration tests for M2 (M0->M1->M2 chain, CaMeL isolation, adversary revision, Web API)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

import pytest
from fastapi.testclient import TestClient

from rsi.anchor import PermissionDeniedError
from rsi.evolve import EvolveBlockRegistry, MetaTraceStore
from rsi.kb import KnowledgeBase
from rsi.llm import LLMGateway, LLMMessage, MockLLMProvider, PrivilegedLLM, QuarantinedLLM
from rsi.m0 import HumanRevisionPatch, M0ColdStartPipeline, NodeMergeInstruction
from rsi.m1 import M1ProblemFramingPipeline
from rsi.m2 import (
    DuplicateHypothesisError,
    M2HypothesisPipeline,
    M2RunRequest,
    MissingObjectiveError,
)
from rsi.types import CallerContext, HAGDecision, ModuleRole
from rsi.ui.demo_mock import build_demo_gateway_and_router
from rsi.ui.server import create_app


@pytest.mark.asyncio
async def test_m2_full_chain_camel_isolation_and_duplicate_block(tmp_path: Path) -> None:
    gw, router = build_demo_gateway_and_router()
    proj_dir = tmp_path / "proj_m2_e2e"
    kb = KnowledgeBase("proj_m2_e2e", proj_dir)
    evolve_db = tmp_path / "meta_m2.sqlite3"
    registry = EvolveBlockRegistry(evolve_db)
    traces = MetaTraceStore(evolve_db)

    # 1. M2 cannot read T3 or DataVault directly (CaMeL Table 7 contract)
    m2_ctx = CallerContext(role=ModuleRole.M2)
    with pytest.raises(PermissionDeniedError):
        kb.t3.sparse_recall(m2_ctx, "charging", top_k=3)
    with pytest.raises(PermissionDeniedError):
        kb.vault.list_entries(m2_ctx)

    # 2. M0 start + approve, but before M1 runs -> M2 raises MissingObjectiveError
    m0 = M0ColdStartPipeline(kb=kb, llm=gw, search_router=router, evolve_registry=registry, trace_store=traces)
    await m0.start("我想研究影响新能源车主选择充电桩的原因有哪些，占比是多少。", current_year=2026)
    await m0.submit_human_feedback(
        HumanRevisionPatch(
            decision=HAGDecision.APPROVE,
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

    m2 = M2HypothesisPipeline(kb=kb, llm=gw, evolve_registry=registry)
    with pytest.raises(MissingObjectiveError):
        await m2.run()

    # 3. Run M1 -> then M2 succeeds, saves verified model files, locks SHA-256 preregistration
    m1 = M1ProblemFramingPipeline(kb=kb, llm=gw, evolve_registry=registry)
    obj = await m1.run()

    pkg = await m2.run(M2RunRequest(objective_id=obj.objective_id))
    hs = pkg.hypothesis_set
    assert hs.preregistration_hash is not None and hs.preregistration_hash.startswith("sha256:")
    assert hs.parent_objective_id == obj.objective_id
    assert hs.parent_objective_hash == obj.objective_hash
    assert len(hs.competing_hypotheses) == 3
    assert all(r.passed for r in pkg.sandbox_results)
    assert pkg.dedup_report.all_passed is True
    assert pkg.critique_report.verdict == "MINOR_NOTES"
    # Verify actual .py model files written to disk
    for h in hs.competing_hypotheses:
        assert (proj_dir / h.model_program_ref).exists()
        assert h.program_sha256 is not None and h.program_sha256.startswith("sha256:")

    # 4. Re-proposing exact same hypotheses immediately is blocked by PriorShiftDeduplicator
    with pytest.raises(DuplicateHypothesisError):
        await m2.run(M2RunRequest(objective_id=obj.objective_id, max_revision_rounds=0))

    assert kb.ledger.verify_chain_integrity().ok is True


@pytest.mark.asyncio
async def test_m2_adversary_major_revision_triggers_targeted_fix(tmp_path: Path) -> None:
    gw_demo, router = build_demo_gateway_and_router()
    proj_dir = tmp_path / "proj_m2_rev"
    kb = KnowledgeBase("proj_m2_rev", proj_dir)
    evolve_db = tmp_path / "meta_rev.sqlite3"
    registry = EvolveBlockRegistry(evolve_db)
    traces = MetaTraceStore(evolve_db)

    m0 = M0ColdStartPipeline(kb=kb, llm=gw_demo, search_router=router, evolve_registry=registry, trace_store=traces)
    await m0.start("影响新能源车主选择充电桩的原因有哪些？", current_year=2026)
    await m0.submit_human_feedback(HumanRevisionPatch(decision=HAGDecision.APPROVE), current_year=2026)
    m1 = M1ProblemFramingPipeline(kb=kb, llm=gw_demo, evolve_registry=registry)
    await m1.run()

    adv_calls = {"count": 0}
    demo_p = gw_demo.privileged._provider

    def revising_handler(messages: Sequence[LLMMessage], tag: str | None) -> str:
        if tag == "m2_adversary":
            adv_calls["count"] += 1
            if adv_calls["count"] == 1:
                return json.dumps(
                    {
                        "verdict": "MAJOR_REVISION_REQUIRED",
                        "findings": [
                            {
                                "candidate_alias": "Candidate_C",
                                "severity": "HIGH",
                                "category": "MISSING_MODERATOR",
                                "message": "缺少低温/SOC交互预测规则",
                                "suggestion": "补充明确交互项证伪判据",
                            }
                        ],
                        "summary": "首次审查要求补充交互项证伪判据。",
                    },
                    ensure_ascii=False,
                )
            return json.dumps({"verdict": "PASS", "findings": [], "summary": "修订后通过审查。"}, ensure_ascii=False)
        return demo_p.default_handler(messages, tag)  # type: ignore[misc]

    rev_gw = LLMGateway(
        privileged=PrivilegedLLM(MockLLMProvider(default_handler=revising_handler)),
        quarantined=QuarantinedLLM(MockLLMProvider()),
    )
    m2 = M2HypothesisPipeline(kb=kb, llm=rev_gw, evolve_registry=registry)
    pkg = await m2.run(M2RunRequest(max_revision_rounds=1))
    assert pkg.revision_rounds_used == 1
    assert pkg.critique_report.verdict == "PASS"
    assert pkg.hypothesis_set.preregistration_hash is not None


def test_web_ui_m2_endpoints(tmp_path: Path) -> None:
    app = create_app(data_dir=tmp_path)
    client = TestClient(app)

    client.post("/api/m0/start", json={"query_raw": "充电桩选择原因及占比", "project_id": "proj_ui_m2", "demo_mode": True})
    client.post("/api/projects/proj_ui_m2/m0/feedback", json={"demo_mode": True, "patch": {"decision": "APPROVE"}})

    # Before M1 runs -> M2 propose returns 409
    r_block = client.post("/api/projects/proj_ui_m2/m2/propose", json={"demo_mode": True})
    assert r_block.status_code == 409

    # Run M1 -> then M2 propose succeeds and GET /m2 returns model codes
    assert client.post("/api/projects/proj_ui_m2/m1/frame", json={"demo_mode": True}).status_code == 200
    r_m2 = client.post("/api/projects/proj_ui_m2/m2/propose", json={"demo_mode": True})
    assert r_m2.status_code == 200
    pkg = r_m2.json()["package"]
    assert pkg["hypothesis_set"]["preregistration_hash"].startswith("sha256:")

    r_get = client.get("/api/projects/proj_ui_m2/m2")
    assert r_get.status_code == 200
    body = r_get.json()
    assert len(body["hypothesis_sets"]) == 1
    assert len(body["model_codes"]) == 3
