"""End-to-end integration tests for M2 (M0->M1->M2 chain, CaMeL isolation, adversary revision, Web API)."""

from __future__ import annotations

from rsi.anchor.citation_verifier import CitationVerifier

import json
import re
from pathlib import Path
from typing import Sequence

import pytest
from fastapi.testclient import TestClient

from rsi.anchor import PermissionDeniedError
from rsi.evolve import EvolveBlockRegistry, MetaTraceStore
from rsi.kb import KnowledgeBase
from rsi.llm import LLMGateway, LLMMessage, MockLLMProvider, PrivilegedLLM, QuarantinedLLM
from rsi.llm.providers import ModelRequestError
from rsi.m0 import HumanRevisionPatch, M0ColdStartPipeline, NodeMergeInstruction
from rsi.m1 import M1ProblemFramingPipeline
from rsi.m2 import (
    DuplicateHypothesisError,
    M2HypothesisPipeline,
    M2RunRequest,
    MissingObjectiveError,
    ReviewRequiredError,
)
from rsi.types import CallerContext, HAGDecision, ModuleRole
from rsi_test_support import build_demo_gateway_and_router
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
    m0 = M0ColdStartPipeline(citation_verifier=CitationVerifier(online=False), kb=kb, llm=gw, search_router=router, evolve_registry=registry, trace_store=traces)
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
        await m2.run(M2RunRequest(objective_id=obj.objective_id, max_revision_rounds=5))

    assert kb.ledger.verify_chain_integrity().ok is True


@pytest.mark.asyncio
@pytest.mark.parametrize("resume_after_veto", [False, True])
async def test_m2_adversary_major_revision_triggers_targeted_fix(tmp_path: Path, resume_after_veto: bool) -> None:
    gw_demo, router = build_demo_gateway_and_router()
    proj_dir = tmp_path / "proj_m2_rev"
    kb = KnowledgeBase("proj_m2_rev", proj_dir)
    evolve_db = tmp_path / "meta_rev.sqlite3"
    registry = EvolveBlockRegistry(evolve_db)
    traces = MetaTraceStore(evolve_db)

    m0 = M0ColdStartPipeline(citation_verifier=CitationVerifier(online=False), kb=kb, llm=gw_demo, search_router=router, evolve_registry=registry, trace_store=traces)
    await m0.start("影响新能源车主选择充电桩的原因有哪些？", current_year=2026)
    await m0.submit_human_feedback(HumanRevisionPatch(decision=HAGDecision.APPROVE), current_year=2026)
    m1 = M1ProblemFramingPipeline(kb=kb, llm=gw_demo, evolve_registry=registry)
    objective = await m1.run()

    adv_calls = {"count": 0}
    allow_fix = not resume_after_veto
    interrupt_review = resume_after_veto
    patch_calls = []
    demo_p = gw_demo.privileged._provider

    def revising_handler(messages: Sequence[LLMMessage], tag: str | None) -> str:
        nonlocal interrupt_review
        if tag == "m2_reviser":
            context = messages[-1].content
            assert objective.problem_statement in context
            assert "T0 锁定范围" in context
            assert all(mod in context for mod in objective.suspected_latent_moderators)
            assert "补充明确交互项证伪判据" in context
            assert "已冻结的其他候选" in context
            patch_calls.append(len(patch_calls) + 1)
            if not allow_fix:
                return '{"candidate_updates":[],"probe_edits":[]}'
            item = json.loads(demo_p.default_handler(messages, tag))["competing_hypotheses"][2]
            item["falsifiable_predictions"].append({"metric":"低温与常温下的 SOC 交互系数差",
                                                    "severe_falsification_rule":"配对温度条件下交互系数差 < 0.1"})
            return json.dumps({"candidate_updates":[item], "probe_edits":[]})
        if tag == "m2_adversary":
            adv_calls["count"] += 1
            assert "forward_program:" in messages[-1].content
            if adv_calls["count"] == 1:
                return json.dumps(
                    {
                        "verdict": "MAJOR_REVISION_REQUIRED",
                        "findings": [
                            {
                                "candidate_alias": "Candidate_C",
                                "severity": "HIGH",
                                "category": "UNFALSIFIABLE",
                                "message": "核心证伪规则缺失，无法判定是否被推翻",
                                "suggestion": "补充明确交互项证伪判据",
                            }
                        ],
                        "summary": "首次审查要求补充交互项证伪判据。",
                    },
                    ensure_ascii=False,
                )
            if interrupt_review:
                interrupt_review = False
                raise ModelRequestError("审核调用超时")
            assert "复核提醒" in messages[-1].content
            return json.dumps(
                {"verdict": "PASS", "findings": [], "summary": "修订后通过审查。"},
                ensure_ascii=False,
            )
        return demo_p.default_handler(messages, tag)  # type: ignore[misc]

    rev_gw = LLMGateway(
        privileged=PrivilegedLLM(MockLLMProvider(default_handler=revising_handler)),
        quarantined=QuarantinedLLM(MockLLMProvider()),
    )
    m2 = M2HypothesisPipeline(kb=kb, llm=rev_gw, evolve_registry=registry)
    if resume_after_veto:
        with pytest.raises(ReviewRequiredError):
            await m2.run(M2RunRequest(max_revision_rounds=3))
        assert not kb.t2.list_hypothesis_sets(CallerContext(role=ModuleRole.ANCHOR))
        assert adv_calls["count"] == 1  # An unchanged draft cannot sample reviewers until one passes it.
        allow_fix = True
        with pytest.raises(ModelRequestError, match="审核调用超时"):
            await m2.run(M2RunRequest(max_revision_rounds=3))
        assert kb.ledger.list_events(stream="M2_DRAFTS")[-1].event_type == "CANDIDATE_DRAFT"
    steps = []
    pkg = await m2.run(M2RunRequest(max_revision_rounds=3), on_step=steps.append)
    assert pkg.revision_rounds_used == (0 if resume_after_veto else 1)
    assert pkg.critique_report.verdict == "PASS"
    assert pkg.hypothesis_set.preregistration_hash is not None
    assert any("独立复核" in detail for detail in steps)
    assert adv_calls["count"] == (3 if resume_after_veto else 2)


def test_web_ui_m2_endpoints(tmp_path: Path, formal_api) -> None:
    app = create_app(data_dir=tmp_path)
    client = TestClient(app)

    client.post("/api/m0/start", json={"query_raw": "充电桩选择原因及占比", "project_id": "proj_ui_m2"})
    client.post("/api/projects/proj_ui_m2/m0/feedback", json={"patch": {"decision": "APPROVE"}})

    # Before M1 runs -> M2 propose returns 409
    r_block = client.post("/api/projects/proj_ui_m2/m2/propose", json={})
    assert r_block.status_code == 409

    # Run M1 -> then M2 propose succeeds and GET /m2 returns model codes
    assert client.post("/api/projects/proj_ui_m2/m1/frame", json={}).status_code == 200
    r_m2 = client.post("/api/projects/proj_ui_m2/m2/propose", json={})
    assert r_m2.status_code == 200
    pkg = r_m2.json()["package"]
    assert pkg["hypothesis_set"]["preregistration_hash"].startswith("sha256:")

    r_get = client.get("/api/projects/proj_ui_m2/m2")
    assert r_get.status_code == 200
    body = r_get.json()
    assert len(body["hypothesis_sets"]) == 1
    assert len(body["model_codes"]) == 3
