"""Regression tests for V2.0 architectural alignment fixes & interactive KB API endpoints."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from rsi.anchor.math_engine import compute_ri_ranking_stability, decide_five_state_verdict
from rsi.evolve import EvolveBlockRegistry, MetaTraceStore
from rsi.kb import KnowledgeBase
from rsi.kb.models import ACEOperation, ACEOperationType, ParameterCluster, VariableNode
from rsi.m4.adapters import _try_parse_real_choice_csv
from rsi.m6 import M6EpochRequest, M6MetaEvolutionPipeline
from rsi.orchestrator import InnerLoopConfig, InnerLoopOrchestrator
from rsi.types import CallerContext, ModuleRole, VariableRole, VerdictCode
from rsi_test_support import build_demo_gateway_and_router
from rsi.ui.server import create_app


def test_top3_ranking_stability_and_max_iterations_verdict_gate() -> None:
    rng = np.random.default_rng(7)
    # Clearly separated top-3 betas -> rank stability should be >= 0.90
    clear_samples = rng.normal(loc=[-2.0, 1.2, 0.5, 0.1], scale=0.05, size=(400, 4))
    ranges = np.ones(4)
    res_clear = compute_ri_ranking_stability(clear_samples, ranges, top_k=3, rope_margin=0.03)
    assert res_clear["rank_stability_passed"] is True
    assert float(res_clear["rank_stability_prob"]) >= 0.90

    # Noisy overlapping betas -> rank stability fails (< 0.90) and blocks CONVERGED_SUPPORT
    noisy_samples = rng.normal(loc=[-1.0, 0.85, 0.70, 0.1], scale=0.45, size=(400, 4))
    res_noisy = compute_ri_ranking_stability(noisy_samples, ranges, top_k=3, rope_margin=0.03)
    assert res_noisy["rank_stability_passed"] is False

    verdict_blocked = decide_five_state_verdict(
        paradigm="PROPORTION_ESTIMATION",
        posterior_probs={"H0": 0.01, "H1": 0.99},
        bf_best_vs_second=20.0,
        bf_best_vs_null=50.0,
        ppc_pvals_mechanistic={"H1": 0.5},
        has_structured_residual=False,
        bf_conflict_rmap=1.0,
        budget_remaining=50.0,
        min_next_cost=10.0,
        audit_passed=True,
        max_ri_hdi_width=0.05,
        target_ri_width=0.06,
        rank_stability_ok=False,
    )
    assert verdict_blocked == VerdictCode.INCONCLUSIVE_CONTINUE

    # Hitting iterations_remaining == 0 triggers BUDGET_EXHAUSTED_PARTIAL even if budget remains
    verdict_iter_cap = decide_five_state_verdict(
        paradigm="PROPORTION_ESTIMATION",
        posterior_probs={"H0": 0.2, "H1": 0.8},
        bf_best_vs_second=4.0,
        bf_best_vs_null=4.0,
        ppc_pvals_mechanistic={"H1": 0.5},
        has_structured_residual=False,
        bf_conflict_rmap=1.0,
        budget_remaining=50.0,
        min_next_cost=10.0,
        audit_passed=True,
        max_ri_hdi_width=0.20,
        target_ri_width=0.06,
        iterations_remaining=0,
    )
    assert verdict_iter_cap == VerdictCode.BUDGET_EXHAUSTED_PARTIAL


def test_t1_remove_node_synchronizes_parameter_cluster(tmp_path: Path) -> None:
    kb = KnowledgeBase("proj_sync", tmp_path / "proj_sync")
    m0_ctx = CallerContext(role=ModuleRole.M0)
    for nid, name, role in [
        ("choice", "选择", VariableRole.OUTCOME),
        ("f1", "费用", VariableRole.OBSERVABLE),
        ("f2", "功率", VariableRole.OBSERVABLE),
        ("f3", "排队", VariableRole.OBSERVABLE),
    ]:
        kb.t1.apply_operation(
            m0_ctx,
            ACEOperation(
                op_type=ACEOperationType.ADD_NODE,
                payload=VariableNode(node_id=nid, name=name, role=role).model_dump(mode="json"),
            ),
        )
    kb.t1.apply_operation(
        m0_ctx,
        ACEOperation(
            op_type=ACEOperationType.UPSERT_PARAMETER_CLUSTER,
            payload=ParameterCluster(
                cluster_id="cl_1",
                name="比例簇",
                target_node_id="choice",
                factor_node_ids=["f1", "f2", "f3"],
                operationalization="RI_k",
                alpha_lit=[1.5, 1.5, 1.0],
                emp_counts=[0.0, 0.0, 0.0],
            ).model_dump(mode="json"),
        ),
    )

    # Remove f3 -> ParameterCluster must drop f3 and recompute proportions summing to 1.0
    kb.t1.apply_operation(
        m0_ctx,
        ACEOperation(op_type=ACEOperationType.REMOVE_NODE, payload={"node_id": "f3"}),
    )
    state = kb.t1.replay(m0_ctx)
    cl = state.active_clusters()[0]
    assert cl.factor_node_ids == ["f1", "f2"]
    assert len(cl.posterior_proportions) == 2
    assert abs(sum(cl.posterior_proportions) - 1.0) < 1e-5


def test_m4_parses_real_long_format_dce_csv(tmp_path: Path) -> None:
    rng = np.random.default_rng(123)
    csv_path = tmp_path / "real_dce.csv"
    rows = []
    for task_id in range(60):
        feats = rng.normal(0.0, 1.0, size=(3, 3))
        utils = feats @ np.array([-1.5, 1.2, 0.8])
        chosen = int(np.argmax(utils))
        for alt in range(3):
            rows.append(
                {
                    "task_id": str(task_id),
                    "alt_id": str(alt),
                    "total_cost": f"{feats[alt, 0]:.4f}",
                    "fast_power": f"{feats[alt, 1]:.4f}",
                    "availability": f"{feats[alt, 2]:.4f}",
                    "soc_urgent": "1" if task_id % 2 == 0 else "0",
                    "chosen": "1" if alt == chosen else "0",
                }
            )
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    with csv_path.open("r", encoding="utf-8", newline="") as f:
        parsed_rows = list(csv.DictReader(f))
    parsed = _try_parse_real_choice_csv(parsed_rows, ["综合费用", "快充功率", "桩位空闲率"])
    assert parsed is not None
    X, y, soc, cols = parsed
    assert X.shape == (60, 3, 3)
    assert y.shape == (60,)
    assert soc is not None and soc.shape == (60,)
    assert cols == ["total_cost", "fast_power", "availability"]


@pytest.mark.asyncio
async def test_m5_emits_diagnostic_traces_consumed_by_m6_and_kb_ask_api(tmp_path: Path, formal_api, choice_csv, monkeypatch) -> None:
    app = create_app(data_dir=tmp_path)
    client = TestClient(app)

    # 1. Start M0 + Approve
    r_s = client.post(
        "/api/m0/start",
        json={"query_raw": "影响新能源车主选择充电桩的原因及占比", "project_id": "proj_arch_fix"},
    )
    assert r_s.status_code == 200
    assert client.post("/api/projects/proj_arch_fix/vault/upload", files={"file": ("choices.csv", choice_csv, "text/csv")}).status_code == 200
    r_a = client.post(
        "/api/projects/proj_arch_fix/m0/feedback",
        json={"patch": {"decision": "APPROVE"}},
    )
    assert r_a.status_code == 200

    # 2. Run M1-M5 inner loop -> emits M5 diagnostic trace
    r_loop = client.post(
        "/api/projects/proj_arch_fix/inner-loop/run",
        json={"initial_budget": 60.0, "max_iterations": 10, "target_ri_width": 0.12},
    )
    assert r_loop.status_code == 200

    # 3. Verify M6 status exposes M5 diagnostic traces & consumes them in run_epoch
    r_m6 = client.get("/api/m6/status")
    assert r_m6.status_code == 200
    assert len(r_m6.json()["m5_diagnostic_traces"]) >= 1
    assert len(r_m6.json()["evolve_blocks"]) >= 8

    r_ep = client.post("/api/m6/epoch", json={"target_block_id": "m0.scoper.system"})
    assert r_ep.status_code == 200
    assert r_ep.json()["result"]["m5_traces_consumed"] >= 1

    # 4. Verify interactive KB Copilot (/kb/ask), T3 tagging, and T2 anomalies field
    r_kb = client.get("/api/projects/proj_arch_fix/kb")
    assert r_kb.status_code == 200
    kb_body = r_kb.json()
    assert "anomalies" in kb_body["t2"]
    assert kb_body["latest_audit"] is not None

    async def check_grounding(system_prompt, user_prompt, call_tag):
        assert call_tag == "kb_ask" and "verdict=" in user_prompt
        return "已引用本项目最新审计记录。"

    monkeypatch.setattr(formal_api.privileged, "complete_text", check_grounding)
    r_ask = client.post(
        "/api/projects/proj_arch_fix/kb/ask",
        json={"question": "目前影响充电桩选择的核心因素占比是多少？"},
    )
    assert r_ask.status_code == 200
    ask_body = r_ask.json()
    assert ask_body["ok"] is True
    assert ask_body["mode"] == "pllm_kb_grounded" and "审计记录" in ask_body["answer_markdown"]
    assert len(ask_body["cited_t3"]) >= 1

    first_sid = kb_body["t3"]["sources"][0]["source_id"]
    r_tag = client.post(
        f"/api/projects/proj_arch_fix/t3/{first_sid}/tag",
        json={"tag": "BANNED_BY_HUMAN"},
    )
    assert r_tag.status_code == 200
    assert "BANNED_BY_HUMAN" in r_tag.json()["source"]["tags"]
