"""Integration tests for M3 (BOED), M4 (Isolated Host Telemetry), M5 (Blind Audit & Verdict), and InnerLoopOrchestrator."""

from __future__ import annotations

from rsi.anchor.citation_verifier import CitationVerifier

import csv
import json
from pathlib import Path
from typing import Sequence
from unittest.mock import AsyncMock
from pydantic import BaseModel
import hashlib
import subprocess
import sys

import pytest
import numpy as np
from fastapi.testclient import TestClient

from rsi.evolve import EvolveBlockRegistry, MetaTraceStore
from rsi.kb import KnowledgeBase
from rsi.llm import LLMGateway, LLMMessage, MockLLMProvider, PrivilegedLLM, QuarantinedLLM
from rsi.m0 import HumanRevisionPatch, M0ColdStartPipeline, NodeMergeInstruction
from rsi.m1 import M1ProblemFramingPipeline
from rsi.m2 import M2HypothesisPipeline
from rsi.m3 import M3DesignSelectionPipeline, M3RunRequest, NoFeasibleDesignError
from rsi.m4 import M4IsolatedExecutionPipeline, M4RunRequest
from rsi.m4.adapters import _evaluate_choice_experiment
from rsi.m5 import M5AuditRefinementPipeline, M5RunRequest, NextRouteAction, UnsignedTelemetryError
from rsi.orchestrator import InnerLoopConfig, InnerLoopOrchestrator
from rsi.types import CallerContext, HAGDecision, ModuleRole, VerdictCode
from rsi_test_support import build_demo_gateway_and_router
from rsi.ui.server import create_app


@pytest.fixture
def no_public_data(monkeypatch):
    class Receipt(BaseModel):
        status: str = "NO_MATCH"
        dataset_id: str | None = None
        message: str = "Test catalogue has no additional independent observations."

    lookup = AsyncMock(return_value=Receipt())
    monkeypatch.setattr("rsi.m0.public_data.PublicDataAcquirer.acquire", lookup)
    return lookup


def test_attribution_preserves_units_and_requires_within_set_contrast():
    rng = np.random.default_rng(39)
    X = rng.normal(size=(50, 3, 2))
    y = np.argmax(X[:, :, 0] - X[:, :, 1], axis=1)
    args = (y, ["a", "b"], np.arange(40), np.arange(40, 50), 12)
    original = _evaluate_choice_experiment(X, *args)
    rescaled = _evaluate_choice_experiment(X * [100., 1.], *args)
    assert np.allclose(original["metrics"]["beta_posterior_mean"],
                       np.asarray(rescaled["metrics"]["beta_posterior_mean"]) * [100., 1.])
    assert np.allclose(original["metrics"]["beta_posterior_cov"],
                       np.asarray(rescaled["metrics"]["beta_posterior_cov"]) * np.outer([100., 1.], [100., 1.]))
    assert original["ri_estimates"] == rescaled["ri_estimates"]
    X[:, :, 0] = np.arange(50)[:, None]
    with pytest.raises(ValueError, match="组内变化"):
        _evaluate_choice_experiment(X, *args)


async def _bootstrap_through_m2(tmp_path: Path, name: str, *, mount_data=True, channel="OFFLINE_DATA_QUERY",
                                configure_gateway=None):
    gw, router = build_demo_gateway_and_router()
    if configure_gateway is not None:
        configure_gateway(gw)
    proj_dir = tmp_path / name
    kb = KnowledgeBase(name, proj_dir)
    evolve_db = tmp_path / f"{name}_meta.sqlite3"
    registry = EvolveBlockRegistry(evolve_db)
    traces = MetaTraceStore(evolve_db)
    if mount_data:
        kb.vault.mount_file(CallerContext(role=ModuleRole.M0),
                            Path(__file__).parents[1] / "fixtures" / "observed_choices.csv",
                            description="Deterministic generated choices for tests only")

    m0 = M0ColdStartPipeline(citation_verifier=CitationVerifier(online=False), kb=kb, llm=gw, search_router=router, evolve_registry=registry, trace_store=traces)
    await m0.start("我想研究影响新能源车主选择充电桩的原因有哪些，占比是多少。", current_year=2026)
    await m0.submit_human_feedback(
        HumanRevisionPatch(
            decision=HAGDecision.APPROVE,
            selected_slots={
                "population_scope": "中国一二线城市私家车主 - 公共快充桩",
                "proportion_operationalization": "离散选择模型 (MNL / Mixed Logit) 效用相对重要性 RI_k",
                "empirical_channel": channel,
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
    assert tel.n_train + tel.n_holdout == 70
    assert tel.metrics["data_source"] == "real_uploaded_csv"
    assert tel.dataset_sha256
    assert len(tel.ri_estimates) == 4
    assert abs(sum(r.mean_ri for r in tel.ri_estimates) - 1.0) < 0.02

    # 3. M5 verifies signature, runs independent single-claim blind audit, updates T1 via ACE atomics
    m5 = M5AuditRefinementPipeline(kb=kb, llm=gw)
    t1_before = kb.t1.replay(CallerContext(role=ModuleRole.M5))
    u_before = sum(e.opinion_u for e in t1_before.active_edges()) / len(t1_before.active_edges())

    audit = await m5.run(M5RunRequest(telemetry_id=tel.telemetry_id, budget_remaining=65.0, target_ri_width=0.12))
    assert audit.blind_audit.all_passed is True
    assert audit.blind_audit.total_claims == 2
    assert set(audit.posterior_probs) == set(tel.per_hypothesis_log_likelihoods)
    assert audit.next_route == NextRouteAction.CONTINUE_TO_M3
    assert audit.ace_ops_applied_count == 1  # V3.0: ParameterCluster empirical proportion writeback

    # Predictive accuracy does not constitute an observation about every causal edge.
    t1_after = kb.t1.replay(CallerContext(role=ModuleRole.M5))
    u_after = sum(e.opinion_u for e in t1_after.active_edges()) / len(t1_after.active_edges())
    assert u_after == u_before

    repeated = m4.run(M4RunRequest(protocol_id=proto.protocol_id, seeds=[901]))
    blocked = await m5.run(M5RunRequest(telemetry_id=repeated.telemetry_id))
    assert repeated.dataset_sha256 == tel.dataset_sha256
    assert blocked.next_route == NextRouteAction.REQUEST_NEW_OBSERVATIONS
    assert blocked.remaining_uncertainty_summary["evidence_reused"]
    assert not blocked.posterior_probs and not blocked.ace_ops_applied_count
    assert (await m5.run(M5RunRequest(telemetry_id=repeated.telemetry_id))).audit_hash == blocked.audit_hash

    # 4. Tampering with stored telemetry triggers UnsignedTelemetryError (0% unsigned logs!)
    tampered = tel.model_copy(update={"max_ri_hdi_width": 0.001})
    m4.telemetry_store.save(tampered)
    with pytest.raises(UnsignedTelemetryError):
        await m5.run(M5RunRequest(telemetry_id=tel.telemetry_id))

    m4.telemetry_store.save(tel)
    m5.audit_store.save(audit.model_copy(update={"explanation_markdown": "changed after blind review"}))
    with pytest.raises(UnsignedTelemetryError):
        await m5.run(M5RunRequest(telemetry_id=tel.telemetry_id))
    assert kb.ledger.verify_chain_integrity().ok is True


@pytest.mark.asyncio
async def test_resumed_run_uses_verified_history_and_pools_only_independent_records(tmp_path):
    kb, gw, registry = await _bootstrap_through_m2(tmp_path, "resumed")
    loop = InnerLoopOrchestrator(kb, gw, registry)
    hset = kb.t2.list_hypothesis_sets(CallerContext(role=ModuleRole.M3))[-1]
    first_protocol = await loop.m3.run()
    first_tel = loop.m4.run(M4RunRequest(protocol_id=first_protocol.protocol_id))
    # Interrupt after the signed M4 output and before M5. Resume must recover that result without charging again.
    source = Path(__file__).parents[1] / "fixtures" / "observed_choices.csv"
    with source.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    rng = np.random.default_rng(52)
    for row in rows:
        row["task_id"] = f"cohort_B_{row['task_id']}"
        row["cost"] = str(float(row["cost"]) + rng.normal(0, 0.25))
    second_file = tmp_path / "independent.csv"
    with second_file.open("w", newline="") as handle:
        out = csv.DictWriter(handle, fieldnames=list(rows[0]))
        out.writeheader()
        out.writerows(rows)
    second = kb.vault.mount_file(CallerContext(role=ModuleRole.M0), second_file)
    provider = gw.privileged._provider
    generate = provider.default_handler
    def propose(messages, tag):
        assert first_tel.telemetry_id in messages[-1].content
        candidate = json.loads(generate(messages, tag))["candidates"][0]
        candidate["execution_spec"]["dataset_id"] = second.dataset_id
        return json.dumps({"candidates": [candidate]})
    provider.handlers["m3_proposer"] = propose
    result = await loop.run(InnerLoopConfig(resume_hypothesis_set_id=hset.hypothesis_set_id, initial_budget=20,
                                            min_next_cost=10))
    assert result.total_iterations == 1 and result.budget_remaining == 5
    assert len(loop.m4.telemetry_store.list_telemetry()) == len(loop.m5.audit_store.list_audits()) == 2
    audit = result.latest_audit
    assert audit.remaining_uncertainty_summary["scored_telemetry_ids"] == [first_tel.telemetry_id, result.latest_telemetry.telemetry_id]
    assert audit.remaining_uncertainty_summary["scores_pooled_over_disjoint_holdouts"]
    priors = {h.hid: h.prior_weight for h in hset.competing_hypotheses}
    combined = {hid: np.log(prior) + first_tel.per_hypothesis_log_likelihoods[hid] +
                result.latest_telemetry.per_hypothesis_log_likelihoods[hid] for hid, prior in priors.items()}
    unnormalized = {hid: np.exp(score - max(combined.values())) for hid, score in combined.items()}
    assert audit.posterior_probs == pytest.approx({hid: v / sum(unnormalized.values()) for hid, v in unnormalized.items()})


@pytest.mark.asyncio
async def test_blocked_m1_resumes_on_public_data_before_new_experiment(tmp_path, monkeypatch):
    from rsi.m0.public_data import AcquisitionResult
    from rsi.m1 import M1EntryReason, M1RunRequest

    kb, gw, registry = await _bootstrap_through_m2(tmp_path, "waiting")
    loop = InnerLoopOrchestrator(kb, gw, registry)
    blocked = await loop.m1.run(M1RunRequest(entry_reason=M1EntryReason.CHANNEL_FALLBACK,
                                             infeasible_channels=["OFFLINE_DATA_QUERY"]))
    assert blocked.human_data_request
    mounted = kb.vault.list_entries(CallerContext(role=ModuleRole.M0))[0]
    search = AsyncMock(return_value=AcquisitionResult(status="ACQUIRED", dataset_id=mounted.dataset_id,
                                                       message="Fixture catalogue includes a matching dataset."))
    monkeypatch.setattr("rsi.m0.public_data.PublicDataAcquirer.acquire", search)
    # Exercise the blocked objective -> acquired data -> newly framed objective handoff independently of M2 dedup.
    entered = []
    async def observe_handoff(req):
        entered.append(req)
        raise LookupError("observed M2 handoff")
    monkeypatch.setattr(loop.m2, "run", observe_handoff)
    with pytest.raises(LookupError, match="observed M2 handoff"):
        await loop.run(InnerLoopConfig(resume_objective_id=blocked.objective_id))
    search.assert_awaited_once()
    assert entered[0].objective_id != blocked.objective_id
    assert not loop.m1.tracker.get_latest_objective().human_data_request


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
    audit = await m5.run(M5RunRequest(telemetry_id=tel.telemetry_id, budget_remaining=5.0, min_next_cost=10.0))
    assert audit.blind_audit.rewrite_rounds_used == 5
    assert audit.blind_audit.all_passed is False
    assert "未采纳" in audit.explanation_markdown
    assert audit.ace_ops_applied_count == 0  # Zero KB mutations allowed!
    assert audit.verdict == VerdictCode.BUDGET_EXHAUSTED_PARTIAL  # Never reports 1_CONVERGED_SUPPORT


@pytest.mark.asyncio
async def test_inner_loop_orchestrator_reports_budget_after_signed_result(tmp_path: Path) -> None:
    gw, router = build_demo_gateway_and_router()
    proj_dir = tmp_path / "proj_loop"
    kb = KnowledgeBase("proj_loop", proj_dir)
    evolve_db = tmp_path / "meta_loop.sqlite3"
    registry = EvolveBlockRegistry(evolve_db)
    traces = MetaTraceStore(evolve_db)
    kb.vault.mount_file(CallerContext(role=ModuleRole.M0),
                        Path(__file__).parents[1] / "fixtures" / "observed_choices.csv")

    m0 = M0ColdStartPipeline(citation_verifier=CitationVerifier(online=False), kb=kb, llm=gw, search_router=router, evolve_registry=registry, trace_store=traces)
    await m0.start("影响新能源车主选择充电桩的原因有哪些，占比是多少？", current_year=2026)
    await m0.submit_human_feedback(HumanRevisionPatch(decision=HAGDecision.APPROVE), current_year=2026)

    orch = InnerLoopOrchestrator(kb=kb, llm=gw, evolve_registry=registry)
    # Run normal closed-loop convergence (M1 -> M2 -> M3 -> M4 -> M5)
    progress = []
    summary = await orch.run(InnerLoopConfig(initial_budget=20.0, min_next_cost=10, target_ri_width=0.12),
                             on_progress=lambda stage, iteration, artifact: progress.append((stage, artifact is not None)))
    assert progress == [(s, finished) for s in ["M1","M2","M3","M4","M5"] for finished in (False, True)]
    assert summary.total_iterations == 1
    assert summary.final_route == NextRouteAction.DELIVER_BUDGET_EXHAUSTED
    assert summary.latest_telemetry.dataset_sha256
    assert summary.budget_remaining == 20.0 - summary.latest_telemetry.cost_spent
    assert kb.ledger.verify_chain_integrity().ok is True


@pytest.mark.asyncio
async def test_missing_data_stops_before_proposal_without_simulated_observations(tmp_path):
    kb, gw, registry = await _bootstrap_through_m2(tmp_path, "empty_dataset", mount_data=False)
    m3 = M3DesignSelectionPipeline(kb, gw, registry)
    with pytest.raises(NoFeasibleDesignError):
        await m3.run()
    assert not m3.protocol_store.list_protocols()


@pytest.mark.asyncio
async def test_simulation_runs_registered_programs_without_empirical_update(tmp_path):
    kb, gw, registry = await _bootstrap_through_m2(tmp_path, "simulation", mount_data=False,
                                                   channel="CODE_SIM_SANDBOX")
    provider = gw.privileged._provider
    gateway_proposal = provider.default_handler

    def simulation_proposal(messages, tag):
        candidate = json.loads(gateway_proposal(messages, tag))["candidates"][0]
        candidate.update(channel="CODE_SIM_SANDBOX", title="条件预测对比", sample_size=128,
                         execution_spec={"experiment_mode":"registered_predictive_comparison"})
        return json.dumps({"candidates": [candidate]})

    provider.handlers["m3_proposer"] = simulation_proposal
    sim = InnerLoopOrchestrator(kb, gw, registry)
    hset = kb.t2.list_hypothesis_sets(CallerContext(role=ModuleRole.M3))[-1]
    summary = await sim.run(InnerLoopConfig(resume_hypothesis_set_id=hset.hypothesis_set_id))
    telemetry, audit = summary.latest_telemetry, summary.latest_audit
    assert summary.final_route == NextRouteAction.DELIVER_DESIGN_EXHAUSTED
    assert summary.total_iterations == 1
    assert summary.design_attempts == 7
    assert not telemetry.n_train and not telemetry.n_holdout
    assert not telemetry.per_hypothesis_log_likelihoods and not audit.posterior_probs
    assert audit.bf_best_vs_second is None and audit.bf_best_vs_null is None
    assert not audit.ace_ops_applied_count and not telemetry.empirical_edge_updates
    assert telemetry.metrics["max_pairwise_js_bits"] > 0
    assert set(telemetry.metrics["per_hypothesis_predictions"]) == {h.hid for h in hset.competing_hypotheses}
    for values in telemetry.metrics["predictions_by_seed"].values():
        assert len(values) == len(telemetry.seeds_used) == 3
        assert all(sum(p) == pytest.approx(1) for p in values)


@pytest.mark.asyncio
async def test_ten_distinct_computational_experiments_feed_results_back_to_design(tmp_path):
    kb, gw, registry = await _bootstrap_through_m2(tmp_path, "ten_conditions", mount_data=False,
                                                   channel="CODE_SIM_SANDBOX")
    hset = kb.t2.list_hypothesis_sets(CallerContext(role=ModuleRole.M3))[-1]
    provider = gw.privileged._provider
    generator = provider.default_handler
    next_conditions = []
    measurements = []

    def propose(messages, tag):
        if measurements:
            assert "measurements" in messages[-1].content
            assert "observed_posterior" in messages[-1].content
        k = (len(next_conditions) + 1) / 32
        next_conditions.append(k)
        experiment = {
            "scientific_question": "How does diffusion strength change the damping of a periodic disturbance?",
            "assumptions": ["Periodic lattice; diffusion-only dynamics."],
            "hypothesis_links": {hset.competing_hypotheses[0].hid: "Fixed no-diffusion baseline."},
            "conditions": [{"name": "baseline", "parameters": {"k": 0}}, {"name": "treatment", "parameters": {"k": k}}],
            "baseline_condition": "baseline", "cells": 32, "steps": 12,
            "initial_state": {"u": "cos(2*pi*cell/cells)"}, "update_state": {"u": "u+k*(left_u-2*u+right_u)"},
            "metric": {"name": "mean squared amplitude", "units": "a.u.2",
                       "expression": "u**2", "aggregation": "last_mean"},
        }
        design = json.loads(generator(messages, tag))["candidates"][0]
        design.update(channel="CODE_SIM_SANDBOX", execution_spec={"computational_experiment": experiment}, cost=0.5)
        return json.dumps({"candidates": [design]})

    def record(stage, iteration, artifact):
        if stage == "M4" and artifact:
            measurements.append(artifact.metrics["measurements"][1]["mean"])

    provider.handlers["m3_proposer"] = propose
    summary = await InnerLoopOrchestrator(kb, gw, registry).run(
        InnerLoopConfig(initial_budget=8, resume_hypothesis_set_id=hset.hypothesis_set_id), on_progress=record)
    assert summary.final_route == NextRouteAction.DELIVER_ITERATION_LIMIT
    assert summary.total_iterations == summary.design_attempts == len(set(next_conditions)) == 10
    assert summary.budget_remaining == 3
    assert summary.data_acquisitions == []
    assert np.all(np.diff(measurements) < 0)
    assert summary.latest_audit.posterior_probs == {}
    assert kb.ledger.verify_chain_integrity().ok


@pytest.mark.asyncio
async def test_signed_numerical_experiment_writes_replayable_files_and_rejects_duplicates(tmp_path):
    kb, gw, registry = await _bootstrap_through_m2(tmp_path, "numerical", mount_data=False,
                                                   channel="CODE_SIM_SANDBOX")
    m3 = M3DesignSelectionPipeline(kb, gw, registry)
    m4 = M4IsolatedExecutionPipeline(kb)
    hset = kb.t2.list_hypothesis_sets(CallerContext(role=ModuleRole.M3))[-1]
    provider = gw.privileged._provider
    generator = provider.default_handler
    spec = {
        "scientific_question": "空间扩散对周期边界初始扰动的衰减率有何影响？",
        "assumptions": ["周期网格，线性局部扩散；数值对照，不构成现场选择证据。"],
        "hypothesis_links": {hset.competing_hypotheses[0].hid: "数值方法对照；此扩散模型不检验旅客选择。"},
        "conditions": [{"name":"静止基线", "parameters":{"k":0}}, {"name":"扩散", "parameters":{"k":0.2}}],
        "baseline_condition":"静止基线", "cells":32, "steps":12,
        "initial_state":{"u":"cos(2*pi*cell/cells)"},
        "update_state":{"u":"u+k*(left_u-2*u+right_u)"},
        "metric":{"name":"末步平均平方振幅","units":"a.u.²","expression":"u**2","aggregation":"last_mean"},
    }
    def propose(messages, tag):
        d = json.loads(generator(messages,tag))["candidates"][0]
        d.update(channel="CODE_SIM_SANDBOX", title="显式有限差分数值对照",
                 execution_spec={"computational_experiment":spec})
        return json.dumps({"candidates":[d]})
    provider.handlers["m3_proposer"] = propose
    protocol = await m3.run()
    tel = m4.run(M4RunRequest(protocol_id=protocol.protocol_id, seeds=[13, 19]))
    assert tel.status == "EXECUTED", tel.infeasible_reason
    assert not tel.per_hypothesis_log_likelihoods and not tel.empirical_edge_updates
    assert tel.metrics["data_source"] == "computational_experiment"
    baseline, treatment = tel.metrics["measurements"]
    expected = 0.5 * (1-4*0.2*np.sin(np.pi/32)**2)**24
    assert baseline["mean"] == pytest.approx(0.5)
    assert treatment["mean"] == pytest.approx(expected)
    destination = kb.project_dir / tel.metrics["experiment_directory"]
    for file, digest in tel.metrics["artifact_files"].items():
        assert "sha256:" + hashlib.sha256((destination/file).read_bytes()).hexdigest() == digest
    saved = (destination/"results.json").read_bytes()
    subprocess.run([sys.executable, "-I", "-S", "experiment.py"], cwd=destination, check=True)
    assert (destination/"results.json").read_bytes() == saved
    with pytest.raises(NoFeasibleDesignError) as repeated:
        await m3.run()
    assert repeated.value.reason_kind == "duplicate"


@pytest.mark.asyncio
async def test_m3_revises_and_replays_multi_file_python_from_signed_failure(tmp_path):
    kb, gw, registry = await _bootstrap_through_m2(tmp_path, "source_revision", mount_data=False,
                                                   channel="CODE_SIM_SANDBOX")
    m3, m4 = M3DesignSelectionPipeline(kb,gw,registry), M4IsolatedExecutionPipeline(kb)
    hset = kb.t2.list_hypothesis_sets(CallerContext(role=ModuleRole.M3))[-1]
    provider = gw.privileged._provider
    default = provider.default_handler
    called = []
    def proposal(messages,tag):
        prompt = messages[-1].content
        repair = "At growth.py:2" in prompt
        called.append(repair)
        helper = ("def add_step(previous, rate):\n    return previous * (1 + rate)\n" if repair
                  else "def add_step(previous, rate):\n    return previous / 0\n")
        source = ("import growth\n\ndef run(parameters, data, seed):\n    value = 1.0\n"
                  "    for i in range(2):\n        value = growth.add_step(value, parameters['rate'])\n    return value\n")
        python = {"scientific_question":"比较增量递推后两周期的结果。","assumptions":["确定性递推"],
                  "hypothesis_links":{hset.competing_hypotheses[0].hid:"仿真对照，无现场验证。"},
                  "conditions":[{"name":"维持","parameters":{"rate":0}},{"name":"增长","parameters":{"rate":0.5}}],
                  "baseline_condition":"维持","metric_name":"末态倍数","metric_units":"倍",
                  "metric_definition":"第二周期末相对于初始值的倍数。","files":{"experiment.py":source,"growth.py":helper}}
        candidate = json.loads(default(messages,tag))["candidates"][0]
        candidate.update(channel="CODE_SIM_SANDBOX",execution_spec={"python_experiment":python})
        return json.dumps({"candidates":[candidate]})
    provider.handlers["m3_proposer"] = proposal
    first = await m3.run()
    failure = m4.run(M4RunRequest(protocol_id=first.protocol_id))
    assert failure.status == "PROTOCOL_INFEASIBLE" and "At growth.py:2" in failure.infeasible_reason
    second = await m3.run()
    result = m4.run(M4RunRequest(protocol_id=second.protocol_id))
    assert result.status == "EXECUTED" and called == [False,True]
    assert [r["mean"] for r in result.metrics["measurements"]] == [1,2.25]
    assert (kb.project_dir/result.metrics["experiment_directory"]/"growth.py").is_file()
    assert kb.ledger.verify_chain_integrity().ok


@pytest.mark.asyncio
async def test_conditional_binary_preregistration_through_design_and_simulation(tmp_path):
    from rsi.m4.adapters import OfflineDataQueryAdapter
    from rsi.m2.deduplicator import jensen_shannon_divergence_bits
    from rsi.anchor.probe_response import joint_probe_distribution
    from rsi.m3.boed_engine import compute_discrete_model_eig_bits

    def configure(gw):
        provider = gw.privileged._provider
        default = provider.default_handler
        def binary_hypotheses(messages,tag):
            result = json.loads(default(messages,tag))
            result["probe"] = {"columns":["incentive"],"rows":[[0.1],[0.8]],"row_labels":["低激励","高激励"],
                               "response_mode":"conditional_binary","binary_outcome_labels":["不合作","合作"]}
            expressions = ["0.5", "0.9", "0.25 if r[0] < 0.5 else 0.95"]
            for h,exp in zip(result["competing_hypotheses"],expressions):
                h["model_program_code"] = ("def sample_prior_predictive(probe_design,n_samples=200,seed=42):\n"
                                           f"    return [{exp} for r in probe_design]\n")
            return json.dumps(result)
        provider.handlers["m2_generator"]=binary_hypotheses
        provider.handlers["m2_reviser"]=binary_hypotheses
        def design(messages,tag):
            d = json.loads(default(messages,tag))["candidates"][0]
            d.update(channel="CODE_SIM_SANDBOX",design_matrix=[[0.1],[0.8]],
                     execution_spec={"experiment_mode":"registered_predictive_comparison","row_labels":["低激励","高激励"]})
            return json.dumps({"candidates":[d]})
        provider.handlers["m3_proposer"] = design

    kb,gw,registry = await _bootstrap_through_m2(tmp_path, "binary", mount_data=False,
                                                channel="CODE_SIM_SANDBOX",configure_gateway=configure)
    hset = kb.t2.list_hypothesis_sets(CallerContext(role=ModuleRole.M3))[-1]
    by = {h.hid:h.probe_predictive_dist for h in hset.competing_hypotheses}
    h0,h1,h2 = by
    assert by[h1] == [0.9,0.9] and by[h2] == [0.25,0.95]
    joint = {key:joint_probe_distribution(p,"conditional_binary") for key,p in by.items()}
    js = jensen_shannon_divergence_bits(joint[h0],joint[h1])
    assert js > 0.1 and hset.dedup_summary["pairwise_js_matrix"][h0][h1] == pytest.approx(js,abs=0.0001)
    protocol = await M3DesignSelectionPipeline(kb,gw,registry).run()
    expected = compute_discrete_model_eig_bits({h.hid:h.prior_weight for h in hset.competing_hypotheses},joint)
    assert protocol.selected_score.eig_model_bits == pytest.approx(expected,abs=1e-6)
    assert protocol.selected_score.per_hypothesis_probs == by
    telemetry = M4IsolatedExecutionPipeline(kb).run(M4RunRequest(protocol_id=protocol.protocol_id))
    assert telemetry.metrics["response_mode"] == "conditional_binary"
    assert telemetry.metrics["binary_outcome_labels"] == ["不合作","合作"]
    assert np.allclose(telemetry.metrics["per_hypothesis_predictions"][h2],[0.25,0.95])
    assert not telemetry.per_hypothesis_log_likelihoods
    refused = OfflineDataQueryAdapter().execute(CallerContext(role=ModuleRole.M4),protocol,{},kb.vault,M4RunRequest())
    assert refused["status"] == "PROTOCOL_INFEASIBLE" and "二元" in refused["infeasible_reason"]
    assert kb.ledger.verify_chain_integrity().ok


def test_web_ui_inner_loop_api(tmp_path: Path, formal_api, choice_csv, no_public_data) -> None:
    app = create_app(data_dir=tmp_path)
    client = TestClient(app)

    bootstrap = client.post("/api/m0/start", json={"query_raw": "充电桩选择原因及占比", "project_id": "proj_ui_loop"})
    assert bootstrap.status_code == 200, bootstrap.text
    assert client.post("/api/projects/proj_ui_loop/vault/upload", files={"file": ("choices.csv", choice_csv, "text/csv")}).status_code == 200
    feedback = client.post("/api/projects/proj_ui_loop/m0/feedback", json={"patch": {"decision": "APPROVE"}})
    assert feedback.status_code == 200, feedback.text

    r_run = client.post(
        "/api/projects/proj_ui_loop/inner-loop/run",
        json={"initial_budget": 60.0, "max_iterations": 10, "target_ri_width": 0.12},
    )
    assert r_run.status_code == 200, r_run.text
    summary = r_run.json()["summary"]
    detail = client.get("/api/runs", params={"project_id": "proj_ui_loop"}).json()["runs"][0]
    run = client.get("/api/runs/" + detail["run_id"]).json()["run"]
    assert run["status"] == "completed"
    assert {"M1","M2","M3","M4","M5","DATA"} <= {e["stage"] for e in run["events"]}
    assert summary["final_route"] == "REQUEST_NEW_OBSERVATIONS"
    no_public_data.assert_awaited_once()
    assert summary["latest_telemetry"]["metrics"]["data_source"] == "real_uploaded_csv"
    assert summary["latest_audit"]["explanation_markdown"]
    assert summary["total_iterations"] == 1

    r_state = client.get("/api/projects/proj_ui_loop/inner-loop")
    assert r_state.status_code == 200
    body = r_state.json()
    assert len(body["protocols"]) == 1
    assert len(body["telemetry"]) == 1
    assert len(body["audits"]) == 1
