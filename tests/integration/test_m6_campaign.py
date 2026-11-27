import asyncio

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from rsi.evolve import M0AlignmentDiff, MetaTraceStore
from rsi.m6 import (
    BenchmarkEvidence, BenchmarkEvaluationScores, M6CampaignRequest,
    M6EpochRequest, M6EpochResult, M6MetaEvolutionPipeline, MutationProposalDraft,
)
from rsi.ui.server import create_app
from rsi_test_support import build_demo_gateway_and_router


def seed_trace(db):
    MetaTraceStore(db).save_m0_diff(M0AlignmentDiff(
        project_id="test_campaign", revision_rounds=1, v_add=["range"],
        alignment_f1=0.72, initial_var_count=7, final_var_count=6,
    ))


def evidence_for(epoch, *, promote=False):
    return BenchmarkEvidence(
        evaluation_ref="test-suite-" + epoch.epoch_id, suite_version="v1",
        candidate_hash=epoch.candidate_hash, baseline_hash=epoch.baseline_hash,
        scores=BenchmarkEvaluationScores(
            d_in_baseline=[0.6, 0.7], d_in_candidate=[0.7, 0.8] if promote else [0.5, 0.6],
            d_out_baseline={"held_out": [0.6, 0.6]}, d_out_candidate={"held_out": [0.6, 0.6]},
            unsigned_log_intercept_rate=1.0, r_hack_baseline=0.0, r_hack_candidate=0.0,
        ),
    )


def mock_mutations(gateway, monkeypatch, *, repeat=False):
    prompts = []

    async def propose(user_prompt, call_tag, **kwargs):
        assert call_tag == "m6_mutator"
        prompts.append(user_prompt)
        variant = 1 if repeat else len(prompts)
        return MutationProposalDraft(mutated_content=f"fixture policy {variant}", rationale=f"test change {variant}")

    monkeypatch.setattr(gateway.privileged, "complete_structured", propose)
    return prompts


@pytest.mark.asyncio
async def test_campaign_resumes_missing_traces_and_real_gate_across_restarts(tmp_path, monkeypatch):
    with pytest.raises(ValidationError):
        M6CampaignRequest(max_epochs=4)
    request = M6CampaignRequest()
    assert request.max_epochs == 5
    db = tmp_path / "meta_evolution.sqlite3"
    gateway, _ = build_demo_gateway_and_router()
    prompts = mock_mutations(gateway, monkeypatch)
    pipeline = M6MetaEvolutionPipeline(db, gateway)
    empty = await pipeline.start_campaign(request)
    assert empty.status == "READY" and empty.last_error and empty.attempted_epochs == 0
    assert not prompts

    seed_trace(db)
    pipeline = M6MetaEvolutionPipeline(db, gateway)
    cid = empty.campaign_id
    first = await pipeline.advance_campaign(cid)
    assert first.status == "AWAITING_BENCHMARK" and first.completed_epochs == 0
    assert await pipeline.start_campaign(request) == first
    assert await pipeline.advance_campaign(cid) == first
    assert len(prompts) == 1

    report = evidence_for(first.epochs[-1])
    with pytest.raises(ValueError):
        await pipeline.advance_campaign(cid, report.model_copy(update={"candidate_hash": "sha256:" + "0" * 64}))
    second = await pipeline.advance_campaign(cid, report)
    assert second.attempted_epochs == 2 and second.epochs[0].status == "REJECTED"
    assert "REJECTED" in prompts[1] and "fixture policy 1" in prompts[1]
    assert await pipeline.advance_campaign(cid, report) == second
    approved = pipeline.evaluate_epoch(second.epochs[-1].epoch_id, evidence_for(second.epochs[-1], promote=True))
    assert approved.new_registry_version == 2
    assert pipeline.get_campaign(cid).status == "READY"
    current = await pipeline.advance_campaign(cid)
    assert current.epochs[-1].baseline_version == 2
    for _ in range(3):
        report = evidence_for(current.epochs[-1])
        current = await pipeline.advance_campaign(cid, report)
    assert current.status == "LIMIT_REACHED" and not current.skipped_epochs
    assert current.attempted_epochs == current.completed_epochs == len(prompts) == 5
    assert await M6MetaEvolutionPipeline(db).advance_campaign(cid, report) == current


@pytest.mark.asyncio
async def test_provider_failure_after_import_retries_only_proposal(tmp_path, monkeypatch):
    db = tmp_path / "meta_evolution.sqlite3"
    gateway, _ = build_demo_gateway_and_router()
    mock_mutations(gateway, monkeypatch)
    pipeline = M6MetaEvolutionPipeline(db, gateway)
    seed_trace(db)
    first = await pipeline.start_campaign(M6CampaignRequest())
    report = evidence_for(first.epochs[-1], promote=True)

    async def interrupted(**kwargs):
        raise TimeoutError("provider timeout")

    monkeypatch.setattr(gateway.privileged, "complete_structured", interrupted)
    suspended = await pipeline.advance_campaign(first.campaign_id, report)
    assert suspended.status == "READY" and suspended.last_error == "provider timeout"
    assert suspended.completed_epochs == suspended.attempted_epochs == 1
    attempts = mock_mutations(gateway, monkeypatch)
    resumed = await M6MetaEvolutionPipeline(db, gateway).advance_campaign(first.campaign_id, report)
    assert resumed.status == "AWAITING_BENCHMARK" and not resumed.last_error
    assert resumed.epochs[0].new_registry_version == resumed.epochs[-1].baseline_version == 2
    # The provider first repeats the deployed policy before producing a new mutation.
    assert len(attempts) == 2 and len(resumed.skipped_epochs) == 1


@pytest.mark.asyncio
async def test_duplicate_generations_consume_bounded_budget(tmp_path, monkeypatch):
    db = tmp_path / "meta_evolution.sqlite3"
    gateway, _ = build_demo_gateway_and_router()
    prompts = mock_mutations(gateway, monkeypatch, repeat=True)
    pipeline = M6MetaEvolutionPipeline(db, gateway)
    seed_trace(db)
    first = await pipeline.start_campaign(M6CampaignRequest())
    final = await pipeline.advance_campaign(first.campaign_id, evidence_for(first.epochs[-1]))
    assert final.status == "LIMIT_REACHED" and final.completed_epochs == 1
    assert len(final.epochs) == 1 and final.attempted_epochs == len(prompts) == 5
    assert [e.ordinal for e in final.skipped_epochs] == [2, 3, 4, 5]


@pytest.mark.asyncio
async def test_stop_during_generation_prevents_late_writes(tmp_path, monkeypatch):
    db = tmp_path / "meta_evolution.sqlite3"
    gateway, _ = build_demo_gateway_and_router()
    entered, release = asyncio.Event(), asyncio.Event()

    async def blocked(**kwargs):
        entered.set()
        await release.wait()
        return MutationProposalDraft(mutated_content="late response", rationale="test")

    monkeypatch.setattr(gateway.privileged, "complete_structured", blocked)
    pipeline = M6MetaEvolutionPipeline(db, gateway)
    seed_trace(db)
    task = asyncio.create_task(pipeline.start_campaign(M6CampaignRequest()))
    await entered.wait()
    cid = pipeline.list_campaigns()[0].campaign_id
    try:
        with pytest.raises(ValueError):
            await pipeline.advance_campaign(cid)
        assert pipeline.stop_campaign(cid).status == "STOPPED"
    finally:
        release.set()
    stopped = await task
    assert stopped.status == "STOPPED" and stopped.attempted_epochs == 0
    assert not pipeline.list_epochs()


@pytest.mark.asyncio
@pytest.mark.parametrize("submit_stale_report", [False, True])
async def test_manual_epoch_can_supersede_campaign_baseline(tmp_path, monkeypatch, submit_stale_report):
    db = tmp_path / "meta_evolution.sqlite3"
    gateway, _ = build_demo_gateway_and_router()
    mock_mutations(gateway, monkeypatch)
    pipeline = M6MetaEvolutionPipeline(db, gateway)
    seed_trace(db)
    first = await pipeline.start_campaign(M6CampaignRequest())
    manual = await pipeline.run_epoch(M6EpochRequest())
    pipeline.evaluate_epoch(manual.epoch_id, evidence_for(manual, promote=True))
    stale_report = evidence_for(first.epochs[-1], promote=True)
    current = await pipeline.advance_campaign(first.campaign_id, stale_report if submit_stale_report else None)
    assert [e.status for e in current.epochs] == ["SUPERSEDED", "AWAITING_BENCHMARK"]
    assert current.epochs[-1].baseline_version == 2 and current.completed_epochs == 0
    assert await pipeline.advance_campaign(first.campaign_id, stale_report) == current
    assert pipeline.stop_campaign(first.campaign_id).epochs[-1].status == "STOPPED"
    with pytest.raises(ValueError):
        pipeline.evaluate_epoch(current.epochs[-1].epoch_id, evidence_for(current.epochs[-1], promote=True))


def test_campaign_http_status_and_stop(tmp_path, formal_api, monkeypatch):
    mock_mutations(formal_api, monkeypatch)
    seed_trace(tmp_path / "meta_evolution.sqlite3")
    with TestClient(create_app(data_dir=tmp_path)) as client:
        assert client.post("/api/m6/campaigns", json={"max_epochs": 4}).status_code == 422
        response = client.post("/api/m6/campaigns", json={})
        assert response.status_code == 200, response.text
        first = response.json()["campaign"]
        assert first["status"] == "AWAITING_BENCHMARK"
        path = f"/api/m6/campaigns/{first['campaign_id']}/advance"
        assert client.post(path, json={}).json()["campaign"] == first
        evidence = evidence_for(M6EpochResult.model_validate(first["epochs"][-1]))
        response = client.post(path, json={"evidence": evidence.model_dump(mode="json")})
        assert response.status_code == 200, response.text
        second = response.json()["campaign"]
        assert second["completed_epochs"] == 1 and second["attempted_epochs"] == 2
        assert client.post(path, json={"stop": True}).json()["campaign"]["status"] == "STOPPED"
        assert client.get("/api/m6/status").json()["campaigns"][0]["status"] == "STOPPED"
