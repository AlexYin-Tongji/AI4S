"""Integration tests for the Scientific RSI Local Web UI FastAPI backend."""

from __future__ import annotations

from pathlib import Path
import threading
import time

from fastapi.testclient import TestClient

from rsi.ui.server import create_app


def test_ui_settings_persistence_and_m0_full_flow(tmp_path: Path, formal_api) -> None:
    app = create_app(data_dir=tmp_path)
    client = TestClient(app)

    # 1. Root page renders HTML
    r_index = client.get("/")
    assert r_index.status_code == 200
    assert "Scientific RSI" in r_index.text

    # 2. Load settings & verify all 3 LLM role descriptions are clearly exposed
    r_set = client.get("/api/settings")
    assert r_set.status_code == 200
    body = r_set.json()
    role_keys = [r["role_key"] for r in body["role_descriptions"]]
    assert role_keys == ["pllm", "qllm", "search_llm"]
    assert "冻结外部锚点" in body["frozen_anchor_summary"]

    # 3. Save settings with masked API key & DeepSeek native search enabled
    s = body["settings"]
    providers_payload = []
    for p in s["providers"]:
        item = {
            "provider_id": p["provider_id"],
            "display_name": p["display_name"],
            "api_protocol": p["api_protocol"],
            "base_url": p["base_url"],
            "api_key_env": p["api_key_env"],
            "models": p["models"],
            "default_thinking": p["default_thinking"],
        }
        if p["provider_id"] == "deepseek-official":
            item["api_key"] = "sk-test-deepseek-secret-123456"
        providers_payload.append(item)

    r_put = client.put(
        "/api/settings",
        json={
            "providers": providers_payload,
            "pllm": s["pllm"],
            "qllm": s["qllm"],
            "search_llm": {**s["search_llm"], "enabled": True, "preset": "deepseek_tools"},
            "openalex_email": "test@example.edu",
            "online_citation_verify": False,
        },
    )
    assert r_put.status_code == 200
    saved_ds = [p for p in r_put.json()["settings"]["providers"] if p["provider_id"] == "deepseek-official"][0]
    assert saved_ds["has_stored_key"] is True
    assert "secret" not in saved_ds["masked_key"]  # never leaks raw secret

    # 4. Submit through the formal API. Only the test supplies the deterministic providers.
    r_start = client.post(
        "/api/m0/start",
        json={
            "query_raw": "我想研究影响新能源车主选择充电桩的原因有哪些，占比是多少。",
            "project_id": "proj_ui_demo",
        },
    )
    assert r_start.status_code == 200
    start_data = r_start.json()
    assert start_data["status"] == "AWAITING_HAG"
    assert len(start_data["calibration_package"]["card3_t1"]["nodes"]) >= 7

    runs = client.get("/api/runs", params={"project_id": "proj_ui_demo"}).json()["runs"]
    run = client.get("/api/runs/" + runs[0]["run_id"]).json()["run"]
    assert run["status"] == "completed"
    assert run["result"]["status"] == "AWAITING_HAG"
    assert [e["detail"] for e in run["events"] if e["detail"]]
    assert client.post("/api/m0/start", json={"query_raw": "demo", "demo_mode": True}).status_code == 422

    # 5. Upload private CSV dataset via multipart endpoint
    csv_bytes = b"respondent_id,total_cost,fast_power,choice\n1,1.3,120,A\n2,1.6,180,B\n"
    r_up = client.post(
        "/api/projects/proj_ui_demo/vault/upload",
        files={"file": ("ev_pilot.csv", csv_bytes, "text/csv")},
    )
    assert r_up.status_code == 200
    assert r_up.json()["entry"]["row_count"] == 2

    # 6. Submit APPROVE with node merge via Web API
    r_fb = client.post(
        "/api/projects/proj_ui_demo/m0/feedback",
        json={
            "patch": {
                "decision": "APPROVE",
                "selected_slots": {"population_scope": "中国一二线城市私家车主 - 公共快充桩"},
                "merge_instructions": [
                    {
                        "source_node_ids": ["electricity_price", "service_fee", "parking_fee"],
                        "new_node_id": "total_cost",
                        "new_name": "综合费用",
                    }
                ],
            },
        },
    )
    assert r_fb.status_code == 200
    fb_data = r_fb.json()
    assert fb_data["status"] == "APPROVED_READY_FOR_M1"
    assert fb_data["charter"] is not None

    # 7. Inspect KB, bitemporal replay, and HippoRAG-2 T3 sparse recall via Web API
    r_kb = client.get("/api/projects/proj_ui_demo/kb")
    assert r_kb.status_code == 200
    kb_data = r_kb.json()
    assert kb_data["ledger_integrity"]["ok"] is True
    assert kb_data["t0"]["locked"] is True
    assert len(kb_data["t1_timeline"]) > 5

    # Replay at early event seq -> pre-merge nodes still exist
    early_seq = kb_data["t1_timeline"][2]["seq"]
    r_kb_old = client.get(f"/api/projects/proj_ui_demo/kb?t1_up_to_seq={early_seq}")
    assert r_kb_old.status_code == 200
    assert len(r_kb_old.json()["t1"]["active_nodes"]) <= 4

    # Sparse T3 recall via HippoRAG-2 PPR
    r_recall = client.post(
        "/api/projects/proj_ui_demo/t3/recall",
        json={"query": "网约车 电价 异质性", "top_k": 3},
    )
    assert r_recall.status_code == 200
    assert len(r_recall.json()["results"]) >= 1


def test_jobs_remain_observable_and_exclusive_after_refresh(tmp_path, formal_api, monkeypatch):
    from rsi.m0.pipeline import M0ColdStartPipeline

    started = threading.Event()
    release = threading.Event()

    async def wait_for_provider(self, query, *, on_step):
        on_step("检索文献并提取证据")
        started.set()
        assert release.wait(timeout=8)
        raise RuntimeError("测试提供方中断")

    monkeypatch.setattr(M0ColdStartPipeline, "start", wait_for_provider)
    client = TestClient(create_app(tmp_path))
    body = {"kind": "m0", "project_id": "observable", "query_raw": "测试任务"}
    try:
        response = client.post("/api/runs", json=body)
        assert response.status_code == 202
        run_id = response.json()["run"]["run_id"]
        assert started.wait(timeout=5)
        fresh = TestClient(create_app(tmp_path))
        run = fresh.get("/api/runs/" + run_id).json()["run"]
        assert run["status"] == "running"
        assert run["events"][-1]["detail"] == "检索文献并提取证据"
        assert fresh.get("/api/projects").json()["projects"][0]["latest_run"]["run_id"] == run_id
        assert fresh.post("/api/runs", json=body).status_code == 409
    finally:
        release.set()
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        run = fresh.get("/api/runs/" + run_id).json()["run"]
        if run["status"] == "failed":
            break
        time.sleep(0.05)
    assert run["status"] == "failed"
    assert run["error"] == "测试提供方中断"


def test_terminal_result_means_project_writer_is_available(tmp_path, formal_api, monkeypatch):
    from rsi.ui.runs import RunJournal

    exporting = threading.Event()
    release = threading.Event()
    original_export = RunJournal.export

    def delay_final_export(self, run_id, *, snapshot=None):
        if snapshot is not None:
            exporting.set()
            assert release.wait(timeout=10)
        return original_export(self, run_id, snapshot=snapshot)

    monkeypatch.setattr(RunJournal, "export", delay_final_export)
    client = TestClient(create_app(tmp_path))
    rid = client.post("/api/runs", json={"kind": "m0", "project_id": "writer", "query_raw": "充电选择"}).json()["run"]["run_id"]
    try:
        assert exporting.wait(timeout=10)
        assert client.get(f"/api/runs/{rid}").json()["run"]["status"] == "running"
    finally:
        release.set()
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        if client.get(f"/api/runs/{rid}").json()["run"]["status"] == "completed":
            break
        time.sleep(.02)
    upload = client.post("/api/projects/writer/vault/upload", files={"file": ("data.csv", b"a,b\n1,2\n")})
    assert upload.status_code == 200, upload.text


def test_abandoned_worker_preserves_stage_history(tmp_path):
    from rsi.ui.runs import RunJournal

    journal = RunJournal(tmp_path)
    with journal.lease("interrupted"):
        run_id = journal.create("interrupted", "inner_loop", "", "M1")
        journal.progress(run_id, "M1", 1, None)
        assert journal.get(run_id)["status"] == "running"
    fresh = RunJournal(tmp_path)
    run = fresh.get(run_id)
    assert run["status"] == "interrupted" and run["events"][0]["stage"] == "M1"


def test_project_in_user_workspace_survives_restart_and_lists_downloads(tmp_path, formal_api):
    import json
    from rsi.config import RSISettings

    data = tmp_path / "workbench"
    workspace = tmp_path / "研究 · 001"
    inputs = workspace / "inputs"
    inputs.mkdir(parents=True)
    notes = workspace / "notes.md"
    notes.write_text("保留我的研究笔记", encoding="utf-8")
    raw = inputs / "observations.csv"
    raw.write_bytes(b"id,n\n1,13\n")
    client = TestClient(create_app(data))
    pid = "my_study"
    query = "影响充电桩选择的因素有哪些？"
    req = {"query_raw": query, "project_id": pid, "workspace_dir": str(workspace)}
    started = client.post("/api/m0/start", json=req)
    assert started.status_code == 200, started.text
    fresh = TestClient(create_app(data))
    project = fresh.get("/api/projects").json()["projects"][0]
    assert project["workspace_dir"] == str(workspace) and project["custom_workspace"]
    assert RSISettings(data_dir=data).project_dir(pid) == workspace
    assert not (data / "projects" / pid).exists()
    assert (workspace / "kb.sqlite3").is_file()
    assert notes.read_text(encoding="utf-8") == "保留我的研究笔记"
    vault_entry = fresh.get(f"/api/projects/{pid}/kb").json()["vault"][0]
    assert vault_entry["original_filename"] == "observations.csv" and vault_entry["row_count"] == 1
    archived = Path(vault_entry["stored_path"])
    original_bytes = raw.read_bytes()
    assert archived.read_bytes() == original_bytes
    raw.write_bytes(original_bytes + b"2,99\n")
    assert archived.read_bytes() == original_bytes
    assert fresh.get(f"/api/projects/{pid}/m0").json()["project_id"] == pid
    saved = fresh.post(f"/api/projects/{pid}/m0/feedback", json={"patch": {"decision": "APPROVE"}})
    assert saved.status_code == 200, saved.text
    assert (workspace / "charter_v0.json").is_file()
    assert list((workspace / "traces").glob("diff_*.json"))
    artifacts = fresh.get(f"/api/projects/{pid}/artifacts").json()["artifacts"]
    files = {a["path"]: a for a in artifacts}
    run_file = next(a for a in artifacts if a["kind"] == "run")
    log = fresh.get(run_file["download_url"]).json()
    assert log["status"] == "completed" and log["result"]["project_id"] == pid
    assert fresh.get(files["kb.sqlite3"]["download_url"]).content.startswith(b"SQLite format 3")
    marker = workspace / "rsi-project.json"
    marker.write_text(json.dumps({"project_id": "different"}), encoding="utf-8")
    assert fresh.get(f"/api/projects/{pid}/m0").status_code == 409
    assert fresh.get(f"/api/projects/{pid}/artifacts").status_code == 409


def test_workspace_cannot_claim_existing_files_or_another_project(tmp_path, formal_api):
    client = TestClient(create_app(tmp_path / "rsi"))
    occupied = tmp_path / "data"
    occupied.mkdir()
    important = occupied / "observations.csv"
    important.write_text("untouched", encoding="utf-8")
    conflict = occupied / "kb.sqlite3"
    conflict.write_bytes(b"user-owned pre-existing database")
    req = {"kind": "m0", "project_id": "test", "query_raw": "测试", "workspace_dir": str(occupied)}
    assert client.post("/api/runs", json=req).status_code == 409
    assert important.read_text(encoding="utf-8") == "untouched"
    assert conflict.read_bytes() == b"user-owned pre-existing database"
    assert not (occupied / "rsi-project.json").exists()
    assert client.post("/api/runs", json={**req, "workspace_dir": "relative"}).status_code == 422
    assert client.post("/api/runs", json={"kind": "inner_loop", "project_id": "test", "max_iterations": 9}).status_code == 422


def test_experiment_browser_requires_signed_filenames_and_matches_hash_on_download(tmp_path):
    import hashlib
    import json
    import sqlite3
    from rsi.anchor.ledger import canonical_hash

    root = tmp_path / "projects" / "e"
    folder = root / "experiments" / "proto_1" / "exec_1"
    folder.mkdir(parents=True)
    code = folder / "helper.py"
    code.write_bytes(b"value = 7\n")
    (folder / "extra.py").write_text("unregistered", encoding="utf-8")
    recorded = {"metrics": {"experiment_directory": folder.relative_to(root).as_posix(),
                            "artifact_files": {"helper.py": "sha256:" + hashlib.sha256(code.read_bytes()).hexdigest()}}}
    recorded["host_signature_hash"] = canonical_hash(recorded)
    with sqlite3.connect(root / "kb.sqlite3") as db:
        db.execute("CREATE TABLE m4_telemetry (payload_json TEXT)")
        db.execute("INSERT INTO m4_telemetry VALUES (?)", (json.dumps(recorded),))
    client = TestClient(create_app(tmp_path))
    listing = client.get("/api/projects/e/artifacts").json()["artifacts"]
    found = [a for a in listing if a["kind"] == "experiment"]
    assert len(found) == 1 and found[0]["path"].endswith("/helper.py")
    assert client.get(found[0]["download_url"]).content == b"value = 7\n"
    assert client.get(found[0]["download_url"].replace("helper.py", "extra.py")).status_code == 404
    code.write_bytes(b"changed\n")
    assert client.get(found[0]["download_url"]).status_code == 409


def test_archived_m2_needs_revision_preserves_unrelated_provider_errors(tmp_path):
    from rsi.ui.runs import RunJournal

    journal = RunJournal(tmp_path)
    scientific = journal.create("p", "inner_loop", "", "M2")
    journal.finish(scientific, error="M2 候选仍需修订，已保存草案和意见。")
    technical = journal.create("p", "inner_loop", "", "M2")
    journal.finish(technical, error="m2_reviser 无法连接到模型")
    timeout = journal.create("p", "inner_loop", "", "M2")
    journal.finish(timeout, error="m2_adversary · deepseek-flash (api.deepseek.com) 在 90 秒内未完成。")
    resumed = RunJournal(tmp_path)
    assert resumed.get(scientific)["status"] == "needs_revision"
    assert resumed.get(scientific)["stop_code"] == "M2_REVISION_REQUIRED"
    assert resumed.get(technical)["status"] == "failed"
    assert resumed.get(technical)["stop_code"] == "EXECUTION_ERROR"
    assert resumed.get(timeout)["stop_code"] == "MODEL_TIMEOUT"


def test_review_timeout_keeps_last_operation_and_pending_draft_in_workspace(tmp_path, monkeypatch, formal_api):
    import json
    from pydantic import BaseModel
    from rsi.llm.providers import ModelTimeoutError
    from rsi.orchestrator import InnerLoopOrchestrator

    class Objective(BaseModel):
        objective_id: str

    client = TestClient(create_app(tmp_path))
    pid = "timeout_progress"
    assert client.post("/api/m0/start", json={"project_id":pid, "query_raw":"研究充电选择"}).status_code == 200
    assert client.post(f"/api/projects/{pid}/m0/feedback", json={"patch":{"decision":"APPROVE"}}).status_code == 200
    async def stalled(self, config, *, on_progress, on_detail):
        on_progress("M1", 1, Objective(objective_id="active"))
        on_progress("M2", 1, None)
        self.kb.ledger.append(stream="M2_DRAFTS", actor_role="M2", event_type="CANDIDATE_DRAFT",
                              payload={"objective_id":"active", "attempt_id":"saved", "revision":1, "draft":{}})
        on_detail("M2", 1, "独立复核 · 核对一项遗留问题")
        raise ModelTimeoutError("m2_adversary", "idle", 90)
    monkeypatch.setattr(InnerLoopOrchestrator, "run", stalled)
    response = client.post(f"/api/projects/{pid}/inner-loop/run", json={})
    assert response.status_code == 422
    record = client.get("/api/runs", params={"project_id":pid}).json()["runs"][0]
    run = client.get("/api/runs/" + record["run_id"]).json()["run"]
    assert run["stop_code"] == "MODEL_TIMEOUT" and run["can_resume_draft"]
    assert run["events"][-1]["state"] == "progress" and "独立复核" in run["events"][-1]["detail"]
    assert "停顿" in run["error"] and "m2_adversary" not in run["error"]
    snapshot = json.loads((tmp_path / "projects" / pid / "runs" / f"{run['run_id']}.json").read_text(encoding="utf-8"))
    assert snapshot["draft_events"] == run["draft_events"] and snapshot["stop_code"] == "MODEL_TIMEOUT"


def test_model_outage_recovers_only_the_latest_open_draft_of_this_objective(tmp_path):
    from pydantic import BaseModel
    from rsi.anchor.ledger import ImmutableEventLedger
    from rsi.ui.runs import RunJournal

    class Objective(BaseModel):
        objective_id: str

    journal = RunJournal(tmp_path)
    db = tmp_path / "projects" / "study" / "kb.sqlite3"
    ledger = ImmutableEventLedger(db)
    obj = Objective(objective_id="obj_1")
    with journal.lease("study"):
        earlier = journal.create("study", "inner_loop", "", "M2")
        journal.progress(earlier, "M1", 1, obj)
        journal.progress(earlier, "M2", 1, None)
        for kind in ["CANDIDATE_DRAFT", "REVISION_REQUIRED"]:
            ledger.append(stream="M2_DRAFTS", actor_role="M2", event_type=kind,
                          payload={"objective_id": "obj_1", "attempt_id": "previous", "feedback": "核对区间"})
        journal.finish(earlier, status="needs_revision", stop_reason="需要修订", stop_code="M2_REVISION_REQUIRED")
        ledger.append(stream="M2_DRAFTS", actor_role="M2", event_type="CANDIDATE_DRAFT",
                      payload={"objective_id": "unrelated", "attempt_id": "unrelated"})
        now = journal.create("study", "inner_loop", "", "M2")
        journal.progress(now, "M1", 1, obj)
        journal.progress(now, "M2", 1, None)
        journal.finish(now, error="模型网络连接失败")
    client = TestClient(create_app(tmp_path))
    failed = client.get(f"/api/runs/{now}").json()["run"]
    assert failed["status"] == "failed"
    assert failed["draft_events"] == [] and failed["can_resume_draft"]
    recovered = failed["recovered_draft"]
    assert recovered["source_run_id"] == earlier and recovered["source"] == "previous_run"
    assert {e["payload"]["attempt_id"] for e in recovered["events"]} == {"previous"}
    ledger.append(stream="M2_DRAFTS", actor_role="M2", event_type="PREREGISTERED",
                  payload={"objective_id": "obj_1", "attempt_id": "previous"})
    historical = client.get(f"/api/runs/{now}").json()["run"]
    assert not historical["can_resume_draft"] and historical["recovered_draft"] == recovered


def test_continuation_keeps_audited_hypotheses_and_respects_human_gate(tmp_path, formal_api, monkeypatch):
    from rsi.m5.pipeline import AuditStore
    from rsi.m5.schemas import BlindAuditReport, M5AuditOutcome, NextRouteAction
    from rsi.orchestrator import InnerLoopOrchestrator
    from rsi.types import VerdictCode

    client = TestClient(create_app(tmp_path))
    pid = "continue_study"
    base = f"/api/projects/{pid}"
    assert client.post("/api/m0/start", json={"query_raw": "影响充电选择的因素有哪些？", "project_id": pid}).status_code == 200
    assert client.post(base + "/m0/feedback", json={"patch": {"decision": "APPROVE"}}).status_code == 200
    assert client.post(base + "/m1/frame", json={}).status_code == 200
    hset = client.post(base + "/m2/propose", json={}).json()["package"]["hypothesis_set"]
    audits = AuditStore(tmp_path / "projects" / pid / "kb.sqlite3")
    audit = M5AuditOutcome(
        project_id=pid, telemetry_id="tel_fixture", hypothesis_set_id=hset["hypothesis_set_id"],
        verdict=VerdictCode.INCONCLUSIVE_CONTINUE, next_route=NextRouteAction.REQUEST_NEW_OBSERVATIONS,
        blind_audit=BlindAuditReport(all_passed=True, total_claims=0, supported_count=0, unsupported_count=0, contradicted_count=0),
    )
    audits.save(audit)
    configs = []

    async def capture(self, config, *, on_progress, on_detail):
        configs.append(config)
        raise RuntimeError("本测试只检查起始阶段")

    monkeypatch.setattr(InnerLoopOrchestrator, "run", capture)
    client.post(base + "/inner-loop/run", json={})
    assert configs[-1].resume_hypothesis_set_id == hset["hypothesis_set_id"]
    audits.save(audit.model_copy(update={"next_route": NextRouteAction.REQUEST_HUMAN_REVIEW}))
    assert client.post("/api/runs", json={"kind": "inner_loop", "project_id": pid}).status_code == 409
    audits.save(audit.model_copy(update={"next_route": NextRouteAction.DELIVER_CONVERGED_SUPPORT}))
    client.post(base + "/inner-loop/run", json={})
    assert configs[-1].resume_objective_id is None and configs[-1].resume_hypothesis_set_id is None
