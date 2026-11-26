"""Integration tests for the Scientific RSI Local Web UI FastAPI backend."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from rsi.ui.server import create_app


def test_ui_settings_persistence_and_m0_demo_full_flow(tmp_path: Path) -> None:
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

    # 4. Start M0 in offline demo mode via Web API
    r_start = client.post(
        "/api/m0/start",
        json={
            "query_raw": "我想研究影响新能源车主选择充电桩的原因有哪些，占比是多少。",
            "project_id": "proj_ui_demo",
            "demo_mode": True,
        },
    )
    assert r_start.status_code == 200
    start_data = r_start.json()
    assert start_data["status"] == "AWAITING_HAG"
    assert len(start_data["calibration_package"]["card3_t1"]["nodes"]) >= 7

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
            "demo_mode": True,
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
