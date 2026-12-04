"""Tests for the Scientific RSI Web API, semantic sanitizer & AI brief endpoints."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from rsi.config import RSISettings
from rsi.web.app import create_app
from rsi.web.demo_seed import DEMO_PROJECT_ID
from rsi.web.presenter import sanitize_prose


def test_prose_sanitizer_removes_ids_and_jargon() -> None:
    raw = (
        "L4跨文献矛盾显示固定比例分账收益较低[src_5646213eed]，"
        "而另一研究提升21.97%[src_df7114b095][clm_0d747a972e]。"
        "围绕最高优先级缺口 gap_001（高速公路场景模型），需用 Pearl 后门与 BOED 验证 L2 因果模型。"
    )
    cleaned = sanitize_prose(raw)
    for forbidden in ("[src_", "[clm_", "gap_001", "L4", "L2", "Pearl", "BOED"):
        assert forbidden not in cleaned
    assert "21.97%" in cleaned
    assert "跨文献分歧" in cleaned


def test_web_api_full_flow(tmp_path: Path) -> None:
    settings = RSISettings(data_dir=tmp_path / "data")
    app = create_app(settings=settings, auto_seed_demo=True)
    client = TestClient(app)

    # 1. Projects list includes seeded demo
    res = client.get("/api/projects")
    assert res.status_code == 200
    projects = res.json()["projects"]
    assert any(p["project_id"] == DEMO_PROJECT_ID for p in projects)

    # 2. Overview includes concise executive brief (replaces 3D strata)
    ov = client.get(f"/api/projects/{DEMO_PROJECT_ID}/overview").json()
    assert ov["counts"]["sources"] == 8
    assert ov["counts"]["variables"] == 9
    assert ov["counts"]["relations"] == 11
    assert ov["counts"]["questions"] == 4
    assert ov["counts"]["hypotheses"] == 7
    assert ov["counts"]["milestones"] == 3
    assert ov["brief"]["one_liner"]
    assert len(ov["brief"]["layer_notes"]) == 4

    # Brief refresh endpoint works gracefully even without API key
    refreshed = client.post(f"/api/projects/{DEMO_PROJECT_ID}/brief/refresh")
    assert refreshed.status_code == 200
    assert refreshed.json()["brief"]["executive_summary"]

    # 3. Causal world + backbone flagging + Pearl identification + SCM simulation
    causal = client.get(f"/api/projects/{DEMO_PROJECT_ID}/causal").json()
    assert len(causal["columns"]) == 4
    assert causal["simulation"]["available"] is True
    assert all("is_backbone" in e for e in causal["edges"])

    ident = client.post(
        f"/api/projects/{DEMO_PROJECT_ID}/causal/identify",
        json={"treatment_id": "canopy_cover", "outcome_id": "surface_temp_drop"},
    ).json()
    assert ident["identifiable"] is True
    assert any(x["id"] == "urban_density" for x in ident["must_control"])

    sim_moist = client.post(
        f"/api/projects/{DEMO_PROJECT_ID}/causal/simulate",
        json={
            "inputs": {
                "soil_moisture": 0.28,
                "canopy_cover": 0.45,
                "smart_irrigation": 0.0,
                "ambient_humidity": 0.45,
                "urban_density": 0.35,
            }
        },
    ).json()
    sim_drought = client.post(
        f"/api/projects/{DEMO_PROJECT_ID}/causal/simulate",
        json={
            "inputs": {
                "soil_moisture": 0.08,
                "canopy_cover": 0.45,
                "smart_irrigation": 0.0,
                "ambient_humidity": 0.45,
                "urban_density": 0.35,
            }
        },
    ).json()
    assert sim_moist["values"]["surface_temp_drop"] > sim_drought["values"]["surface_temp_drop"]

    # 4. Hypotheses & preregistration
    hyps = client.get(f"/api/projects/{DEMO_PROJECT_ID}/hypotheses").json()
    assert len(hyps["questions"]) == 4
    prereg = client.post(f"/api/projects/{DEMO_PROJECT_ID}/hypotheses/hyp_q2_pulse/preregister")
    assert prereg.status_code == 200
    assert prereg.json()["ok"] is True

    # 5. Evidence atlas, source detail & hybrid search
    ev = client.get(f"/api/projects/{DEMO_PROJECT_ID}/evidence").json()
    assert len(ev["clusters"]) == 3
    assert len(ev["citation_edges"]) >= 6
    assert len(ev["datasets"]) >= 2

    src_detail = client.get(f"/api/projects/{DEMO_PROJECT_ID}/evidence/source/src_chen2025").json()
    assert len(src_detail["sections"]) >= 3
    assert len(src_detail["references"]) >= 1
    assert len(src_detail["linked_variables"]) >= 1

    srch = client.get(f"/api/projects/{DEMO_PROJECT_ID}/evidence/search", params={"q": "气孔关闭 干旱"}).json()
    assert len(srch["passages"]) >= 1

    # 6. Charter + lock
    charter = client.get(f"/api/projects/{DEMO_PROJECT_ID}/charter").json()
    assert charter["available"] is True
    assert len(charter["symbols"]) == 9
    assert charter["locked"] is False
    lock_res = client.post(f"/api/projects/{DEMO_PROJECT_ID}/charter/lock")
    assert lock_res.status_code == 200
    assert client.get(f"/api/projects/{DEMO_PROJECT_ID}/charter").json()["locked"] is True

    # 7. Timeline & snapshot diff
    tl = client.get(f"/api/projects/{DEMO_PROJECT_ID}/timeline").json()
    assert len(tl["milestones"]) == 3
    assert len(tl["research_rounds"]) == 3
    m0 = tl["milestones"][0]["id"]
    m2 = tl["milestones"][2]["id"]
    diff = client.get(
        f"/api/projects/{DEMO_PROJECT_ID}/timeline/diff",
        params={"from_id": m0, "to_id": m2},
    ).json()
    assert len(diff["added_sources"]) == 3
    assert len(diff["added_hypotheses"]) == 7
    assert diff["charter_created"] is True
