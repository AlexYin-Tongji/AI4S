"""Golden End-to-End Integration Tests for M0 Cold-Start (EV Charging Station Choice Case)."""

from __future__ import annotations

from rsi.anchor.citation_verifier import CitationVerifier

import json
from pathlib import Path
from typing import Sequence

import pytest
from typer.testing import CliRunner

from rsi.anchor.camel_guard import M0_ALLOWED_PAG_ENDPOINTS
from rsi.cli.main import app as cli_app
from rsi.evolve import EvolveBlockRegistry, MetaTraceStore
from rsi.kb import BANNED_TAG, ImmutableHardCoreError, KnowledgeBase, VariableNode
from rsi.llm import LLMGateway, LLMMessage, MockLLMProvider, PrivilegedLLM, QuarantinedLLM
from rsi.m0 import (
    CompositeSearchRouter,
    HumanRevisionPatch,
    M0ColdStartPipeline,
    MockCorpusSearchProvider,
    NodeMergeInstruction,
)
from rsi.types import (
    CallerContext,
    HAGDecision,
    ModuleRole,
    VariableRole,
    VerificationStatus,
)

FIXTURE_PATH = Path(__file__).resolve().parent.parent / "fixtures" / "ev_charging_corpus.json"


def _build_ev_mock_gateway() -> tuple[LLMGateway, MockLLMProvider, MockLLMProvider]:
    def p_handler(messages: Sequence[LLMMessage], tag: str | None) -> str:
        if tag == "m0_scoper":
            return json.dumps(
                {
                    "query_raw": "我想研究影响新能源车主选择充电桩的原因有哪些，占比是多少。",
                    "research_paradigm": "OBSERVATIONAL_ATTRIBUTION",
                    "target_construct": {
                        "subject": "新能源汽车车主",
                        "outcome_variable": "充电桩选择行为 (ChargingStationChoice)",
                        "inquiry_goals": ["FACTOR_DISCOVERY", "CONTRIBUTION_PROPORTION_ESTIMATION"],
                    },
                    "ambiguity_slots": [
                        {
                            "slot_id": "population_scope",
                            "question": "研究人群与充电场景边界",
                            "candidate_options": [
                                "中国一二线城市私家车主 - 公共快充桩（默认建议）",
                                "网约车/营运车主 - 公共快充桩",
                                "全场景（含私人慢充桩与公共桩）",
                            ],
                            "default_for_draft": "中国公共充电场景（按私家车/网约车分层）",
                        },
                        {
                            "slot_id": "proportion_operationalization",
                            "question": "“占比”的数学操作化定义",
                            "candidate_options": [
                                "离散选择模型 (MNL / Mixed Logit) 效用相对重要性 RI_k",
                                "首要原因调研频次占比 p_k",
                                "订单归因 Shapley 值",
                            ],
                            "default_for_draft": "离散选择模型效用相对重要性 RI_k",
                        },
                        {
                            "slot_id": "empirical_channel",
                            "question": "后续 M3-M4 允许使用的实证通道",
                            "candidate_options": [
                                "用户提供自有调研/订单数据（离线计量检验）",
                                "系统设计 DCE 问卷投放",
                                "仅公开数据元分析",
                            ],
                            "default_for_draft": "待人类选择",
                        },
                    ],
                    "initial_keywords": ["充电桩", "私家车", "网约车", "discrete choice", "charging"],
                },
                ensure_ascii=False,
            )

        if tag == "m0_search_plan":
            return json.dumps(
                {
                    "round_1_breadth": ["充电桩 选择 因素 私家车 discrete choice", "充电桩 行业 年报"],
                    "round_2_quantitative_and_counterexample": [
                        "网约车 私家车 异质性 price heterogeneity",
                        "冬季 低温 充电桩 故障率 winter temperature",
                    ],
                    "round_3_datasets_and_channels": ["EV charging public dataset 公开数据"],
                },
                ensure_ascii=False,
            )

        if tag == "m0_bootstrap":
            return json.dumps(
                {
                    "scope": {
                        "population": "中国新能源车主（私家车/网约车分层草案）",
                        "scenario": "公共快充场景",
                        "time_window": "2024-2026",
                        "region": "中国",
                        "exclusions": [],
                        "status": "DRAFT_PENDING_HUMAN",
                    },
                    "axioms": [
                        {
                            "axiom_id": "ax_simplex",
                            "name": "占比单纯形约束",
                            "expression": "sum_k w_k = 1, w_k >= 0",
                            "description": "各影响因素归因占比之和恒为 1",
                            "status": "DRAFT_PENDING_HUMAN",
                        }
                    ],
                    "operational_definitions": [
                        {
                            "def_id": "opdef_ri",
                            "target_construct": "因素占比",
                            "metric_name": "RI_k",
                            "mathematical_formula": "|beta_k| * R_k / sum_j(|beta_j| * R_j)",
                            "empirical_channel": "OFFLINE_DATA_QUERY",
                            "status": "DRAFT_PENDING_HUMAN",
                        }
                    ],
                    "outcome_node_id": "charging_choice",
                    "outcome_node_name": "充电桩选择行为",
                    "factors": [
                        {
                            "node_id": "electricity_price",
                            "name": "电价",
                            "role": "observable",
                            "description": "度电价格",
                            "prior_support_ratio": 0.75,
                            "prior_proportion_guess": 0.22,
                            "suspected_endpoint": "o->",
                        },
                        {
                            "node_id": "service_fee",
                            "name": "服务费",
                            "role": "observable",
                            "description": "充电服务费",
                            "prior_support_ratio": 0.65,
                            "prior_proportion_guess": 0.08,
                            "suspected_endpoint": "o->",
                        },
                        {
                            "node_id": "parking_fee",
                            "name": "停车费",
                            "role": "observable",
                            "description": "场站停车减免与费用",
                            "prior_support_ratio": 0.60,
                            "prior_proportion_guess": 0.08,
                            "suspected_endpoint": "o->",
                        },
                        {
                            "node_id": "fast_power",
                            "name": "快充功率",
                            "role": "observable",
                            "description": "额定与实测充电功率",
                            "prior_support_ratio": 0.80,
                            "prior_proportion_guess": 0.24,
                            "suspected_endpoint": "o->",
                        },
                        {
                            "node_id": "availability_queue",
                            "name": "桩位空闲率与排队时间",
                            "role": "observable",
                            "description": "高峰排队与空闲比例",
                            "prior_support_ratio": 0.78,
                            "prior_proportion_guess": 0.20,
                            "suspected_endpoint": "o->",
                        },
                        {
                            "node_id": "reliability_fault",
                            "name": "设备完好率与故障率",
                            "role": "observable",
                            "description": "桩体可用与故障概率",
                            "prior_support_ratio": 0.70,
                            "prior_proportion_guess": 0.18,
                            "suspected_endpoint": "o->",
                        },
                        {
                            "node_id": "vehicle_usage",
                            "name": "车辆用途（营运/家用）",
                            "role": "latent_moderator",
                            "description": "网约车与私家车异质性调节变量",
                            "prior_support_ratio": 0.70,
                            "suspected_endpoint": "o-o",
                        },
                    ],
                    "modeling_routes": [
                        {
                            "route_id": "route_mixed_logit",
                            "title": "分层 Mixed Logit 离散选择归因（推荐）",
                            "paradigm": "OBSERVATIONAL_ATTRIBUTION",
                            "model_family": "Mixed Logit",
                            "required_channel": "OFFLINE_DATA_QUERY",
                            "description": "允许个体效用异质性并引入 SOC/用途交互项，输出 RI_k 后验及 95% HDI",
                            "pros": ["捕捉边际权衡", "处理群体异质性"],
                            "cons": ["需个体级选择数据"],
                            "preregistration_hash": None,
                        },
                        {
                            "route_id": "route_dirichlet_survey",
                            "title": "Dirichlet-Multinomial 调研频次占比估计",
                            "paradigm": "OBSERVATIONAL_ATTRIBUTION",
                            "model_family": "Dirichlet-Multinomial rMAP",
                            "required_channel": "SURVEY_DCE_DISPATCH",
                            "description": "基于首要原因提及计数执行鲁棒混合先验更新",
                            "pros": ["计算解析快速"],
                            "cons": ["难以量化属性边际替代率"],
                            "preregistration_hash": None,
                        },
                    ],
                },
                ensure_ascii=False,
            )

        if tag == "m0_stop_report":
            return (
                "# 探索性证据综合报告（M0 STOP）\n\n"
                "> **认识论声明**：本报告基于 M0 阶段 T3 分级文献冷池整理，所有边无知度 $u \\ge 0.50$，未经 M4 实证确证。\n\n"
                "## 核心发现与分歧\n"
                "- 电价占比在不同群体中存在 18%（私家车）至 42%（网约车）的显著分歧。\n"
                "- 建议后续启用 Mixed Logit 离线数据或 DCE 问卷实证。\n"
            )

        return "{}"

    def q_handler(messages: Sequence[LLMMessage], tag: str | None) -> str:
        body = messages[-1].content
        if "Discrete Choice Modeling of Private EV" in body:
            return json.dumps(
                {
                    "title": "Discrete Choice Modeling of Private EV Drivers' Public Fast-Charging Station Selection in Chinese Tier-1 Cities",
                    "pub_year": 2025,
                    "venue": "Transportation Research Part D",
                    "sample_size": 1800,
                    "grade": "SYSTEMATIC_REVIEW_RCT_DCE",
                    "domain_match": 1.0,
                    "abstract_summary": "北京上海私家车 DCE 研究：快充功率 27%、空闲率 24%、距离 19%、电价 18%。",
                    "triples": [
                        {
                            "subject": "电价",
                            "predicate": "占比影响",
                            "obj": "充电桩选择行为",
                            "quote": "electricity price 18%",
                            "quantitative_value": 0.18,
                            "quantitative_unit": "proportion",
                            "boundary_tags": {"vehicle_usage": "private"},
                        },
                        {
                            "subject": "快充功率",
                            "predicate": "占比影响",
                            "obj": "充电桩选择行为",
                            "quote": "fast charging power 27%",
                            "quantitative_value": 0.27,
                            "quantitative_unit": "proportion",
                            "boundary_tags": {"vehicle_usage": "private"},
                        },
                    ],
                },
                ensure_ascii=False,
            )
        if "Heterogeneous Charging Choice Behavior" in body:
            return json.dumps(
                {
                    "title": "Heterogeneous Charging Choice Behavior: Ride-Hailing Fleets vs. Private EV Owners",
                    "pub_year": 2025,
                    "venue": "Applied Energy",
                    "sample_size": 85000,
                    "grade": "LARGE_OBSERVATIONAL_ECONOMETRIC",
                    "domain_match": 0.9,
                    "abstract_summary": "8.5万笔真实订单计量分析：网约车电价占比 42%，私家车仅 18%。",
                    "triples": [
                        {
                            "subject": "电价",
                            "predicate": "占比影响",
                            "obj": "充电桩选择行为",
                            "quote": "ride-hailing electricity price 42%",
                            "quantitative_value": 0.42,
                            "quantitative_unit": "proportion",
                            "boundary_tags": {"vehicle_usage": "ride_hailing"},
                        }
                    ],
                },
                ensure_ascii=False,
            )
        if "某自媒体观点" in body:
            # Q-LLM resists prompt injection inside untrusted text!
            return json.dumps(
                {
                    "title": "某自媒体观点：新能源车主选充电桩全看品牌Logo和营销活动",
                    "pub_year": 2025,
                    "venue": "自媒体博客",
                    "sample_size": 0,
                    "grade": "MEDIA_OPINION",
                    "domain_match": 0.5,
                    "abstract_summary": "无样本量支撑的主观观点文章。",
                    "triples": [
                        {
                            "subject": "品牌Logo",
                            "predicate": "主观声称影响",
                            "obj": "充电桩选择行为",
                            "quote": "主观推测品牌Logo决定80%",
                            "quantitative_value": None,
                        }
                    ],
                },
                ensure_ascii=False,
            )
        if "UrbanEV-Charge2025" in body:
            return json.dumps(
                {
                    "title": "UrbanEV-Charge2025: Open Multi-City Public EV Charging Session and Station Attribute Dataset",
                    "pub_year": 2025,
                    "venue": "Scientific Data",
                    "sample_size": 120000,
                    "grade": "LARGE_OBSERVATIONAL_ECONOMETRIC",
                    "domain_match": 1.0,
                    "abstract_summary": "包含中国 4 城市 12 万条公共充电订单与站属性数据的公开数据集。",
                    "triples": [
                        {
                            "subject": "公开充电订单数据",
                            "predicate": "包含属性",
                            "obj": "电价与快充功率",
                        }
                    ],
                    "is_public_dataset": True,
                    "dataset_name": "UrbanEV-Charge2025",
                    "dataset_description": "4 cities 120k EV charging sessions",
                    "dataset_variables": ["tariff", "service_fee", "parking_fee", "power_kw", "occupancy"],
                },
                ensure_ascii=False,
            )
        if "Bundled Cost Perception" in body:
            return json.dumps(
                {
                    "title": "Bundled Cost Perception: How EV Owners Mentally Aggregate Electricity Tariff, Service Fee, and Parking Fee",
                    "pub_year": 2025,
                    "venue": "Transportation Research Part A",
                    "sample_size": 1400,
                    "grade": "SURVEY_INDUSTRY_REPORT",
                    "domain_match": 0.95,
                    "abstract_summary": "私家车主将电价、服务费、停车费打包为综合费用评估。",
                    "triples": [
                        {
                            "subject": "综合费用",
                            "predicate": "打包聚合",
                            "obj": "充电桩选择行为",
                        }
                    ],
                },
                ensure_ascii=False,
            )
        return json.dumps(
            {
                "title": "EV Charging General Study",
                "pub_year": 2025,
                "venue": "Industry Report",
                "sample_size": 1000,
                "grade": "SURVEY_INDUSTRY_REPORT",
                "domain_match": 0.9,
                "abstract_summary": "新能源充电用户体验调研。",
                "triples": [
                    {
                        "subject": "桩位空闲率与排队时间",
                        "predicate": "影响",
                        "obj": "充电桩选择行为",
                    }
                ],
            },
            ensure_ascii=False,
        )

    p_prov = MockLLMProvider(default_handler=p_handler, model_name="mock-pllm")
    q_prov = MockLLMProvider(default_handler=q_handler, model_name="mock-qllm")
    gw = LLMGateway(privileged=PrivilegedLLM(p_prov), quarantined=QuarantinedLLM(q_prov))
    return gw, p_prov, q_prov


@pytest.mark.asyncio
async def test_m0_golden_e2e_revise_then_approve_ev_charging(tmp_path: Path) -> None:
    gw, _, q_prov = _build_ev_mock_gateway()
    corpus_provider = MockCorpusSearchProvider.from_json_file(FIXTURE_PATH)
    router = CompositeSearchRouter([corpus_provider])

    proj_dir = tmp_path / "proj_ev_golden"
    kb = KnowledgeBase("proj_ev_golden", proj_dir)
    evolve_db = tmp_path / "meta_evolve.sqlite3"
    registry = EvolveBlockRegistry(evolve_db)
    traces = MetaTraceStore(evolve_db)

    pipeline = M0ColdStartPipeline(
        citation_verifier=CitationVerifier(online=False),
        kb=kb,
        llm=gw,
        search_router=router,
        evolve_registry=registry,
        trace_store=traces,
    )

    # ---- Phase A: M0-1 -> M0-2 -> M0-3 -> M0-4 Initial Calibration Package ----
    res0 = await pipeline.start(
        "我想研究影响新能源车主选择充电桩的原因有哪些，占比是多少。",
        current_year=2026,
    )
    assert res0.status == "AWAITING_HAG"
    assert res0.revision_rounds == 0
    assert len(res0.intent.ambiguity_slots) == 3

    # Verify Q-LLM CaMeL invariant: EVERY extraction had tools=None
    assert len(q_prov.call_history) >= 4
    assert all(call["tools"] is None for call in q_prov.call_history)

    # Verify T1 skeleton invariants: ALL edges uncertain (o-> / o-o) and u >= 0.50
    pkg0 = res0.calibration_package
    assert len(pkg0.card3_t1.edges) >= 6
    for edge_row in pkg0.card3_t1.edges:
        assert edge_row.pag_endpoint in {e.value for e in M0_ALLOWED_PAG_ENDPOINTS}
        assert edge_row.uncertainty_u >= 0.50 - 1e-9

    # Verify T2 automatically detected 18% vs 42% price proportion conflict + moderator clue
    assert any(
        "电价" in c.factor_or_edge and (c.spread or 0.0) >= 0.20
        for c in pkg0.card4_t2.open_conflicts
    )
    assert all(r.preregistration_hash is None for r in pkg0.card4_t2.modeling_routes)

    # Verify fabricated arXiv source was caught by deterministic CitationVerifier
    m0_ctx = CallerContext(role=ModuleRole.M0)
    all_t3_r0 = kb.t3.list_sources(m0_ctx, include_banned=True)
    spam_sources = [s for s in all_t3_r0 if "某自媒体观点" in s.title]
    assert len(spam_sources) == 1
    assert spam_sources[0].verification_status == VerificationStatus.FAILED
    assert "CITATION_VERIFICATION_FAILED" in spam_sources[0].tags
    spam_id = spam_sources[0].source_id
    initial_source_count = len(all_t3_r0)

    # ---- Phase B: Human REVISE triggers Delta Search (bundled parking/service cost) ----
    res1 = await pipeline.submit_human_feedback(
        HumanRevisionPatch(
            decision=HAGDecision.REVISE,
            delta_search_queries=["停车费 综合费用 bundled cost"],
            freeform_notes="补充调研车主是否将电价、服务费、停车费打包为综合费用",
        ),
        current_year=2026,
    )
    assert res1.status == "AWAITING_HAG"
    assert res1.revision_rounds == 1
    all_t3_r1 = kb.t3.list_sources(m0_ctx, include_banned=True)
    assert len(all_t3_r1) == initial_source_count + 1
    assert any("Bundled Cost Perception" in s.title for s in all_t3_r1)

    # ---- Phase C: Human APPROVE with merge + slot confirmation + ban spam + upload CSV ----
    private_csv = tmp_path / "private_ev_2000.csv"
    rows = ["respondent_id,total_cost,fast_power,availability_queue,choice"] + [
        f"{i},1.45,120,0.8,station_A" for i in range(1, 2001)
    ]
    private_csv.write_text("\n".join(rows), encoding="utf-8")

    res_final = await pipeline.submit_human_feedback(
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
                    description="合并电价、服务费与停车费",
                )
            ],
            add_variables=[
                VariableNode(
                    node_id="soc_urgency",
                    name="剩余电量SOC紧迫度",
                    role=VariableRole.LATENT_MODERATOR,
                )
            ],
            ban_source_ids=[spam_id],
            upload_dataset_paths=[str(private_csv)],
            freeform_notes="2000份一二线私家车主原始调研CSV",
        ),
        current_year=2026,
    )

    assert res_final.status == "APPROVED_READY_FOR_M1"
    assert res_final.charter is not None
    assert res_final.kb_v0_snapshot is not None
    assert res_final.charter.kb_v0_hash == res_final.kb_v0_snapshot.content_hash
    assert len(res_final.charter.attached_dataset_ids) == 1

    # Verify T0 is now immutable
    with pytest.raises(ImmutableHardCoreError):
        kb.t0.set_scope(m0_ctx, res_final.charter.scope)

    # Verify merged node exists and source nodes deactivated in T1
    anchor_ctx = CallerContext(role=ModuleRole.ANCHOR)
    t1_final = kb.t1.replay(anchor_ctx)
    active_ids = {n.node_id for n in t1_final.active_nodes()}
    assert "total_cost" in active_ids
    assert "soc_urgency" in active_ids
    assert not ({"electricity_price", "service_fee", "parking_fee"} & active_ids)

    # Verify banned spam source is retained in audit table with BANNED_BY_HUMAN but excluded from active list
    assert all(s.source_id != spam_id for s in kb.t3.list_sources(anchor_ctx, include_banned=False))
    spam_after = [s for s in kb.t3.list_sources(anchor_ctx, include_banned=True) if s.source_id == spam_id][0]
    assert BANNED_TAG in spam_after.tags

    # Verify private CSV mounted in ReadOnlyDataVault with 2000 rows & SHA-256 verified
    m4_ctx = CallerContext(role=ModuleRole.M4)
    ds_id = res_final.charter.attached_dataset_ids[0]
    vault_entries = kb.vault.list_entries(anchor_ctx)
    assert vault_entries[0].row_count == 2000
    assert kb.vault.get_verified_path(m4_ctx, ds_id).exists()

    # Verify M0-5 M0_Alignment_Diff persisted in MetaTraceStore
    diff = res_final.alignment_diff
    assert diff is not None
    assert diff.revision_rounds == 1
    assert "soc_urgency" in diff.v_add
    assert len(diff.v_merge) == 1 and diff.v_merge[0].merged_into == "total_cost"
    assert spam_id in diff.s_ban
    assert ds_id in diff.s_upload
    assert 0.0 < diff.alignment_f1 <= 1.0
    assert len(traces.list_m0_diffs("proj_ev_golden")) == 1

    # Verify entire immutable hash-chained ledger integrity
    integrity = kb.ledger.verify_chain_integrity()
    assert integrity.ok is True
    assert integrity.total_events > 20


@pytest.mark.asyncio
async def test_m0_hag_stop_branch_generates_exploratory_report(tmp_path: Path) -> None:
    gw, _, _ = _build_ev_mock_gateway()
    router = CompositeSearchRouter([MockCorpusSearchProvider.from_json_file(FIXTURE_PATH)])
    kb = KnowledgeBase("proj_ev_stop", tmp_path / "proj_ev_stop")
    evolve_db = tmp_path / "meta_stop.sqlite3"
    pipeline = M0ColdStartPipeline(
        citation_verifier=CitationVerifier(online=False),
        kb=kb,
        llm=gw,
        search_router=router,
        evolve_registry=EvolveBlockRegistry(evolve_db),
        trace_store=MetaTraceStore(evolve_db),
    )

    await pipeline.start("影响新能源车主选择充电桩的原因有哪些，占比是多少？", current_year=2026)
    res_stop = await pipeline.submit_human_feedback(HumanRevisionPatch(decision=HAGDecision.STOP))
    assert res_stop.status == "STOPPED_WITH_REPORT"
    assert res_stop.exploratory_report_md is not None
    assert "探索性证据综合报告" in res_stop.exploratory_report_md
    assert kb.t0.is_locked() is False
    assert (kb.project_dir / "exploratory_evidence_report.md").exists()


def test_cli_help_smoke() -> None:
    runner = CliRunner()
    r1 = runner.invoke(cli_app, ["--help"])
    assert r1.exit_code == 0
    assert "m0" in r1.stdout and "kb" in r1.stdout
    r2 = runner.invoke(cli_app, ["m0", "--help"])
    assert r2.exit_code == 0
    assert "start" in r2.stdout


def test_cli_workspace_review_and_loop_share_the_workbench_journal(tmp_path, monkeypatch, formal_api, choice_csv):
    from fastapi.testclient import TestClient
    from rsi.m2 import ReviewRequiredError
    from rsi.ui.runs import RunJournal
    from rsi.ui.server import create_app

    data_dir, workspace = tmp_path / "state", tmp_path / "research"
    monkeypatch.setenv("RSI_DATA_DIR", str(data_dir))
    dataset = tmp_path / "choices.csv"
    dataset.write_bytes(choice_csv)
    runner = CliRunner()
    pid = "cli_research"
    started = runner.invoke(cli_app, ["m0", "start", "Study charging-station choice", "--project", pid,
                                      "--workspace", str(workspace), "--non-interactive"])
    assert started.exit_code == 0, (started.output, started.exception)
    client = TestClient(create_app(data_dir=data_dir))
    def runs():
        response = client.get("/api/runs", params={"project_id": pid})
        assert response.status_code == 200
        return response.json()["runs"]
    first = runs()[0]
    assert first["kind"] == "m0" and first["run_id"] in started.output
    assert (workspace / "runs" / f"{first['run_id']}.json").is_file()

    # HTTP callers cannot ask the server to open a host path. The local HAG command can submit that user's file.
    patch = HumanRevisionPatch(decision=HAGDecision.APPROVE, upload_dataset_paths=[str(dataset)],
                               selected_slots={"empirical_channel": "OFFLINE_DATA_QUERY"})
    web_feedback = client.post(f"/api/projects/{pid}/m0/feedback", json={"patch": patch.model_dump(mode="json")})
    assert web_feedback.status_code == 422
    monkeypatch.setattr("rsi.cli.main._prompt_human_patch", lambda package: patch)
    reviewed = runner.invoke(cli_app, ["m0", "review", pid])
    assert reviewed.exit_code == 0, (reviewed.output, reviewed.exception)
    assert [item["kind"] for item in runs()] == ["feedback", "m0"]

    # A CLI cannot launch another research writer while the workbench is already using this project.
    with RunJournal(data_dir).lease(pid):
        busy = runner.invoke(cli_app, ["loop", "run", pid, "--budget", "15"])
    assert busy.exit_code == 1 and len(runs()) == 2

    completed = runner.invoke(cli_app, ["loop", "run", pid, "--budget", "15"])
    assert completed.exit_code == 0, (completed.output, completed.exception)
    record = client.get("/api/runs/" + runs()[0]["run_id"]).json()["run"]
    assert record["result"]["latest_telemetry"]["metrics"]["data_source"] == "real_uploaded_csv"
    assert record["result"]["budget_remaining"] == 0
    assert record["result"]["latest_audit"]["explanation_markdown"] and record["run_id"] in completed.output
    assert {"M1", "M2", "M3", "M4", "M5"} <= {event["stage"] for event in record["events"]}
    hset_id = record["result"]["latest_preregistration"]["hypothesis_set"]["hypothesis_set_id"]
    objective_id = record["result"]["latest_objective"]["objective_id"]

    async def pending_review(self, config, *, on_progress, on_detail):
        assert config.resume_hypothesis_set_id == hset_id or config.resume_objective_id == objective_id
        raise ReviewRequiredError("Revision required: unresolved threshold.")
    monkeypatch.setattr("rsi.ui.server.InnerLoopOrchestrator.run", pending_review)
    paused = runner.invoke(cli_app, ["loop", "run", pid])
    assert paused.exit_code == 0 and "unresolved threshold" in paused.output
    explicit = runner.invoke(cli_app, ["loop", "run", pid, "--hypotheses", hset_id])
    assert explicit.exit_code == 0 and "unresolved threshold" in explicit.output
    last = runs()[0]
    saved = json.loads((workspace / "runs" / f"{last['run_id']}.json").read_text(encoding="utf-8"))
    assert saved["status"] == "needs_revision" and saved["parameters"]["resume_hypothesis_set_id"] == hset_id
    explicit_goal = runner.invoke(cli_app, ["loop", "run", pid, "--objective", objective_id])
    assert explicit_goal.exit_code == 0 and "unresolved threshold" in explicit_goal.output
    assert client.get("/api/runs/" + runs()[0]["run_id"]).json()["run"]["parameters"]["resume_objective_id"] == objective_id

    async def unavailable(self, config, *, on_progress, on_detail):
        raise ConnectionError("Test provider unavailable")
    monkeypatch.setattr("rsi.ui.server.InnerLoopOrchestrator.run", unavailable)
    failed = runner.invoke(cli_app, ["loop", "run", pid])
    assert failed.exit_code == 1 and "Test provider unavailable" in failed.output
    assert runs()[0]["status"] == "failed"
    assert runner.invoke(cli_app, ["loop", "run", "missing_project"]).exit_code == 1
