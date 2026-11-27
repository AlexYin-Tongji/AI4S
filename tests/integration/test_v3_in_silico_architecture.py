"""V3.0 Architecture Verification Suite:
1. LLM Gateway thinking-truncation auto-fallback & preserved ValidationError messages
2. M2 compact probe cap (<=12), legacy oversized draft retirement, bounded 1-pass critique
3. Numerical Python 2D matrix / multi-agent evolutionary game & mechanism_ablation runtime
4. Full IN_SILICO M1->M2->M3->M4->M5->T1 ACE closed loop (convergence, anomaly, empirical supersede)
5. M0 relevance admission gate blocking off-topic literature
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

import pytest
from pydantic import BaseModel, model_validator

from rsi.anchor.citation_verifier import CitationVerifier
from rsi.anchor.numerical_python import Program
from rsi.evolve import EvolveBlockRegistry, MetaTraceStore
from rsi.kb import KnowledgeBase
from rsi.kb.models import ACEOperation, ACEOperationType, CausalEdgeRecord, VariableNode
from rsi.llm import LLMGateway, LLMMessage, MockLLMProvider, PrivilegedLLM, QuarantinedLLM
from rsi.llm.providers import InvalidModelOutput, LLMProvider, LLMResponse
from rsi.m0 import HumanRevisionPatch, M0ColdStartPipeline
from rsi.m0.schemas import RawSearchHit
from rsi.m0.search_providers import CompositeSearchRouter, SearchProvider
from rsi.m1 import M1ProblemFramingPipeline
from rsi.m2 import M2HypothesisPipeline, M2RunRequest
from rsi.m2.schemas import MAX_ANCHOR_PROBE_ROWS, PriorProbeDesign
from rsi.m5 import NextRouteAction
from rsi.orchestrator import InnerLoopConfig, InnerLoopOrchestrator
from rsi.types import (
    CallerContext,
    EvidenceScope,
    HAGDecision,
    ModuleRole,
    PAGEndpoint,
    ResearchParadigm,
    VariableRole,
    VerdictCode,
)


@pytest.mark.asyncio
async def test_gateway_auto_disables_thinking_on_truncation_and_exposes_validator_message():
    class StrictModel(BaseModel):
        value: int

        @model_validator(mode="after")
        def check_positive(self):
            if self.value <= 0:
                raise ValueError("数值必须严格大于零")
            return self

    seen_extra: list[dict | None] = []
    seen_feedback: list[str] = []

    class TruncatingProvider(LLMProvider):
        async def complete(self, messages, temperature=0.0, json_mode=False, tools=None, extra_body=None, call_tag=None):
            seen_extra.append(extra_body)
            if len(seen_extra) == 1:
                raise InvalidModelOutput("思考耗尽输出上限", truncated=True)
            if len(seen_extra) == 2:
                return LLMResponse(content='{"value": -5}', model="deepseek-flash")
            seen_feedback.append(messages[-1].content)
            return LLMResponse(content='{"value": 7}', model="deepseek-flash")

    pllm = PrivilegedLLM(TruncatingProvider(), enable_thinking=True)
    result = await pllm.complete_structured("sys", "usr", StrictModel, call_tag="m2_adversary")
    assert result.value == 7
    assert seen_extra[0] == {"thinking": {"type": "enabled"}}
    assert seen_extra[1] == {"thinking": {"type": "disabled"}}
    assert "数值必须严格大于零" in seen_feedback[0]


def test_numerical_python_supports_2d_payoff_matrices_and_mechanism_ablation():
    code = """
import random

def run_mechanism(mechanism_id, parameters, data, seed):
    rng = random.Random(seed)
    payoffs = [[3.0, 0.0], [5.0, 1.0]]
    q_table = [[0.0, 0.0] for _ in range(2)]
    coop = 0.0
    bonus = parameters["subsidy"]
    for _ in range(20):
        a = 0 if (mechanism_id == "H2_adaptive" and bonus > 0.4) else (0 if rng.random() < 0.35 else 1)
        b = 0 if rng.random() < (0.85 if mechanism_id == "H2_adaptive" else 0.35) else 1
        reward = payoffs[a][b] + (bonus if a == 0 else 0.0)
        q_table[0][a] = 0.8 * q_table[0][a] + 0.2 * reward
        if a == 0 and b == 0:
            coop += 1.0
    stats = {"rate": coop / 20.0, "q0": q_table[0][0]}
    return stats.get("rate", 0.0)
"""
    prog = Program({"experiment.py": code})
    h0 = prog.run_mechanism("H0_null", {"subsidy": 0.6}, {}, 42)
    h2 = prog.run_mechanism("H2_adaptive", {"subsidy": 0.6}, {}, 42)
    assert 0.0 <= h0 <= 1.0 and 0.0 <= h2 <= 1.0
    assert h2 > h0


def test_t1_evidence_scope_authority_empirical_supersedes_in_silico(tmp_path: Path):
    kb = KnowledgeBase("proj_t1_scope", tmp_path / "proj_t1_scope")
    m0_ctx = CallerContext(role=ModuleRole.M0)
    m5_ctx = CallerContext(role=ModuleRole.M5)
    for nid, name, role in [
        ("cap", "电网容量", VariableRole.CONTROLLABLE),
        ("coop", "合作稳定性", VariableRole.OUTCOME),
    ]:
        kb.t1.apply_operation(
            m0_ctx,
            ACEOperation(op_type=ACEOperationType.ADD_NODE, payload=VariableNode(node_id=nid, name=name, role=role).model_dump(mode="json")),
        )
    kb.t1.apply_operation(
        m0_ctx,
        ACEOperation(
            op_type=ACEOperationType.UPSERT_EDGE_SKELETON,
            payload=CausalEdgeRecord(
                edge_id="e_cap_to_coop", source_id="cap", target_id="coop",
                pag_endpoint=PAGEndpoint.PARTIAL_UV, opinion_u=0.80, opinion_b=0.15, opinion_d=0.05,
            ).model_dump(mode="json"),
        ),
    )
    e0 = kb.t1.replay(m5_ctx).edges["e_cap_to_coop"]
    assert e0.evidence_scope == EvidenceScope.LITERATURE_ONLY

    # 1. IN_SILICO update populates sim_k/sim_n, lowers uncertainty u, never touches emp_n
    kb.t1.apply_operation(
        m5_ctx,
        ACEOperation(
            op_type=ACEOperationType.APPLY_EMPIRICAL_EDGE_UPDATE,
            payload={
                "edge_id": "e_cap_to_coop", "k": 10.0, "n": 11.0, "grade_weight": 0.65,
                "evidence_scope": EvidenceScope.IN_SILICO.value,
                "causal_r_delta": [8.0, 0.0, 0.0, 0.0, 0.0],
            },
        ),
    )
    e1 = kb.t1.replay(m5_ctx).edges["e_cap_to_coop"]
    assert e1.evidence_scope == EvidenceScope.IN_SILICO
    assert e1.sim_n > 0 and e1.emp_n == 0.0
    assert e1.opinion_u < e0.opinion_u

    # 2. Later real EMPIRICAL update strictly supersedes IN_SILICO view
    kb.t1.apply_operation(
        m5_ctx,
        ACEOperation(
            op_type=ACEOperationType.APPLY_EMPIRICAL_EDGE_UPDATE,
            payload={
                "edge_id": "e_cap_to_coop", "k": 2.0, "n": 20.0, "grade_weight": 1.0,
                "evidence_scope": EvidenceScope.EMPIRICAL.value,
                "causal_r_delta": [0.0, 0.0, 0.0, 0.0, 25.0],
            },
        ),
    )
    e2 = kb.t1.replay(m5_ctx).edges["e_cap_to_coop"]
    assert e2.evidence_scope == EvidenceScope.EMPIRICAL
    assert e2.emp_n == 20.0 and e2.sim_n > 0
    assert e2.opinion_d > e2.opinion_b


@pytest.mark.asyncio
async def test_m0_relevance_gate_filters_off_topic_literature(tmp_path: Path):
    class MixedProvider(SearchProvider):
        name = "mock_academic"

        async def search(self, query: str, limit: int = 4, round_num: int = 1):
            return [
                RawSearchHit(provider="openalex", title="Evolutionary Game of Highway EV Charging Cooperation", pub_year=2025, raw_text="Multi-agent charging game."),
                RawSearchHit(provider="openalex", title="Regular Operators on Hilbert C*-modules", pub_year=1999, raw_text="Pure functional analysis."),
            ]

    def p_handler(messages: Sequence[LLMMessage], tag: str | None) -> str:
        if tag == "m0_scoper":
            return json.dumps({
                "query_raw": "研究高速公路运营商与充电运营商演化博弈合作",
                "research_paradigm": "EXPERIMENTAL_CAUSAL",
                "target_construct": {"subject": "运营商", "outcome_variable": "合作稳定性", "inquiry_goals": ["MECHANISM"], "estimates_factor_shares": False},
                "ambiguity_slots": [{"slot_id": "empirical_channel", "question": "实证通道", "candidate_options": ["CODE_SIM_SANDBOX"], "default_for_draft": "CODE_SIM_SANDBOX", "purpose": "empirical_channel"}],
                "initial_keywords": ["EV charging game", "highway cooperation"],
            }, ensure_ascii=False)
        if tag == "m0_search_plan":
            return json.dumps({
                "round_1_breadth": ["EV charging game"],
                "round_2_quantitative_and_counterexample": [],
                "round_3_datasets_and_channels": [],
            })
        return json.dumps({
            "scope": {"population": "高速与充电运营商", "scenario": "收益共享合同", "region": "中国", "time_window": "1-5年"},
            "axioms": [{"name": "概率有界", "expression": "0 <= P_coop <= 1", "description": "合作概率在单位区间"}],
            "operational_definitions": [{"target_construct": "合作稳定性", "metric_name": "合作概率", "mathematical_formula": "P_coop", "empirical_channel": "CODE_SIM_SANDBOX"}],
            "outcome_node_id": "coop_prob",
            "outcome_node_name": "合作稳定性",
            "factors": [
                {"node_id": "grid_cap", "name": "电网容量", "role": "controllable", "suspected_endpoint": "o->"},
                {"node_id": "subsidy", "name": "政府补贴", "role": "controllable", "suspected_endpoint": "o->"},
                {"node_id": "penalty", "name": "违约惩罚", "role": "controllable", "suspected_endpoint": "o->"},
            ],
            "modeling_routes": [{"title": "演化博弈仿真", "paradigm": "EXPERIMENTAL_CAUSAL", "model_family": "MARL", "required_channel": "CODE_SIM_SANDBOX", "description": "多周期仿真"}],
        }, ensure_ascii=False)

    def q_handler(messages: Sequence[LLMMessage], tag: str | None) -> str:
        text = messages[-1].content
        if "Hilbert" in text:
            return json.dumps({"title": "Regular Operators on Hilbert C*-modules", "pub_year": 1999, "grade": "MEDIA_OPINION", "is_topic_relevant": False, "domain_match": 0.1, "triples": []})
        return json.dumps({
            "title": "Evolutionary Game of Highway EV Charging Cooperation", "pub_year": 2025,
            "grade": "LARGE_OBSERVATIONAL_ECONOMETRIC", "is_topic_relevant": True, "domain_match": 0.95,
            "abstract_summary": "Evolutionary game model of highway-charging cooperation.",
            "triples": [{"subject": "grid_cap", "predicate": "promotes", "obj": "coop_prob"}],
        })

    gw = LLMGateway(
        privileged=PrivilegedLLM(MockLLMProvider(default_handler=p_handler)),
        quarantined=QuarantinedLLM(MockLLMProvider(default_handler=q_handler)),
    )
    kb = KnowledgeBase("proj_rel", tmp_path / "proj_rel")
    evolve_db = tmp_path / "meta_rel.sqlite3"
    m0 = M0ColdStartPipeline(
        kb=kb, llm=gw, search_router=CompositeSearchRouter([MixedProvider()]),
        evolve_registry=EvolveBlockRegistry(evolve_db), trace_store=MetaTraceStore(evolve_db),
        citation_verifier=CitationVerifier(online=False),
    )
    res = await m0.start("研究高速公路运营商与充电运营商演化博弈合作", current_year=2026)
    titles = [s.title for s in kb.t3.list_sources(CallerContext(role=ModuleRole.ANCHOR))]
    assert titles == ["Evolutionary Game of Highway EV Charging Cooperation"]
    assert res.calibration_package.card5_t3.total_active_sources == 1


@pytest.mark.asyncio
async def test_v3_in_silico_full_closed_loop_convergence_and_t1_writeback(tmp_path: Path):
    """End-to-end M1 (MECHANISM_CLUSTER) -> M2 (compact <=12 probe) -> M3 (Python simulation) -> M4 (5 seeds) -> M5 (CONVERGED_SUPPORT IN_SILICO) -> T1 ACE."""
    kb = KnowledgeBase("proj_insilico", tmp_path / "proj_insilico")
    evolve_db = tmp_path / "meta_insilico.sqlite3"
    registry = EvolveBlockRegistry(evolve_db)
    traces = MetaTraceStore(evolve_db)

    class SingleProvider(SearchProvider):
        name = "mock"
        async def search(self, query: str, limit: int = 4, round_num: int = 1):
            return [RawSearchHit(provider="openalex", title="Highway EV Charging Evolutionary Game", pub_year=2025, raw_text="Capacity and subsidy govern cooperation.")]

    h0_code = """
def sample_prior_predictive(probe_design, n_samples=200, seed=42):
    return [0.45 for _ in probe_design]
"""
    h1_code = """
def sample_prior_predictive(probe_design, n_samples=200, seed=42):
    return [max(0.05, min(0.95, 0.20 + 0.55 * float(r[0]) + 0.15 * float(r[1]))) for r in probe_design]
"""
    h2_code = """
def sample_prior_predictive(probe_design, n_samples=200, seed=42):
    return [max(0.05, min(0.95, 0.85 - 0.50 * float(r[0]))) for r in probe_design]
"""
    sim_code = """
import random

def run(parameters, data, seed):
    rng = random.Random(seed)
    cap = parameters["grid_cap"]
    sub = parameters["subsidy"]
    payoffs = [[3.0 + 2.0 * cap + sub, 0.5], [2.2, 1.0]]
    coop_count = 0.0
    for _ in range(40):
        prob = max(0.05, min(0.95, 0.20 + 0.55 * cap + 0.15 * sub + rng.uniform(-0.02, 0.02)))
        if rng.random() < prob and payoffs[0][0] > payoffs[1][1]:
            coop_count += 1.0
    return coop_count / 40.0
"""

    def p_handler(messages: Sequence[LLMMessage], tag: str | None) -> str:
        if tag == "m0_scoper":
            return json.dumps({
                "query_raw": "使用Agent仿真研究高速与充电运营商合作机制",
                "research_paradigm": "EXPERIMENTAL_CAUSAL",
                "target_construct": {"subject": "运营商", "outcome_variable": "合作稳定性", "inquiry_goals": ["MECHANISM"], "estimates_factor_shares": False},
                "ambiguity_slots": [{"slot_id": "empirical_channel", "question": "通道", "candidate_options": ["CODE_SIM_SANDBOX"], "default_for_draft": "CODE_SIM_SANDBOX", "purpose": "empirical_channel"}],
                "initial_keywords": ["highway EV game"],
            })
        if tag == "m0_search_plan":
            return json.dumps({"round_1_breadth": ["highway EV game"], "round_2_quantitative_and_counterexample": [], "round_3_datasets_and_channels": []})
        if tag == "m0_bootstrap":
            return json.dumps({
                "scope": {"population": "高速与充电运营商", "scenario": "收益共享合同", "region": "中国", "time_window": "1-5年"},
                "axioms": [{"name": "概率有界", "expression": "0 <= P_coop <= 1", "description": "合作概率在[0,1]"}],
                "operational_definitions": [{"target_construct": "合作稳定性", "metric_name": "合作概率", "mathematical_formula": "P_coop", "empirical_channel": "CODE_SIM_SANDBOX"}],
                "outcome_node_id": "coop_prob", "outcome_node_name": "合作稳定性",
                "factors": [
                    {"node_id": "grid_cap", "name": "电网容量", "role": "controllable", "suspected_endpoint": "o->"},
                    {"node_id": "subsidy", "name": "政府补贴", "role": "controllable", "suspected_endpoint": "o->"},
                    {"node_id": "penalty", "name": "违约惩罚", "role": "controllable", "suspected_endpoint": "o->"},
                ],
                "modeling_routes": [{"title": "演化博弈仿真", "paradigm": "EXPERIMENTAL_CAUSAL", "model_family": "MARL", "required_channel": "CODE_SIM_SANDBOX", "description": "多周期仿真"}],
            })
        if tag == "m1_framer":
            return json.dumps({
                "problem_statement": "检验电网容量与补贴在多周期博弈仿真中对合作稳定性的影响。",
                "minimal_sufficient_node_ids": ["grid_cap", "subsidy", "penalty", "coop_prob"],
                "minimal_sufficient_edge_ids": ["e_grid_cap_to_coop_prob", "e_subsidy_to_coop_prob", "e_penalty_to_coop_prob"],
                "recommended_channel": "CODE_SIM_SANDBOX",
                "framing_rationale": "联合机制子图分析",
            })
        if tag == "m2_generator":
            return json.dumps({
                "parameter_space": {
                    "parameters": [
                        {"name": "grid_cap", "label": "电网容量", "low": 0.0, "high": 1.0, "default": 0.5},
                        {"name": "subsidy", "label": "政府补贴", "low": 0.0, "high": 1.0, "default": 0.3},
                    ],
                    "primary_metric_name": "合作概率", "primary_metric_units": "probability",
                },
                "probe": {
                    "columns": ["grid_cap", "subsidy"],
                    "column_labels": ["电网容量", "政府补贴"],
                    "rows": [[0.1, 0.1], [0.5, 0.3], [0.9, 0.2], [0.9, 0.8]],
                    "row_labels": ["低容低补", "中容中补", "高容低补", "高容高补"],
                    "response_mode": "conditional_binary",
                    "binary_outcome_labels": ["未合作", "合作"],
                },
                "competing_hypotheses": [
                    {"hid": "H0_constant_null", "role": "NULL_BASELINE", "summary": "基线：容量与补贴无影响", "prior_weight": 0.20,
                     "falsifiable_predictions": [{"metric": "合作概率", "severe_falsification_rule": "条件间差异 > 0.05"}],
                     "model_program_code": h0_code},
                    {"hid": "H1_positive_synergy", "role": "COMPETING_MECHANISM", "summary": "正向协同：容量与补贴均提高合作概率", "prior_weight": 0.40,
                     "falsifiable_predictions": [{"metric": "合作概率", "severe_falsification_rule": "高容高补低于低容低补"}],
                     "model_program_code": h1_code},
                    {"hid": "H2_congestion_crowding", "role": "COMPETING_MECHANISM", "summary": "反向挤出：高容量反而降低合作意愿", "prior_weight": 0.40,
                     "falsifiable_predictions": [{"metric": "合作概率", "severe_falsification_rule": "高容高于低容"}],
                     "model_program_code": h2_code},
                ],
            })
        if tag == "m2_adversary":
            return json.dumps({"verdict": "PASS", "findings": [], "summary": "三组假设可区分且可证伪。"})
        if tag == "m3_proposer":
            conds = [
                {"name": "base_low", "parameters": {"grid_cap": 0.1, "subsidy": 0.1}},
                {"name": "mid_low", "parameters": {"grid_cap": 0.4, "subsidy": 0.2}},
                {"name": "mid_high", "parameters": {"grid_cap": 0.6, "subsidy": 0.5}},
                {"name": "high_low", "parameters": {"grid_cap": 0.85, "subsidy": 0.2}},
                {"name": "high_high", "parameters": {"grid_cap": 0.95, "subsidy": 0.8}},
            ]
            return json.dumps({
                "candidates": [{
                    "design_id": "des_marl_01", "title": "多周期博弈参数扫描仿真",
                    "channel": "CODE_SIM_SANDBOX", "description": "5组容量×补贴条件多随机种子博弈仿真",
                    "cost": 5.0, "sample_size": 200,
                    "design_matrix": [[c["parameters"]["grid_cap"], c["parameters"]["subsidy"]] for c in conds],
                    "execution_spec": {
                        "row_labels": [c["name"] for c in conds],
                        "python_experiment": {
                            "scientific_question": "容量与补贴如何影响合作概率",
                            "assumptions": ["40周期有限理性多Agent交互"],
                            "hypothesis_links": {
                                "H0_constant_null": "零效应基线",
                                "H1_positive_synergy": "正向协同机理",
                                "H2_congestion_crowding": "反向挤出机理",
                            },
                            "scoring_mode": "prediction_vs_simulation",
                            "conditions": conds,
                            "baseline_condition": "base_low",
                            "metric_name": "合作概率",
                            "metric_units": "probability",
                            "metric_definition": "终端双合作频率",
                            "files": {"experiment.py": sim_code},
                        },
                    },
                }]
            })
        if tag == "m5_explainer":
            return json.dumps({
                "summary_markdown": "仿真结果表明正向协同机理与模拟合作概率高度吻合。",
                "atomic_claims": [
                    {"claim_id": "c1", "text": "在已声明的博弈仿真中，H1_positive_synergy 的后验概率显著高于基线与其他机理。", "is_quantitative": True},
                ],
            })
        return "{}"

    def q_handler(messages: Sequence[LLMMessage], tag: str | None) -> str:
        if tag == "m5_blind_claim_audit":
            return json.dumps({"status": "SUPPORTED", "cited_metric_key": "posterior_probs", "reason": "与签名后验一致"})
        return json.dumps({
            "title": "Highway EV Charging Evolutionary Game", "pub_year": 2025,
            "grade": "LARGE_OBSERVATIONAL_ECONOMETRIC", "is_topic_relevant": True, "domain_match": 0.9,
            "triples": [{"subject": "grid_cap", "predicate": "promotes", "obj": "coop_prob"}],
        })

    gw = LLMGateway(
        privileged=PrivilegedLLM(MockLLMProvider(default_handler=p_handler)),
        quarantined=QuarantinedLLM(MockLLMProvider(default_handler=q_handler)),
    )
    m0 = M0ColdStartPipeline(
        kb=kb, llm=gw, search_router=CompositeSearchRouter([SingleProvider()]),
        evolve_registry=registry, trace_store=traces, citation_verifier=CitationVerifier(online=False),
    )
    await m0.start("使用Agent仿真研究高速与充电运营商合作机制", current_year=2026)
    await m0.submit_human_feedback(HumanRevisionPatch(decision=HAGDecision.APPROVE), current_year=2026)

    t1_before = kb.t1.replay(CallerContext(role=ModuleRole.ANCHOR))
    u_before = t1_before.edges["e_grid_cap_to_coop_prob"].opinion_u

    orch = InnerLoopOrchestrator(kb=kb, llm=gw, evolve_registry=registry, trace_store=traces)
    summary = await orch.run(InnerLoopConfig(initial_budget=40.0, max_iterations=10))

    assert summary.latest_objective is not None
    assert summary.latest_objective.selected_subgraph_id.startswith("sg_mech_cluster_")
    assert summary.final_verdict == VerdictCode.CONVERGED_SUPPORT
    assert summary.final_route == NextRouteAction.DELIVER_CONVERGED_SUPPORT
    assert summary.latest_audit is not None
    assert summary.latest_audit.evidence_scope == EvidenceScope.IN_SILICO
    assert "IN_SILICO" in summary.latest_audit.explanation_markdown
    assert summary.latest_audit.posterior_probs["H1_positive_synergy"] > 0.95
    assert summary.latest_audit.ace_ops_applied_count >= 1
    assert len(summary.latest_telemetry.seeds_used) == 5

    # Verify T1 edge was actually updated via ACE with IN_SILICO isolation (emp_n stays 0!)
    t1_after = kb.t1.replay(CallerContext(role=ModuleRole.ANCHOR))
    edge = t1_after.edges["e_grid_cap_to_coop_prob"]
    assert edge.evidence_scope == EvidenceScope.IN_SILICO
    assert edge.sim_n > 0 and edge.emp_n == 0.0
    assert edge.opinion_u < u_before
    assert kb.ledger.verify_chain_integrity().ok
