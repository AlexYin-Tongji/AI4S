"""Comprehensive unit & API tests for V3 CS-First Knowledge Base redesign."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

import pytest
from fastapi.testclient import TestClient

from rsi.anchor.citation_verifier import CitationVerifier
from rsi.anchor.math_engine import (
    compute_cs_empirical_evidence_strength,
    compute_cs_literature_evidence,
    evaluate_pag_edge_math,
)
from rsi.kb import (
    ACEOperation,
    ACEOperationType,
    CanonicalTerm,
    CausalEdgeRecord,
    ClaimRef,
    EvalAnchor,
    EvidenceClaimTriple,
    ExperimentRef,
    HardCoreAxiom,
    HypothesisCard,
    KnowledgeBase,
    LiteratureSource,
    PAGPatchProposal,
    ParameterCluster,
    ProvenanceBundle,
    ResearchIssue,
    ResearchScope,
    VariableNode,
)
from rsi.llm import LLMGateway, LLMMessage, MockLLMProvider, PrivilegedLLM, QuarantinedLLM
from rsi.m0 import (
    AutonomousLiteratureTool,
    CompositeSearchRouter,
    FullTextPaperFetcher,
    MockCorpusSearchProvider,
)
from rsi.m0.literature_tool import strip_html_to_sections
from rsi.m0.prompts import M0_QLLM_EXTRACT_INSTRUCTION
from rsi.types import (
    CallerContext,
    ClaimType,
    EffectSign,
    EvidenceScope,
    HypothesisStatus,
    IssueKind,
    IssueStatus,
    ModuleRole,
    PAGEndpoint,
    PremiseType,
    ReadingDepth,
    RelationKind,
    ResearchParadigm,
    SourceTier,
    VariableRole,
    VerificationStatus,
)
from rsi.ui.server import create_app


def test_t0_glossary_compiled_prompt_and_versioned_charter(tmp_path: Path) -> None:
    kb = KnowledgeBase("proj_cs_t0", tmp_path / "proj_cs_t0")
    m0 = CallerContext(role=ModuleRole.M0)
    anchor_ok = CallerContext(role=ModuleRole.ANCHOR, hag_approval_token="hag_v1")

    kb.t0.set_scope(
        m0,
        ResearchScope(population="7B-70B Transformer LLMs", scenario="Long-context decoding (>32K)", region="A100/H100"),
    )
    kb.t0.upsert_glossary_term(
        m0,
        CanonicalTerm(
            canonical_name="Sequence Length",
            symbol="L",
            definition="Total prompt + generated tokens in KV cache",
            aliases=["context_len", "seq_len", "T"],
        ),
    )
    kb.t0.upsert_axiom(
        m0,
        HardCoreAxiom(
            name="Decode Memory-Bandwidth Bound",
            expression="",
            description="Single-batch autoregressive decoding is bound by HBM bandwidth rather than FLOPs.",
            premise_type=PremiseType.SYSTEM_CONSTRAINT,
        ),
    )
    kb.t0.set_eval_anchor(
        m0,
        EvalAnchor(
            primary_metric="TPOT (ms/token)",
            guardrail_metrics=["LongBench accuracy drop <= 0.5%"],
            baseline_definition="FP16 FlashAttention-2",
            allowed_channels=["CODE_SIM_SANDBOX", "OFFLINE_DATA_QUERY"],
        ),
    )

    ch1, snap_v0 = kb.freeze_v0(anchor_ok, "KV-cache quantization impact on long-context LLM decoding", ResearchParadigm.EXPERIMENTAL_CAUSAL)
    assert ch1.version == 1
    assert "Sequence Length" in ch1.compiled_prompt_block
    assert "Decode Memory-Bandwidth Bound" in ch1.compiled_prompt_block
    assert "TPOT (ms/token)" in ch1.compiled_prompt_block
    assert set(snap_v0.layer_hashes.keys()) == {"t0", "t1", "t2", "t3", "vault"}

    # Issue human-signed Charter v2 without creating a new project
    snap_v2 = kb.freeze_epoch_snapshot(anchor_ok, label="KB_charter_v2")
    ch2 = kb.t0.revise_charter(
        ctx=anchor_ok,
        revision_reason="Extend regime to MoE architectures after paradigm anomaly",
        kb_snapshot_hash=snap_v2.content_hash,
        axioms=[
            *ch1.axioms,
            HardCoreAxiom(
                name="Fair Token Budget",
                description="All compared methods use identical calibration token budgets.",
                premise_type=PremiseType.EVAL_RULE,
            ),
        ],
    )
    assert ch2.version == 2
    assert ch2.supersedes_charter_id == ch1.charter_id
    assert len(kb.t0.list_charter_versions(anchor_ok)) == 2


def test_frozen_math_judge_pag_evolution_and_parameter_cluster_separation(tmp_path: Path) -> None:
    # Full-text vs abstract-only reading depth discounting
    _, d_full, _, ess_full = compute_cs_literature_evidence(SourceTier.PEER_REVIEWED, ReadingDepth.FULL_TEXT, 2025, 2026)
    _, d_abs, _, ess_abs = compute_cs_literature_evidence(SourceTier.PEER_REVIEWED, ReadingDepth.ABSTRACT_ONLY, 2025, 2026)
    assert d_full == 1.0 and d_abs == 0.35
    assert ess_full > ess_abs * 2.0

    # In-silico simulation can NEVER promote PAG endpoint to confirmed '->'
    sim_r, sim_s, sim_vec = compute_cs_empirical_evidence_strength(0.4, stability_score=0.95, n_replicates=5, supported=True, is_in_silico=True)
    verdict_sim = evaluate_pag_edge_math(
        alpha_lit=2.0, beta_lit=1.0, emp_k=0.0, emp_n=0.0, sim_k=sim_r, sim_n=sim_r + sim_s, causal_r_vec=sim_vec
    )
    assert verdict_sim["evidence_scope"] == EvidenceScope.IN_SILICO
    assert verdict_sim["pag_endpoint"] in (PAGEndpoint.PARTIAL_UV, PAGEndpoint.CIRCLE)
    assert verdict_sim["pag_endpoint"] != PAGEndpoint.DIRECTED_UV

    # Real empirical confirmation promotes to '->'
    emp_r, emp_s, emp_vec = compute_cs_empirical_evidence_strength(0.5, stability_score=0.95, n_replicates=10, supported=True, is_in_silico=False)
    verdict_emp = evaluate_pag_edge_math(
        alpha_lit=2.0, beta_lit=1.0, emp_k=emp_r, emp_n=emp_r + emp_s, causal_r_vec=emp_vec
    )
    assert verdict_emp["evidence_scope"] == EvidenceScope.EMPIRICAL
    assert verdict_emp["pag_endpoint"] == PAGEndpoint.DIRECTED_UV
    assert verdict_emp["opinion_u"] < 0.25

    # Verify ParameterCluster physically separates sim_counts from emp_counts
    kb = KnowledgeBase("proj_sep", tmp_path / "proj_sep")
    m0 = CallerContext(role=ModuleRole.M0)
    m5 = CallerContext(role=ModuleRole.M5)
    for nid, role in [("f1", VariableRole.DESIGN), ("f2", VariableRole.DESIGN), ("m1", VariableRole.METRIC)]:
        kb.t1.apply_operation(
            m0,
            ACEOperation(
                op_type=ACEOperationType.ADD_NODE,
                payload=VariableNode(node_id=nid, name=nid, role=role).model_dump(mode="json"),
            ),
        )
    kb.t1.apply_operation(
        m0,
        ACEOperation(
            op_type=ACEOperationType.UPSERT_PARAMETER_CLUSTER,
            payload=ParameterCluster(
                cluster_id="cl_sep",
                name="test",
                target_node_id="m1",
                factor_node_ids=["f1", "f2"],
                operationalization="RI",
                alpha_lit=[1.5, 1.5],
                emp_counts=[0.0, 0.0],
            ).model_dump(mode="json"),
        ),
    )
    kb.t1.apply_operation(
        m5,
        ACEOperation(
            op_type=ACEOperationType.APPLY_EMPIRICAL_PROPORTION_UPDATE,
            payload={"cluster_id": "cl_sep", "emp_counts_delta": [100.0, 0.0], "evidence_scope": "IN_SILICO"},
        ),
    )
    st_sim = kb.t1.replay(m5)
    assert st_sim.clusters["cl_sep"].evidence_scope == EvidenceScope.IN_SILICO
    assert st_sim.clusters["cl_sep"].emp_counts == [0.0, 0.0]
    assert st_sim.clusters["cl_sep"].sim_counts == [100.0, 0.0]

    # Now add real empirical counts: empirical overrides in-silico cleanly with zero contamination!
    kb.t1.apply_operation(
        m5,
        ACEOperation(
            op_type=ACEOperationType.APPLY_EMPIRICAL_PROPORTION_UPDATE,
            payload={"cluster_id": "cl_sep", "emp_counts_delta": [0.0, 20.0], "evidence_scope": "EMPIRICAL"},
        ),
    )
    st_emp = kb.t1.replay(m5)
    assert st_emp.clusters["cl_sep"].evidence_scope == EvidenceScope.EMPIRICAL
    assert st_emp.clusters["cl_sep"].emp_counts == [0.0, 20.0]
    assert st_emp.clusters["cl_sep"].posterior_proportions[1] > 0.80


def test_v3_simplified_t2_lineage_projector_and_bitemporal_diff(tmp_path: Path) -> None:
    kb = KnowledgeBase("proj_cs_full", tmp_path / "proj_cs_full")
    m0 = CallerContext(role=ModuleRole.M0)
    m2 = CallerContext(role=ModuleRole.M2)
    m5 = CallerContext(role=ModuleRole.M5)
    anchor = CallerContext(role=ModuleRole.ANCHOR, hag_approval_token="hag_cs_1")

    # 1. T3 PaperCard with full-text AtomicClaim + bilingual concept
    src = kb.t3.ingest_source(
        m0,
        LiteratureSource(
            source_id="src_kivi",
            title="KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache",
            pub_year=2024,
            venue="ICML",
            source_tier=SourceTier.PEER_REVIEWED,
            reading_depth=ReadingDepth.FULL_TEXT,
            quarantine_verified=True,
            problem_summary="KV cache memory dominates long-context decoding.",
            method_summary="Per-channel key quantization and per-token value quantization.",
            limitations=["Accuracy degrades on needle retrieval at 2-bit without residual buffer."],
            triples=[
                EvidenceClaimTriple(
                    triple_id="clm_kivi_1",
                    source_id="src_kivi",
                    subject="KV Cache Quantization",
                    predicate="reduces",
                    obj="Memory Bandwidth Pressure",
                    claim_type=ClaimType.ABLATION_GAIN,
                    statement="2-bit asymmetric KV quantization cuts KV memory by 2.6x and boosts throughput 2.35x.",
                    section="Experiments",
                    evidence_loc="Table 2 / Sec 4.2",
                    effect_direction=EffectSign.POSITIVE,
                    quote="KIVI reduces peak memory usage by 2.6x and achieves 2.35x-3.47x throughput.",
                    quantitative_summary="2.6x memory reduction, 2.35x throughput",
                )
            ],
        ),
    )

    # Bilingual recall: Chinese query recalls English KV cache paper!
    recalled = kb.t3.sparse_recall(CallerContext(role=ModuleRole.M1), "KV缓存 量化 显存带宽", top_k=3)
    assert recalled and recalled[0].source.source_id == src.source_id

    # 2. T1 multi-hop PAG (Design -> Mechanism -> Metric)
    for node in [
        VariableNode(node_id="kv_bits", name="KV 量化位宽", symbol="b_kv", role=VariableRole.DESIGN, aliases=["KV Cache Quantization"]),
        VariableNode(node_id="hbm_bw", name="显存带宽压力", symbol="P_hbm", role=VariableRole.MECHANISM),
        VariableNode(node_id="tpot", name="单 Token 生成延迟", symbol="TPOT", role=VariableRole.METRIC),
    ]:
        kb.t1.apply_operation(m0, ACEOperation(op_type=ACEOperationType.ADD_NODE, payload=node.model_dump(mode="json")))

    claim_ref = ClaimRef(paper_id=src.source_id, claim_id="clm_kivi_1", quote=src.triples[0].quote, evidence_loc="Table 2 / Sec 4.2")
    kb.t1.apply_operation(
        m0,
        ACEOperation(
            op_type=ACEOperationType.UPSERT_EDGE_SKELETON,
            payload=CausalEdgeRecord(
                edge_id="e_kv_to_hbm",
                source_id="kv_bits",
                target_id="hbm_bw",
                relation_kind=RelationKind.CAUSAL_EFFECT,
                effect_sign=EffectSign.NEGATIVE,
                supporting_source_ids=[src.source_id],
                claim_refs=[claim_ref],
                pag_endpoint=PAGEndpoint.PARTIAL_UV,
                opinion_u=0.60,
            ).model_dump(mode="json"),
        ),
    )
    kb.t1.apply_operation(
        m0,
        ACEOperation(
            op_type=ACEOperationType.UPSERT_EDGE_SKELETON,
            payload=CausalEdgeRecord(
                edge_id="e_hbm_to_tpot",
                source_id="hbm_bw",
                target_id="tpot",
                relation_kind=RelationKind.CAUSAL_EFFECT,
                effect_sign=EffectSign.POSITIVE,
                supporting_source_ids=[src.source_id],
                claim_refs=[claim_ref],
                pag_endpoint=PAGEndpoint.PARTIAL_UV,
                opinion_u=0.60,
            ).model_dump(mode="json"),
        ),
    )

    # 3. T0 + Freeze KB_v0
    kb.t0.set_scope(m0, ResearchScope(population="LLM Inference", scenario="Batch=1, L=32K"))
    kb.t0.upsert_axiom(m0, HardCoreAxiom(name="Bandwidth Bound", description="Decoding is HBM-bound."))
    kb.freeze_v0(anchor, "KV cache quantization effect on TPOT", ResearchParadigm.EXPERIMENTAL_CAUSAL)

    # 4. Simplified T2 ResearchIssue + Graph-Anchored HypothesisCard
    issue = kb.t2.upsert_issue(
        m0,
        ResearchIssue(
            issue_id="iss_kv_hbm",
            kind=IssueKind.BLIND_SPOT,
            title="验证 4-bit KV 量化在长上下文下对带宽压力的因果效应",
            summary="当前仅有文献线索，需受控消融验证。",
            target_edge_ids=["e_kv_to_hbm"],
            claim_refs=[claim_ref],
        ),
    )
    hyp = kb.t2.preregister_hypothesis_card(
        m2,
        HypothesisCard(
            hypothesis_id="hyp_kivi_ablation",
            target_issue_id=issue.issue_id,
            title="4-bit 对称/非对称量化显著降低长上下文显存带宽压力",
            mechanism_statement="在 L=32K 时，将 KV 量化至 4-bit 减少访存流量 >60%，从而降低 TPOT。",
            baseline_ref="FP16 FlashAttention-2",
            falsifiable_criteria="若 L=32K 下 HBM 读流量降幅 <30% 或 TPOT 未改善 >=15%，则证伪。",
            proposed_pag_patch=PAGPatchProposal(patch_type="CONFIRM_EDGE", target_edge_id="e_kv_to_hbm"),
            grounded_in=ProvenanceBundle(pag_edge_ids=["e_kv_to_hbm"], claim_refs=[claim_ref], issue_ids=[issue.issue_id]),
        ),
    )
    assert hyp.status == HypothesisStatus.PREREGISTERED
    assert hyp.preregistration_hash is not None and hyp.preregistration_hash.startswith("sha256:")

    # 5. M5 Empirical Update -> Edge promotes to '->' + Issue resolves + Epoch Snapshot
    kb.t1.apply_operation(
        m5,
        ACEOperation(
            op_type=ACEOperationType.APPLY_EMPIRICAL_EDGE_UPDATE,
            payload={
                "edge_id": "e_kv_to_hbm",
                "k": 14.0,
                "n": 15.0,
                "causal_r_delta": [25.0, 0.0, 0.0, 0.0, 0.0],
                "evidence_scope": "EMPIRICAL",
                "experiment_ref": ExperimentRef(
                    hypothesis_id=hyp.hypothesis_id,
                    telemetry_id="tel_kv_001",
                    audit_id="aud_kv_001",
                    effect_summary="TPOT improved 2.1x at L=32K",
                ).model_dump(mode="json"),
            },
        ),
    )
    kb.t2.append_hypothesis_audit(m5, hyp.hypothesis_id, HypothesisStatus.SUPPORTED, {"audit_id": "aud_kv_001", "verdict": "SUPPORTED"})
    kb.t2.resolve_issue(m5, issue.issue_id, resolved_by_hypothesis_id=hyp.hypothesis_id, resolved_by_audit_id="aud_kv_001")
    kb.freeze_epoch_snapshot(anchor, label="KB_v1")

    # Verify Epoch Diff (KB_v0 -> KB_v1)
    epoch_diff = kb.diff_epochs(anchor, "KB_v0", "KB_v1")
    assert any(t["edge_id"] == "e_kv_to_hbm" and t["to"] == "->" for t in epoch_diff["t1_diff"]["endpoint_transitions"])
    assert "hyp_kivi_ablation" in epoch_diff["t2_new_hypotheses"]

    # Verify Bidirectional Spatial Lineage (Paper -> Edge -> Hypothesis AND Edge -> Claim + Experiment)
    paper_lineage = kb.trace_lineage(anchor, src.source_id)
    assert any(d.entity_id == "e_kv_to_hbm" for d in paper_lineage.downstream)
    assert any(d.entity_id == hyp.hypothesis_id for d in paper_lineage.downstream)

    edge_lineage = kb.trace_lineage(anchor, "e_kv_to_hbm")
    assert any(u.entity_type == "claim" and u.meta.get("evidence_loc") == "Table 2 / Sec 4.2" for u in edge_lineage.upstream)
    assert any(u.entity_type == "experiment" and u.entity_id == "tel_kv_001" for u in edge_lineage.upstream)

    # Verify Context Projector stage isolation (M3 omits T3 claims; M5_AUDIT has zero T1/T3 bias)
    p_m1 = kb.projector.project_for_stage(anchor, "M1_FRAME", sparse_query="KV 量化")
    assert "V1_T0_CHARTER" in p_m1.views_included and "V2_T1_GLOBAL" in p_m1.views_included and "V4_TEMPORAL_DELTA" in p_m1.views_included
    p_m3 = kb.projector.project_for_stage(anchor, "M3_DESIGN", focus_edge_ids=["e_kv_to_hbm"])
    assert "Table 2 / Sec 4.2" not in p_m3.rendered_prompt  # M3 deliberately strips T3 literature quotes
    p_m5 = kb.projector.project_for_stage(anchor, "M5_AUDIT")
    assert p_m5.views_included == ["V1_T0_EVAL_ONLY"]


@pytest.mark.asyncio
async def test_autonomous_literature_tool_and_html_section_parser(tmp_path: Path) -> None:
    sample_html = (
        "<html><body><nav>menu</nav><h1>Introduction</h1>"
        "<p>KV cache memory bandwidth limits autoregressive LLM decoding latency.</p>"
        "<h2>Experiments</h2><p>Table 2 shows 2.6x memory reduction and 2.3x throughput gain at 32K context.</p>"
        "</body></html>"
    )
    sections = strip_html_to_sections(sample_html)
    assert "### Introduction" in sections and "2.6x memory reduction" in sections

    corpus = [
        {
            "search_round": 1,
            "match_keywords": ["kv", "quantization", "cache"],
            "title": "KIVI: Asymmetric 2bit KV Cache Quantization",
            "authors": ["Liu, Zirui"],
            "pub_year": 2024,
            "venue": "ICML",
            "doi": "10.48550/arXiv.2402.02750",
            "url": "https://arxiv.org/abs/2402.02750",
            "raw_text": "Full paper excerpt: 2-bit KV quantization cuts memory by 2.6x and improves throughput by 2.35x on Llama-2-70B.",
        }
    ]
    router = CompositeSearchRouter([MockCorpusSearchProvider(corpus)])

    def p_handler(messages: Sequence[LLMMessage], tag: str | None) -> str:
        if "已精读入库：0/" in messages[-1].content:
            return json.dumps({"action": "search_catalog", "queries": ["kv cache quantization"], "focus": "breadth"})
        return json.dumps({"action": "finish", "rationale": "Enough seed papers distilled."})

    def q_handler(messages: Sequence[LLMMessage], tag: str | None) -> str:
        return json.dumps(
            {
                "title": "KIVI: Asymmetric 2bit KV Cache Quantization",
                "pub_year": 2024,
                "venue": "ICML",
                "grade": "LARGE_OBSERVATIONAL_ECONOMETRIC",
                "is_topic_relevant": True,
                "domain_match": 0.95,
                "abstract_summary": "Asymmetric 2-bit KV cache quantization.",
                "problem_summary": "KV cache memory bottleneck.",
                "method_summary": "Per-channel K, per-token V quantization.",
                "key_results_summary": "2.6x less memory, 2.35x throughput.",
                "limitations": ["Degrades without residual window."],
                "triples": [
                    {
                        "subject": "KV Cache Quantization",
                        "predicate": "reduces",
                        "obj": "Memory Footprint",
                        "claim_type": "ABLATION_GAIN",
                        "statement": "2-bit KV quantization reduces peak memory by 2.6x.",
                        "evidence_loc": "Table 2",
                        "quote": "2-bit KV quantization cuts memory by 2.6x",
                        "quantitative_summary": "2.6x memory reduction",
                    }
                ],
            }
        )

    gw = LLMGateway(
        privileged=PrivilegedLLM(MockLLMProvider(default_handler=p_handler)),
        quarantined=QuarantinedLLM(MockLLMProvider(default_handler=q_handler)),
    )
    kb = KnowledgeBase("proj_lit_tool", tmp_path / "proj_lit_tool")
    tool = AutonomousLiteratureTool(
        llm=gw,
        search_router=router,
        citation_verifier=CitationVerifier(online=False),
        fetcher=FullTextPaperFetcher(enabled=False),
    )
    sources, _, trace = await tool.run_autonomous_review(
        ctx=CallerContext(role=ModuleRole.M0),
        kb=kb,
        research_topic="KV cache quantization for long-context LLMs",
        extract_instruction=M0_QLLM_EXTRACT_INSTRUCTION,
        max_rounds=2,
    )
    assert len(sources) == 1
    assert trace.rounds_executed == 2
    assert sources[0].method_summary == "Per-channel K, per-token V quantization."
    assert sources[0].triples[0].evidence_loc == "Table 2"


def test_v3_kb_api_lineage_projector_diff_and_charter_revise(tmp_path: Path) -> None:
    app = create_app(data_dir=tmp_path)
    client = TestClient(app)

    pid = "proj_api_v3"
    pdir = tmp_path / "projects" / pid
    kb = KnowledgeBase(pid, pdir)
    m0 = CallerContext(role=ModuleRole.M0)
    anchor = CallerContext(role=ModuleRole.ANCHOR, hag_approval_token="hag_api_1")

    src = kb.t3.ingest_source(
        m0,
        LiteratureSource(
            source_id="src_api_1",
            title="FlashAttention-2: Faster Attention with Better Parallelism",
            pub_year=2024,
            venue="ICLR",
            source_tier=SourceTier.PEER_REVIEWED,
            reading_depth=ReadingDepth.FULL_TEXT,
            quarantine_verified=True,
            triples=[
                EvidenceClaimTriple(
                    triple_id="clm_fa2",
                    source_id="src_api_1",
                    subject="IO-Aware Tiling",
                    predicate="improves",
                    obj="Attention Throughput",
                    evidence_loc="Sec 3.1",
                    quote="2x speedup over FlashAttention-1",
                )
            ],
        ),
    )
    kb.t1.apply_operation(m0, ACEOperation(op_type=ACEOperationType.ADD_NODE, payload=VariableNode(node_id="tiling", name="IO 感知分块", role=VariableRole.DESIGN).model_dump(mode="json")))
    kb.t1.apply_operation(m0, ACEOperation(op_type=ACEOperationType.ADD_NODE, payload=VariableNode(node_id="tps", name="注意力吞吐", role=VariableRole.METRIC).model_dump(mode="json")))
    kb.t1.apply_operation(
        m0,
        ACEOperation(
            op_type=ACEOperationType.UPSERT_EDGE_SKELETON,
            payload=CausalEdgeRecord(
                edge_id="e_tiling_tps",
                source_id="tiling",
                target_id="tps",
                supporting_source_ids=[src.source_id],
                claim_refs=[ClaimRef(paper_id=src.source_id, claim_id="clm_fa2", quote="2x speedup", evidence_loc="Sec 3.1")],
                opinion_u=0.60,
            ).model_dump(mode="json"),
        ),
    )
    kb.t0.set_scope(m0, ResearchScope(population="GPU Attention Kernels", scenario="A100 FP16"))
    kb.t0.upsert_axiom(m0, HardCoreAxiom(name="SRAM vs HBM", description="On-chip SRAM is 10x faster than HBM."))
    kb.freeze_v0(anchor, "IO-aware tiling effect on attention throughput", ResearchParadigm.EXPERIMENTAL_CAUSAL)

    r_kb = client.get(f"/api/projects/{pid}/kb")
    assert r_kb.status_code == 200
    body = r_kb.json()
    assert body["t0"]["compiled_prompt_block"]
    assert len(body["snapshots"]) >= 1

    r_lin = client.get(f"/api/projects/{pid}/kb/lineage/e_tiling_tps")
    assert r_lin.status_code == 200
    assert any(u["entity_id"] == "clm_fa2" for u in r_lin.json()["upstream"])

    r_proj = client.get(f"/api/projects/{pid}/kb/project?stage=M1_FRAME")
    assert r_proj.status_code == 200
    assert "V1_T0_CHARTER" in r_proj.json()["views_included"]

    r_diff = client.get(f"/api/projects/{pid}/kb/diff?from_snapshot=KB_v0")
    assert r_diff.status_code == 200
    assert r_diff.json()["from_snapshot"] == "KB_v0"

    r_rev = client.post(
        f"/api/projects/{pid}/t0/revise-charter",
        json={"revision_reason": "Add H100 FP8 regime", "scope_overrides": {"scenario": "A100/H100 FP16+FP8"}},
    )
    assert r_rev.status_code == 200
    assert r_rev.json()["charter"]["version"] == 2
