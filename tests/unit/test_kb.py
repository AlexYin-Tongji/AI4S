"""Unit & integration tests for the Four-Tier Lakatosian Knowledge Base (T0-T3)."""

from __future__ import annotations

from pathlib import Path

import pytest

from rsi.anchor import AnchorViolationError, PermissionDeniedError
from rsi.kb import (
    ACEOperation,
    ACEOperationType,
    BANNED_TAG,
    CausalEdgeRecord,
    CompetingHypothesis,
    EvidenceClaimTriple,
    HardCoreAxiom,
    HypothesisSet,
    ImmutableHardCoreError,
    KnowledgeBase,
    LiteratureSource,
    ModelingRouteDraft,
    OperationalDefinition,
    ParameterCluster,
    ResearchScope,
    VariableNode,
)
from rsi.types import (
    CallerContext,
    EvidenceGrade,
    HypothesisRole,
    ModuleRole,
    PAGEndpoint,
    ResearchParadigm,
    VariableRole,
)


def test_t0_draft_lock_and_immutability(tmp_path: Path) -> None:
    kb = KnowledgeBase("proj_t0", tmp_path / "proj_t0")
    m0 = CallerContext(role=ModuleRole.M0)
    anchor_no_tok = CallerContext(role=ModuleRole.ANCHOR)
    anchor_ok = CallerContext(role=ModuleRole.ANCHOR, hag_approval_token="hag_signed_001")

    kb.t0.set_scope(
        m0,
        ResearchScope(population="一二线城市私家车主", scenario="公共快充", region="中国"),
    )
    kb.t0.upsert_axiom(
        m0,
        HardCoreAxiom(name="占比单纯形约束", expression="sum(w_k)=1, w_k>=0", description="因素占比和为1"),
    )
    kb.t0.upsert_definition(
        m0,
        OperationalDefinition(
            target_construct="占比",
            metric_name="RI_k",
            mathematical_formula="|beta_k| * R_k / sum_j(|beta_j| * R_j)",
            empirical_channel="OFFLINE_DATA_QUERY",
        ),
    )

    # M0 cannot lock T0
    with pytest.raises(PermissionDeniedError):
        kb.t0.lock_charter(m0, "proj_t0", "q", ResearchParadigm.OBSERVATIONAL_ATTRIBUTION, "sha256:abc")

    # Anchor without human token cannot lock T0
    with pytest.raises(AnchorViolationError):
        kb.t0.lock_charter(anchor_no_tok, "proj_t0", "q", ResearchParadigm.OBSERVATIONAL_ATTRIBUTION, "sha256:abc")

    charter, snap = kb.freeze_v0(anchor_ok, "充电桩选择原因及占比", ResearchParadigm.OBSERVATIONAL_ATTRIBUTION)
    assert charter.kb_v0_hash == snap.content_hash
    assert kb.t0.is_locked() is True

    # Locked T0 rejects subsequent draft writes
    with pytest.raises(ImmutableHardCoreError):
        kb.t0.upsert_axiom(
            m0, HardCoreAxiom(name="illegal", expression="x=1", description="should fail")
        )


def test_t1_ace_event_sourcing_merge_and_bitemporal_replay(tmp_path: Path) -> None:
    kb = KnowledgeBase("proj_t1", tmp_path / "proj_t1")
    m0 = CallerContext(role=ModuleRole.M0)
    m5 = CallerContext(role=ModuleRole.M5)

    # Add nodes
    for nid, name, role in [
        ("elec_price", "电价", VariableRole.OBSERVABLE),
        ("service_fee", "服务费", VariableRole.OBSERVABLE),
        ("parking_fee", "停车费", VariableRole.OBSERVABLE),
        ("fast_power", "快充功率", VariableRole.OBSERVABLE),
        ("choice", "充电桩选择", VariableRole.OUTCOME),
    ]:
        kb.t1.apply_operation(
            m0,
            ACEOperation(
                op_type=ACEOperationType.ADD_NODE,
                payload=VariableNode(node_id=nid, name=name, role=role).model_dump(mode="json"),
            ),
        )

    # M0 rejected if attempting confirmed causal arrow ->
    with pytest.raises(AnchorViolationError):
        kb.t1.apply_operation(
            m0,
            ACEOperation(
                op_type=ACEOperationType.UPSERT_EDGE_SKELETON,
                payload=CausalEdgeRecord(
                    edge_id="e_bad",
                    source_id="elec_price",
                    target_id="choice",
                    pag_endpoint=PAGEndpoint.DIRECTED_UV,
                    opinion_u=0.60,
                ).model_dump(mode="json"),
            ),
        )

    # Valid skeleton edges (o-> with u >= 0.50)
    for src in ("elec_price", "service_fee", "parking_fee", "fast_power"):
        kb.t1.apply_operation(
            m0,
            ACEOperation(
                op_type=ACEOperationType.UPSERT_EDGE_SKELETON,
                payload=CausalEdgeRecord(
                    edge_id=f"e_{src}_choice",
                    source_id=src,
                    target_id="choice",
                    alpha_lit=2.5,
                    beta_lit=1.0,
                    pag_endpoint=PAGEndpoint.PARTIAL_UV,
                    opinion_u=0.60,
                ).model_dump(mode="json"),
            ),
        )

    # Add parameter cluster
    evt_before_merge = kb.t1.apply_operation(
        m0,
        ACEOperation(
            op_type=ACEOperationType.UPSERT_PARAMETER_CLUSTER,
            payload=ParameterCluster(
                cluster_id="cl_ev",
                name="充电桩选择占比",
                target_node_id="choice",
                factor_node_ids=["elec_price", "service_fee", "parking_fee", "fast_power"],
                operationalization="RI_k",
                alpha_lit=[1.5, 0.8, 0.7, 2.0],
                emp_counts=[0.0, 0.0, 0.0, 0.0],
            ).model_dump(mode="json"),
        ),
    )

    # Merge elec_price + service_fee + parking_fee into total_cost
    kb.t1.apply_operation(
        m0,
        ACEOperation(
            op_type=ACEOperationType.MERGE_NODES,
            payload={
                "source_node_ids": ["elec_price", "service_fee", "parking_fee"],
                "merged_node": VariableNode(
                    node_id="total_cost",
                    name="综合费用",
                    role=VariableRole.OBSERVABLE,
                    origin="HUMAN_HAG",
                ).model_dump(mode="json"),
            },
            reason="Human requested combining price/service/parking into total_cost",
        ),
    )

    now_state = kb.t1.replay(m0)
    active_ids = {n.node_id for n in now_state.active_nodes()}
    assert active_ids == {"total_cost", "fast_power", "choice"}
    assert now_state.clusters["cl_ev"].factor_node_ids == ["total_cost", "fast_power"]
    assert now_state.clusters["cl_ev"].alpha_lit == pytest.approx([3.0, 2.0])

    # Historical bitemporal replay restores pre-merge state cleanly!
    old_state = kb.t1.replay(m0, up_to_seq=evt_before_merge.seq)
    old_ids = {n.node_id for n in old_state.active_nodes()}
    assert old_ids == {"elec_price", "service_fee", "parking_fee", "fast_power", "choice"}

    # M5 applies empirical update -> rMAP updates posterior without double counting
    kb.t1.apply_operation(
        m5,
        ACEOperation(
            op_type=ACEOperationType.APPLY_EMPIRICAL_EDGE_UPDATE,
            payload={
                "edge_id": "e_total_cost_to_choice",
                "k": 18,
                "n": 20,
                "causal_r_delta": [30.0, 0.0, 0.0, 0.0, 0.0],
            },
        ),
    )
    post_state = kb.t1.replay(m5)
    e = post_state.edges["e_total_cost_to_choice"]
    assert e.pag_endpoint == PAGEndpoint.DIRECTED_UV
    assert e.opinion_u < 0.20
    assert kb.ledger.verify_chain_integrity().ok is True


def test_t2_preregistration_and_t3_hipporag2_sparse_recall(tmp_path: Path) -> None:
    kb = KnowledgeBase("proj_t23", tmp_path / "proj_t23")
    m0 = CallerContext(role=ModuleRole.M0)
    m1 = CallerContext(role=ModuleRole.M1)
    m2 = CallerContext(role=ModuleRole.M2)

    # M0 cannot lock a preregistration hash in T2
    with pytest.raises(AnchorViolationError):
        kb.t2.add_modeling_route_draft(
            m0,
            ModelingRouteDraft(
                title="MNL",
                paradigm=ResearchParadigm.OBSERVATIONAL_ATTRIBUTION,
                model_family="MNL",
                required_channel="OFFLINE_DATA_QUERY",
                description="test",
                preregistration_hash="sha256:illegal",
            ),
        )

    # M2 preregisters valid competing hypothesis set with independent H0
    hset = HypothesisSet(
        hypothesis_set_id="hset_ev_001",
        paradigm=ResearchParadigm.OBSERVATIONAL_ATTRIBUTION,
        competing_hypotheses=[
            CompetingHypothesis(
                hid="H0_null",
                role=HypothesisRole.NULL_BASELINE,
                summary="Equal weights null",
                model_program_ref="models/h0.py",
                prior_weight=0.15,
            ),
            CompetingHypothesis(
                hid="H1_mnl",
                role=HypothesisRole.COMPETING_MECHANISM,
                summary="Homogeneous MNL",
                model_program_ref="models/h1.py",
                prior_weight=0.40,
            ),
            CompetingHypothesis(
                hid="H2_mixed",
                role=HypothesisRole.COMPETING_MECHANISM,
                summary="Heterogeneous Mixed Logit",
                model_program_ref="models/h2.py",
                prior_weight=0.45,
            ),
        ],
    )
    locked = kb.t2.preregister_hypothesis_set(m2, hset)
    assert locked.preregistration_hash is not None and locked.preregistration_hash.startswith("sha256:")

    # T3 rejects unquarantined external source
    with pytest.raises(AnchorViolationError):
        kb.t3.ingest_source(
            m0,
            LiteratureSource(title="Unverified Raw Web", pub_year=2025, quarantine_verified=False),
        )

    # Ingest quarantined bilingual sources and verify HippoRAG 2 PPR sparse recall
    s1 = kb.t3.ingest_source(
        m0,
        LiteratureSource(
            source_id="src_price",
            title="网约车与私家车充电价格敏感度分层对比研究",
            pub_year=2025,
            sample_size=2500,
            grade=EvidenceGrade.LARGE_OBSERVATIONAL_ECONOMETRIC,
            abstract_summary="网约车车主高度关注充电电价与服务费，价格占比达42%；私家车更重视快充功率。",
            quarantine_verified=True,
            triples=[
                EvidenceClaimTriple(
                    source_id="src_price",
                    subject="充电电价与服务费",
                    predicate="强烈影响",
                    obj="网约车充电桩选择",
                    quantitative_value=0.42,
                    quantitative_unit="proportion",
                ),
                EvidenceClaimTriple(
                    source_id="src_price",
                    subject="快充功率",
                    predicate="正向影响",
                    obj="私家车充电桩选择",
                    quantitative_value=0.28,
                    quantitative_unit="proportion",
                ),
            ],
        ),
    )
    s2 = kb.t3.ingest_source(
        m0,
        LiteratureSource(
            source_id="src_winter",
            title="北方冬季低温环境对新能源车快充兼容性与排队时间的影响",
            pub_year=2025,
            sample_size=1200,
            grade=EvidenceGrade.SURVEY_INDUSTRY_REPORT,
            abstract_summary="冬季低温下桩位排队等待时间与设备故障率成为首要痛点。",
            quarantine_verified=True,
            triples=[
                EvidenceClaimTriple(
                    source_id="src_winter",
                    subject="环境温度",
                    predicate="调节",
                    obj="排队等待时间",
                ),
            ],
        ),
    )
    s3 = kb.t3.ingest_source(
        m0,
        LiteratureSource(
            source_id="src_spam",
            title="某自媒体猜测充电桩品牌Logo决定一切",
            pub_year=2024,
            sample_size=0,
            grade=EvidenceGrade.MEDIA_OPINION,
            abstract_summary="主观臆测品牌标识最重要。",
            quarantine_verified=True,
            triples=[
                EvidenceClaimTriple(source_id="src_spam", subject="品牌Logo", predicate="影响", obj="充电桩选择")
            ],
        ),
    )

    # Ban spam source -> retained in audit trail, excluded from active recall
    kb.t3.tag_source(m0, s3.source_id, BANNED_TAG)
    recalled = kb.t3.sparse_recall(m1, "冬季低温 排队时间 影响因素", top_k=2)
    assert len(recalled) == 2
    assert recalled[0].source.source_id == s2.source_id
    assert all(r.source.source_id != s3.source_id for r in recalled)
    assert len(kb.t3.list_sources(m0, include_banned=True)) == 3
    assert len(kb.t3.list_sources(m0, include_banned=False)) == 2
