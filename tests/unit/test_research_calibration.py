from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from rsi.anchor.citation_verifier import CitationVerifier
from rsi.kb.manager import KnowledgeBase
from rsi.kb.models import OperationalDefinition, ResearchScope
from rsi.m0.bootstrapper import KBBootstrapper
from rsi.m0.hag import HAGController
from rsi.m0.retriever import CitationAdmissionError, SnowballRetriever
from rsi.m0.schemas import (
    AmbiguitySlot, BootstrapPlan, HumanRevisionPatch, IntentDecomposition,
    QuarantinedEvidenceCard, RawSearchHit, SearchQueryPlan,
)
from rsi.m0.scoper import _ensure_required_ambiguity_slots
from rsi.m1.pipeline import _derive_allowed_channels
from rsi.types import CallerContext, ModuleRole, ResearchParadigm


@pytest.mark.asyncio
async def test_empty_and_unverified_searches_get_new_queries_until_a_source_is_admitted():
    ctx = CallerContext(role=ModuleRole.M0)
    retriever = SnowballRetriever(MagicMock(), MagicMock(), CitationVerifier(online=False), MagicMock())
    retriever.plan_queries = AsyncMock(side_effect=[
        SearchQueryPlan(round_1_breadth=["traffic wave", f"query {i}"]) for i in range(5)
    ])
    retriever._execute_queries_and_ingest = AsyncMock(
        side_effect=[([], []), CitationAdmissionError("unverified"), ([], []), ([], []), (["accepted"], [])]
    )
    assert await retriever.run_snowball_search(ctx, MagicMock(), MagicMock()) == (["accepted"], [])
    calls = retriever._execute_queries_and_ingest.call_args_list
    assert [q for call in calls for _, q in call.args[2]].count("traffic wave") == 1
    assert "unverified" in retriever.plan_queries.call_args_list[-1].kwargs["previous_search"]


@pytest.mark.asyncio
async def test_traffic_calibration_and_priors_survive_freeze(tmp_path):
    kb = KnowledgeBase("traffic", tmp_path)
    ctx = CallerContext(role=ModuleRole.M0)
    slot = AmbiguitySlot(slot_id="road_type", purpose="scenario", question="选择何种道路？",
                         candidate_options=["高速公路", "环形道路"], default_for_draft="高速公路")
    intent = _ensure_required_ambiguity_slots(IntentDecomposition(
        query_raw="研究交通波传播", research_paradigm=ResearchParadigm.HYBRID_EMPIRICAL,
        target_construct={"subject": "道路交通", "outcome_variable": "传播速度"},
        ambiguity_slots=[slot],
    ))
    assert [s.slot_id for s in intent.ambiguity_slots] == ["road_type", "empirical_channel"]
    metric = OperationalDefinition(def_id="speed", target_construct="交通波", metric_name="波速",
                                   mathematical_formula="dx/dt", empirical_channel="观测数据")
    plan = BootstrapPlan(
        scope=ResearchScope(population="车辆", scenario="高速公路"), axioms=[],
        operational_definitions=[metric], outcome_node_id="wave", outcome_node_name="波速",
        factors=[{"node_id": f, "name": f, "role": "observable", "supporting_source_ids": ["unknown"]}
                 for f in ["density", "speed"]], modeling_routes=[],
    )
    gateway = SimpleNamespace(privileged=SimpleNamespace(complete_structured=AsyncMock(return_value=plan)))
    registry = MagicMock()
    registry.get_latest.return_value = None
    await KBBootstrapper(gateway, registry).bootstrap(ctx, kb, intent)
    graph = kb.t1.replay(ctx)
    assert not graph.active_clusters() and not kb.t0.list_axioms(ctx)
    assert all((e.alpha_lit, e.beta_lit, e.opinion_u, e.supporting_source_ids) == (1, 1, 1, [])
               for e in graph.active_edges())
    hag = HAGController(gateway, registry)
    defaults = {s.slot_id: s.default_for_draft for s in intent.ambiguity_slots}
    patch = HumanRevisionPatch(decision="APPROVE", selected_slots={"road_type": "环形道路", "empirical_channel": "仿真实验"})
    hag.apply_human_patch(ctx, kb, patch, defaults, intent.ambiguity_slots)
    anchor = CallerContext(role=ModuleRole.ANCHOR, hag_approval_token="approved")
    charter, snapshot = kb.freeze_v0(anchor, intent.query_raw, intent.research_paradigm)
    assert charter.scope.scenario == "环形道路"
    assert charter.scope.calibrated_choices["road_type"].value == "环形道路"
    assert charter.operational_definitions[0].mathematical_formula == "dx/dt"
    assert charter.kb_v0_hash == snapshot.content_hash
    assert _derive_allowed_channels(charter, []) == ["CODE_SIM_SANDBOX"]
    assert _derive_allowed_channels(charter, ["CODE_SIM_SANDBOX"]) == []


@pytest.mark.asyncio
async def test_dataset_search_round_is_not_dataset_evidence(tmp_path):
    kb = KnowledgeBase("traffic", tmp_path)
    ctx = CallerContext(role=ModuleRole.M0)
    hit = RawSearchHit(provider="arxiv", title="Traffic capacity estimation", pub_year=2023,
                       search_round=3, is_dataset_candidate=True, raw_text="Research abstract",
                       url="https://arxiv.org/abs/2301.12345")
    card = QuarantinedEvidenceCard(title=hit.title)
    extractor = AsyncMock(return_value=SimpleNamespace(data=card, quarantine_verified=True))
    gateway = SimpleNamespace(quarantined=SimpleNamespace(extract_structured=extractor))
    retriever = SnowballRetriever(gateway, MagicMock(), CitationVerifier(online=False), MagicMock())
    _, dataset = await retriever._quarantine_and_ingest_hit(ctx, kb, hit, "Extract", 2026)
    assert dataset is None
    card.is_public_dataset = True
    card.dataset_name = "Named capacity dataset"
    card.dataset_url = "https://example.invalid/absent-from-source.csv"
    hit.raw_text = f"Public archive {card.dataset_name} is described here."
    _, dataset = await retriever._quarantine_and_ingest_hit(ctx, kb, hit, "Extract", 2026)
    assert dataset.access_mode == "metadata_only" and dataset.url is None
