from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from rsi.m2.adversary import AdversarialCritic
from rsi.m2.generator import apply_revision_patch
from rsi.m2.review_scope import ReviewedDraft
from rsi.m2.schemas import AdversarialCritiqueReport, CritiqueFinding, HypothesisRevisionPatch, HypothesisSetDraft


def reviewed_draft():
    draft = HypothesisSetDraft.model_validate({
        "competing_hypotheses": [
            {"hid": hid, "role": role, "summary": hid, "prior_weight": weight, "model_program_code": "return 0.5"}
            for hid, role, weight in [("base", "NULL_BASELINE", .2), ("slope", "COMPETING_MECHANISM", .4),
                                      ("hinge", "COMPETING_MECHANISM", .4)]
        ],
        "probe": {"columns":["capacity"], "rows":[[0.0],[1.0]], "row_labels":["低","高"]},
    })
    aliases = {"Candidate_A":"base", "Candidate_B":"slope", "Candidate_C":"hinge"}
    issue = CritiqueFinding(candidate_alias="Candidate_C", severity="HIGH", category="UNFALSIFIABLE",
                            message="规则无法区分阈值两侧。", suggestion="在阈值两侧固定其他条件。")
    return ReviewedDraft(draft, AdversarialCritiqueReport(
        verdict="MAJOR_REVISION_REQUIRED", findings=[issue], alias_map=aliases, summary="需补阈值检验。"))


def test_revision_patch_preserves_members_and_numbered_rows():
    previous = reviewed_draft()
    original = previous.draft
    replacement = original.competing_hypotheses[2].model_copy(update={"summary":"新阈值检验"})
    patch = HypothesisRevisionPatch.model_validate({
        "candidate_updates":[replacement],
        "probe_edits":[{"row_number":2,"values":[.6],"label":"略高于阈值"},{"values":[.4],"label":"略低于阈值"}],
    })
    updated = apply_revision_patch(original, patch, previous.targeted_hids)
    assert original.probe.rows == [[0.0],[1.0]]
    assert updated.probe.rows == [[0.0],[.6],[.4]]
    assert previous.changed_rows(updated) == {2,3}
    assert previous.changed_hids(updated) == {"hinge"}
    assert updated.competing_hypotheses[:2] == original.competing_hypotheses[:2]
    with pytest.raises(ValueError, match="局部修订"):
        apply_revision_patch(original, HypothesisRevisionPatch(candidate_updates=original.competing_hypotheses),
                             previous.targeted_hids)
    with pytest.raises(ValueError, match="先验"):
        apply_revision_patch(original, HypothesisRevisionPatch(
            candidate_updates=[replacement.model_copy(update={"prior_weight":.45})]), previous.targeted_hids)
    allocation = HypothesisRevisionPatch(candidate_updates=[], prior_weights={"base":.3,"slope":.3,"hinge":.4})
    with pytest.raises(ValueError, match="先验"):
        apply_revision_patch(original, allocation, previous.targeted_hids)
    reweighted = apply_revision_patch(original, allocation, previous.targeted_hids, can_reweight=True)
    assert [h.prior_weight for h in reweighted.competing_hypotheses] == [.3,.3,.4]
    assert [h.model_program_code for h in original.competing_hypotheses] == [h.model_program_code for h in reweighted.competing_hypotheses]


@pytest.mark.asyncio
async def test_v3_critic_enforces_core_blocker_scope_and_downgrades_non_core_highs():
    from rsi.kb.models import ResearchProgramCharter, ResearchScope
    from rsi.m1.schemas import ConvergenceTrack, InquiryObjective, M1EntryReason, T3AwakeningReport, TensionBreakdown, TriggerMode
    from rsi.m2.schemas import DedupReport
    from rsi.types import CallerContext, ModuleRole, ResearchParadigm

    previous = reviewed_draft()
    charter = ResearchProgramCharter(
        project_id="p_scope",
        query_raw="test",
        research_paradigm=ResearchParadigm.EXPERIMENTAL_CAUSAL,
        scope=ResearchScope(population="all", scenario="sim"),
        operational_definitions=[],
        axioms=[],
        charter_hash="sha256:c",
        kb_v0_hash="sha256:k",
    )
    objective = InquiryObjective(
        project_id="p_scope",
        round_index=1,
        entry_reason=M1EntryReason.NORMAL_ADVANCE,
        research_paradigm=ResearchParadigm.EXPERIMENTAL_CAUSAL,
        convergence_track=ConvergenceTrack.STRUCTURAL_CAUSAL,
        selected_subgraph_id="sg_1",
        selected_subgraph_title="sg",
        trigger_mode=TriggerMode.HIGH_UNCERTAINTY_BLIND_SPOT,
        tension_breakdown=TensionBreakdown(is_reachable=True, mean_u=0.8, mean_conflict=0.1, has_anomaly=False, n_stagnant=0, priority_score=0.5),
        problem_statement="test problem",
        framing_rationale="test",
        minimal_sufficient_node_ids=["a", "b"],
        minimal_sufficient_edge_ids=["e1"],
        minimal_subgraph_mermaid="flowchart LR",
        t3_awakening=T3AwakeningReport(awakened=False, reason="test"),
    )
    dedup = DedupReport(all_passed=True, probe=previous.draft.probe)
    probe_dists = {"base": [0.5, 0.5], "slope": [0.3, 0.7], "hinge": [0.2, 0.8]}

    # 1. Non-core HIGH (MISSING_MODERATOR) must be automatically downgraded to MEDIUM -> MINOR_NOTES (not blocking!)
    reply = {
        "verdict": "MAJOR_REVISION_REQUIRED",
        "findings": [{
            "candidate_alias": "Candidate_C", "severity": "HIGH", "category": "MISSING_MODERATOR",
            "message": "探针点不够密。", "suggestion": "再加 20 行探针。",
        }],
        "summary": "建议补充更多探针行。",
    }

    async def structured(*, schema_cls, **kwargs):
        return schema_cls.model_validate(reply)

    critic = AdversarialCritic(SimpleNamespace(privileged=SimpleNamespace(complete_structured=structured)), None)
    report = await critic.critique(
        CallerContext(role=ModuleRole.M2), charter, objective,
        previous.draft.competing_hypotheses, probe_dists, dedup,
    )
    assert report.verdict == "MINOR_NOTES"
    assert report.findings[0].severity == "MEDIUM"

    # 2. Core HIGH (UNFALSIFIABLE) remains HIGH -> MAJOR_REVISION_REQUIRED
    reply["findings"][0]["category"] = "UNFALSIFIABLE"
    report2 = await critic.critique(
        CallerContext(role=ModuleRole.M2), charter, objective,
        previous.draft.competing_hypotheses, probe_dists, dedup,
    )
    assert report2.verdict == "MAJOR_REVISION_REQUIRED"
    assert report2.findings[0].severity == "HIGH"
