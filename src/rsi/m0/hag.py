"""M0-4 Human Alignment Gate (HAG): 5-Card Calibration Package, Patch Application, and STOP Report."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Dict, List, Tuple

from rsi.evolve.registry import EvolveBlockRegistry
from rsi.kb.manager import KnowledgeBase
from rsi.kb.models import (
    ACEOperation,
    ACEOperationType,
    CalibratedChoice,
    CausalEdgeRecord,
    ResearchScope,
    VariableNode,
)
from rsi.kb.t3_cold_pool import BANNED_TAG
from rsi.llm.gateway import LLMGateway
from rsi.m0.prompts import M0_STOP_REPORT_SYSTEM_PROMPT
from rsi.m0.schemas import (
    AmbiguitySlot,
    CalibrationPackage,
    Card1ScopeAndSlots,
    Card2T0Constraints,
    Card3T1Skeleton,
    Card4T2ConflictsAndRoutes,
    Card5T3SourcesAndVault,
    EdgeHeatmapRow,
    HumanRevisionPatch,
    IntentDecomposition,
    SourceBrief,
)
from rsi.types import CallerContext, HardCoreStatus, PAGEndpoint, VariableRole


class HAGController:
    """Builds 5-card calibration packages, applies human revisions, and generates STOP reports."""

    def __init__(self, llm: LLMGateway, evolve_registry: EvolveBlockRegistry) -> None:
        self.llm = llm
        self.evolve_registry = evolve_registry

    @staticmethod
    def build_calibration_package(
        ctx: CallerContext,
        kb: KnowledgeBase,
        intent: IntentDecomposition,
        slot_selections: Dict[str, str],
        revision_round: int,
    ) -> CalibrationPackage:
        # Card 1 & 2 (T0)
        scope = kb.t0.get_scope(ctx)
        glossary = kb.t0.list_glossary(ctx)
        axioms = kb.t0.list_axioms(ctx)
        defs = kb.t0.list_definitions(ctx)
        eval_anchor = kb.t0.get_eval_anchor(ctx)

        # Card 3 (T1 skeleton + heatmap + spatial provenance preview)
        t1_state = kb.t1.replay(ctx)
        active_nodes = t1_state.active_nodes()
        node_names = {n.node_id: n.name for n in active_nodes}
        edge_rows: List[EdgeHeatmapRow] = []
        for e in t1_state.active_edges():
            edge_rows.append(
                EdgeHeatmapRow(
                    edge_id=e.edge_id,
                    source_name=node_names.get(e.source_id, e.source_id),
                    target_name=node_names.get(e.target_id, e.target_id),
                    pag_endpoint=e.pag_endpoint.value,
                    relation_kind=e.relation_kind.value,
                    condition_context=e.condition_context,
                    uncertainty_u=e.opinion_u,
                    conflict_score=e.conflict_score,
                    w_lit_post=e.w_lit_post,
                    supporting_source_ids=list(e.supporting_source_ids),
                    claim_count=len(e.claim_refs),
                )
            )
        edge_rows.sort(key=lambda r: (r.conflict_score, r.uncertainty_u), reverse=True)

        proportion_preview: Dict[str, float] = {}
        for cluster in t1_state.active_clusters():
            for fid, prop in zip(cluster.factor_node_ids, cluster.posterior_proportions):
                proportion_preview[node_names.get(fid, fid)] = round(prop, 4)

        # Card 4 (T2 open issues + conflicts + modeling routes)
        issues = kb.t2.list_issues(ctx)
        conflicts = kb.t2.list_open_conflicts(ctx)
        routes = kb.t2.list_route_drafts(ctx)

        # Card 5 (T3 active sources + datasets + vault)
        active_sources = kb.t3.list_sources(ctx, include_banned=False)
        grade_counts = dict(Counter(s.grade.value for s in active_sources))
        sorted_sources = sorted(active_sources, key=lambda s: s.ess_single, reverse=True)
        top_briefs = [
            SourceBrief(
                source_id=s.source_id,
                title=s.title,
                pub_year=s.pub_year,
                grade=s.grade.value,
                source_tier=s.source_tier.value,
                reading_depth=s.reading_depth.value,
                ess_single=s.ess_single,
                verification_status=s.verification_status.value,
                tags=s.tags,
            )
            for s in sorted_sources[:12]
        ]

        return CalibrationPackage(
            project_id=kb.project_id,
            revision_round=revision_round,
            card1_scope=Card1ScopeAndSlots(
                query_raw=intent.query_raw,
                research_paradigm=intent.research_paradigm,
                ambiguity_slots=intent.ambiguity_slots,
                current_slot_selections=dict(slot_selections),
                draft_scope=scope,
            ),
            card2_t0=Card2T0Constraints(
                glossary=glossary,
                axioms=axioms,
                operational_definitions=defs,
                eval_anchor=eval_anchor,
            ),
            card3_t1=Card3T1Skeleton(
                nodes=active_nodes,
                edges=edge_rows,
                mermaid_graph=t1_state.to_mermaid(),
                proportion_prior_preview=proportion_preview,
            ),
            card4_t2=Card4T2ConflictsAndRoutes(
                open_issues=issues,
                open_conflicts=conflicts,
                modeling_routes=routes,
            ),
            card5_t3=Card5T3SourcesAndVault(
                total_active_sources=len(active_sources),
                grade_distribution=grade_counts,
                top_sources=top_briefs,
                public_datasets=kb.t3.list_public_datasets(ctx),
                mounted_private_datasets=kb.vault.list_entries(ctx),
            ),
        )

    def apply_human_patch(
        self,
        ctx: CallerContext,
        kb: KnowledgeBase,
        patch: HumanRevisionPatch,
        slot_selections: Dict[str, str],
        ambiguity_slots: List[AmbiguitySlot],
    ) -> Tuple[Dict[str, str], List[str]]:
        """Apply human calibration edits (slots, scope, T1 add/remove/merge, T3 ban, private data)."""
        slots = {s.slot_id: s for s in ambiguity_slots}
        unknown = set(patch.selected_slots) - slots.keys()
        if unknown:
            raise ValueError(f"校准项不属于当前研究：{', '.join(sorted(unknown))}")
        updated_slots = dict(slot_selections)
        updated_slots.update(patch.selected_slots)

        # 1. Update T0 scope / operationalization from selected slots & overrides
        current_scope = kb.t0.get_scope(ctx) or ResearchScope(
            population="unspecified", scenario="unspecified"
        )
        scope_updates = dict(patch.scope_overrides)
        scope_fields = {"population", "scenario", "region", "time_window", "exclusions"}
        if set(scope_updates) - scope_fields:
            raise ValueError("范围修订包含未知字段。")
        choices = {
            sid: CalibratedChoice(question=slots[sid].question, value=value, purpose=slots[sid].effective_purpose())
            for sid, value in updated_slots.items() if sid in slots
        }
        for sid, value in patch.selected_slots.items():
            field = slots[sid].effective_purpose()
            if field in scope_fields:
                scope_updates.setdefault(field, value)
        if choices != current_scope.calibrated_choices or scope_updates:
            checked = ResearchScope.model_validate({
                **current_scope.model_dump(), **scope_updates, "calibrated_choices": choices,
                "status": HardCoreStatus.DRAFT_PENDING_HUMAN,
            })
            kb.t0.set_scope(ctx, checked)

        # 2. T1 ACE operations: add, merge, remove, direction fixes
        t1_state = kb.t1.replay(ctx)
        outcome_nodes = [n for n in t1_state.active_nodes() if n.role == VariableRole.OUTCOME]
        outcome_id = outcome_nodes[0].node_id if outcome_nodes else None

        for node in patch.add_variables:
            human_node = node.model_copy(update={"origin": "HUMAN_HAG"})
            kb.t1.apply_operation(
                ctx,
                ACEOperation(
                    op_type=ACEOperationType.ADD_NODE,
                    payload=human_node.model_dump(mode="json"),
                    reason="Human added variable at HAG",
                ),
            )
            if outcome_id and human_node.node_id != outcome_id:
                edge = CausalEdgeRecord(
                    edge_id=f"e_{human_node.node_id}_to_{outcome_id}",
                    source_id=human_node.node_id,
                    target_id=outcome_id,
                    origin="HUMAN_HAG",
                    alpha_lit=1.5,
                    beta_lit=1.0,
                    w_vague=0.30,
                    pag_endpoint=PAGEndpoint.PARTIAL_UV,
                    opinion_u=0.65,
                )
                kb.t1.apply_operation(
                    ctx,
                    ACEOperation(
                        op_type=ACEOperationType.UPSERT_EDGE_SKELETON,
                        payload=edge.model_dump(mode="json"),
                        reason="Link human-added variable to outcome with high initial uncertainty",
                    ),
                )
                # Also synchronize active proportion ParameterClusters when adding observable/controllable factor
                if human_node.role in (VariableRole.OBSERVABLE, VariableRole.CONTROLLABLE):
                    latest_t1 = kb.t1.replay(ctx)
                    for cluster in latest_t1.active_clusters():
                        if cluster.target_node_id == outcome_id and human_node.node_id not in cluster.factor_node_ids:
                            updated_cluster = cluster.model_copy(
                                update={
                                    "factor_node_ids": [*cluster.factor_node_ids, human_node.node_id],
                                    "alpha_lit": [*cluster.alpha_lit, 0.5],
                                    "emp_counts": [*cluster.emp_counts, 0.0],
                                }
                            )
                            kb.t1.apply_operation(
                                ctx,
                                ACEOperation(
                                    op_type=ACEOperationType.UPSERT_PARAMETER_CLUSTER,
                                    payload=updated_cluster.model_dump(mode="json"),
                                    reason=f"Include human-added factor {human_node.node_id} in proportion cluster",
                                ),
                            )

        for merge in patch.merge_instructions:
            merged_node = VariableNode(
                node_id=merge.new_node_id,
                name=merge.new_name,
                role=VariableRole.OBSERVABLE,
                description=merge.description,
                origin="HUMAN_HAG",
            )
            kb.t1.apply_operation(
                ctx,
                ACEOperation(
                    op_type=ACEOperationType.MERGE_NODES,
                    payload={
                        "source_node_ids": merge.source_node_ids,
                        "merged_node": merged_node.model_dump(mode="json"),
                    },
                    reason=f"Human merged {merge.source_node_ids} into {merge.new_node_id}",
                ),
            )

        for nid in patch.remove_variable_ids:
            kb.t1.apply_operation(
                ctx,
                ACEOperation(
                    op_type=ACEOperationType.REMOVE_NODE,
                    payload={"node_id": nid},
                    reason="Human removed variable at HAG",
                ),
            )

        for fix in patch.edge_direction_fixes:
            kb.t1.apply_operation(
                ctx,
                ACEOperation(
                    op_type=ACEOperationType.FIX_EDGE_DIRECTION,
                    payload={"edge_id": fix.edge_id, "pag_endpoint": fix.pag_endpoint.value},
                    reason="Human refined prior PAG endpoint at HAG",
                ),
            )

        # 3. T3 Ban low-quality sources (retain audit record, exclude from recall)
        for sid in patch.ban_source_ids:
            kb.t3.tag_source(ctx, sid, BANNED_TAG)

        # 4. Mount private empirical datasets into immutable ReadOnlyDataVault
        mounted_ids: List[str] = []
        for raw_path in patch.upload_dataset_paths:
            entry = kb.vault.mount_file(
                ctx,
                Path(raw_path),
                description=patch.freeform_notes or "Uploaded at M0-4 HAG",
            )
            mounted_ids.append(entry.dataset_id)

        return updated_slots, mounted_ids

    async def generate_stop_report(
        self,
        ctx: CallerContext,
        pkg: CalibrationPackage,
    ) -> str:
        """Generate an exploratory evidence synthesis report when human selects HAG STOP."""
        block = self.evolve_registry.get_latest(ctx, "m0.stop_report.system")
        system_prompt = block.content if block else M0_STOP_REPORT_SYSTEM_PROMPT
        return await self.llm.privileged.complete_text(
            system_prompt=system_prompt,
            user_prompt=(
                "人类决定在 M0 阶段选择 STOP（文献证据已足够支持探索性决策）。"
                "请基于以下 5 张结构化校准包信息生成《探索性证据综合报告》：\n\n"
                f"{pkg.to_markdown()}"
            ),
            call_tag="m0_stop_report",
        )
