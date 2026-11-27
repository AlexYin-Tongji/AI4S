"""M1 Neuro-Symbolic Problem Framer: P-LLM synthesis + deterministic anti-hallucination validator."""

from __future__ import annotations

from typing import Dict, List, Optional

from rsi.evolve.registry import EvolveBlockRegistry
from rsi.kb.models import CausalEdgeRecord, ResearchProgramCharter, VariableNode
from rsi.kb.t1_causal_graph import T1GraphState
from rsi.llm.gateway import LLMGateway
from rsi.m1.prompts import M1_FRAMER_SYSTEM_PROMPT
from rsi.m1.schemas import (
    CandidateSubgraph,
    ConvergenceTrack,
    HumanDataRequest,
    InquiryObjective,
    LLMProblemFrameDraft,
    M1EntryReason,
    T3AwakeningReport,
)
from rsi.types import CallerContext, PAGEndpoint, VariableRole


def _render_minimal_mermaid(
    node_ids: List[str],
    edge_ids: List[str],
    active_nodes: Dict[str, VariableNode],
    active_edges: Dict[str, CausalEdgeRecord],
) -> str:
    lines = ["flowchart LR"]
    node_set = set(node_ids)
    for nid in node_ids:
        node = active_nodes.get(nid)
        if node is None:
            continue
        lines.append(f'    {nid}["{node.name} ({node.role.value})"]')
    for eid in edge_ids:
        edge = active_edges.get(eid)
        if edge is None or edge.source_id not in node_set or edge.target_id not in node_set:
            continue
        arrow = "-->" if edge.pag_endpoint == PAGEndpoint.DIRECTED_UV else "-.->"
        label = f"{edge.pag_endpoint.value} | u={edge.opinion_u:.2f}, c={edge.conflict_score:.2f}"
        lines.append(f'    {edge.source_id} {arrow}|"{label}"| {edge.target_id}')
    return "\n".join(lines)


def _select_convergence_track(
    selected: CandidateSubgraph,
) -> ConvergenceTrack:
    if selected.target_cluster_id is not None:
        return ConvergenceTrack.PROPORTION_ESTIMATION
    return ConvergenceTrack.STRUCTURAL_CAUSAL


class ProblemFramer:
    """Synthesizes validated InquiryObjective from deterministic subgraph selection + P-LLM framing."""

    def __init__(self, llm: LLMGateway, evolve_registry: EvolveBlockRegistry) -> None:
        self.llm = llm
        self.evolve_registry = evolve_registry

    async def frame(
        self,
        ctx: CallerContext,
        project_id: str,
        round_index: int,
        entry_reason: M1EntryReason,
        charter: ResearchProgramCharter,
        t1_state: T1GraphState,
        selected: CandidateSubgraph,
        all_candidates: List[CandidateSubgraph],
        t3_awakening: T3AwakeningReport,
        allowed_channels: List[str],
        infeasible_channels: List[str],
        t0_review_alert: bool = False,
        t0_review_reason: Optional[str] = None,
        notes: str = "",
    ) -> InquiryObjective:
        active_nodes: Dict[str, VariableNode] = {n.node_id: n for n in t1_state.active_nodes()}
        active_edges: Dict[str, CausalEdgeRecord] = {e.edge_id: e for e in t1_state.active_edges()}

        node_catalog = "\n".join(
            f"- {nid}: {active_nodes[nid].name} ({active_nodes[nid].role.value})"
            for nid in selected.node_ids
            if nid in active_nodes
        )
        edge_catalog = "\n".join(
            f"- {eid}: {active_edges[eid].source_id} {active_edges[eid].pag_endpoint.value} "
            f"{active_edges[eid].target_id} (u={active_edges[eid].opinion_u:.2f}, c={active_edges[eid].conflict_score:.2f})"
            for eid in selected.edge_ids
            if eid in active_edges
        )
        t3_summary = "\n".join(
            f"- [{b.source_id}] ({b.pub_year}, {b.grade}, PPR={b.ppr_score:.2f}) {b.title} | "
            f"triples={'; '.join(b.matched_triples)}"
            for b in t3_awakening.briefs
        )

        block = self.evolve_registry.get_latest(ctx, "m1.framer.system")
        system_prompt = block.content if block else M1_FRAMER_SYSTEM_PROMPT
        calibrated = "\n".join(
            f"- {choice.question} {choice.value}" for choice in charter.scope.calibrated_choices.values()
        )
        t0_block = charter.compiled_prompt_block or (
            f"研究总目标（T0 Charter 锁定）：{charter.query_raw}\n"
            f"锁定研究范围：人群={charter.scope.population} | 场景={charter.scope.scenario} | 地域={charter.scope.region}"
        )
        user_prompt = (
            f"{t0_block}\n"
            f"人工确认的研究口径（优先于冷启动草案）：\n{calibrated or '此章程未单独记录槽位'}\n"
            f"研究范式：{charter.research_paradigm.value}\n"
            f"入口场景：{entry_reason.value}\n"
            f"确定性引擎已锁定的最高张力子图：{selected.subgraph_id}（{selected.title}）\n"
            "面向研究者的问题、解释和科学假设使用节点的可读名称，只有引用字段填写节点标识。\n"
            f"张力分解：Priority={selected.tension.priority_score:.4f}, mean_u={selected.tension.mean_u:.2f}, "
            f"mean_conflict={selected.tension.mean_conflict:.2f}, has_anomaly={selected.tension.has_anomaly}, "
            f"n_stagnant={selected.tension.n_stagnant}\n"
            f"可用节点列表：\n{node_catalog}\n"
            f"可用边列表：\n{edge_catalog or '（无边）'}\n"
            f"疑似调节/混杂线索：{', '.join(selected.suspected_moderators) or '暂无'}\n"
            f"允许的实证通道：{', '.join(allowed_channels) or '无可用通道（需请求人类补充）'}\n"
            f"已排除的不可行通道：{', '.join(infeasible_channels) or '无'}\n"
            f"稀疏唤醒的 T3 证据（限 3-5 条）：\n{t3_summary or '（本轮未唤醒 T3）'}\n"
            f"附加说明：{notes or '无'}"
        )

        draft = await self.llm.privileged.complete_structured(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            schema_cls=LLMProblemFrameDraft,
            call_tag="m1_framer",
        )

        # ---- Deterministic Anti-Hallucination & Contract Validation ----
        valid_nodes = [nid for nid in draft.minimal_sufficient_node_ids if nid in active_nodes]
        if len(valid_nodes) < 2:
            valid_nodes = [nid for nid in selected.node_ids if nid in active_nodes]
        # Ensure OUTCOME/METRIC node is always included
        outcome_ids = [n.node_id for n in active_nodes.values() if n.role.is_outcome_like()]
        for oid in outcome_ids:
            if oid not in valid_nodes:
                valid_nodes.append(oid)
        valid_node_set = set(valid_nodes)

        valid_edges = [
            eid
            for eid in draft.minimal_sufficient_edge_ids
            if eid in active_edges
            and active_edges[eid].source_id in valid_node_set
            and active_edges[eid].target_id in valid_node_set
        ]
        if not valid_edges:
            valid_edges = [
                eid
                for eid in selected.edge_ids
                if eid in active_edges
                and active_edges[eid].source_id in valid_node_set
                and active_edges[eid].target_id in valid_node_set
            ]

        # Reconcile empirical channel with Charter + M4 infeasibility exclusions
        human_data_request: Optional[HumanDataRequest] = None
        recommended_channel: Optional[str] = None
        if allowed_channels:
            recommended_channel = (
                draft.recommended_channel
                if draft.recommended_channel in allowed_channels
                else allowed_channels[0]
            )
        else:
            human_data_request = HumanDataRequest(
                reason="当前章程的实证通道均不可执行，请补充与研究口径匹配的数据或通道。",
                exhausted_channels=list(infeasible_channels),
                requested_data_description=(
                    f"请为子问题“{selected.title}”补充可用原始数据（如 CSV/Parquet）或授权新的外部实证采集通道。"
                ),
            )

        merged_moderators = sorted(
            {
                *selected.suspected_moderators,
                *(m.strip() for m in draft.suspected_latent_moderators if m.strip()),
            }
        )
        track = _select_convergence_track(selected)
        precision_targets = (
            {"target_ri_hdi_width": 0.06, "alpha_anom": 0.01, "tau_acc": 10.0}
            if track == ConvergenceTrack.PROPORTION_ESTIMATION
            else {"eps": 0.05, "tau_acc": 10.0, "tau_rej": 10.0, "alpha_anom": 0.01}
        )

        mermaid = _render_minimal_mermaid(valid_nodes, valid_edges, active_nodes, active_edges)

        return InquiryObjective(
            project_id=project_id,
            round_index=round_index,
            entry_reason=entry_reason,
            research_paradigm=charter.research_paradigm,
            convergence_track=track,
            # Deterministic engine locks selected_subgraph_id & tension_breakdown (LLM cannot tamper)
            selected_subgraph_id=selected.subgraph_id,
            selected_subgraph_title=selected.title,
            trigger_mode=selected.trigger_mode,
            tension_breakdown=selected.tension,
            problem_statement=draft.problem_statement.strip() or f"围绕“{selected.title}”开展实证检验与参数估计。",
            framing_rationale=draft.framing_rationale.strip()
            or f"该子图认知张力 Priority={selected.tension.priority_score:.4f} 排名第一。",
            minimal_sufficient_node_ids=valid_nodes,
            minimal_sufficient_edge_ids=valid_edges,
            minimal_subgraph_mermaid=mermaid,
            target_parameter_cluster_id=selected.target_cluster_id,
            suspected_latent_moderators=merged_moderators,
            allowed_empirical_channels=allowed_channels,
            recommended_channel=recommended_channel,
            attached_dataset_ids=list(charter.attached_dataset_ids),
            precision_targets=precision_targets,
            t3_awakening=t3_awakening,
            t3_evidence_briefs=t3_awakening.briefs,
            t0_review_alert=t0_review_alert,
            t0_review_reason=t0_review_reason,
            human_data_request=human_data_request,
            candidate_rankings=all_candidates,
        )
