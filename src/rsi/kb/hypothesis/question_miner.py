"""L3 Literature- and World-Graph-Grounded Scientific Question Miner."""

from __future__ import annotations

from typing import List

from rsi.kb.hypothesis.models import (
    MinedQuestionBatch,
    QuestionMiningReport,
    QuestionTaxonomy,
    ResearchQuestion,
)
from rsi.kb.info.facade import InformationLayerFacade
from rsi.kb.info.models import KnowledgeGap
from rsi.kb.models import ClaimRef
from rsi.kb.world.facade import WorldModelFacade
from rsi.llm.gateway import LLMGateway
from rsi.types import CallerContext, SectionRole

_QUESTION_MINER_SYSTEM = """你是跨学科科研知识库 L3（假设与问题层）的深度提问专家。
你的任务是精读 L4 信息层提供的文献全景、局限/讨论原文分块、跨文献矛盾，同时结合 L2 因果世界模型中的高无知边、高冲突边和 Causal BOED 高价值干预节点，提出**高含金量、可证伪、非平庸**的科学问题。
请覆盖以下 6 类科学问题分类学（taxonomy）中最具价值的方向：
1. CONTRADICTION（跨文献矛盾背后隐藏的调节机制或边界条件）
2. MISSING_MEDIATOR（已知 X 影响 Y，但中间传导黑箱尚未拆解）
3. BOUNDARY_ASSUMPTION_FAILURE（经典结论依赖的前置假设在边界外是否崩溃）
4. CROSS_CLUSTER_BRIDGE（子主题 A 的机制是否能迁移/解释子主题 B 的现象）
5. TRADEOFF_FRONTIER（两个指标间的经典权衡能否被新机制打破）
6. CAUSAL_IDENTIFICATION_GAP（L2 图谱中存在潜混杂或方向未定 o-o/o->，需要受控干预区分）

硬约束：
- 每个问题必须锚定真实的 target_node_ids / target_edge_ids 与 supporting_claim_ids；
- 若某关键问题在现有 L4 文献中明显证据不足，请设 needs_l4_followup=true 并给出精准的 followup_gap_hint，以驱动 L4 增量深研究。"""


class ScientificQuestionMiner:
    """Mines deep, grounded ResearchQuestions by jointly reading L4 evidence and L2 causal graph gaps."""

    def __init__(self, llm: LLMGateway) -> None:
        self.llm = llm

    async def mine_questions(
        self,
        ctx: CallerContext,
        research_topic: str,
        info: InformationLayerFacade,
        world: WorldModelFacade,
        max_questions: int = 6,
    ) -> QuestionMiningReport:
        landscape = info.get_landscape(ctx)
        wm = info.get_working_memory(ctx)
        claims = info.list_claims(ctx)
        claims_by_id = {c.claim_id: c for c in claims}

        # Explicitly read LIMITATIONS & DISCUSSION chunks from L4 (where real scientific questions live!)
        limitation_chunks = await info.retrieve_chunks(
            ctx,
            query=f"{research_topic} limitation failure boundary assumption contradiction",
            top_k=8,
            section_roles=[SectionRole.LIMITATIONS, SectionRole.DISCUSSION],
        )
        world_state = world.get_state(ctx)
        top_interventions = world.rank_interventions(ctx, top_k=5)

        clusters_txt = "\n".join(
            f"- [{c.node_id}] {c.title}：{c.summary} | 张力：{'; '.join(c.open_tensions[:3])}"
            for c in landscape.clusters
        ) or "（暂无主题簇）"

        contradictions_txt = "\n".join(
            f"- {ct.topic}: {ct.side_a_summary} VS {ct.side_b_summary}（疑似调节：{ct.suspected_boundary_factor}）"
            for ct in landscape.contradictions
        ) or "（暂无显式矛盾记录）"

        lim_txt = "\n".join(
            f"- [{r.chunk.chunk_id} | {r.source.title[:40]}] {r.chunk.text[:260]}"
            for r in limitation_chunks
        ) or "（暂无局限章节原文块）"

        nodes_txt = "\n".join(
            f"- {v.node_id} ({v.name} | {v.category.value} | {v.observability.value})"
            for v in world_state.active_variables()
        ) or "（暂无 L2 节点）"

        edges_txt = "\n".join(
            f"- {e.edge_id}: {e.source_id} {e.pag_endpoint.value} {e.target_id} "
            f"(u={e.opinion_u:.2f}, conflict={e.conflict_score:.2f}, regime_split={e.recommend_regime_split}, ctx={e.condition_context})"
            for e in sorted(
                world_state.active_edges(),
                key=lambda x: (x.recommend_regime_split, x.conflict_score, x.opinion_u),
                reverse=True,
            )[:15]
        ) or "（暂无 L2 边）"

        boed_txt = "\n".join(
            f"- do({iv.node_id}) EIG={iv.eig_score:.2f}: {iv.rationale}"
            for iv in top_interventions
        ) or "（暂无干预排序）"

        claims_txt = "\n".join(
            f"- [{c.claim_id}] ({c.claim_type.value}) {c.statement or f'{c.subject} {c.predicate} {c.obj}'}"
            for c in claims[:30]
        ) or "（暂无原子论断）"

        open_wm_gaps = ""
        if wm and wm.gaps:
            unresolved = [g for g in wm.gaps if g.status != "resolved"]
            if unresolved:
                open_wm_gaps = "\n### L4 尚未完全闭合的知识缺口\n" + "\n".join(
                    f"- [{g.gap_id}] ({g.kind}) {g.description}" for g in unresolved[:6]
                )

        batch = await self.llm.privileged.complete_structured(
            system_prompt=_QUESTION_MINER_SYSTEM,
            user_prompt=(
                f"研究课题：{research_topic}\n\n"
                f"### L4 主题景观综述\n{landscape.root.summary if landscape.root else '（无）'}\n{clusters_txt}\n\n"
                f"### L4 跨文献矛盾\n{contradictions_txt}\n\n"
                f"### L4 论文 Limitations/Discussion 关键原文分块\n{lim_txt}\n\n"
                f"### L4 原子论断目录\n{claims_txt}\n{open_wm_gaps}\n\n"
                f"### L2 因果世界模型节点与高张力边\n{nodes_txt}\n{edges_txt}\n\n"
                f"### L2 Causal BOED 高信息增益干预候选\n{boed_txt}\n\n"
                f"请提炼最多 {max_questions} 个高价值、互补的科学问题（MinedQuestionBatch）。"
            ),
            schema_cls=MinedQuestionBatch,
            call_tag="l3_mine_questions",
        )

        valid_nodes = set(world_state.variables.keys())
        valid_edges = set(world_state.edges.keys())
        questions: List[ResearchQuestion] = []
        followup_gaps: List[KnowledgeGap] = []

        for p in batch.questions[:max_questions]:
            refs = [
                ClaimRef(
                    paper_id=claims_by_id[cid].source_id,
                    claim_id=cid,
                    quote=claims_by_id[cid].verbatim_quote or claims_by_id[cid].statement[:160],
                    evidence_loc=claims_by_id[cid].evidence_loc or claims_by_id[cid].chunk_id,
                )
                for cid in p.supporting_claim_ids
                if cid in claims_by_id
            ]
            priority = round(
                0.40 * p.scientific_significance + 0.35 * p.novelty_score + 0.25 * p.testability_score,
                4,
            )
            rq = ResearchQuestion(
                taxonomy=p.taxonomy,
                title=p.title,
                question_statement=p.question_statement,
                rationale=p.rationale,
                target_node_ids=[n for n in p.target_node_ids if n in valid_nodes],
                target_edge_ids=[e for e in p.target_edge_ids if e in valid_edges],
                claim_refs=refs,
                suspected_moderators=p.suspected_moderators,
                needs_l4_followup=p.needs_l4_followup,
                followup_gap_hint=p.followup_gap_hint,
                scientific_significance=p.scientific_significance,
                testability_score=p.testability_score,
                novelty_score=p.novelty_score,
                priority_score=priority,
            )
            questions.append(rq)
            if rq.needs_l4_followup and rq.followup_gap_hint.strip():
                gap_kind = (
                    "contradiction"
                    if rq.taxonomy == QuestionTaxonomy.CONTRADICTION
                    else (
                        "missing_counterexample"
                        if rq.taxonomy == QuestionTaxonomy.BOUNDARY_ASSUMPTION_FAILURE
                        else "missing_mechanism"
                    )
                )
                followup_gaps.append(
                    KnowledgeGap(
                        gap_id=f"gap_l3_{rq.question_id}",
                        facet_id="l3_spiral",
                        kind=gap_kind,
                        description=f"[L3 追问 {rq.title}] {rq.followup_gap_hint}",
                        priority=min(1.0, rq.priority_score + 0.1),
                    )
                )

        questions.sort(key=lambda q: q.priority_score, reverse=True)
        return QuestionMiningReport(questions=questions, suggested_l4_gaps=followup_gaps)
