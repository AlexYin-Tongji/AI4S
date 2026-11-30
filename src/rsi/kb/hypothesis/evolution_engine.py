"""L3 Co-Scientist Hypothesis Evolution Engine: Generate -> Proximity Dedup -> Critic & Backdoor -> Elo Debate."""

from __future__ import annotations

import itertools
from typing import Dict, List, Sequence, Tuple
from uuid import uuid4

import numpy as np

from rsi.kb.hypothesis.models import (
    CompetingHypothesisBatch,
    CritiqueOutput,
    DebateMatchResult,
    EvolvedHypothesis,
    HypothesisCritique,
    HypothesisEvolutionReport,
    PairwiseDebateOutput,
    ResearchQuestion,
)
from rsi.kb.info.facade import InformationLayerFacade
from rsi.kb.models import ClaimRef, ProvenanceBundle
from rsi.kb.world.facade import WorldModelFacade
from rsi.llm.gateway import LLMGateway
from rsi.types import CallerContext, HypothesisStatus

_GENERATE_SYSTEM = """你是自动化科研假设生成器（对标 Google AI Co-Scientist · Generation Agent）。
针对给定的科学问题，请提出 2-4 个**互斥且可区分的竞争假设**（CompetingHypothesisBatch）：
- 至少包含 1 个 BASELINE_NULL 或 EXISTING_EXPLANATION（保守/主流对照）；
- 至少包含 1-2 个 NOVEL_MECHANISM 或 BOUNDARY_MODERATOR（新机理或条件调节解释）；
- 每条假设必须给出：清晰的 mechanism_statement、fair baseline_ref、可证伪判据 falsifiable_criteria、以及对 L2 因果世界模型的显式修补提案 proposed_world_patch（如 ADD_MECHANISM_NODE / SPLIT_REGIME / CONFIRM_EDGE / REFUTE_EDGE）；
- 若涉及明确的干预变量与结果变量，请填写 L2 中真实存在的 treatment_node_id 和 outcome_node_id。"""

_CRITIC_SYSTEM = """你是严谨的虚拟同行评议审稿人（Reflection / Critic Agent）。
请对照 L4 检索出的既有文献原子论断以及 L2 Pearl 因果识别结果，审查这条候选假设：
1. 判断是否已被既有文献直接证实或证伪（already_tested_in_literature，若重叠请列出 overlapping_claim_ids）；
2. 检查其可证伪性（falsifiability_score）与方法学严谨度（methodological_rigor），特别是是否忽略了 L2 提示的混杂变量调整集或对撞变量陷阱；
3. 给出 verdict（PASS / REVISE / REJECT）与具体可执行的修改建议。"""

_DEBATE_SYSTEM = """你是科研假设锦标赛裁判（Ranking / Debate Agent）。
请对同一科学问题下的两条竞争假设 A 与 B 进行两两科学辩论对比：
从机制解释力、与现有文献证据的契合度、新颖性、可证伪性与实验可行性五个维度权衡，裁决 winner（A / B / TIE）与 margin（clear / narrow / tie），并给出简明理由。"""


def _elo_update(rating_a: float, rating_b: float, score_a: float, k_factor: float = 32.0) -> Tuple[float, float]:
    expected_a = 1.0 / (1.0 + 10.0 ** ((rating_b - rating_a) / 400.0))
    expected_b = 1.0 - expected_a
    delta_a = k_factor * (score_a - expected_a)
    delta_b = k_factor * ((1.0 - score_a) - expected_b)
    return round(delta_a, 2), round(delta_b, 2)


class HypothesisEvolutionEngine:
    """Co-Scientist inspired Generate -> Proximity Dedup -> Literature/Causal Critic -> Elo Debate pipeline."""

    def __init__(self, llm: LLMGateway, proximity_dedup_threshold: float = 0.86) -> None:
        self.llm = llm
        self.proximity_dedup_threshold = proximity_dedup_threshold

    async def _proximity_dedup(
        self,
        info: InformationLayerFacade,
        hypotheses: List[EvolvedHypothesis],
    ) -> Tuple[List[EvolvedHypothesis], int]:
        """Cluster semantically near-duplicate hypotheses using L4 EmbeddingProvider (Proximity Graph)."""
        if len(hypotheses) <= 1:
            for i, h in enumerate(hypotheses):
                hypotheses[i] = h.model_copy(update={"proximity_cluster_id": f"pclus_{i}"})
            return hypotheses, 0

        texts = [f"{h.title}. {h.mechanism_statement} {h.falsifiable_criteria}" for h in hypotheses]
        mat = await info.embedder.embed_texts(texts)
        sims = mat @ mat.T

        kept: List[EvolvedHypothesis] = []
        kept_indices: List[int] = []
        deduped = 0
        for idx, h in enumerate(hypotheses):
            dup_of = None
            cluster_id = f"pclus_{len(kept)}"
            for k_pos, prev_idx in enumerate(kept_indices):
                # Never collapse a BASELINE_NULL into a NOVEL_MECHANISM even if wording overlaps
                if hypotheses[prev_idx].role == h.role and float(sims[idx, prev_idx]) >= self.proximity_dedup_threshold:
                    dup_of = kept[k_pos].hypothesis_id
                    cluster_id = kept[k_pos].proximity_cluster_id or f"pclus_{k_pos}"
                    break
            if dup_of is not None:
                deduped += 1
            else:
                kept.append(h.model_copy(update={"proximity_cluster_id": cluster_id}))
                kept_indices.append(idx)
        return kept, deduped

    async def _critique_and_ground_hypothesis(
        self,
        ctx: CallerContext,
        hyp: EvolvedHypothesis,
        info: InformationLayerFacade,
        world: WorldModelFacade,
    ) -> Tuple[EvolvedHypothesis, HypothesisCritique]:
        # 1. Active literature check against L4 to detect already-solved/refuted claims
        query = f"{hyp.title} {hyp.mechanism_statement}"
        recalled = await info.retrieve_claims(ctx, query=query, top_k=6)
        lit_brief = "\n".join(
            f"- [{r.claim.claim_id}] (score={r.score:.2f}, {r.source.pub_year}) "
            f"{r.claim.statement or f'{r.claim.subject} {r.claim.predicate} {r.claim.obj}'}"
            for r in recalled
        ) or "（L4 中未检索到高度重合论断）"

        # 2. Deterministic Pearl Backdoor / Collider identification from L2 when nodes are specified
        world_state = world.get_state(ctx)
        adj_set: List[str] = []
        colliders: List[str] = []
        id_method = ""
        causal_note = "（未绑定具体 L2 处理/结果节点对，跳过后门自动识别）"
        if (
            hyp.treatment_node_id
            and hyp.outcome_node_id
            and hyp.treatment_node_id in world_state.variables
            and hyp.outcome_node_id in world_state.variables
        ):
            id_res = world.identify_effect(ctx, hyp.treatment_node_id, hyp.outcome_node_id)
            adj_set = list(id_res.minimal_adjustment_set)
            colliders = list(id_res.forbidden_colliders)
            id_method = id_res.method
            causal_note = (
                f"Pearl 识别结果：identifiable={id_res.identifiable}, method={id_res.method}, "
                f"minimal_adjustment_set={adj_set}, forbidden_colliders={colliders}. {id_res.explanation}"
            )

        out = await self.llm.privileged.complete_structured(
            system_prompt=_CRITIC_SYSTEM,
            user_prompt=(
                f"候选假设 [{hyp.hypothesis_id}] ({hyp.role.value})：{hyp.title}\n"
                f"- 机理陈述：{hyp.mechanism_statement}\n"
                f"- 基线参照：{hyp.baseline_ref}\n"
                f"- 可证伪判据：{hyp.falsifiable_criteria}\n"
                f"- 拟修补 L2 图操作：{hyp.proposed_world_patch.model_dump(mode='json')}\n\n"
                f"### L4 查重与反证检索结果\n{lit_brief}\n\n"
                f"### L2 因果识别引擎确定性报告\n{causal_note}\n\n"
                "请返回结构化审稿意见 CritiqueOutput。"
            ),
            schema_cls=CritiqueOutput,
            call_tag=f"l3_critique_{hyp.hypothesis_id}",
        )
        valid_cids = {r.claim.claim_id for r in recalled}
        critique = HypothesisCritique(
            hypothesis_id=hyp.hypothesis_id,
            verdict=out.verdict,
            novelty_score=out.novelty_score,
            falsifiability_score=out.falsifiability_score,
            methodological_rigor=out.methodological_rigor,
            already_tested_in_literature=out.already_tested_in_literature,
            overlapping_claim_ids=[cid for cid in out.overlapping_claim_ids if cid in valid_cids],
            confounder_warnings=list(
                dict.fromkeys(
                    [
                        *out.confounder_warnings,
                        *(
                            [f"L2 Pearl Engine: Do NOT condition on collider/descendant {colliders}"]
                            if colliders
                            else []
                        ),
                    ]
                )
            ),
            revision_suggestions=out.revision_suggestions,
            summary=out.summary,
        )
        updated_hyp = hyp.model_copy(
            update={
                "required_adjustment_set": adj_set,
                "forbidden_colliders": colliders,
                "identification_method": id_method,
                "critiques": [*hyp.critiques, critique],
            }
        )
        return updated_hyp, critique

    async def _run_tournament(
        self,
        question: ResearchQuestion,
        group: List[EvolvedHypothesis],
    ) -> Tuple[List[EvolvedHypothesis], List[DebateMatchResult]]:
        if len(group) < 2:
            return group, []

        ratings: Dict[str, float] = {h.hypothesis_id: h.elo_rating for h in group}
        matches: List[DebateMatchResult] = []
        # Pairwise debates capped at 6 matches per question group for cost control
        pairs = list(itertools.combinations(group, 2))[:6]
        for ha, hb in pairs:
            crit_a = ha.critiques[-1].summary if ha.critiques else ""
            crit_b = hb.critiques[-1].summary if hb.critiques else ""
            res = await self.llm.privileged.complete_structured(
                system_prompt=_DEBATE_SYSTEM,
                user_prompt=(
                    f"核心科学问题：{question.title} — {question.question_statement}\n\n"
                    f"### 假设 A [{ha.hypothesis_id}] ({ha.role.value})\n"
                    f"- 标题：{ha.title}\n- 机理：{ha.mechanism_statement}\n"
                    f"- 证伪判据：{ha.falsifiable_criteria}\n- 审稿摘要：{crit_a}\n\n"
                    f"### 假设 B [{hb.hypothesis_id}] ({hb.role.value})\n"
                    f"- 标题：{hb.title}\n- 机理：{hb.mechanism_statement}\n"
                    f"- 证伪判据：{hb.falsifiable_criteria}\n- 审稿摘要：{crit_b}\n\n"
                    "请给出公正的科学辩论裁决 PairwiseDebateOutput。"
                ),
                schema_cls=PairwiseDebateOutput,
                call_tag=f"l3_debate_{ha.hypothesis_id}_{hb.hypothesis_id}",
            )
            if res.winner == "A":
                score_a, win_id = 1.0, ha.hypothesis_id
            elif res.winner == "B":
                score_a, win_id = 0.0, hb.hypothesis_id
            else:
                score_a, win_id = 0.5, "TIE"
            da, db = _elo_update(ratings[ha.hypothesis_id], ratings[hb.hypothesis_id], score_a)
            ratings[ha.hypothesis_id] = round(ratings[ha.hypothesis_id] + da, 2)
            ratings[hb.hypothesis_id] = round(ratings[hb.hypothesis_id] + db, 2)
            matches.append(
                DebateMatchResult(
                    question_id=question.question_id,
                    hypothesis_a_id=ha.hypothesis_id,
                    hypothesis_b_id=hb.hypothesis_id,
                    winner_id=win_id,
                    margin=res.margin,
                    elo_delta_a=da,
                    elo_delta_b=db,
                    reasoning=res.reasoning,
                )
            )

        updated = [h.model_copy(update={"elo_rating": ratings[h.hypothesis_id]}) for h in group]
        updated.sort(key=lambda h: h.elo_rating, reverse=True)
        return updated, matches

    async def generate_and_evolve(
        self,
        ctx: CallerContext,
        questions: Sequence[ResearchQuestion],
        info: InformationLayerFacade,
        world: WorldModelFacade,
        max_questions_to_expand: int = 3,
    ) -> HypothesisEvolutionReport:
        """Execute full Generate -> Proximity Dedup -> Critic & Backdoor -> Elo Tournament pipeline."""
        world_state = world.get_state(ctx)
        claims_by_id = {c.claim_id: c for c in info.list_claims(ctx)}
        nodes_catalog = "\n".join(
            f"- {v.node_id} ({v.name} | {v.category.value})" for v in world_state.active_variables()
        )
        edges_catalog = "\n".join(
            f"- {e.edge_id}: {e.source_id} {e.pag_endpoint.value} {e.target_id} (ctx={e.condition_context})"
            for e in world_state.active_edges()
        )

        target_qs = list(questions)[:max_questions_to_expand]
        total_generated = 0
        total_deduped = 0
        total_rejected = 0
        all_matches: List[DebateMatchResult] = []
        all_survivors: List[EvolvedHypothesis] = []

        for q in target_qs:
            group_id = f"hgrp_{uuid4().hex[:8]}"
            recalled_claims = await info.retrieve_claims(ctx, query=f"{q.title} {q.question_statement}", top_k=8)
            ev_txt = "\n".join(
                f"- [{r.claim.claim_id}] {r.claim.statement or f'{r.claim.subject} {r.claim.predicate} {r.claim.obj}'}"
                for r in recalled_claims
            ) or "（无额外论断）"

            batch = await self.llm.privileged.complete_structured(
                system_prompt=_GENERATE_SYSTEM,
                user_prompt=(
                    f"科学问题 [{q.question_id}] ({q.taxonomy.value})：{q.title}\n"
                    f"- 问题描述：{q.question_statement}\n"
                    f"- 提出依据：{q.rationale}\n"
                    f"- 疑似调节因子：{', '.join(q.suspected_moderators) or '待定'}\n\n"
                    f"### L2 因果世界模型目录\n节点：\n{nodes_catalog}\n边：\n{edges_catalog}\n\n"
                    f"### L4 相关原子论断\n{ev_txt}\n\n"
                    "请提出 2-4 个结构清晰、可证伪的互斥竞争假设。"
                ),
                schema_cls=CompetingHypothesisBatch,
                call_tag=f"l3_generate_{q.question_id}",
            )

            raw_hyps: List[EvolvedHypothesis] = []
            for draft in batch.hypotheses:
                refs = [
                    ClaimRef(
                        paper_id=claims_by_id[cid].source_id,
                        claim_id=cid,
                        quote=claims_by_id[cid].verbatim_quote or claims_by_id[cid].statement[:160],
                        evidence_loc=claims_by_id[cid].evidence_loc or claims_by_id[cid].chunk_id,
                    )
                    for cid in draft.supporting_claim_ids
                    if cid in claims_by_id
                ] or list(q.claim_refs[:3])
                raw_hyps.append(
                    EvolvedHypothesis(
                        question_id=q.question_id,
                        competing_group_id=group_id,
                        role=draft.role,
                        title=draft.title,
                        mechanism_statement=draft.mechanism_statement,
                        baseline_ref=draft.baseline_ref,
                        formal_prediction=draft.formal_prediction,
                        falsifiable_criteria=draft.falsifiable_criteria,
                        proposed_world_patch=draft.proposed_world_patch,
                        treatment_node_id=draft.treatment_node_id,
                        outcome_node_id=draft.outcome_node_id,
                        grounded_in=ProvenanceBundle(
                            pag_node_ids=list(q.target_node_ids),
                            pag_edge_ids=list(q.target_edge_ids),
                            claim_refs=refs,
                            issue_ids=[q.question_id],
                        ),
                        status=HypothesisStatus.DRAFT,
                    )
                )

            total_generated += len(raw_hyps)
            deduped_hyps, n_dedup = await self._proximity_dedup(info, raw_hyps)
            total_deduped += n_dedup

            critiqued_survivors: List[EvolvedHypothesis] = []
            for hyp in deduped_hyps:
                updated_h, critique = await self._critique_and_ground_hypothesis(ctx, hyp, info, world)
                if critique.verdict == "REJECT":
                    total_rejected += 1
                    continue
                critiqued_survivors.append(updated_h)

            ranked, matches = await self._run_tournament(q, critiqued_survivors)
            all_matches.extend(matches)
            all_survivors.extend(ranked)

        all_survivors.sort(key=lambda h: h.elo_rating, reverse=True)
        return HypothesisEvolutionReport(
            question_ids=[q.question_id for q in target_qs],
            generated_count=total_generated,
            deduplicated_count=total_deduped,
            rejected_count=total_rejected,
            debate_matches=all_matches,
            surviving_hypotheses=all_survivors,
        )
