"""M2 Hypothesis & Executable Forward Model Generator (reads ONLY M1-passed T3 briefs, zero direct T3 access)."""

from __future__ import annotations

from typing import List

from rsi.evolve.registry import EvolveBlockRegistry
from rsi.kb.models import HypothesisSet, ResearchProgramCharter, VariableNode
from rsi.llm.gateway import LLMGateway
from rsi.m1.schemas import InquiryObjective
from rsi.m2.prompts import M2_GENERATOR_SYSTEM_PROMPT, M2_REVISER_SYSTEM_PROMPT
from rsi.m2.schemas import HypothesisSetDraft
from rsi.types import CallerContext


def _format_objective_context(
    charter: ResearchProgramCharter,
    objective: InquiryObjective,
    active_nodes: List[VariableNode],
    historical_sets: List[HypothesisSet],
    notes: str = "",
) -> str:
    node_map = {n.node_id: n for n in active_nodes}
    scoped_nodes = "\n".join(
        f"- {nid}: {node_map[nid].name} ({node_map[nid].role.value})"
        for nid in objective.minimal_sufficient_node_ids
        if nid in node_map
    )
    t3_briefs = "\n".join(
        f"- [{b.source_id}] ({b.pub_year}, {b.grade}, ESS={b.ess_single:.2f}) {b.title} | "
        f"triples={'; '.join(b.matched_triples)}"
        for b in objective.t3_evidence_briefs
    )
    hist_summary = "\n".join(
        f"- {hs.hypothesis_set_id}: "
        + "; ".join(f"{h.hid}({h.role.value}, p={h.prior_weight}): {h.summary[:80]}" for h in hs.competing_hypotheses)
        for hs in historical_sets[-5:]
    )
    return (
        f"T0 锁定目标：{charter.query_raw}\n"
        f"T0 锁定范围：人群={charter.scope.population} | 场景={charter.scope.scenario}\n"
        f"M1 界定子问题（{objective.objective_id}）：{objective.problem_statement}\n"
        f"收敛轨道：{objective.convergence_track.value} | 推荐实证通道：{objective.recommended_channel}\n"
        f"最小充分子图节点：\n{scoped_nodes}\n"
        f"M1 提示的疑似调节/混杂变量：{', '.join(objective.suspected_latent_moderators) or '无'}\n"
        f"M1 稀疏传参的 T3 精简证据（3-5 条）：\n{t3_briefs or '（无）'}\n"
        f"T2 历史已预注册假设（新假设须避免重复）：\n{hist_summary or '（暂无历史）'}\n"
        f"附加要求：{notes or '无'}"
    )


def normalize_draft_priors(draft: HypothesisSetDraft) -> HypothesisSetDraft:
    """Gently normalize minor floating-point rounding drift while preserving strict p_min >= 0.05."""
    weights = [h.prior_weight for h in draft.competing_hypotheses]
    total = sum(weights)
    if total > 0 and abs(total - 1.0) <= 0.02 and abs(total - 1.0) > 1e-7:
        scaled = [round(w / total, 6) for w in weights]
        # Absorb residual into largest weight so exact sum == 1.0
        max_idx = max(range(len(scaled)), key=lambda i: scaled[i])
        scaled[max_idx] = round(scaled[max_idx] + (1.0 - sum(scaled)), 6)
        updated = [
            h.model_copy(update={"prior_weight": w})
            for h, w in zip(draft.competing_hypotheses, scaled)
        ]
        return draft.model_copy(update={"competing_hypotheses": updated})
    return draft


class HypothesisGenerator:
    """Generates and revises mutually exclusive competing hypothesis sets + executable forward code."""

    def __init__(self, llm: LLMGateway, evolve_registry: EvolveBlockRegistry) -> None:
        self.llm = llm
        self.evolve_registry = evolve_registry

    async def generate(
        self,
        ctx: CallerContext,
        charter: ResearchProgramCharter,
        objective: InquiryObjective,
        active_nodes: List[VariableNode],
        historical_sets: List[HypothesisSet],
        notes: str = "",
    ) -> HypothesisSetDraft:
        block = self.evolve_registry.get_latest(ctx, "m2.generator.system")
        system_prompt = block.content if block else M2_GENERATOR_SYSTEM_PROMPT
        user_prompt = _format_objective_context(
            charter, objective, active_nodes, historical_sets, notes=notes
        )
        draft = await self.llm.privileged.complete_structured(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            schema_cls=HypothesisSetDraft,
            call_tag="m2_generator",
        )
        return normalize_draft_priors(draft)

    async def revise(
        self,
        ctx: CallerContext,
        previous_draft: HypothesisSetDraft,
        feedback_summary: str,
    ) -> HypothesisSetDraft:
        block = self.evolve_registry.get_latest(ctx, "m2.reviser.system")
        system_prompt = block.content if block else M2_REVISER_SYSTEM_PROMPT
        user_prompt = (
            f"上一版草案 JSON：\n{previous_draft.model_dump_json(indent=2)}\n\n"
            f"必须修复的审查/沙盒/去重反馈：\n{feedback_summary}"
        )
        revised = await self.llm.privileged.complete_structured(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            schema_cls=HypothesisSetDraft,
            call_tag="m2_reviser",
        )
        return normalize_draft_priors(revised)
