"""M2 Hypothesis & Executable Forward Model Generator (reads ONLY M1-passed T3 briefs, zero direct T3 access)."""

from __future__ import annotations

from typing import List
import json

from pydantic import model_validator

from rsi.evolve.registry import EvolveBlockRegistry
from rsi.kb.models import HypothesisSet, ResearchProgramCharter, VariableNode
from rsi.llm.gateway import LLMGateway
from rsi.m1.schemas import InquiryObjective
from rsi.m2.prompts import M2_GENERATOR_SYSTEM_PROMPT, M2_REVISER_SYSTEM_PROMPT
from rsi.m2.schemas import HypothesisRevisionPatch, HypothesisSetDraft, PriorProbeDesign
from rsi.m2.review_scope import ReviewedDraft
from rsi.types import CallerContext


def format_objective_context(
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
    t0_prefix = (
        f"{charter.compiled_prompt_block}\nT0 锁定范围：{charter.scope.model_dump_json()}"
        if charter.compiled_prompt_block
        else (
            f"T0 锁定目标：{charter.query_raw}\n"
            f"T0 锁定范围：{charter.scope.model_dump_json()}"
        )
    )
    return (
        "请给出精炼的 parameter_space（3-8 个核心参数及上下界）以及仅用于自检与去重的轻量锚定探针 probe"
        "（4-8 行典型边界对比，硬上限 12 行；完整实验矩阵与网格扫描由 M3 负责，不要堆砌大量行）。\n"
        "互斥备选项使用 categorical 并将各行归一化为 1；不同情境下的事件发生概率用 conditional_binary："
        "每行情境独立返回 P(发生|该情境)，禁止跨行归一化，并给出 binary_outcome_labels=[未发生,发生]。"
        "每个前向模型严格按 probe.columns 顺序读取输入，并体现竞争机理间的可区分预测。\n"
        f"{t0_prefix}\n"
        f"M1 界定子问题（{objective.objective_id}）：{objective.problem_statement}\n"
        f"目标参数簇：{objective.target_parameter_cluster_id or '无'} | 允许的实验通道：{', '.join(objective.allowed_empirical_channels)}\n"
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
        system_prompt = block.content if block and block.version > 1 else M2_GENERATOR_SYSTEM_PROMPT
        user_prompt = format_objective_context(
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
        research_context: str,
    ) -> HypothesisSetDraft:
        block = self.evolve_registry.get_latest(ctx, "m2.reviser.system")
        system_prompt = block.content if block and block.version > 1 else M2_REVISER_SYSTEM_PROMPT
        user_prompt = (
            f"{research_context}\n\n"
            f"上一版草案 JSON：\n{previous_draft.model_dump_json()}\n\n"
            "请精准修复下方反馈中的问题，保持 probe 精简在 4-8 行（严禁超过 12 行），所有模型严格按 probe.columns 顺序读取输入。\n"
            f"审查和执行反馈：\n{feedback_summary}"
        )
        revised = await self.llm.privileged.complete_structured(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            schema_cls=HypothesisSetDraft,
            call_tag="m2_reviser",
        )
        return normalize_draft_priors(revised)

    async def revise_blockers(
        self, ctx: CallerContext, current: HypothesisSetDraft, previous: ReviewedDraft, research_context: str,
        execution_feedback: str = "",
    ) -> HypothesisSetDraft:
        targets = previous.targeted_hids
        probe = current.probe
        assert probe is not None
        protected = [h.hid for h in current.competing_hypotheses if h.hid not in targets]
        editable = [h.model_dump(mode="json") for h in current.competing_hypotheses if h.hid in targets]
        system = self.evolve_registry.get_latest(ctx, "m2.reviser.system")
        prompt = (
            f"{research_context}\n当前待关闭的阻断意见：\n{previous.repair_instructions()}\n"
            f"当前执行门控反馈：{execution_feedback or '无'}\n"
            f"允许修改的候选：{json.dumps(editable, ensure_ascii=False, separators=(',', ':'))}\n"
            f"已冻结的其他候选：{protected}。保留各候选的标识、角色和候选内容中的先验权重。\n"
            f"当前共用探针：{probe.model_dump_json()}\n"
            "返回局部补丁。candidate_updates 只列本次需要修改的候选，给出该候选的完整内容。"
            "优先修正程序或规则中已指出的矛盾；优先复用现有对照。确需调整时用 probe_edits 定点修改原行，"
            "或仅增补最少的匹配行，每次最多8行。复核时将重新计算各候选输出。"
            "先验探针只需证明该检验可实施；样本量、重复实验和统计功效安排在实验阶段。"
        )
        if previous.can_reweight:
            prompt += "\n若要修正基线先验，单独用 prior_weights 给出全组权重且总和为1，保留所有候选的程序和角色。"

        class TargetedPatch(HypothesisRevisionPatch):
            @model_validator(mode="after")
            def validate_targets(self):
                apply_revision_patch(current, self, targets, previous.can_reweight)
                return self

        patch = await self.llm.privileged.complete_structured(
            system_prompt=system.content if system and system.version > 1 else M2_REVISER_SYSTEM_PROMPT,
            user_prompt=prompt, schema_cls=TargetedPatch, call_tag="m2_reviser",
        )
        return apply_revision_patch(current, patch, targets, previous.can_reweight)


def apply_revision_patch(current: HypothesisSetDraft, patch: HypothesisRevisionPatch, targets: set[str],
                         can_reweight: bool = False) -> HypothesisSetDraft:
    """Merge only addressed hypotheses and bounded, numbered edits, preserving all other fields."""
    positions = {h.hid: i for i, h in enumerate(current.competing_hypotheses)}
    hypotheses = current.competing_hypotheses.copy()
    changed = set()
    for update in patch.candidate_updates:
        if update.hid not in targets or update.hid not in positions or update.hid in changed:
            raise ValueError("局部修订只能更新未解决问题所涉及的候选，每个标识限一次。")
        index = positions[update.hid]
        original = hypotheses[index]
        if update.role != original.role or update.prior_weight != original.prior_weight:
            raise ValueError("局部修订必须保留已冻结的角色和先验权重。")
        hypotheses[index] = update
        changed.add(update.hid)
    if patch.prior_weights:
        weights = patch.prior_weights
        if (not can_reweight or weights.keys() != positions.keys() or abs(sum(weights.values()) - 1.0) > 1e-6
                or any(not .05 <= w <= .90 for w in weights.values())):
            raise ValueError("只有基线或先验硬伤允许单独重分配全组先验，须覆盖原候选、满足范围并归一化。")
        hypotheses = [h.model_copy(update={"prior_weight": weights[h.hid]}) for h in hypotheses]
    probe = current.probe
    if patch.probe_edits:
        if probe is None:
            raise ValueError("缺少原始探针。")
        rows, labels = probe.rows.copy(), probe.row_labels.copy()
        replaced = set()
        for edit in patch.probe_edits:
            if edit.row_number is None:
                rows.append(edit.values)
                labels.append(edit.label)
            elif edit.row_number > len(probe.rows) or edit.row_number in replaced:
                raise ValueError("只能更新原有探针行，每一行限一次。")
            else:
                replaced.add(edit.row_number)
                rows[edit.row_number - 1], labels[edit.row_number - 1] = edit.values, edit.label
        probe = PriorProbeDesign.model_validate({**probe.model_dump(), "rows": rows, "row_labels": labels})
    return current.model_copy(update={"competing_hypotheses": hypotheses, "probe": probe})
