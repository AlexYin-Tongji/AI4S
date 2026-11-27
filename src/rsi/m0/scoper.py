"""M0-1 Intent Decomposition & Paradigm Scoping (never silently assumes missing definitions)."""

from __future__ import annotations

from rsi.evolve.registry import EvolveBlockRegistry
from rsi.llm.gateway import LLMGateway
from rsi.m0.prompts import M0_SCOPER_SYSTEM_PROMPT
from rsi.m0.schemas import AmbiguitySlot, IntentDecomposition
from rsi.types import CallerContext


def _ensure_required_ambiguity_slots(intent: IntentDecomposition) -> IntentDecomposition:
    """Deterministic anchor guardrail: ensure critical ambiguity slots are always surfaced."""
    slots = list(intent.ambiguity_slots)
    purposes = {s.effective_purpose() for s in slots}
    if not slots:
        slots.append(
            AmbiguitySlot(
                slot_id="study_scope",
                question=f"在什么条件下研究“{intent.target_construct.subject}”？",
                candidate_options=[intent.target_construct.subject],
                default_for_draft=intent.target_construct.subject,
            )
        )

    if intent.estimates_proportions() and "proportion_metric" not in purposes:
        slots.append(
            AmbiguitySlot(
                slot_id="proportion_operationalization",
                question="“占比/贡献度”的数学操作化口径",
                candidate_options=[
                    "离散选择模型 (MNL / Mixed Logit) 效用相对重要性 RI_k（推荐，可测边际权衡）",
                    "调研首要原因提及频次占比 p_k（Dirichlet-Multinomial 模型）",
                    "观测数据方差解释 / Shapley 归因占比",
                ],
                default_for_draft="待确认占比定义",
            )
        )

    if "empirical_channel" not in purposes:
        slots.append(
            AmbiguitySlot(
                slot_id="empirical_channel",
                question="后续 M3-M4 允许使用的实证获取通道",
                candidate_options=[
                    "分析已有观测数据", "执行预注册仿真实验", "收集新的实验或调研数据",
                ],
                default_for_draft="待人类选择",
            )
        )

    return intent.model_copy(update={"ambiguity_slots": slots})


class IntentScoper:
    """M0-1: Decomposes raw one-sentence research request into structured IntentDecomposition."""

    def __init__(self, llm: LLMGateway, evolve_registry: EvolveBlockRegistry) -> None:
        self.llm = llm
        self.evolve_registry = evolve_registry

    async def decompose(self, ctx: CallerContext, query_raw: str) -> IntentDecomposition:
        block = self.evolve_registry.get_latest(ctx, "m0.scoper.system")
        system_prompt = block.content if block else M0_SCOPER_SYSTEM_PROMPT
        intent = await self.llm.privileged.complete_structured(
            system_prompt=system_prompt,
            user_prompt=(f"用户原始科研需求：\n{query_raw}\n请按本课题的研究对象与目标设置槽位，标明各槽位的 purpose。"
                         "向研究者展示的问题和选项用自然语言表述，程序标识放在专属字段。"),
            schema_cls=IntentDecomposition,
            call_tag="m0_scoper",
        )
        # Preserve exact raw user query and apply deterministic ambiguity slot guardrails
        intent = intent.model_copy(update={"query_raw": query_raw})
        return _ensure_required_ambiguity_slots(intent)
