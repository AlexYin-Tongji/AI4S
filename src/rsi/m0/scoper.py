"""M0-1 Intent Decomposition & Paradigm Scoping (never silently assumes missing definitions)."""

from __future__ import annotations

from rsi.evolve.registry import EvolveBlockRegistry
from rsi.llm.gateway import LLMGateway
from rsi.m0.prompts import M0_SCOPER_SYSTEM_PROMPT
from rsi.m0.schemas import AmbiguitySlot, IntentDecomposition
from rsi.types import CallerContext, ResearchParadigm


def _ensure_required_ambiguity_slots(intent: IntentDecomposition) -> IntentDecomposition:
    """Deterministic anchor guardrail: ensure critical ambiguity slots are always surfaced."""
    existing_ids = {s.slot_id for s in intent.ambiguity_slots}
    slots = list(intent.ambiguity_slots)

    if "population_scope" not in existing_ids:
        slots.append(
            AmbiguitySlot(
                slot_id="population_scope",
                question="研究对象人群与具体场景边界",
                candidate_options=[
                    "核心目标人群（细化地域与主要使用场景，默认建议）",
                    "按关键群体分层对比（如高频/低频或营运/个人）",
                    "全场景宽口径范围",
                ],
                default_for_draft="待人类确认具体人群与场景边界",
            )
        )

    is_attribution = intent.research_paradigm in (
        ResearchParadigm.OBSERVATIONAL_ATTRIBUTION,
        ResearchParadigm.HYBRID_EMPIRICAL,
    )
    wants_proportion = any(
        k in intent.query_raw.lower() for k in ("占比", "比例", "权重", "proportion", "share", "importance")
    )
    if (is_attribution or wants_proportion) and "proportion_operationalization" not in existing_ids:
        slots.append(
            AmbiguitySlot(
                slot_id="proportion_operationalization",
                question="“占比/贡献度”的数学操作化口径",
                candidate_options=[
                    "离散选择模型 (MNL / Mixed Logit) 效用相对重要性 RI_k（推荐，可测边际权衡）",
                    "调研首要原因提及频次占比 p_k（Dirichlet-Multinomial 模型）",
                    "观测数据方差解释 / Shapley 归因占比",
                ],
                default_for_draft="离散选择模型效用相对重要性 RI_k",
            )
        )

    if "empirical_channel" not in existing_ids:
        slots.append(
            AmbiguitySlot(
                slot_id="empirical_channel",
                question="后续 M3-M4 允许使用的实证获取通道",
                candidate_options=[
                    "用户提供自有调研/观测数据（离线计量检验）",
                    "系统设计离散选择实验 (DCE) / 问卷由外部平台收集",
                    "基于公开数据集与多源文献执行分层贝叶斯综合",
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
            user_prompt=f"用户原始科研需求：\n{query_raw}",
            schema_cls=IntentDecomposition,
            call_tag="m0_scoper",
        )
        # Preserve exact raw user query and apply deterministic ambiguity slot guardrails
        intent = intent.model_copy(update={"query_raw": query_raw})
        return _ensure_required_ambiguity_slots(intent)
