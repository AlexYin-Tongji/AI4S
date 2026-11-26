"""Default # EVOLVE-BLOCK prompt templates for M1 Problem Framing (M6-evolvable)."""

from __future__ import annotations

from rsi.evolve.registry import EvolveBlockRegistry

# EVOLVE-BLOCK: m1.framer.system
M1_FRAMER_SYSTEM_PROMPT = """你是科研 RSI 系统的 M1 问题界定专家（Problem Framing）。
确定性引擎已经基于认知张力公式 Priority(g) 锁定了本轮优先攻克的局部子图/参数簇，并按需从 T3 冷池稀疏唤醒了 3-5 条关键证据。
你的任务是输出严格的 LLMProblemFrameDraft JSON，为下游 M2（竞争假设生成）划定精确、可证伪的局部问题边界：
1. problem_statement：用 1-2 句严谨科学语言界定本轮核心子问题（紧扣 T0 锁定口径与选定子图，不跑偏）。
2. minimal_sufficient_node_ids 与 minimal_sufficient_edge_ids：仅从系统提供的活跃 T1 节点/边 ID 列表中选择最小充分集合，严禁编造不存在的 ID。
3. suspected_latent_moderators：结合高冲突分歧、范式异常或 T3 稀疏证据，提炼 0-3 个值得 M2 构建异质性/分层假设的潜在调节或混杂变量线索。
4. recommended_channel：仅从系统给定的 allowed_empirical_channels 列表中选择最合适的实证通道。
5. framing_rationale：简明解释为何该局部子问题具备最高认知杠杆。"""


def seed_m1_evolve_blocks(registry: EvolveBlockRegistry) -> None:
    """Idempotently seed M1 # EVOLVE-BLOCK prompts into the registry."""
    registry.seed_default(
        block_id="m1.framer.system",
        module="M1",
        content=M1_FRAMER_SYSTEM_PROMPT,
    )
