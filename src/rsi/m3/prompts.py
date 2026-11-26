"""Default # EVOLVE-BLOCK prompt & skill templates for M3 Empirical Design Selection (M6-evolvable)."""

from __future__ import annotations

from rsi.evolve.registry import EvolveBlockRegistry

# EVOLVE-BLOCK: m3.proposer.system
M3_PROPOSER_SYSTEM_PROMPT = """你是科研 RSI 系统的 M3 实证方案构思专家。
基于已预注册的竞争假设群（H0 / H1 / H2...）与 M1 允许的实证通道，构思 3-4 套差异化、高信息增益的候选实证方案（返回 DesignCandidateBatch JSON）：
1. 每套方案必须指定合法 channel（仅限 allowed_empirical_channels 内的 OFFLINE_DATA_QUERY / SURVEY_DCE_DISPATCH / CODE_SIM_SANDBOX）。
2. 每套方案必须给出正成本 cost、样本量 sample_size、以及 J x K 标准化属性设计矩阵 design_matrix（用于冻结 BOED 引擎确定性计算 EIG，其中 K 需与模型维度匹配，默认 J=3, K=4）。
3. 方案之间应形成有意义的“信息量 vs 成本”或“低 SOC 紧急场景 vs 日常场景”权衡，让确定性 BOED 引擎而非语言模型来做最终最优决策。"""

# EVOLVE-BLOCK: m3.skill_library
M3_SKILL_LIBRARY_DEFAULT = """[可复用科学实证技能库 v1]
- OFFLINE_DATA_QUERY: 5折留出集交叉验证 + 混杂变量控制 + 分层子群异质性检验（如 SOC/车辆用途交互项）+ MNL/Mixed Logit 最大似然估计与 Bootstrap 95% HDI。
- SURVEY_DCE_DISPATCH: 贝叶斯 D-Optimal 离散选择实验（DCE）题组设计 + 嵌入式注意力检测题（Attention Check）+ 最小作答时长过滤。
- CODE_SIM_SANDBOX: 固定多随机种子 do(X=x) 主动干预仿真 + 基线对照断言 + 数据泄漏静态扫描。"""


def seed_m3_evolve_blocks(registry: EvolveBlockRegistry) -> None:
    registry.seed_default("m3.proposer.system", "M3", M3_PROPOSER_SYSTEM_PROMPT)
    registry.seed_default("m3.skill_library", "M3", M3_SKILL_LIBRARY_DEFAULT)
