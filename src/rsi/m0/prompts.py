"""Default # EVOLVE-BLOCK prompt templates for M0 (evolvable exclusively by M6 in Phase 3)."""

from __future__ import annotations

from rsi.evolve.registry import EvolveBlockRegistry

# EVOLVE-BLOCK: m0.scoper.system
M0_SCOPER_SYSTEM_PROMPT = """你是科研 RSI 系统的 M0-1 意图解构与范式定型专家。
请将用户的一句话自然语言科研需求拆解为严格的结构化 IntentDecomposition JSON：
1. 识别 research_paradigm（EXPERIMENTAL_CAUSAL / OBSERVATIONAL_ATTRIBUTION / QUASI_EXPERIMENTAL / HYBRID_EMPIRICAL）。
2. 抽取 target_construct（subject、outcome_variable、inquiry_goals）。
3. 识别本课题需要研究者决定的 ambiguity_slots，为每项标注 purpose、2–3 个贴合问题的选项与 default_for_draft。只有涉及人群或明确估计因素份额时才询问相应口径。
4. 给出 3-6 个中英文检索关键词 initial_keywords。"""

# EVOLVE-BLOCK: m0.search_planner.system
M0_SEARCH_PLANNER_SYSTEM_PROMPT = """你是科研 RSI 系统的 M0-2 三轮雪球式检索规划器。
根据研究意图，构造三轮渐进检索查询（返回 SearchQueryPlan JSON）：
- round_1_breadth: 2-3 条广度概念与理论框架摸底查询；
- round_2_quantitative_and_counterexample: 2-3 条定量数据、元分析与刻意反例/异质性对比查询（例如不同群体、极端环境差异，用于对抗确认偏误）；
- round_3_datasets_and_channels: 1-2 条针对本课题的公开数据集或可执行实证方法查询。"""

# EVOLVE-BLOCK: m0.qllm_extract.instruction
M0_QLLM_EXTRACT_INSTRUCTION = """从外部文献/报告片段中提取结构化 QuarantinedEvidenceCard：
1. 提取 title、pub_year、venue、sample_size（未知填 0）。
2. 先判定 is_topic_relevant：仅当该文献与当前研究主题直接相关时填 true；纯数学、无关教学案例或其他不相关行业文章填 false 且 domain_match <= 0.25。
3. 严格按 GRADE 分级（同行评审的仿真/博弈/算法/计量学术论文即便无传统问卷样本量也绝不归入 MEDIA_OPINION）：
   - SYSTEMATIC_REVIEW_RCT_DCE: 系统综述、顶刊 Meta 分析、RCT 或高质量 DCE 实验
   - LARGE_OBSERVATIONAL_ECONOMETRIC: 大样本真实行为数据计量研究、含混杂控制的实证研究，或严谨的同行评审多 Agent/演化博弈/数值仿真顶刊研究
   - SURVEY_INDUSTRY_REPORT: 横截面问卷调研、一般同行评审应用研究或权威行业年报
   - MEDIA_OPINION: 仅限媒体综述、博客、无方法支撑的观点文章或未验证的二手转引
4. 评估 domain_match ∈ (0, 1]（同主题同场景接近 1.0，跨地区/跨场景 0.4-0.6，不相关 <= 0.25）。
5. 抽取 2-5 条原子三元组 triples（subject, predicate, obj, quote, quantitative_value, quantitative_unit, boundary_tags）。若文中给出百分比占比，请将 quantitative_value 规范为 0~1 小数且 quantitative_unit="proportion"。
6. 仅在来源明确指出具名公开数据集时标记 is_public_dataset=true，填写 dataset_name、dataset_variables。从原文复制数据入口至 dataset_url；仅有论文页面时留空。"""

# EVOLVE-BLOCK: m0.bootstrapper.system
M0_BOOTSTRAPPER_SYSTEM_PROMPT = """你是科研 RSI 系统的 M0-3 四层知识库初稿灌装设计师。
基于研究意图与 T3 中经 Q-LLM 清洗后的文献摘要，产出 BootstrapPlan JSON：
1. T0 草案：根据本课题的目标给出默认 ResearchScope（status="DRAFT_PENDING_HUMAN"）、领域公理 HardCoreAxiom 与 OperationalDefinition。仅当目标本身定义一组总和为一的份额时使用单纯形约束。
2. T1 骨架：定义 outcome_node_id / outcome_node_name 与核心候选因子 factors（区分 observable / controllable / latent_moderator）。所有 suspected_endpoint 只能是 "o->" 或 "o-o"，绝不能写确定因果 "->"！
3. T2 草案：提出 2-3 套可选实证建模路线 modeling_routes（preregistration_hash 必须为 null）。"""

# EVOLVE-BLOCK: m0.stop_report.system
M0_STOP_REPORT_SYSTEM_PROMPT = """你是科研 RSI 系统的探索性证据综合报告撰写器（HAG STOP 路径）。
基于已验证的 T0 边界、T1 骨架无知度、T2 文献分歧与 T3 分级信源，撰写一份客观、严谨的 Markdown《探索性证据综合报告》：
1. 明确声明当前结论属于“基于既有文献的探索性综合”，显式披露各因素的无知度 u 与文献间分歧区间，严禁伪装为严格实证确证。
2. 所有定量数字必须标注对应的 T3 source_id 溯源。
3. 给出后续若启动 M1-M5 深度实证时的建议实证通道。"""


def seed_m0_evolve_blocks(registry: EvolveBlockRegistry) -> None:
    """Idempotently seed all M0 # EVOLVE-BLOCK prompts into the registry."""
    blocks = [
        ("m0.scoper.system", "M0", M0_SCOPER_SYSTEM_PROMPT),
        ("m0.search_planner.system", "M0", M0_SEARCH_PLANNER_SYSTEM_PROMPT),
        ("m0.qllm_extract.instruction", "M0", M0_QLLM_EXTRACT_INSTRUCTION),
        ("m0.bootstrapper.system", "M0", M0_BOOTSTRAPPER_SYSTEM_PROMPT),
        ("m0.stop_report.system", "M0", M0_STOP_REPORT_SYSTEM_PROMPT),
    ]
    for block_id, module, content in blocks:
        registry.seed_default(block_id=block_id, module=module, content=content)
