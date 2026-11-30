# 知识库 V3 · 第二层「因果世界模型层（L2 Causal World Model）」架构设计

- **核心模块**：`src/rsi/kb/world/`（`models.py`, `math_engine.py`, `extractor.py`, `facade.py`）
- **定位**：跨学科问题的结构化因果世界模拟器，解决「高质量因果变量抽取」与「图级确定性因果数学推演」两大核心难题。

## 1. 四步跨学科构图流水线（`FourStageWorldExtractor`）

替代单次 Prompt 吐全图的易幻觉方案，采用四步流水线：
1. **Claim-Level Entity Harvesting**：汇总 L4 全部 `AtomicClaim` 中的原始概念提及、量化值与适用边界标签（零截断）。
2. **Canonical Variable Resolution**：合并跨论文同义变量为规范 `WorldVariable`（保留 `aliases`、单位、观测性 `OBSERVABLE/LATENT/DERIVED`），过滤不可操作化宏大词，并赋予严格因果层级 `VariableCategory`（`CONFOUNDER_LATENT / REGIME_CONTEXT (tier 0) → INTERVENTION_DESIGN (tier 1) → MECHANISM_STATE (tier 2) → OUTCOME_METRIC (tier 3)`）。
3. **Topological Tiering + BFS Local Expansion**：按因果拓扑层级逐节点向 L4 混合检索召回相关论断，局部展开直接出边，从结构上杜绝非法逆向边与大规模成环。
4. **Symbolic & PAG Math Gate**：用冻结数学引擎计算冷启动不确定度下界（`u >= 0.50`）、连续效应量元分析异质性 $\tau^2$，执行 Meek 规则传导并排序高信息增益干预点。

## 2. 双层因果数学引擎（`src/rsi/kb/world/math_engine.py`）

### Layer A：全图因果逻辑推理（确定性、零 LLM 覆盖）
- **Meek 方向传导（`propagate_meek_rules`）**：迭代应用 R1（避免新增无屏蔽对撞 `a -> b o-o c => b -> c`）、R2（无环性传导）、R3（菱形规则）及拓扑层级约束，并检测残留有向环。
- **Pearl 图形因果识别（`identify_causal_effect`）**：基于精确 Bayes-Ball `is_d_separated` 算法自动计算：
  - **Backdoor 最小调整集**（`minimal_adjustment_set`）与全部有效调整集；
  - **Collider / Descendant 陷阱警告**（明确列出绝不可条件化的对撞变量与处理后代）；
  - **Frontdoor 中介识别**（当存在潜混杂阻断后门时，自动检查可观测中介是否满足前门准则）。
- **图级 Causal BOED（`rank_interventions_by_eig`）**：结合相邻边无知度 `u`、冲突度 `c` 与未定 PAG 端点数量，排序最值得干预的 `do(X)` 节点。

### Layer B：定量贝叶斯与混合统计发现
- **连续效应量元分析（`bayesian_continuous_meta_update`）**：DerSimonian-Laird 随机效应异质性方差 $\tau^2$ + 两成分 Normal-Normal rMAP 鲁棒先验折扣，高 $\tau^2$ 自动触发 `recommend_regime_split`。
- **混合统计因果发现（`hybrid_pc_discover`）**：当挂载观测数据矩阵时，执行 Fisher-Z 偏相关 PC 骨架与 v-structure 发现，并受 L2 拓扑层级与禁连边先验约束。
- **安全 AST 结构方程仿真（`simulate_scm_intervention`）**：对挂载的 `StructuralEquationSpec` 执行 `do(X=x)` 前向干预仿真，自动分解总效应（Total Effect）、自然直接效应（Direct Effect）与中介效应（Mediated Effect）。
