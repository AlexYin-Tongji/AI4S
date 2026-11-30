# 知识库 V3 · 第三层「假设与问题层（L3 Hypothesis & Question Layer）」架构设计

- **核心模块**：`src/rsi/kb/hypothesis/`（`models.py`, `question_miner.py`, `evolution_engine.py`, `facade.py`）
- **定位**：深度阅读 L4 资料并结合 L2 因果图盲区主动提出科学问题，通过类 Google AI Co-Scientist 漏斗演化出高质量、去重、经过文献反证与后门校核的竞争假设。

## 1. 第一级：文献 + 图谱驱动的深度提问挖掘器（`ScientificQuestionMiner`）

输入同时融合：
- L4 RAPTOR 主题树全景与跨文献矛盾（`TopicLandscapeView`）
- L4 专门召回的 **`LIMITATIONS` / `DISCUSSION` 原文分块**（高价值科学问题的主要诞生地）
- L2 因果图中的高无知边、高冲突/需拆 Regime 边、以及 Causal BOED 高信息增益干预候选

按 6 类跨学科科学问题分类学（`QuestionTaxonomy`）产出强溯源 `ResearchQuestion`：
1. `CONTRADICTION`（跨文献矛盾背后的隐蔽调节机制）
2. `MISSING_MEDIATOR`（已知 `X -> Y` 之间的机制黑箱）
3. `BOUNDARY_ASSUMPTION_FAILURE`（经典前提在边界外是否失效）
4. `CROSS_CLUSTER_BRIDGE`（跨子主题簇的机制迁移缺口）
5. `TRADEOFF_FRONTIER`（既有帕累托权衡的潜在突破点）
6. `CAUSAL_IDENTIFICATION_GAP`（L2 潜混杂或方向未定边，需 `do(X)` 区分）

**方案 B 螺旋反馈**：当某高优先级问题在现有 L4 中证据不足时，自动生成定向 `KnowledgeGap` 回调 `kb.info.run_targeted_followup()` 触发增量深研究。

## 2. 第二级：Co-Scientist 竞争假设演化引擎（`HypothesisEvolutionEngine`）

1. **竞争假设组生成**：为高优问题生成互斥竞争假设（`BASELINE_NULL` / `EXISTING_EXPLANATION` / `NOVEL_MECHANISM` / `BOUNDARY_MODERATOR`），每条显式声明拟修补 L2 的 `PAGPatchProposal`。
2. **语义邻近度去重（Proximity Dedup）**：复用 L4 `EmbeddingProvider` 计算假设间余弦相似度矩阵，自动过滤同角色近义换皮重复。
3. **文献查重 + Pearl 后门双通道质询（Critic）**：
   - 自动调用 L4 `retrieve_claims` 检查是否已有文献直接验证或证伪该假设；
   - 自动调用 L2 `identify_effect(treatment, outcome)` 为假设自动绑定 `required_adjustment_set` 与 `forbidden_colliders` 警告。
4. **两两科学辩论与 Elo 锦标赛（Debate Tournament）**：同问题下存活假设两两辩论并更新确定性 Elo 分数；支持通过 `preregister()` 锁定不可篡改的 SHA-256 预注册哈希并镜像至 T2 账本。
