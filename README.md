# Scientific RSI · 跨学科四层科研知识库底座（`feat/kb-v3-redesign`）

本分支专注构建**跨学科通用四层科研知识库**，采用**自底向上 + 方案 B 螺旋共建**架构（`L4 深研究 → L2 因果世界模型 ↔ L3 问题与假设层 → L1 符号与形式化编译器`）：

| 层级 | 模块路径 | 核心职责 | 设计文档 |
| --- | --- | --- | --- |
| **L1 符号与形式化层** | `src/rsi/kb/formal/` | 类型化符号表、跨学科 9 维量纲与 AST 齐次性检查、问题元组 $\mathcal{P}=(\mathcal{D},\mathcal{X},\mathcal{Y},\mathcal{C},\mathcal{O})$、跨层校验与版本化双通道编译 | [l1_formalization_layer.md](docs/l1_formalization_layer.md) |
| **L2 因果世界模型层** | `src/rsi/kb/world/` | 四步跨学科 BFS 变量抽取与消歧、双层因果数学引擎（Meek R1–R3 / Pearl Backdoor & Frontdoor & Collider / Causal BOED / 连续效应量贝叶斯元分析 / 混合 PC / SCM 干预仿真） | [l2_causal_world_model.md](docs/l2_causal_world_model.md) |
| **L3 假设与问题层** | `src/rsi/kb/hypothesis/` | 文献局限与图谱盲区 6 类科学问题挖掘、类 Co-Scientist 竞争假设生成/语义去重/文献与后门质询/Elo 辩论演化与 SHA-256 预注册 | [l3_hypothesis_layer.md](docs/l3_hypothesis_layer.md) |
| **L4 信息层** | `src/rsi/kb/info/` | 跨学科多源采集（OpenAlex / arXiv / S2 / Europe PMC / 本地 PDF·MD）、结构感知章节分块、CaMeL 隔离双阶段蒸馏、BM25+Dense+PPR 三路混合检索、RAPTOR 主题树与多轮反思深研究引擎 | [l4_information_layer.md](docs/l4_information_layer.md) |
| **统一螺旋编排器** | `src/rsi/kb/builder.py` | 一键编排 `L4 → L2 ↔ L3（含 L4 增量追搜与 L2 图谱修补）→ L1 → 冻结 Merkle 快照` | — |

## 快速开始

```bash
uv sync --extra dev
cp .env.example .env  # 填写 P-LLM / Q-LLM 及可选 Embedding API 配置
uv run pytest -q
```

## 命令行工具

```bash
# 一键运行四层自底向上螺旋构建
uv run rsi kb build "你的跨学科研究课题" --project my_study --max-rounds 4

# 查看四层知识库总览与不可变账本完整性
uv run rsi kb inspect my_study

# L4 信息层独立操作（深研究 / 三路混合检索 / 查看主题树）
uv run rsi info research "研究课题" --project my_study --local ./papers/
uv run rsi info query my_study "查询关键词" --mode chunks --section RESULTS --section LIMITATIONS
uv run rsi info inspect my_study

# L2 因果世界模型查看与 Pearl 因果识别
uv run rsi world inspect my_study
uv run rsi world identify my_study <treatment_node_id> <outcome_node_id>

# L3 科学问题与 Elo 假设查看
uv run rsi hyp inspect my_study

# L1 形式化问题规范查看与跨层编译器校核
uv run rsi formal inspect my_study
```
