# Scientific RSI（冷启动前置、双层双锚科研递归自进化框架 V2.0）

基于 [科研RSI整体架构设计.md](科研RSI整体架构设计.md) 与 [科研RSI架构实现细节.md](科研RSI架构实现细节.md) 实现的全栈科研递归自进化框架（**冻结外部锚点 + 四层知识核心 T0–T3 + M0 冷启动 + 内环发现引擎 M1–M5 + 外环元进化 M6 + 本地 Web UI & CLI**）。

## 全栈模块一览

| 层级 / 模块 | 源码位置 | 核心能力与安全红线 |
| :--- | :--- | :--- |
| **冻结外部锚点** | `src/rsi/anchor/` | 二项/5 态主观逻辑、PAG 投影、分离存储 rMAP 矩匹配、GRADE→ESS 封顶、DCE Laplace-Fisher EIG、五态判决机、CaMeL 权限矩阵（表七）、DOI/arXiv 核验、只读私数卷与防篡改 SHA-256 哈希链账本 |
| **双通道 LLM 网关** | `src/rsi/llm/` | `P-LLM` 与 `Q-LLM`（物理锁 `tools=None`）严格隔离，兼容 DeepSeek / Qwen / OpenAI / Ollama |
| **四层知识核心 T0–T3** | `src/rsi/kb/` | T0 硬核与不可变 Charter · T1 ACE 事件溯源与双时态回放 · T2 冲突/预注册演化链 · T3 **HippoRAG-2** PPR ($\alpha=0.5$) + BM25 稀疏召回 |
| **M0 冷启动与 HAG** | `src/rsi/m0/` | 意图解构与歧义槽位 · 三轮雪球检索 + Delta Search（含 **OpenAlex / arXiv / Tavily / DeepSeek·Qwen 原生联网搜索**）· 5 张校准卡门控（`APPROVE / REVISE / STOP`）· `M0_Alignment_Diff` 沉淀 |
| **M1 界定问题** | `src/rsi/m1/` | Charter 锁定硬门控 · 确定性局部子图提取与 $\text{Priority}(g)$ 停滞衰减排序 · 按需稀疏唤醒 3–5 条 T3 证据 · 防幻觉校验与 `T0_REVIEW_ALERT` |
| **M2 提出候选与预注册** | `src/rsi/m2/` | 独立正权重 $H_0$ + $\ge 2$ 互斥机理 · 无网无数据 AST/子进程先验自检沙盒 · 语义余弦 + 探针 JS 散度去重 · 洁净上下文匿名反方审查 · T2 SHA-256 不可变预注册 |
| **M3 双轨 BOED 选优** | `src/rsi/m3/` | 离散模型辨识 EIG + 连续参数/DCE Laplace-Fisher EIG + 成本归一化效用 $U(\xi)$ 确定性选优 |
| **M4 隔离实证执行** | `src/rsi/m4/` | `OFFLINE_DATA_QUERY` / `SURVEY_DCE_DISPATCH` / `CODE_SIM_SANDBOX` 80/20 留出折 MNL/Mixed Logit 拟合 + RI 95% HDI + 宿主管控层直写签名遥测 |
| **M5 独立审计与精炼** | `src/rsi/m5/` | 0% 未签名日志硬拦截 · 独立单主张零历史盲审 · 五态认知判决机（`1 / -1 / 0 / 2 / 3`）· ACE 原子写入 T1 |
| **内环编排器** | `src/rsi/orchestrator/` | 自动串联 **M1 → M2 → M3 → M4 → M5** 状态路由与预算控制 |
| **M6 外环元进化** | `src/rsi/m6/` | HGM 支系元生产力（CMP + UCB - 新颖性惩罚）选父 · 配对 Bootstrap 双集零退化门控（$\mathcal{D}_{\text{in}}$ 正向修复 + $\mathcal{D}_{\text{out}}$ 零退化 + 100% 安全一票否决）· 唯一可写 `# EVOLVE-BLOCK` |
| **本地 Web UI & CLI** | `src/rsi/ui/`, `src/rsi/cli/` | 仿 DeepSeek Harness（dsh）端点池 + 3 角色模型路由配置 · M0 5 卡校准 · M1/M2/M3–M5/M6 与知识库全流程可视化工作台 |

## 快速开始

```powershell
# 1. 安装依赖（Python >= 3.11 + uv）
uv sync --extra dev

# 2. 启动本地图形化 Web UI（可视化配置大模型 + 全流程 M0–M6 工作台，内置免 Key 充电桩演示模式）
uv run rsi ui

# 3. 运行全量单元测试与端到端集成测试
uv run pytest -v

# 4. CLI 快捷命令示例
uv run rsi m0 start "我想研究影响新能源车主选择充电桩的原因有哪些，占比是多少。"
uv run rsi m1 frame <project_id> --demo
uv run rsi m2 propose <project_id> --demo
uv run rsi loop run <project_id> --demo
uv run rsi m6 evolve --block m0.scoper.system --demo
uv run rsi kb inspect <project_id>
```
