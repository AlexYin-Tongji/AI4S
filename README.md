# Scientific RSI（科研递归自进化框架 — PR-01 底座与 M0 冷启动）

基于 [科研RSI整体架构设计.md](科研RSI整体架构设计.md) 与 [科研RSI架构实现细节.md](科研RSI架构实现细节.md) 实现的 **PR-01 核心基础底座与 M0 冷启动闭环**。

## 已实现模块

1. **冻结外部锚点（`src/rsi/anchor/`）**
   - `math_engine.py`：二项与 5 态多项主观逻辑、确定性 PAG 端点投影、分离存储 rMAP 精确更新与矩匹配、Dirichlet-Multinomial 占比 rMAP、GRADE → Power Prior + ESS 封顶、DCE Fisher-Laplace EIG、RI 95% HDI 与 M5 五态认知判决机。
   - `ledger.py`：规范化 JSON SHA-256、SQLite 追加式哈希链事件账本（含防篡改校验）与 `KB_v0` 快照冻结。
   - `camel_guard.py`：默认拒绝的 CaMeL 全局权限矩阵（表七）及 M0/T1/T2/T3 认识论红线拦截器。
   - `citation_verifier.py`：确定性 DOI / arXiv ID 格式校验与可选 CrossRef 在线真实性核验。
   - `data_vault.py`：只读私有数据卷挂载、CSV/JSON 统计剖面提取与读取时 SHA-256 完整性校验。
2. **双通道 LLM 隔离网关与元进化预留（`src/rsi/llm/`、`src/rsi/evolve/`）**
   - `PrivilegedLLM`（P-LLM）与 `QuarantinedLLM`（Q-LLM，硬锁 `tools=None`）物理分离。
   - `EvolveBlockRegistry`（`# EVOLVE-BLOCK` 仅允许 M6 写入）与 `MetaTraceStore`（沉淀 `M0_Alignment_Diff`）。
3. **中央四层知识核心（`src/rsi/kb/`）**
   - **T0**：硬核公理、研究边界、口径定义与人类确认后不可变的 `ResearchProgramCharter`。
   - **T1**：基于 `ImmutableEventLedger` 的 ACE 原子事件溯源图谱，支持合并变量、条件拆分、双时态任意时间点回放与 Mermaid 渲染。
   - **T2**：文献分歧（`OpenConflict`）、建模草案与 SHA-256 预注册假说账本（强制独立 $H_0$ 与先验归一化）。
   - **T3**：隔离清洗文献冷池与公开数据集索引，内置借鉴 **HippoRAG 2** 的 Passage+Phrase+Synonym 统一图 Personalized PageRank（$\alpha=0.5$）+ BM25 稀疏 Top-$k$ 召回。
4. **M0 冷启动五步闭环与交互 CLI（`src/rsi/m0/`、`src/rsi/cli/`）**
   - M0-1 意图解构与歧义槽位识别 → M0-2 三轮雪球检索 & Delta Search（支持 **OpenAlex / arXiv / Tavily** 以及 **大模型原生搜索 API**：DeepSeek `deepseek_web_search`、DashScope/Qwen `enable_search`、OpenAI `web_search_options` 与自定义扩展）→ M0-3 四层灌装与定量分歧自动检测 → M0-4 5 张校准卡交互门控（`APPROVE / REVISE / STOP`）→ M0-5 `M0_Alignment_Diff` 与 `M0_Alignment_F1` 沉淀。

## 快速开始

```bash
# 1. 安装依赖（Python >= 3.11 + uv）
uv sync --extra dev

# 2. 复制并配置环境变量（支持 DeepSeek / Qwen / OpenAI / Ollama）
cp .env.example .env

# 3. 启动本地图形化 Web UI（推荐：可视化配置大模型 + M0 5张校准卡 + 四层知识库审计）
uv run rsi ui
# 默认打开 http://127.0.0.1:8080（支持 --port 8080 --no-browser）

# 4. 运行全量单元测试与充电桩 Golden E2E 集成测试（离线可跑）
uv run pytest -v

# 5. 或通过终端 CLI 启动交互式 M0 冷启动与 M1 问题界定
uv run rsi m0 start "我想研究影响新能源车主选择充电桩的原因有哪些，占比是多少。"
uv run rsi m1 frame <project_id> --demo

# 6. 检查项目四层知识库与哈希链完整性
uv run rsi kb inspect <project_id>
```

### 开启大模型原生搜索（如 DeepSeek / Qwen）

在 `.env` 中启用即可（输出仍强制经过无工具权限的 `Q-LLM` 隔离清洗与 `CitationVerifier` 校验）：

```ini
# DeepSeek 官方原生搜索工具（deepseek_web_search / deepseek_read_url）
RSI_SEARCH_LLM_ENABLED=true
RSI_SEARCH_LLM_PRESET=deepseek_tools
RSI_SEARCH_LLM_BASE_URL=https://api.deepseek.com
RSI_SEARCH_LLM_MODEL=deepseek-chat

# 或阿里云 DashScope / Qwen（extra_body: {"enable_search": true}）
# RSI_SEARCH_LLM_PRESET=dashscope_enable_search
```
