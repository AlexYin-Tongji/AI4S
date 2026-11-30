# 知识库 V3 · 第四层「信息层（L4 Information Layer）」架构设计与 PR 实现规划

- **目标分支**：`feat/kb-v3-redesign`
- **全局定位**：跨学科通用四层知识库底座的**最底层（L4）**，面向「方案 B（L4 深研究 → L2 因果世界模型骨架 ↔ L3 问题/假设层螺旋共建 → L1 符号与形式化）」提供**深度、可溯源、可按需钻取、抗幻觉、抗 Prompt Injection** 的科研信息基础设施。
- **核心解决的问题**：
  1. 彻底替代旧版 `literature_tool.py`“只看标题列表盲搜 3 轮”的浅层检索，构建对标 Gemini Deep Research / PaperQA2 / STORM 的**「多视角拆解 → 检索/引文滚雪球 → 粗筛与全文精读 → 显式反思更新工作记忆 → 基于内容缺口自主规划下一轮」**深研究闭环；
  2. 为信息层建立清晰独立的内部四级架构（原文与结构分块 → 混合索引 → 蒸馏卡片与主题摘要树 → 深研究状态机），消除扁平单表存储与硬编码单学科同义词。

---

## 一、总体分层架构与数据流

```mermaid
flowchart TB
    subgraph UP["上层消费者（方案 B 螺旋共建）"]
        L2["L2 因果世界模型层"]
        L3["L3 假设与问题层"]
    end

    subgraph L4["L4 信息层（src/rsi/kb/info/）"]
        Facade["InformationLayerFacade（统一门面与工具契约）"]

        subgraph Engine["L4.3 深研究控制层（DeepResearchEngine）"]
            Planner["Facet & Step Planner（P-LLM）"]
            WM["ResearchWorkingMemory（跨轮结构化研究笔记）"]
            Reflector["Evidence Reflector（P-LLM 读清洗后新证据更新缺口）"]
            TreeBuilder["TopicTreeBuilder（RAPTOR 分层主题树）"]
        end

        subgraph Distill["L4.2 安全采集与双阶段蒸馏层（CaMeL 隔离边界）"]
            Router["MultiSourceRouter（OpenAlex / arXiv / S2 / EuropePMC / Tavily / Local）"]
            Verifier["CitationVerifier（确定性防幻觉核验）"]
            Fetcher["DocumentFetcher & StructureChunker（HTML / PDF 章节分块）"]
            QDistill["QuarantinedDistiller（无工具 Q-LLM：粗筛 + 按章节精读抽取）"]
        end

        subgraph Index["L4.1 混合检索与图谱索引层（HybridRetriever）"]
            BM25["双语分词 BM25 索引"]
            Dense["语义向量索引（EmbeddingProvider）"]
            Graph["实体-分块-引文异构图（PPR 多跳召回）"]
        end

        subgraph Store["L4.0 分层持久化存储层（InformationStore）"]
            DocVault["documents/（内容寻址原始全文 Markdown/PDF 缓存）"]
            SQLite["kb.sqlite3（sources / chunks / claims / citations / topic_nodes / sessions）"]
        end
    end

    L2 <-->|"读取主题树 / 混合检索 / 触发增量追搜"| Facade
    L3 <-->|"精读分块 / 查矛盾与反例 / 触发查重检索"| Facade

    Facade --> Planner
    Facade --> Index
    Facade --> Store

    Planner -->|"读完整 WorkingMemory 决策下一步动作"| Router
    Router --> Verifier
    Verifier --> Fetcher
    Fetcher -->|"写入原文缓存与章节块"| Store
    Fetcher -->|"分批送入无工具沙箱"| QDistill
    QDistill -->|"PaperCard + AtomicClaims（绑定 chunk_id）"| Store
    QDistill -->|"清洗后新证据摘要"| Reflector
    Reflector -->|"更新结论 / 矛盾 / 新 KnowledgeGaps"| WM
    WM -->|"驱动下一轮检索或收敛停止"| Planner
    WM -->|"轮次结束后聚类建树"| TreeBuilder
    TreeBuilder --> Store
    Store --> Index
```

> [!IMPORTANT]
> **CaMeL 安全边界与“大模型自己看资料”如何兼得？**
> 外部网页/PDF 永远是不可信文本，绝不直接拼进拥有规划与检索权限的 P-LLM 上下文。
> 解决方案是**双阶段隔离阅读**：
> 1. 所有原始文档分块只进入**物理无工具的 Q-LLM**（`QuarantinedDistiller`），由 Q-LLM 输出结构化 `PaperCard`、`AtomicClaim`（含逐字引文 + `chunk_id`）以及针对当前 `KnowledgeGap` 的**结构化精读笔记（`GapReadingNote`）**；
> 2. P-LLM（`Reflector` 与 `Planner`）每一轮**完整阅读的是这些已清洗、已核验的实质性内容**（而不再是过去的一行论文标题），据此判断矛盾、衍生新缺口、自主决定下一轮查什么、精读哪篇、追哪条引文。

---

## 二、核心抽象设计（5 大正交接口与数据模型）

信息层全部收编在独立子包 `src/rsi/kb/info/` 下，各模块之间严格通过 `Protocol` / `ABC` 解耦，任何检索源、文档解析器、向量模型、存储后端均可独立替换与离线单测。

### 抽象 1：多源采集与文档分块（`acquisition.py` & `chunker.py`）

跨学科通用要求不偏向单一学科来源，抽象为三个职责单一的组件：

#### 1.1 检索连接器 `SearchConnector` + 引文图扩展 `CitationGraphConnector`
```python
class SearchFilter(BaseModel):
    year_from: Optional[int] = None
    year_to: Optional[int] = None
    disciplines: List[str] = Field(default_factory=list)   # 如 ["physics", "economics", "cs", "biology"]
    source_kinds: List[Literal["academic", "preprint", "web", "dataset"]] = Field(default_factory=list)

class SearchConnector(ABC):
    name: str
    supported_kinds: FrozenSet[str]

    @abstractmethod
    async def search(
        self, query: str, limit: int = 8, filters: Optional[SearchFilter] = None
    ) -> List[RawSearchHit]: ...

class CitationGraphConnector(ABC):
    @abstractmethod
    async def fetch_references(self, seed: LiteratureSource, limit: int = 8) -> List[RawSearchHit]: ...

    @abstractmethod
    async def fetch_citing_works(self, seed: LiteratureSource, limit: int = 8) -> List[RawSearchHit]: ...
```
- **内置跨学科连接器**：
  - `OpenAlexConnector`（同时实现 `SearchConnector` + `CitationGraphConnector`）：覆盖全学科 2.5 亿+ 文献，免费免 Key，原生支持向后参考文献与向前被引滚雪球；
  - `ArxivConnector`：物理、数学、CS、统计、定量生物/金融预印本；
  - `SemanticScholarConnector`：跨学科高质量元数据、摘要与 OA PDF 链接；
  - `EuropePMCConnector`（新增，免费免 Key）：生物、医学、生命科学开放获取全文 XML/摘要；
  - `TavilyConnector` & `LLMNativeSearchConnector`：可选启用，用于行业年报、政策文件、技术博客等灰文献补充；
  - `LocalCorpusConnector`（新增）：支持用户直接把本地文件夹的 PDF / Markdown / TXT 论文挂载进 L4 一起分块索引与深读；
  - `MockCorpusConnector`：离线确定性测试夹具。

#### 1.2 全文抓取器 `DocumentFetcher`
- 按优先级尝试获取全文，严格限制最大字节数与超时：
  1. `Local file`（本地 PDF/MD/TXT）
  2. `arXiv HTML`（`https://arxiv.org/html/{id}`，结构最干净，保留公式与章节）
  3. `Europe PMC Full-Text XML`（对有 PMCID 的生物医学论文）
  4. `OA PDF`（通过纯 Python 轻量库 `pypdf` 提取分页文本，零 C++ 编译依赖）
  5. `OA HTML`（通用正文抽取）
  6. 均失败则优雅降级为 `ABSTRACT_ONLY`，并将原文摘要包装为单块 `ABSTRACT` chunk（保证下游统一按 Chunk 处理）。

#### 1.3 结构感知分块器 `StructureAwareChunker`
**核心思想：科研论文不能按固定 500 字符机械截断**，必须保留科学论证结构（例如 L3 提问题时往往要专门搜所有论文的 `LIMITATIONS` 与 `DISCUSSION`，L2 建因果图时要重点看 `METHODOLOGY` 与 `RESULTS`）。

```python
class SectionRole(str, Enum):
    ABSTRACT = "ABSTRACT"
    INTRODUCTION = "INTRODUCTION"
    BACKGROUND = "BACKGROUND"
    METHODOLOGY = "METHODOLOGY"
    EXPERIMENTAL_SETUP = "EXPERIMENTAL_SETUP"
    RESULTS = "RESULTS"
    DISCUSSION = "DISCUSSION"
    LIMITATIONS = "LIMITATIONS"
    CONCLUSION = "CONCLUSION"
    APPENDIX = "APPENDIX"
    OTHER = "OTHER"

class DocumentChunk(BaseModel):
    chunk_id: str                           # e.g. "chk_{source_id}_{seq:03d}"
    source_id: str
    section_role: SectionRole               # 规范化跨学科章节角色
    heading_path: str                       # e.g. "4. Experiments > 4.2 Ablation Study"
    order_index: int
    text: str                               # 目标 400-800 tokens，按段落/公式/表格边界切分，保留 80 token 重叠
    token_estimate: int
    char_start: int
    char_end: int
    has_table: bool = False
    has_equation: bool = False
    content_hash: str                       # SHA-256，用于增量去重与精确溯源校验
```
- **切块算法**：
  1. 基于标题层级（HTML `<h1>-<h4>` / Markdown `#` / PDF 编号章节正则如 `1. Introduction`, `3.2 Methodology`, `Limitations`）切分为逻辑章节，并用规则映射到 `SectionRole`；
  2. 章节内部按段落聚合，尽量不拆断 Markdown 表格与公式块；单段超长时按句子边界回退切分并保留相邻段落上下文重叠；
  3. 原始完整 Markdown 文本按 `sha256` 存入 `<project_dir>/documents/{source_id}.md`，`kb.sqlite3` 存分块元信息与正文，随时支持回溯精读。

---

### 抽象 2：跨学科统一信源画像与原子论断（`models.py`）

为了摆脱旧版“CS 权重一套公式、社科 GRADE 又一套公式”的割裂，L4 为每篇文献定义统一的**跨学科可信度画像**：

```python
class StudyDesign(str, Enum):
    META_ANALYSIS_SYSTEMATIC_REVIEW = "META_ANALYSIS_SYSTEMATIC_REVIEW"
    CONTROLLED_EXPERIMENT = "CONTROLLED_EXPERIMENT"      # 含 RCT、实验室受控实验、CS 消融/基准受控实验
    QUASI_EXPERIMENTAL = "QUASI_EXPERIMENTAL"            # DID / IV / 自然实验
    OBSERVATIONAL_EMPIRICAL = "OBSERVATIONAL_EMPIRICAL"  # 观测统计、大规模实证/田野数据
    THEORETICAL_FORMAL = "THEORETICAL_FORMAL"            # 数学证明、理论推导、形式化界
    SIMULATION_COMPUTATIONAL = "SIMULATION_COMPUTATIONAL"# 数值仿真、计算模拟
    SURVEY_REVIEW_OPINION = "SURVEY_REVIEW_OPINION"      # 综述、行业报告、观点评论

class ReadingDepth(str, Enum):
    FULL_TEXT_CHUNKED = "FULL_TEXT_CHUNKED"              # 权重 1.00：全文解析并精读关键章节
    SECTION_SELECTIVE = "SECTION_SELECTIVE"              # 权重 0.75：按需精读了部分核心章节
    ABSTRACT_ONLY = "ABSTRACT_ONLY"                      # 权重 0.35：仅读标题与摘要

class AtomicClaim(BaseModel):
    claim_id: str
    source_id: str
    chunk_id: str                                        # 强外键！精确锚定到具体原文分块
    section_role: SectionRole
    claim_type: ClaimType                                # CAUSAL_MECHANISM / EMPIRICAL_FINDING / TRADE_OFF / THEORY_BOUND / FAILURE_MODE / MEASUREMENT_METHOD
    subject: str
    predicate: str
    obj: str
    statement: str                                       # 完整自包含论断句
    effect_direction: EffectSign                         # + / - / ~ / ?
    verbatim_quote: str                                  # 原文逐字引文片段（便于校验防幻觉）
    evidence_loc: str                                    # 如 "Section 4.2, Table 3"
    quantitative_value: Optional[float] = None
    quantitative_unit: Optional[str] = None
    quantitative_summary: str = ""
    regime_conditions: Dict[str, str] = Field(default_factory=dict)  # 适用边界条件（如温度/样本群体/模型规模/年份）
    extracted_entities: List[str] = Field(default_factory=list)      # 为 L2 节点抽取预留的原始概念提及
    confidence: float = Field(default=0.7, ge=0.0, le=1.0)
```
- **冻结数学引擎无缝衔接**：`anchor/math_engine.py` 新增统一函数 `compute_universal_literature_ess(source_tier, study_design, reading_depth, pub_year, current_year, sample_size, domain_match)`，保持单篇 ESS 上限与总 ESS 上限（`ess_max_single`, `ess_max_total`）由冻结锚点确定性计算，完全兼容旧版接口。

---

### 抽象 3：双阶段隔离蒸馏器（`distiller.py`）

借鉴 **PaperQA2（RCS 机制）**，拆分为两步，全部严格走无工具 `QuarantinedLLM`：

```python
class TriageVerdict(BaseModel):
    is_relevant: bool
    domain_match: float = Field(ge=0.0, le=1.0)
    matched_facet_ids: List[str]                         # 命中当前哪些研究子面
    recommend_full_text: bool                            # 是否值得抓取全文深读
    target_sections: List[SectionRole]                   # 建议优先精读的章节
    brief_rationale: str

class GapReadingNote(BaseModel):
    gap_id: str
    source_id: str
    chunk_ids: List[str]
    answer_summary: str                                  # 该论文对指定缺口提供了什么证据或反例
    supports_or_contradicts: Literal["supports", "contradicts", "qualifies", "insufficient"]

class QuarantinedDistiller:
    async def triage_hit(
        self, hit: RawSearchHit, topic: str, facets: List[ResearchFacet]
    ) -> QuarantinedEnvelope[TriageVerdict]: ...

    async def distill_chunks(
        self,
        hit: RawSearchHit,
        chunks: List[DocumentChunk],
        topic: str,
        active_gaps: List[KnowledgeGap],
        reading_depth: ReadingDepth,
    ) -> Tuple[QuarantinedEnvelope[DistilledPaperBundle], List[GapReadingNote]]: ...
```
- **为什么这样抽象很关键**：
  - 检索召回 20 篇候选时，先用极低成本的 `triage_hit` 刷掉不相关文献，只对高价值 Top-K 抓取全文与分块精读；
  - 对长论文（如 30+ 个 Chunks），不再截断丢弃后半部分（**论文最宝贵的 Results 和 Limitations 往往在后半部分！**），而是按 `SectionRole` 优先级分组（`ABSTRACT+INTRO`、`METHOD+SETUP`、`RESULTS`、`DISCUSSION+LIMITATIONS`）分批送 Q-LLM 抽取并归并去重，同时直接产出针对当前 `active_gaps` 的 `GapReadingNote`！

---

### 抽象 4：三路混合检索与 RAPTOR 主题树（`embeddings.py`, `retriever.py`, `topic_tree.py`）

#### 4.1 可插拔向量抽象 `EmbeddingProvider`
```python
class EmbeddingProvider(ABC):
    dim: int

    @abstractmethod
    async def embed_texts(self, texts: Sequence[str]) -> np.ndarray:
        """返回 shape=(len(texts), dim) 的 L2 归一化 float32 向量矩阵。"""
```
- `OpenAICompatibleEmbeddingProvider`：直接对接任意兼容 `/v1/embeddings` 的服务（OpenAI、DashScope/Qwen、SiliconFlow、Ollama 等），在 `RSISettings` 中新增可选配置项 `RSI_EMBEDDING_*`；
- `LocalHashedNGramEmbeddingProvider`：**零外部依赖默认兜底**（基于字符 2/3-gram + 词 token 的特征哈希 L2 向量，256 维），未配 Embedding API 或离线跑单测时依然无缝运行，彻底消除单学科硬编码同义词表。

#### 4.2 三路混合检索引擎 `HybridRetriever`
对 Chunk 与 Claim 同时支持以下三路召回，使用 **Reciprocal Rank Fusion (RRF)** 融合并叠加可读深度与信源可信度加权：
1. **Sparse BM25**：中英文混合分词（英文词元 + 中文 unigram/bigram），精确命中专有名词、缩写、公式变量；
2. **Dense Vector Search**：对 `l4_chunks.embedding_blob` / `l4_claims.embedding_blob` 做 NumPy 矩阵点积（单课题数千个 chunk 下 < 5ms，无需额外部署 Milvus/Qdrant）；
3. **Entity-Chunk-Citation 异构图 PPR（升级版 HippoRAG-2）**：
   - 节点类型：`source`、`chunk`、`entity`（来自 `AtomicClaim.extracted_entities`）；
   - 边类型：`chunk-contains-entity`、`entity-relates-entity`、`entity-similar-entity`（用 Embedding 余弦相似度 ≥ 0.82 动态建立，**跨学科通用**）、`source-cites-source`（真实引文边）；
   - 缓存按内容哈希失效，避免每次查询重建图。

#### 4.3 分层主题摘要树 `TopicTreeBuilder`（RAPTOR-lite）
为了解决“上层 LLM（L2/L3）面对 30 篇论文、300 个 Chunk 时上下文爆炸，而只看摘要又丢失细节”的经典矛盾：
- **Level 0（叶节点）**：每篇文献的 `PaperCard` 摘要 + 关联 `chunk_id` 列表；
- **Level 1（子主题簇节点）**：按 `ResearchFacet` 或向量聚类分组，由 P-LLM（仅读清洗后的 PaperCard & AtomicClaims）汇总成子主题综述节点，显式包含：`summary`、`consensus_points`、`open_tensions`、`key_claim_ids`、`member_source_ids`；
- **Level 2（根节点）**：整个课题的全局文献景观图（Landscape Overview）。
- 上层 L2/L3 使用时遵循 **“先看树顶（Level 2 → Level 1）→ 锁定感兴趣主题/矛盾 → 调用 `drill_down` / `search_chunks` 精读具体原文分块”** 的渐进式阅读协议！

---

### 抽象 5：对标 Gemini Deep Research 的多轮自主深研究引擎（`deep_research.py`）

这是用户最关心的核心模块。每一轮严格执行 **Plan → Acquire & Quarantine Read → Reflect → Checkpoint** 状态机：

```mermaid
stateDiagram-v2
    [*] --> InitFacets: Round 0（STORM 多视角拆解课题为 Facets 与初始 Gaps）
    InitFacets --> PlanStep: 读取完整 ResearchWorkingMemory
    PlanStep --> Converged: P-LLM 判断缺口收敛或达预算上限
    PlanStep --> ExecuteActions: 输出并行动作（search / snowball / deep_read）
    ExecuteActions --> QuarantineIngest: CitationVerifier 核验 + 粗筛 + 全文分块 + Q-LLM 蒸馏
    QuarantineIngest --> ReflectMemory: P-LLM 精读本轮清洗后的新结论/矛盾/Gap笔记
    ReflectMemory --> Checkpoint: 更新 WorkingMemory（关闭旧 Gap、衍生深层新 Gap）并持久化
    Checkpoint --> PlanStep: 下一轮（round < max_rounds）
    Converged --> BuildTopicTree: 构建 RAPTOR 分层主题摘要树
    BuildTopicTree --> [*]
```

#### 5.1 跨轮状态数据结构 `ResearchWorkingMemory`
```python
class ResearchFacet(BaseModel):
    facet_id: str
    title: str
    perspective: str                      # 多视角（如：核心机制 / 量化实证 / 反例与失效边界 / 方法与数据）
    coverage_score: float = 0.0           # 0.0 ~ 1.0
    synthesized_findings: List[str]       # 已吸收的实质性结论（每条标注 [source_id]）
    open_subquestions: List[str]

class KnowledgeGap(BaseModel):
    gap_id: str
    facet_id: str
    kind: Literal[
        "missing_mechanism",
        "contradiction",
        "weak_evidence",
        "missing_counterexample",
        "missing_dataset",
        "terminology_ambiguity",
    ]
    description: str
    priority: float = Field(ge=0.0, le=1.0)
    status: Literal["open", "investigating", "resolved", "unresolvable"] = "open"
    evidence_notes: List[str] = Field(default_factory=list)
    follow_up_hint: str = ""

class ContradictionNote(BaseModel):
    contradiction_id: str
    topic: str
    side_a_summary: str
    side_a_claim_ids: List[str]
    side_b_summary: str
    side_b_claim_ids: List[str]
    suspected_boundary_factor: str = ""

class DeepReadCandidate(BaseModel):
    source_id: str
    title: str
    reason: str
    target_sections: List[SectionRole]

class ResearchWorkingMemory(BaseModel):
    session_id: str
    research_topic: str
    round_num: int = 0
    facets: List[ResearchFacet] = Field(default_factory=list)
    gaps: List[KnowledgeGap] = Field(default_factory=list)
    contradictions: List[ContradictionNote] = Field(default_factory=list)
    discovered_terms: List[str] = Field(default_factory=list)   # 跨轮学到的新专业术语/同义词
    deep_read_queue: List[DeepReadCandidate] = Field(default_factory=list)
    queries_executed: List[str] = Field(default_factory=list)
    ingested_source_ids: List[str] = Field(default_factory=list)
    marginal_gain_history: List[float] = Field(default_factory=list)
    stop_reason: str = ""
```

#### 5.2 规划器每轮输出动作 `ResearchStepPlan`
```python
class PlannedQuery(BaseModel):
    query: str
    target_gap_id: str
    source_kind: Literal["academic", "preprint", "web", "dataset"] = "academic"
    rationale: str

class PlannedSnowball(BaseModel):
    seed_source_id: str
    direction: Literal["backward", "forward", "both"] = "both"
    target_gap_id: str
    rationale: str

class PlannedDeepRead(BaseModel):
    source_id: str
    target_sections: List[SectionRole]
    target_gap_id: str
    rationale: str

class ResearchStepPlan(BaseModel):
    should_stop: bool = False
    stop_rationale: str = ""
    queries: List[PlannedQuery] = Field(default_factory=list, max_length=4)
    snowballs: List[PlannedSnowball] = Field(default_factory=list, max_length=3)
    deep_reads: List[PlannedDeepRead] = Field(default_factory=list, max_length=3)
    round_strategy_summary: str = ""
```

#### 5.3 关键收敛与预算控制（防止无限搜或浅尝辄止）
```python
class DeepResearchBudget(BaseModel):
    min_rounds: int = 2                   # 至少运行 2 轮，确保至少经历一次“读后追搜”
    max_rounds: int = 5                   # 默认 5 轮（可按需调高）
    max_sources_total: int = 24           # 入库文献总数上限
    max_fulltext_per_round: int = 4       # 每轮全文精读并发上限
    max_hits_per_query: int = 5
    min_marginal_new_claims: int = 2      # 连续两轮新增有效 claim 低于阈值触发边际收益收敛
```
- **增量追搜能力（直接服务方案 B 的 L2 ↔ L3 螺旋）**：`DeepResearchEngine.run_targeted_followup(session_id, new_gaps, budget)` 允许在 L2 建图或 L3 提问题阶段，随时往已有 `ResearchWorkingMemory` 注入新的 `KnowledgeGap` 并续跑 1–2 轮深研究，结果自动并入同一套存储、索引与主题树！

---

## 三、SQLite 持久化表结构设计（`store.py`）

在项目独立的 `kb.sqlite3` 中新增 7 张职责清晰的 L4 表（所有写操作继续记录到 `ImmutableEventLedger` 保持完整审计链）：

| 表名 | 核心列 | 作用 |
| --- | --- | --- |
| `l4_sources` | `source_id (PK)`, `doi`, `arxiv_id`, `pub_year`, `source_tier`, `study_design`, `reading_depth`, `ess_single`, `verification_status`, `raw_doc_path`, `payload_json` | 统一信源元数据与 `PaperCard`（兼容旧 `t3_sources` 读取视图） |
| `l4_chunks` | `chunk_id (PK)`, `source_id (FK)`, `section_role`, `heading_path`, `order_index`, `token_estimate`, `content_hash`, `text`, `embedding_blob` | 结构化原文分块 + 向量缓存，支持按章节/论文精准定位 |
| `l4_claims` | `claim_id (PK)`, `source_id (FK)`, `chunk_id (FK)`, `claim_type`, `effect_direction`, `payload_json`, `embedding_blob` | 细粒度原子论断，强绑定 `chunk_id` 实现原文级溯源 |
| `l4_citation_edges` | `citing_source_id`, `cited_key`, `cited_source_id`, `direction`, `PRIMARY KEY (citing_source_id, cited_key)` | 文献引文拓扑图，支撑多跳 PPR 与滚雪球去重 |
| `l4_topic_nodes` | `node_id (PK)`, `level`, `parent_id`, `facet_id`, `title`, `payload_json`, `embedding_blob` | RAPTOR 分层主题摘要树（Level 0/1/2） |
| `l4_public_datasets` | `dataset_id (PK)`, `source_id`, `payload_json` | 发现的公开数据集元数据 |
| `l4_research_sessions` & `l4_research_rounds` | `session_id`, `round_num`, `memory_json`, `plan_json`, `metrics_json`, `created_at` | Deep Research 多轮工作记忆快照，支持断点续跑与增量追搜 |

---

## 四、上层契约：`InformationLayerFacade`（对接未来 L2 / L3 / L1）

上层模块只依赖这一组稳定、语义清晰的 API，无需关心底层 SQLite 或检索实现：

```python
class InformationLayerFacade:
    # 1. 深研究驱动（冷启动 + 螺旋增量追搜）
    async def run_deep_research(
        self, ctx: CallerContext, topic: str, budget: Optional[DeepResearchBudget] = None,
        local_paths: Optional[List[Path]] = None, on_progress: Optional[Callable[[str], None]] = None,
    ) -> DeepResearchReport: ...

    async def run_targeted_followup(
        self, ctx: CallerContext, session_id: str, gaps: List[KnowledgeGap],
        max_rounds: int = 2, on_progress: Optional[Callable[[str], None]] = None,
    ) -> DeepResearchReport: ...

    # 2. 宏观视图（给 L2 抽骨架 & L3 鸟瞰文献格局）
    def get_landscape(self, ctx: CallerContext) -> TopicLandscapeView: ...
    def get_working_memory(self, ctx: CallerContext, session_id: Optional[str] = None) -> Optional[ResearchWorkingMemory]: ...

    # 3. 混合检索（给 L2 实体核证 & L3 提问/反证/查重）
    async def retrieve_chunks(
        self, ctx: CallerContext, query: str, top_k: int = 8,
        section_roles: Optional[List[SectionRole]] = None, source_ids: Optional[List[str]] = None,
    ) -> List[ChunkRecallResult]: ...

    async def retrieve_claims(
        self, ctx: CallerContext, query: str, top_k: int = 12,
        claim_types: Optional[List[ClaimType]] = None,
    ) -> List[ClaimRecallResult]: ...

    # 4. Agentic 按需下钻阅读（精确溯源）
    def read_source_sections(
        self, ctx: CallerContext, source_id: str, section_roles: Optional[List[SectionRole]] = None
    ) -> List[DocumentChunk]: ...

    def get_chunk(self, ctx: CallerContext, chunk_id: str) -> Optional[DocumentChunk]: ...
    def get_citation_neighborhood(self, ctx: CallerContext, source_id: str) -> CitationNeighborhood: ...
```

---

## 五、PR 实现规划（审核通过后即按此落地）

为保证改动干净、可逐项回归验证，规划为 **两个连续提交（或同一 PR 分两个清晰阶段）**：

### 阶段 0：仓库无关代码清理（`chore: prune non-KB modules on feat/kb-v3-redesign`）
- **删除目录与文件**：
  - `src/rsi/m1/`、`src/rsi/m2/`、`src/rsi/m3/`、`src/rsi/m4/`、`src/rsi/m5/`、`src/rsi/m6/`、`src/rsi/orchestrator/`、`src/rsi/evolve/`
  - 对应非 KB 集成/单元测试：`tests/integration/test_m1_e2e.py`、`test_m2_e2e.py`、`test_m3_m4_m5_loop.py`、`test_m6_campaign.py`、`test_m6_meta_evolution.py`、`test_v3_in_silico_architecture.py`、`test_ui_api.py` 及对应单测（`test_m1_*`、`test_m2_*`、`test_review_evidence.py`、`test_numerical_experiment.py`、`test_llm_and_evolve.py` 等）
  - 清理 `src/rsi/ui/` 中耦合 `m1-m6` 的路由与页面（注：先向你确认下面「开放确认点 #1」——是把 `ui/` 一并清理掉只留纯 Python + 精简 CLI，还是留一个极简 KB 查看器）
- **保留核心底座**：
  - `src/rsi/kb/`、`src/rsi/anchor/`、`src/rsi/llm/`、`src/rsi/config.py`、`src/rsi/types.py`、`src/rsi/limits.py`、`src/rsi/workspaces.py`
  - `src/rsi/m0/` 中的检索/核验能力迁移收编至 `src/rsi/kb/info/` 后清理旧冗余代码

### 阶段 1：信息层（L4）完整实现（`feat(kb-info): build L4 deep research, structure chunking, hybrid index & topic tree`）

#### 新增与修改文件清单
| 路径 | 类型 | 职责 |
| --- | --- | --- |
| `pyproject.toml` | 修改 | 新增轻量纯 Python 依赖 `pypdf>=5.0.0`（用于 OA/本地 PDF 全文解析）；其余完全复用已有 `httpx`/`numpy`/`networkx`/`rank-bm25`/`pydantic`/`openai` |
| `src/rsi/config.py` & `.env.example` | 修改 | 新增可选 Embedding 配置项（`RSI_EMBEDDING_API_KEY` / `BASE_URL` / `MODEL`，不填自动回退本地向量）与深研究默认轮次配置 |
| `src/rsi/types.py` | 修改 | 新增 `SectionRole`、`StudyDesign`、扩展 `ReadingDepth`（`FULL_TEXT_CHUNKED`/`SECTION_SELECTIVE`/`ABSTRACT_ONLY`）与跨学科 `ClaimType` |
| `src/rsi/anchor/math_engine.py` | 修改 | 新增跨学科统一 `compute_universal_literature_ess()` |
| `src/rsi/kb/info/__init__.py` | 新增 | 导出信息层公共 API 与 `InformationLayerFacade` |
| `src/rsi/kb/info/models.py` | 新增 | `DocumentChunk`、`AtomicClaim`、`LiteratureSource`、`ResearchWorkingMemory`、`ResearchStepPlan`、`TopicTreeNode`、`RecallResult` 等完整 Pydantic 模型 |
| `src/rsi/kb/info/connectors.py` | 新增 | `SearchConnector` / `CitationGraphConnector` 抽象与 `OpenAlex`、`arXiv`、`SemanticScholar`、`EuropePMC`、`Tavily`、`LLMNative`、`LocalCorpus`、`MockCorpus` 实现及 `MultiSourceRouter` |
| `src/rsi/kb/info/chunker.py` | 新增 | `DocumentFetcher`（HTML/XML/PDF/本地）与 `StructureAwareChunker`（章节角色识别 + 段落/表格/公式感知分块） |
| `src/rsi/kb/info/embeddings.py` | 新增 | `EmbeddingProvider` 抽象 + `OpenAICompatibleEmbeddingProvider` + 零依赖 `LocalHashedNGramEmbeddingProvider` |
| `src/rsi/kb/info/store.py` | 新增 | `InformationStore`（SQLite 7 张 L4 表 + `documents/` 原文缓存 + CaMeL 权限检查 + `ImmutableEventLedger` 审计） |
| `src/rsi/kb/info/distiller.py` | 新增 | `QuarantinedDistiller`（无工具 Q-LLM 两阶段粗筛 Triage + 章节分组深读 + `GapReadingNote` 抽取） |
| `src/rsi/kb/info/retriever.py` | 新增 | `HybridRetriever`（BM25 + Dense + 实体/分块/引文异构图 PPR 三路 RRF 融合，支持按 `section_roles` / `claim_types` 过滤） |
| `src/rsi/kb/info/topic_tree.py` | 新增 | `TopicTreeBuilder`（RAPTOR-lite 自底向上主题聚类摘要树构建与下钻接口） |
| `src/rsi/kb/info/deep_research.py` | 新增 | `DeepResearchEngine`（Round 0 多视角拆解 → 多轮 Plan/Execute/Reflect/Checkpoint 状态机 → 收敛判断 → 增量追搜） |
| `src/rsi/kb/info/facade.py` | 新增 | `InformationLayerFacade`（统一对外门面，接入 `KnowledgeBase.info` 并保留 `KnowledgeBase.t3` 兼容层） |
| `src/rsi/cli/main.py` | 修改 | 精简为知识库专用 CLI，提供 `rsi info research "<topic>"`、`rsi info query "<q>"`、`rsi info inspect <project_id>` 方便直接命令行实测 |
| `tests/unit/test_l4_chunker_and_store.py` | 新增 | 章节分块、PDF/HTML 解析、原文缓存、SQLite CRUD 与强外键溯源单测 |
| `tests/unit/test_l4_hybrid_retriever.py` | 新增 | BM25 + Dense + 异构图 PPR 三路召回、章节过滤与无硬编码跨语种语义匹配单测 |
| `tests/unit/test_l4_deep_research_loop.py` | 新增 | 离线 Mock 多轮 Deep Research 端到端测试：验证第 2 轮规划**真正读取了第 1 轮结论与矛盾并衍生新查询**、验证引文滚雪球、全文深读、增量追搜、RAPTOR 主题树构建以及 CaMeL 隔离不变式 |

---

## 六、审核确认点（请你拍板）

1. **`src/rsi/ui/` 的处理**：本分支清理时，你希望把 `ui/` **一并清理掉**（专注纯 Python 知识库核心 + 精简 CLI 调试，等四层全部定型后再做新 UI），还是保留一套精简只读页面？
2. **Embedding 默认策略**：上述设计中，配置了 OpenAI 兼容 Embedding API 时自动走远程语义向量，未配置时零依赖回退到本地向量（不强制拉取几百 MB 的 PyTorch/SentenceTransformers 模型），你觉得这个轻量化取舍合适吗？
3. **跨学科数据源**：默认免 Key 开启 `OpenAlex + arXiv + Semantic Scholar + Europe PMC`（另支持本地 PDF/MD 导入和可选 `Tavily / Search-LLM`），是否满足你的跨学科覆盖预期，或者还有特定学科库（如 CrossRef / PubMed / CORE）你想直接放进第一批？

如果整体架构与 PR 规划没问题，回复确认（或指出要调整的细节），我立刻按此分阶段清理并编码实现、跑通全部测试！
