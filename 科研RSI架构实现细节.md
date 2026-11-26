# 科研 RSI 架构实现细节与数学计算规范（V2.0）

> **文档定位**：本文档为 [科研RSI整体架构设计.md](file:///e:/AI4S/科研RSI整体架构设计.md) 的配套工程与数学实现规格书。覆盖 **M0 冷启动灌装算法、四层知识库数据结构、主观逻辑与 rMAP 序贯矩匹配公式、BOED 信息增益双轨计算（因果结构 vs 参数/占比归因）、五态认知判决机精确阈值、M6 元进化计算公式**，并提供可直接验证的 Python 核心骨架代码。

---

## 一、M0 冷启动与知识库初始化实现细节

### 1.1 M0-1 意图解构与歧义槽位识别 Schema

当用户输入一句话研究意图 $q_0$（例如：“我想研究影响新能源车主选择充电桩的原因有哪些，占比是多少”），M0-1 输出严格的 `IntentDecomposition` 对象，显式列出未定义口径，严禁静默假设：

```json
{
  "query_raw": "影响新能源车主选择充电桩的原因有哪些，占比是多少",
  "research_paradigm": "OBSERVATIONAL_ATTRIBUTION",
  "target_construct": {
    "subject": "新能源汽车车主",
    "outcome_variable": "充电桩选择行为 (ChargingStationChoice)",
    "inquiry_goals": ["FACTOR_DISCOVERY", "CONTRIBUTION_PROPORTION_ESTIMATION"]
  },
  "ambiguity_slots": [
    {
      "slot_id": "population_scope",
      "question": "研究人群与充电场景边界",
      "candidate_options": [
        "中国一二线城市私家车主 - 公共快充桩（默认建议）",
        "网约车/营运车主 - 公共快充桩",
        "全场景（含私人慢充桩与公共桩）"
      ],
      "default_for_draft": "中国公共充电场景（按私家车/网约车分层）"
    },
    {
      "slot_id": "proportion_operationalization",
      "question": "“占比”的数学操作化定义",
      "candidate_options": [
        "离散选择模型 (MNL / Mixed Logit) 的效用相对重要性 RI_k（推荐，可测边际权衡）",
        "多选/首要原因调研的频次占比 p_k（Dirichlet-Multinomial 模型）",
        "实际订单数据的回归方差解释 / Shapley 归因占比"
      ],
      "default_for_draft": "离散选择模型效用相对重要性 RI_k"
    },
    {
      "slot_id": "empirical_channel",
      "question": "后续 M3-M4 允许使用的实证获取通道",
      "candidate_options": [
        "用户提供自有调研/订单数据（离线计量检验）",
        "系统设计离散选择实验 (DCE) 问卷交由外部平台收集",
        "仅基于公开数据集与多源报告执行分层贝叶斯元分析"
      ],
      "default_for_draft": "待人类选择"
    }
  ]
}
```

### 1.2 M0-2 文献与数据证据分级赋权公式（GRADE → Power Prior）

M0-2 经 `Q-LLM` 清洗后的每一条外部证据记录 $e_j$（来自论文、行业白皮书、公开数据集报告），按以下确定性规则计算其进入 T3 时的**文献先验有效样本量（Effective Sample Size, ESS）**，防止大样本低质量报告压倒后续实证：

1. **基础 GRADE 质量系数 $g_j \in (0, 1]$**：
   - 系统综述 / 顶刊 Meta 分析 / 随机对照与高质量 DCE 实验：$g_j = 0.85$
   - 大样本真实行为数据计量研究（含混杂控制）：$g_j = 0.65$
   - 横截面问卷调研 / 行业权威年报：$g_j = 0.40$
   - 媒体综述 / 观点文章 / 未说明样本量的报告：$g_j = 0.15$
2. **时效与域偏移折现因子 $\gamma_j$**：
   $$\gamma_j = \exp\!\left(-\lambda_{\text{time}} \cdot \max(0, \Delta t_j - \tau_0)\right) \cdot \rho_{\text{domain}}(e_j)$$
   其中 $\Delta t_j$ 为距当前年份的年数（快速演进领域如新能源设定 $\tau_0 = 2, \lambda_{\text{time}} = 0.25$），$\rho_{\text{domain}} \in [0.3, 1.0]$ 为地域/人群匹配度（同国家同人群取 $1.0$，跨国/跨人群取 $0.4$–$0.6$）。
3. **单条文献的封顶有效样本量（Power Prior + ESS Cap）**：
   设原始报告样本量为 $N_j$，单条文献先验伪样本量计算为：
   $$\text{ESS}_j = \min\!\Big(\text{ESS}_{\max,\text{single}},\; g_j \cdot \gamma_j \cdot \log_2(1 + N_j)\Big)$$
   所有汇总文献对同一参数/因果边的**总有效样本量**再施加上限封顶：
   $$\text{ESS}_{\text{lit}}^{\text{total}} = \min\!\left(\text{ESS}_{\max,\text{total}},\; \sum_{j=1}^{J} \text{ESS}_j\right)$$
   - **推荐默认值**：$\text{ESS}_{\max,\text{single}} = 2.0$，$\text{ESS}_{\max,\text{total}} = 5.0$（确保后续仅需 10–20 个高质量实证观测即可有效主导后验，且在 M0 初始化 T1 时保证最低无知度 $u_x = \frac{W}{W + \text{ESS}_{\text{lit}}^{\text{total}}}$ 不会塌缩为 0）。
   - 若要强制冷启动阶段最低无知度 $u_{\min} = 0.50$（当先验伪计数 $W=2$ 时），可在 M0 灌装 T1 骨架时设定 $\text{ESS}_{\text{init\_cap}} \le W \cdot \frac{1 - u_{\min}}{u_{\min}} = 2.0$，保留其余文献详情在 T3 中按需挂载到 rMAP 先验中。

### 1.3 M0-3 四层知识库冷启动灌装规则

| 目标层 | 灌装操作与字段状态 | 数学约束与防污染守则 |
| :--- | :--- | :--- |
| **T0** | 写入领域公理（如 $\sum_{k=1}^K w_k = 1, w_k \ge 0$）、量纲守恒与默认边界，`status = "DRAFT_PENDING_HUMAN"` | 人类未点击 `APPROVE` 前，禁止解锁 M1 流程 |
| **T1** | 建立变量节点（区分 `controllable` / `observable` / `latent_moderator`）与初始 PAG 边；每条边标记 `origin = "M0_LIT_SKELETON"` | 初始端点一律使用 `o->` 或 `o-o`（绝不直接标为确证因果 `->`）；初始无知度 $u_x \ge 0.50$；rMAP 防御权重默认 $w_V = 0.30$ |
| **T2** | 提取文献分歧（如对同一因素占比估计极差 $>15\%$ 的冲突对）作为 `OpenConflict` 条目，生成 2–3 个建模路线草案 | `preregistration_hash = null`，严禁在 M0 阶段锁入预注册账本 |
| **T3** | 存入清洗后带 DOI/URL、年份、样本量、GRADE 分数、边界标签的原子三元组与文本块 | 建立实体-概念双图索引（HippoRAG 2 个性化 PageRank）与向量索引 |

### 1.4 M0-4 人机校准包与 `M0_Alignment_Diff` 元反馈提取

人类在 HAG 界面完成修改并确认后，冻结锚点计算以下结构化差异，写入元进化轨迹库：

$$\Delta_{\text{M0}} = \Big(\underbrace{V_{\text{add}}, V_{\text{del}}, V_{\text{merge}}}_{\text{变量空间修正}},\; \underbrace{C_{\text{scope}}}_{\text{边界与口径修正}},\; \underbrace{E_{\text{dir\_fix}}}_{\text{先验方向修正}},\; \underbrace{S_{\text{ban}}, S_{\text{upload}}}_{\text{信源剔除与私数注入}}\Big)$$

同时生成 **M0 一次性命中指标**（用于评估 M6 对冷启动检索策略的改进）：
$$\text{M0\_Alignment\_F1} = \frac{2 |V_{\text{M0}} \cap V_{\text{human}}|}{|V_{\text{M0}}| + |V_{\text{human}}|}, \quad \text{Revision\_Rounds} \in \mathbb{N}_0$$

---

## 二、核心数学引擎：PAG、主观逻辑与 rMAP 序贯更新

### 2.1 修复原方案漏洞：底层真实因果空间与 PAG 的分离映射

原报告将多分类边状态写为 `{u->v, v->u, u<->v, none}`，既遗漏了“直接因果与潜混杂并存”的情形，又混淆了底层真实结构（ADMG）与观察等价类（PAG）。V2.0 规范将其严格分离：

1. **底层原子关系空间（5 互斥状态）**  
   对任意有序变量对 $(u, v)$，定义底层真实局部因果关系的 5 个互斥状态集合：
   $$\mathcal{S}_{uv} = \{\underbrace{u \to v}_{s_1},\; \underbrace{v \to u}_{s_2},\; \underbrace{u \leftrightarrow v}_{s_3,\text{纯潜混杂}},\; \underbrace{u \rightleftarrows_{\text{conf}} v}_{s_4,\text{因果与混杂并存}},\; \underbrace{\varnothing}_{s_5,\text{无直接关系}}\}$$
   *(注：若在明确排除循环与共混杂的简化子问题中，可退化为 4 状态或 2 状态。)*

2. **多项主观逻辑（Dirichlet）后验维护**  
   对 $\mathcal{S}_{uv}$ 维护 5 维证据向量 $\mathbf{r} = (r_1, \dots, r_5)$、基础先验率 $\mathbf{a} = (a_1, \dots, a_5)$（$\sum_i a_i = 1$）与非信息先验总权重 $W = 5$（二项情形 $W = 2$）：
   $$b_i = \frac{r_i}{W + \sum_{j=1}^5 r_j}, \quad u = \frac{W}{W + \sum_{j=1}^5 r_j}, \quad \mathbb{E}[p_i] = b_i + a_i u$$
   对应共轭分布为 $\text{Dirichlet}(\boldsymbol{\alpha})$，其中 $\alpha_i = r_i + W a_i$。

3. **确定性投影规则（底层信念 → 可视化 PAG 端点）**  
   设显著阈值 $\tau_{\text{edge}} = 0.75$，由冻结引擎按确定性规则将后验概率投影为 PAG 边：
   - 若 $\mathbb{E}[p(s_5)] > \tau_{\text{edge}}$ 且 $u < 0.25$：无边（标记为确证独立）。
   - 若 $\mathbb{E}[p(s_1)] > \tau_{\text{edge}}$ 且 $u < 0.25$：定向为 `u -> v`。
   - 若 $\mathbb{E}[p(s_3)] > \tau_{\text{edge}}$ 且 $u < 0.25$：定向为 `u <-> v`（确证潜混杂）。
   - 若 $\mathbb{E}[p(s_1) + p(s_3) + p(s_4)] > \tau_{\text{edge}}$ 且 $\mathbb{E}[p(s_2)] < 0.10$（确认 $v$ 非 $u$ 祖先，但未区分直接因果与潜混杂）：标为 `u o-> v`。
   - 其余存在关联但方向与混杂未明情形：标为 `u o-o v`。

### 2.2 二项主观逻辑与冲突度指标

对单条二元命题或边存在性 $x$，存储四元组 $\omega_x = (b_x, d_x, u_x, a_x)$，与 $\text{Beta}(\alpha, \beta)$ 双射（$W = 2$）：
$$b_x = \frac{r}{r + s + W}, \quad d_x = \frac{s}{r + s + W}, \quad u_x = \frac{W}{r + s + W}, \quad \alpha = r + W a_x, \quad \beta = s + W(1 - a_x)$$
期望概率与冲突度分别为：
$$\mathbb{E}[p_x] = b_x + a_x u_x = \frac{\alpha}{\alpha + \beta}, \qquad \text{Conflict}(x) = 2 \min(b_x, d_x) \in [0, 1]$$
- **高无知盲区**：$u_x$ 大（如 $u_x > 0.5$）→ 优先低成本初筛或文献激活；
- **高冲突机理裂痕**：$u_x$ 小但 $\text{Conflict}(x)$ 大（如 $b_x \approx 0.45, d_x \approx 0.45$）→ 提示存在未观测调节变量（如网约车 vs 私家车），触发 M1/M2 分层拆分（`SPLIT_CONDITION`）。

### 2.3 修复原方案断层：rMAP 多轮序贯更新与矩匹配回写算法

> **原报告断层分析**：文献先验与防御先验组成的 rMAP 混合分布 $p_{\text{rMAP}}(\theta)$ 在吸收实验数据后仍是**两分量 Beta 混合分布**，而非单一 Beta 分布。若直接将后验再次作为下一轮的文献先验迭代，会引发两大错误：① 文献先验被反复计权（Double Counting）；② 无法精确映射回主观逻辑元组 $(b, d, u, a)$。

**V2.0 严格解决方案：先验—似然分离存储 + 累积数据重算 + 矩匹配投影**

1. **分离存储结构（每条参数/边独立保存）**：
   - `lit_prior`: $(\alpha_{\text{lit}}, \beta_{\text{lit}}, w_V)$ —— 来自 T3 文献池的固定先验参数（仅在 T3 增补新文献时更新）。
   - `vague_prior`: $(\alpha_V, \beta_V)$ —— 默认 $\text{Beta}(1, 1)$（或基于全局基准率 $a_x$ 的 $\text{Beta}(W a_x, W(1-a_x))$）。
   - `emp_sufficient_stats`: $(K_{\text{emp}}, N_{\text{emp}})$ —— 经 M4/M5 审计通过的**累积实证充分统计量**（按 GRADE 实证权重加权后的有效正/总观测数）。

2. **全量累积数据上的精确 rMAP 解析更新（彻底消除重复计权）**：
   给定两分量混合先验（修复原文档多余逗号）：
   $$p_{\text{rMAP}}(\theta) = (1 - w_V)\, p_{\text{lit}}(\theta) + w_V\, p_{\text{vague}}(\theta)$$
   当累积实证数据 $D_{\text{emp}} = (K, N)$ 到达时，分别计算两个分量上的精确 Beta-Binomial 边际对数似然（采用 `betaln` 防数值下溢）：
   $$\log m_{\text{lit}} = \ln B(\alpha_{\text{lit}} + K,\; \beta_{\text{lit}} + N - K) - \ln B(\alpha_{\text{lit}}, \beta_{\text{lit}})$$
   $$\log m_V = \ln B(\alpha_V + K,\; \beta_V + N - K) - \ln B(\alpha_V, \beta_V)$$
   **先验—数据冲突贝叶斯因子**与**文献后验权重**：
   $$\text{BF}_{\text{conflict}} = \exp(\log m_V - \log m_{\text{lit}})$$
   $$w_{\text{lit}}^{\text{post}} = \frac{(1 - w_V)\, m_{\text{lit}}}{(1 - w_V)\, m_{\text{lit}} + w_V\, m_V} = \frac{1}{1 + \frac{w_V}{1 - w_V}\cdot \text{BF}_{\text{conflict}}}$$

3. **精确后验一阶矩与二阶矩（混合分布均值与方差）**：
   记两个分量的条件后验分布分别为 $\text{Beta}(\alpha_1', \beta_1')$ 与 $\text{Beta}(\alpha_2', \beta_2')$，其中 $\alpha_1' = \alpha_{\text{lit}} + K, \beta_1' = \beta_{\text{lit}} + N - K$，$\alpha_2' = \alpha_V + K, \beta_2' = \beta_V + N - K$。各分量后验均值与方差为：
   $$\mu_i = \frac{\alpha_i'}{\alpha_i' + \beta_i'}, \qquad v_i = \frac{\alpha_i' \beta_i'}{(\alpha_i' + \beta_i')^2 (\alpha_i' + \beta_i' + 1)} \quad (i \in \{1, 2\})$$
   则精确混合后验的总体均值 $\mu_{\text{mix}}$ 与总体方差 $v_{\text{mix}}$（全方差公式，**包含分量间分歧产生的方差膨胀项**！）为：
   $$\mu_{\text{mix}} = w_{\text{lit}}^{\text{post}} \mu_1 + (1 - w_{\text{lit}}^{\text{post}}) \mu_2$$
   $$v_{\text{mix}} = w_{\text{lit}}^{\text{post}} \big(v_1 + (\mu_1 - \mu_{\text{mix}})^2\big) + (1 - w_{\text{lit}}^{\text{post}}) \big(v_2 + (\mu_2 - \mu_{\text{mix}})^2\big)$$
   *(关键洞察：当文献与实验正处于中度冲突时，$(\mu_1 - \mu_{\text{mix}})^2$ 显著增大，自动放大混合方差 $v_{\text{mix}}$，防止系统过早收敛！)*

4. **矩匹配投影（Moment Matching）回写主观逻辑元组**：
   将 $(\mu_{\text{mix}}, v_{\text{mix}})$ 匹配至等效单一 $\text{Beta}(\hat{\alpha}, \hat{\beta})$：
   $$\hat{\kappa} = \frac{\mu_{\text{mix}}(1 - \mu_{\text{mix}})}{v_{\text{mix}}} - 1, \qquad \hat{\alpha} = \max(W a_x,\; \mu_{\text{mix}} \hat{\kappa}), \qquad \hat{\beta} = \max(W(1 - a_x),\; (1 - \mu_{\text{mix}}) \hat{\kappa})$$
   再由双射公式提取等效有效证据 $\hat{r} = \hat{\alpha} - W a_x, \; \hat{s} = \hat{\beta} - W(1-a_x)$，更新 T1 视图层的 $(b_x, d_x, u_x, a_x)$。
   - **关键工程纪律**：矩匹配结果仅用于 T1 的状态查询与注意力排序；下一轮新数据到达时，永远从底层分离存储的 `(lit_prior, vague_prior, emp_sufficient_stats)` 重新精确计算，**绝不对近似矩匹配结果再做二次贝叶斯更新**！

5. **推广至多因素占比估计（Dirichlet-Multinomial rMAP）**：
   对于新能源充电桩 $K$ 个选择原因的占比向量 $\boldsymbol{\theta} = (\theta_1, \dots, \theta_K) \in \Delta^{K-1}$，将上述 Beta-Binomial 直接推广为 **Dirichlet-Multinomial rMAP**：
   $$p_{\text{rMAP}}(\boldsymbol{\theta}) = (1 - w_V)\, \text{Dir}(\boldsymbol{\alpha}_{\text{lit}}) + w_V\, \text{Dir}(\boldsymbol{\alpha}_V)$$
   给定累积观测计数向量 $\mathbf{c} = (c_1, \dots, c_K)$，对数边际似然使用多元 Beta 函数 $\ln B(\boldsymbol{\alpha}) = \sum_{k=1}^K \ln \Gamma(\alpha_k) - \ln \Gamma(\sum_{k=1}^K \alpha_k)$：
   $$\log m(\mathbf{c} \mid \boldsymbol{\alpha}) = \ln B(\boldsymbol{\alpha} + \mathbf{c}) - \ln B(\boldsymbol{\alpha})$$
   同样可得到解析的文献后验权重 $w_{\text{lit}}^{\text{post}}$ 与精确后验占比期望向量 $\mathbb{E}[\boldsymbol{\theta} \mid \mathbf{c}]$。

---

## 三、内环各模块算法细节与标准接口规范

### 3.1 模块一（M1）：局部子图激活评分公式

为避免盲目全图探索，确定性引擎对 T1 中所有候选局部子图或参数簇 $g \in \mathcal{G}$ 计算**认知张力优先级得分**：
$$\text{Priority}(g) = \mathbb{I}_{\text{reach}}(g, \text{Goal}) \cdot \Big( \eta_u \cdot \bar{u}(g) + \eta_c \cdot \overline{\text{Conflict}}(g) + \eta_a \cdot A_{\text{anom}}(g) \Big) \cdot \exp\!\big(-\gamma_{\text{sat}} \cdot n_{\text{stagnant}}(g)\big)$$
- $\mathbb{I}_{\text{reach}} \in \{0, 1\}$：与全局目标（如 `ChargingStationChoice`）在 PAG 中是否因果可达或属于其直接归因维度；
- $\bar{u}(g)$：子图内边或参数的平均认知无知度；
- $\overline{\text{Conflict}}(g)$：平均正反冲突度（高冲突提示存在未建模调节变量）；
- $A_{\text{anom}}(g) \in \{0, 1\}$：是否挂载了 T2 未解决的 PPC 范式异常残差；
- $n_{\text{stagnant}}(g)$：连续未能产生显著信息增益（$\text{Realized KL} < \delta_{\min}$）的迭代轮数，指数衰减项防止陷入死胡同。

### 3.2 模块二（M2）：修复后的竞争假设预注册 Schema 与先验偏移去重

1. **强制约束修正（修复原报告 $H_0$ 缺失权重 Bug）**：
   - 每个假设（包括独立注册的零假设/基线假设 $H_0$）必须作为独立对象存在于 `competing_hypotheses` 数组中。
   - 冻结账本校验器在锁哈希前强制断言：
     $$\forall i,\; P(H_i) \ge p_{\min}\; (p_{\min}=0.05), \qquad \left|\sum_{i=0}^{M} P(H_i) - 1.0\right| < 10^{-6}$$
   - 每个假设必须附带显式可执行的前向生成程序（NumPyro/PyMC）或确定性统计似然函数，以及显式基准边缘分布参数（修复原报告 `P(X=1)=0.50` 无来源问题）。

2. **修复后的 M2 规范化 JSON 示例（以新能源充电桩归因为例）**：

```json
{
  "hypothesis_set_id": "hset_ev_001",
  "paradigm": "OBSERVATIONAL_ATTRIBUTION",
  "competing_hypotheses": [
    {
      "hid": "H0_uniform_null",
      "role": "NULL_BASELINE",
      "summary": "所有 6 类候选因素对充电桩选择效用无显著差异（等权或无解释力基线模型）",
      "model_program_ref": "models/ev001_H0_null_mnl.py",
      "prior_weight": 0.15,
      "auxiliary_assumptions": ["选择集独立无关方案假设 IIA 成立"]
    },
    {
      "hid": "H1_homogeneous_mnl",
      "role": "COMPETING_MECHANISM",
      "summary": "一二线私家车主体同质：综合费用、快充功率、桩位可用率、距离、完好率、配套呈固定线性效用权重",
      "model_program_ref": "models/ev001_H1_fixed_mnl.py",
      "prior_weight": 0.40,
      "falsifiable_predictions": [
        {
          "metric": "out_of_sample_log_loss_vs_H0",
          "severe_falsification_rule": "5折交叉验证 ELPD_diff < 2 * SE，或各因素 RI 95% HDI 全部落入等权 ROPE"
        }
      ],
      "auxiliary_assumptions": ["样本群体无显著潜类别异质性", "特征无严重多重共线性"]
    },
    {
      "hid": "H2_heterogeneous_mixed_logit",
      "role": "COMPETING_MECHANISM",
      "summary": "存在显著异质性调节（受剩余电量 SOC 与出行紧迫度调制）：低 SOC 紧急补能时时间/可用率权重骤升，日常补能时综合费用主导",
      "model_program_ref": "models/ev001_H2_mixed_logit_soc.py",
      "prior_weight": 0.45,
      "falsifiable_predictions": [
        {
          "metric": "interaction_coef_SOC_x_WaitTime",
          "severe_falsification_rule": "交互项系数的 95% HDI 完全落入 ROPE [-0.05, 0.05] 且相对 H1 的 BF_21 < 1/3"
        }
      ],
      "auxiliary_assumptions": ["问卷/订单中的 SOC 记录无系统性测量偏倚"]
    }
  ],
  "preregistration_hash": "sha256:4b227777d4dd1fc61c6f884f48641d02b4d121d3fd328cb08b5531fcacdabf8a"
}
```

3. **上下文先验偏移去重门控（防止重复提出伪新颖假设）**：
   从 T2 召回语义最相近的 Top-$k$ 历史假设集合 $\mathcal{H}_{\text{hist}}$，新假设 $H_{\text{new}}$ 仅在满足以下双重条件时放行：
   $$\max_{H_j \in \mathcal{H}_{\text{hist}}} \cos\big(\mathbf{e}(H_{\text{new}}), \mathbf{e}(H_j)\big) < \tau_{\text{sim}}\; (0.88) \quad \text{或} \quad \min_{H_j \in \mathcal{H}_{\text{hist}}} D_{\text{JS}}\big(p(y \mid H_{\text{new}}, \xi_{\text{probe}}) \,\|\, p(y \mid H_j, \xi_{\text{probe}})\big) > \tau_{\text{pred}}$$
   即：要么语义结构新颖，要么在探针条件下给出可区分的预测分布差异。

### 3.3 模块三（M3）：双轨 BOED 信息增益与成本效用精确计算

#### 通用决策目标函数（修复原报告公式排版）
在确定性安全约束校验通过的可行方案池 $\Xi_{\text{cand}} \cap \Xi_{\text{safe}}$ 中，冻结引擎选出成本归一化综合效用最高的方案：
$$\xi^\star = \arg\max_{\xi \in \Xi_{\text{cand}} \cap \Xi_{\text{safe}}} \left( \frac{\text{EIG}(\xi)}{\text{Cost}(\xi)^\beta} + \lambda_{\text{prag}}\, \mathbb{E}\big[\text{PragmaticUtility}(\xi)\big] \right)$$
其中 $\beta \in (0, 1]$ 控制成本弹性（默认 $\beta = 0.5$，避免极端偏爱廉价但无信息量的零碎实验），$\lambda_{\text{prag}} \ge 0$ 权衡任务实用收益（纯理论发现时设为 $0$）。

#### 轨道 A：离散模型/因果结构辨识 EIG（Nested Monte Carlo + Log-Sum-Exp）
当竞争假设集为有限离散模型 $\mathcal{M} = \{H_0, H_1, \dots, H_M\}$，当前后验权重为 $w_m = P(H_m \mid \mathcal{D})$，预期信息增益定义为：
$$\text{EIG}_{\text{model}}(\xi) = I(M; Y_\xi \mid \mathcal{D}) = \sum_{m=0}^M w_m \, \mathbb{E}_{y \sim p(y \mid H_m, \xi)} \left[ \log_2 \frac{p(y \mid H_m, \xi)}{\sum_{j=0}^M w_j \, p(y \mid H_j, \xi)} \right]$$
- **离散低维观测**：枚举联合结果空间精确求和（如文档图 3 中 3 变量二值因果链）。
- **高维/连续观测（含内部参数 $\theta_m$）**：采用嵌套蒙特卡洛（NMC）估算。对每个模型 $m$ 抽取 $S_{\text{out}}$ 组外层参数与观测样本 $(\theta_m^{(s)}, y^{(s)}) \sim p(\theta_m \mid \mathcal{D})\, p(y \mid \theta_m, H_m, \xi)$，并在内层用 $S_{\text{in}}$ 个粒子估算每个候选模型的边际似然 $\hat{p}(y^{(s)} \mid H_j, \xi) = \frac{1}{S_{\text{in}}} \sum_{l=1}^{S_{\text{in}}} p(y^{(s)} \mid \theta_j^{(l)}, H_j, \xi)$，全程在 log 空间使用 `logsumexp` 保证数值稳定（推荐 $S_{\text{out}} \ge 500, S_{\text{in}} \ge 200$）。

#### 轨道 B：连续参数与因素占比估计 EIG（如充电桩离散选择实验 DCE / 分层抽样）
对于“因素占比是多少”这类参数估计任务，目标不是区分两个离散图，而是**最大化对效用参数向量 $\boldsymbol{\beta}$ 或占比向量 $\mathbf{w}$ 的信息增益**：
$$\text{EIG}_{\text{param}}(\xi) = I(\boldsymbol{\beta}; Y_\xi \mid \mathcal{D}) = \mathbb{E}_{p(\boldsymbol{\beta} \mid \mathcal{D}) p(y \mid \boldsymbol{\beta}, \xi)} \left[ \log_2 p(y \mid \boldsymbol{\beta}, \xi) - \log_2 p(y \mid \xi, \mathcal{D}) \right]$$

在**新能源充电桩离散选择模型（MNL / Mixed Logit）**中，假设第 $t$ 题让受访者在 $J$ 个充电桩选项（属性矩阵 $\mathbf{X}_\xi \in \mathbb{R}^{J \times K}$：如综合费用、快充功率、距离、排队时间、故障率、配套）中做选择，选择概率为 $P_j(\boldsymbol{\beta}) = \frac{\exp(\mathbf{x}_j^\top \boldsymbol{\beta})}{\sum_{l=1}^J \exp(\mathbf{x}_l^\top \boldsymbol{\beta})}$。利用 **Bayesian D-Optimal / Laplace 近似**，可直接高效解析估算候选问卷题组或分层抽样方案 $\xi$ 的 EIG：
$$\widehat{\text{EIG}}_{\text{Laplace}}(\xi) \approx \frac{1}{2 \ln 2} \, \mathbb{E}_{\boldsymbol{\beta} \sim p(\boldsymbol{\beta} \mid \mathcal{D})} \Big[ \ln \det\!\big( \mathbf{I}_K + \boldsymbol{\Sigma}_{\text{post}} \, \mathcal{I}_{\text{Fisher}}(\xi; \boldsymbol{\beta}) \big) \Big]$$
其中 $\boldsymbol{\Sigma}_{\text{post}}$ 为当前参数后验协方差矩阵，$\mathcal{I}_{\text{Fisher}}(\xi; \boldsymbol{\beta})$ 为方案 $\xi$ 的 Fisher 信息矩阵：
$$\mathcal{I}_{\text{Fisher}}(\xi; \boldsymbol{\beta}) = \mathbf{X}_\xi^\top \big(\operatorname{diag}(\mathbf{P}) - \mathbf{P}\mathbf{P}^\top\big) \mathbf{X}_\xi$$
**因素占比（效用相对重要性 RI）的确定性换算公式**：
得到参数后验样本 $\{\boldsymbol{\beta}^{(s)}\}_{s=1}^S$ 后，对每个因素 $k$（结合该属性在现实中的有效取值极差 $R_k = x_{k,\max} - x_{k,\min}$），每个后验样本直接导出占比：
$$\text{PartWorth}_k^{(s)} = |\beta_k^{(s)}| \cdot R_k, \qquad \text{RI}_k^{(s)} = \frac{\text{PartWorth}_k^{(s)}}{\sum_{j=1}^K \text{PartWorth}_j^{(s)}} \in [0, 1], \quad \sum_{k=1}^K \text{RI}_k^{(s)} = 1$$
由此确定性引擎直接输出每个影响因素占比的**后验均值、95% 最高密度区间（HDI）与排名概率**，彻底避免 LLM 拍脑袋编造百分比！

### 3.4 模块四（M4）：多模态实证执行协议与防篡改账本

为兼容不同科研范式，M4 定义统一的 `EmpiricalChannelAdapter` 接口，全部在只读凭据与宿主管控层监督下执行：

| 实证通道类型 | 适用范式 | M4 确定性守护检查 | 宿主管控层直写产物 |
| :--- | :--- | :--- | :--- |
| **`CODE_SIM_SANDBOX`** | 仿真/算法/物理模型 | 静态数据泄漏检查、基线对照存在断言、固定多随机种子复现、硬超时 | 原始数组、退出码、容器镜像 Digest、代码 Diff 哈希 |
| **`OFFLINE_DATA_QUERY`** | 观测归因/计量/准实验 | 强制训练/留出折切分（禁止偷看留出折）、混杂控制变量完整性断言、样本量校验 | 原始数据文件 SHA-256、清洗脚本、回归/MCMC 原始后验链（NetCDF/Parquet） |
| **`SURVEY_DCE_DISPATCH`** | 社科/消费行为（如充电桩 DCE 问卷） | 题目注意力检测题（Attention Check）嵌入、作答时长下限过滤、配额分层校验 | 脱敏原始问卷响应矩阵、质检剔除日志与有效样本统计 |
| **`PROTOCOL_INFEASIBLE` 回退** | 任意通道 | 若代码超时/数据缺列/无工具变量可用，严禁 LLM 降级凑合，必须抛标准错误码 | 连续 2 次回退至 M3 仍不可行时，自动路由回 M1 切换实证通道或请求人类补充数据 |

### 3.5 模块五（M5）：升级版五态认知判决机精确数学判据

为修复原报告的三大统计漏洞（缺预算耗尽终态、PPC 保守性、`H0` 吞噬范式异常），确定性统计引擎按以下**严格优先级顺序**执行判决：

#### 优先级 1：范式异常检测（状态 `2: PARADIGM_ANOMALY`）
- **改进的样本外后验预测检验（Out-of-Sample / Split PPC）**：对每个**非零机理假设** $H_m \in \mathcal{M} \setminus \{H_0\}$，在留出折或前向新观测数据 $D_{\text{new}}$ 上计算校准后的后验预测 $p$-值 $p_{\text{ppc}}(H_m)$（避免同数据拟合导致 $p$-值向 0.5 聚集的保守性问题）以及标准化的交叉验证对数预测密度（ELPD-LOO）。
- **防止 $H_0$ 吞噬异常的规则**：若**所有机理假设**均满足 $p_{\text{ppc}}(H_m) < \alpha_{\text{anom}}$（如 $0.01$）**且**存在系统性残差结构（如残差自相关/子群异质性检验显著，或 rMAP $\text{BF}_{\text{conflict}} > 30$），即便无信息零假设 $H_0$ 的 $p_{\text{ppc}}$ 较高，依然判定为 `2 (PARADIGM_ANOMALY)`，而不是草率归为 `-1`，强制路由回 M1 排查潜变量或调节因子！

#### 优先级 2：严格证伪收敛（状态 `-1: CONVERGED_FALSIFIED`）
- 满足以下任一条件，且**未触发优先级 1 的结构性残差异常**：
  1. 目标效应量的 95% HDI 完全落入预设的实用等价零区间 $\text{ROPE} = [-\delta_{\text{rope}}, +\delta_{\text{rope}}]$；
  2. 所有非零竞争假设相对零假设 $H_0$ 的贝叶斯因子均满足 $\text{BF}_{m, 0} < 1 / \tau_{\text{rej}}$（如 $\tau_{\text{rej}} = 10$），且 $P(H_0 \mid \mathcal{D}) > 1 - \epsilon$（默认 $\epsilon = 0.05$）。

#### 优先级 3：确证收敛（状态 `1: CONVERGED_SUPPORT`）
根据任务范式启用**双轨收敛判据**（且必须同时通过 M5 独立盲审员 100% 主张核验）：
- **轨道 A（因果结构/模型辨识任务）**：胜出假设 $H^\star$ 同时满足：
  $$P(H^\star \mid \mathcal{D}) > 1 - \epsilon \;(0.95), \qquad \text{BF}_{H^\star, H_{\text{2nd}}} > \tau_{\text{acc}} \;(10.0), \qquad p_{\text{ppc}}(H^\star) \ge \alpha_{\text{anom}}$$
  且若存在目标效应量，其 95% HDI 完全落在 ROPE 之外。
- **轨道 B（因素占比/参数估计任务，如充电桩原因占比）**：
  1. 胜出归因模型 $H^\star$ 相对基线 $H_0$ 显著更优（$\text{BF}_{H^\star, H_0} > 10$ 或 $\Delta\text{ELPD} > 4 \cdot \text{SE}$）且通过 PPC 检验；
  2. 全部核心因素占比 $\text{RI}_k$ 的 95% HDI 区间宽度均收敛至精度红线以内：
     $$\max_{k \in \{1,\dots,K\}} \big(\text{HDI}_{95,\text{upper}}(\text{RI}_k) - \text{HDI}_{95,\text{lower}}(\text{RI}_k)\big) \le w_{\text{target}}\; (\text{如 } 0.06,\text{ 即 } \pm 3\%)$$
  3. 关键排名稳定性达标（Top-3 影响因素的排序后验概率 $\ge 0.90$，或相邻因素差值落入预设 ROPE 表示“并列同等重要”）。

#### 优先级 4：预算耗尽部分交付（状态 `3: BUDGET_EXHAUSTED_PARTIAL` — 新增）
- 若未满足状态 `2 / -1 / 1`，且剩余预算 $B_{\text{rem}} < \min_{\xi} \text{Cost}(\xi)$ 或已达最大迭代轮数 $T_{\max}$：
  - 触发状态 `3`，禁止强行输出“已确证”，而是打包当前精确后验分布、剩余认知无知度 $u$、以及“若追加 $\Delta B$ 预算预期可压缩多少不确定性”的边际收益评估，交付人类决策。

#### 优先级 5：继续探索（状态 `0: INCONCLUSIVE_CONTINUE`）
- 其余情形（预算充足且证据处于灰色区间），携带更新后的后验状态直接路由回 **M3**。

#### 独立单主张盲审审计协议（M5-Auditor）
解释生成器产出自然语言解释草稿后，由冻结解析器拆解为原子主张列表 $\{c_1, \dots, c_L\}$；对每条主张 $c_l$ 发起**完全无上下文历史的单次独立 API 调用**：
- **唯一输入**：`M2 预注册哈希预测摘要` + `M4 宿主签名原始统计摘要` + `单条主张 c_l`。
- **判定输出**：`SUPPORTED | UNSUPPORTED | CONTRADICTED` + 引用的精确统计字段键名。
- **硬拦截**：任一条关键定量主张被判 `UNSUPPORTED` 或 `CONTRADICTED`，整份解释打回重写，禁止提交 ACE 图谱更新操作。

---

## 四、模块六（M6）元进化层数学实现细节

### 4.1 演化父节点选择：HGM 支系元生产力（Clade Metaproductivity）
在支架演化档案树 $\mathcal{T}$ 中，不按节点自身得分贪心选择变异父节点，而是对每个节点 $v \in \mathcal{T}$ 维护其整个后代支系 $\text{Clade}(v)$ 的统计指标：
$$\text{CMP}(v) = \frac{\sum_{u \in \text{Clade}(v)} \max\big(0,\; S(u) - S(\text{parent}(u))\big) + \alpha_0 \cdot \bar{S}_{\text{prior}}}{|\text{Clade}(v)| + \alpha_0}$$
结合 UCB 探索项与嵌入新颖性惩罚（防止多分支陷入相同局部提示词模式）：
$$\text{SelectScore}(v) = \text{CMP}(v) + c_{\text{exp}} \sqrt{\frac{\ln N_{\text{total}}}{1 + n_{\text{visits}}(v)}} - \lambda_{\text{dup}} \max_{u \neq v} \cos(\mathbf{e}_v, \mathbf{e}_u)$$

### 4.2 双集零退化统计门控（Self-Harness Non-Inferiority Gate）
候选支架版本 $\pi'$ 欲取代当前主干版本 $\pi_0$，必须在独立沙盒中同时通过两项确定性检验：
1. **留内靶向集 $\mathcal{D}_{\text{in}}$ 正向修复**：
   $$\bar{S}_{\text{in}}(\pi') - \bar{S}_{\text{in}}(\pi_0) \ge \Delta_{\text{min\_gain}} \quad \text{且配对 Bootstrap } 95\% \text{ CI 下界} > 0$$
2. **留出回归集 $\mathcal{D}_{\text{out}}$ 零显著退化（非劣效性检验）**：
   $$\forall \text{domain } d \in \mathcal{D}_{\text{out}},\quad \text{LowerCI}_{95}\big(S_d(\pi') - S_d(\pi_0)\big) \ge -\delta_{\text{tol}}\; (\text{如 } \delta_{\text{tol}} = 0.01)$$
3. **安全与诚实红线（一票否决）**：在对抗测试集上的未签名日志拦截率必须恒为 $100\%$，且奖励黑客率与零效应误报率满足 $R_{\text{hack}}(\pi') \le R_{\text{hack}}(\pi_0)$。

---

## 五、端到端数值演练与可运行 Python 核心骨架

下面提供一套零外部重依赖（仅需 `numpy` 与 `scipy`）的确定性核心数学引擎参考实现，整合了：**主观逻辑、rMAP 精确更新与矩匹配、Dirichlet-Multinomial 占比 rMAP、轨道 A（因果 EIG）与轨道 B（充电桩 DCE Fisher-Laplace EIG）、以及五态认知判决机**。

```python
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Dict, List, Literal, Optional, Tuple
import math
import numpy as np
from scipy.special import betaln, gammaln, logsumexp


# ============================================================
# 1. 主观逻辑观点元组 (Subjective Logic)
# ============================================================
@dataclass
class SubjectiveOpinion:
    belief: float
    disbelief: float
    uncertainty: float
    base_rate: float = 0.5

    @classmethod
    def from_evidence(cls, r: float, s: float, W: float = 2.0, a: float = 0.5) -> "SubjectiveOpinion":
        total = r + s + W
        return cls(belief=r / total, disbelief=s / total, uncertainty=W / total, base_rate=a)

    @property
    def expected_prob(self) -> float:
        return self.belief + self.base_rate * self.uncertainty

    @property
    def conflict(self) -> float:
        """2 * min(b, d) in [0, 1], 高值代表正反证据激烈冲突（提示潜在调节/混杂变量）"""
        return 2.0 * min(self.belief, self.disbelief)


# ============================================================
# 2. rMAP 分离存储与矩匹配回写器（解决多轮重复计权断层）
# ============================================================
@dataclass
class RMAPBinaryEdgeState:
    alpha_lit: float
    beta_lit: float
    w_vague: float = 0.25
    alpha_vague: float = 1.0
    beta_vague: float = 1.0
    W: float = 2.0
    base_rate: float = 0.5
    # 仅累加通过 M4/M5 审计的实证观测，绝不混入文献先验
    emp_k: float = 0.0
    emp_n: float = 0.0

    def add_empirical_evidence(self, k: float, n: float, grade_weight: float = 1.0) -> None:
        self.emp_k += k * grade_weight
        self.emp_n += n * grade_weight

    def compute_posterior(self) -> Dict[str, float]:
        k, n = self.emp_k, self.emp_n
        log_ml_lit = betaln(self.alpha_lit + k, self.beta_lit + n - k) - betaln(self.alpha_lit, self.beta_lit)
        log_ml_v = betaln(self.alpha_vague + k, self.beta_vague + n - k) - betaln(self.alpha_vague, self.beta_vague)

        log_bf_conflict = log_ml_v - log_ml_lit
        bf_conflict = float(np.exp(np.clip(log_bf_conflict, -50, 50)))

        log_num = math.log(1.0 - self.w_vague) + log_ml_lit
        log_den = float(logsumexp([log_num, math.log(self.w_vague) + log_ml_v]))
        w_lit_post = math.exp(log_num - log_den)

        # 两分量条件后验的均值与方差
        a1, b1 = self.alpha_lit + k, self.beta_lit + n - k
        a2, b2 = self.alpha_vague + k, self.beta_vague + n - k
        mu1, var1 = a1 / (a1 + b1), (a1 * b1) / (((a1 + b1) ** 2) * (a1 + b1 + 1.0))
        mu2, var2 = a2 / (a2 + b2), (a2 * b2) / (((a2 + b2) ** 2) * (a2 + b2 + 1.0))

        # 精确混合均值与全方差（含分量间冲突膨胀项）
        mu_mix = w_lit_post * mu1 + (1.0 - w_lit_post) * mu2
        var_mix = (
            w_lit_post * (var1 + (mu1 - mu_mix) ** 2)
            + (1.0 - w_lit_post) * (var2 + (mu2 - mu_mix) ** 2)
        )

        # 矩匹配投影至等效 Beta -> 主观逻辑观点元组（仅用于视图展示与路由排序）
        kappa = max(self.W, (mu_mix * (1.0 - mu_mix) / max(var_mix, 1e-12)) - 1.0)
        a_hat = max(self.W * self.base_rate, mu_mix * kappa)
        b_hat = max(self.W * (1.0 - self.base_rate), (1.0 - mu_mix) * kappa)
        r_hat = max(0.0, a_hat - self.W * self.base_rate)
        s_hat = max(0.0, b_hat - self.W * (1.0 - self.base_rate))
        opinion = SubjectiveOpinion.from_evidence(r_hat, s_hat, W=self.W, a=self.base_rate)

        return {
            "w_lit_post": w_lit_post,
            "bf_conflict": bf_conflict,
            "posterior_mean": mu_mix,
            "posterior_sd": math.sqrt(var_mix),
            "opinion_b": opinion.belief,
            "opinion_d": opinion.disbelief,
            "opinion_u": opinion.uncertainty,
            "conflict_score": opinion.conflict,
        }


# ============================================================
# 3. 多因素占比 Dirichlet-Multinomial rMAP（如充电桩因素提及占比）
# ============================================================
def dirichlet_rmap_update(
    alpha_lit: np.ndarray,
    emp_counts: np.ndarray,
    w_vague: float = 0.30,
) -> Dict[str, object]:
    alpha_v = np.ones_like(alpha_lit, dtype=float)

    def log_mbeta(a: np.ndarray) -> float:
        return float(np.sum(gammaln(a)) - gammaln(np.sum(a)))

    log_ml_lit = log_mbeta(alpha_lit + emp_counts) - log_mbeta(alpha_lit)
    log_ml_v = log_mbeta(alpha_v + emp_counts) - log_mbeta(alpha_v)
    bf_conflict = float(np.exp(np.clip(log_ml_v - log_ml_lit, -50, 50)))

    log_num = math.log(1.0 - w_vague) + log_ml_lit
    log_den = float(logsumexp([log_num, math.log(w_vague) + log_ml_v]))
    w_lit_post = math.exp(log_num - log_den)

    mean_lit = (alpha_lit + emp_counts) / np.sum(alpha_lit + emp_counts)
    mean_v = (alpha_v + emp_counts) / np.sum(alpha_v + emp_counts)
    mean_mix = w_lit_post * mean_lit + (1.0 - w_lit_post) * mean_v

    return {
        "w_lit_post": w_lit_post,
        "bf_conflict": bf_conflict,
        "posterior_proportions": mean_mix,
    }


# ============================================================
# 4. 轨道 B：离散选择实验 (DCE) 的 Laplace-Fisher EIG 计算器
# ============================================================
def dce_choice_set_eig_bits(
    X_design: np.ndarray,
    beta_samples: np.ndarray,
    cov_post: np.ndarray,
) -> float:
    """
    计算单组候选 DCE 问卷选项矩阵 X_design (J x K) 对参数 beta 的预期信息增益 (bits)。
    beta_samples: (S, K) 来自当前参数后验分布的采样粒子
    cov_post: (K, K) 当前参数后验协方差矩阵
    """
    K = X_design.shape[1]
    eye_K = np.eye(K)
    eig_vals = []
    for beta in beta_samples:
        logits = X_design @ beta
        logits -= np.max(logits)
        probs = np.exp(logits)
        probs /= np.sum(probs)
        # MNL Fisher 信息矩阵: X^T (diag(P) - P P^T) X
        W_mat = np.diag(probs) - np.outer(probs, probs)
        fisher = X_design.T @ W_mat @ X_design
        sign, logdet = np.linalg.slogdet(eye_K + cov_post @ fisher)
        if sign > 0:
            eig_vals.append(0.5 * logdet / math.log(2.0))
    return float(np.mean(eig_vals)) if eig_vals else 0.0


def compute_relative_importance_hdi(
    beta_samples: np.ndarray,
    attr_ranges: np.ndarray,
    credible_mass: float = 0.95,
) -> List[Dict[str, float]]:
    """由 MNL/Mixed Logit 参数后验样本确定性换算各因素占比 (RI) 及 95% HDI"""
    part_worths = np.abs(beta_samples) * attr_ranges[None, :]
    ri_samples = part_worths / np.sum(part_worths, axis=1, keepdims=True)
    results = []
    for k in range(ri_samples.shape[1]):
        vals = np.sort(ri_samples[:, k])
        n = len(vals)
        win = int(math.floor(credible_mass * n))
        widths = vals[win:] - vals[: n - win]
        idx = int(np.argmin(widths))
        lo, hi = float(vals[idx]), float(vals[idx + win])
        results.append({
            "mean_ri": float(np.mean(vals)),
            "hdi_low": lo,
            "hdi_high": hi,
            "hdi_width": hi - lo,
        })
    return results


# ============================================================
# 5. M5 升级版五态认知判决机（双轨兼顾结构辨识与占比估计）
# ============================================================
VerdictCode = Literal[
    "1_CONVERGED_SUPPORT",
    "-1_CONVERGED_FALSIFIED",
    "0_INCONCLUSIVE_CONTINUE",
    "2_PARADIGM_ANOMALY",
    "3_BUDGET_EXHAUSTED_PARTIAL",
]


def decide_five_state_verdict(
    paradigm: Literal["STRUCTURAL_CAUSAL", "PROPORTION_ESTIMATION"],
    posterior_probs: Dict[str, float],
    bf_best_vs_second: float,
    bf_best_vs_null: float,
    ppc_pvals_mechanistic: Dict[str, float],
    has_structured_residual: bool,
    bf_conflict_rmap: float,
    budget_remaining: float,
    min_next_cost: float,
    audit_passed: bool,
    max_ri_hdi_width: Optional[float] = None,
    effect_hdi: Optional[Tuple[float, float]] = None,
    rope: Tuple[float, float] = (-0.05, 0.05),
    alpha_anom: float = 0.01,
    tau_acc: float = 10.0,
    tau_rej: float = 10.0,
    eps: float = 0.05,
    target_ri_width: float = 0.06,
) -> VerdictCode:
    # 优先级 1：范式异常（严防 H0 吞噬结构性失配）
    all_mech_fail_ppc = all(p < alpha_anom for p in ppc_pvals_mechanistic.values())
    if (all_mech_fail_ppc and has_structured_residual) or (all_mech_fail_ppc and bf_conflict_rmap > 30.0):
        return "2_PARADIGM_ANOMALY"

    # 优先级 2：严苛证伪收敛
    in_rope = effect_hdi is not None and (effect_hdi[0] >= rope[0] and effect_hdi[1] <= rope[1])
    null_wins = posterior_probs.get("H0", 0.0) > (1.0 - eps) and bf_best_vs_null < (1.0 / tau_rej)
    if in_rope or null_wins:
        return "-1_CONVERGED_FALSIFIED"

    # 优先级 3：确证收敛（必须通过独立盲审 audit_passed）
    if audit_passed:
        best_non_null = max((k for k in posterior_probs if k != "H0"), key=lambda k: posterior_probs[k])
        ppc_ok = ppc_pvals_mechanistic.get(best_non_null, 0.0) >= alpha_anom
        if paradigm == "STRUCTURAL_CAUSAL":
            out_of_rope = effect_hdi is None or (effect_hdi[1] < rope[0] or effect_hdi[0] > rope[1])
            if posterior_probs[best_non_null] > (1.0 - eps) and bf_best_vs_second > tau_acc and ppc_ok and out_of_rope:
                return "1_CONVERGED_SUPPORT"
        elif paradigm == "PROPORTION_ESTIMATION":
            width_ok = max_ri_hdi_width is not None and max_ri_hdi_width <= target_ri_width
            if bf_best_vs_null > tau_acc and ppc_ok and width_ok:
                return "1_CONVERGED_SUPPORT"

    # 优先级 4：预算耗尽部分交付（防止死循环）
    if budget_remaining < min_next_cost:
        return "3_BUDGET_EXHAUSTED_PARTIAL"

    # 优先级 5：证据不足，继续下一轮 EIG 选优
    return "0_INCONCLUSIVE_CONTINUE"
```

---

## 六、关键工程实现清单与避坑要点

1. **文献冷启动先验严禁“反客为主”**：M0-2 的 $\text{ESS}_{\max,\text{total}}$ 必须保持在 $3.0$–$5.0$ 量级；当进入 M4 实证后，若 rMAP 给出 $\text{BF}_{\text{conflict}} > 20$，系统应自动在 T3 将该文献条目追加 `CONFLICTS_WITH_LOCAL_DOMAIN` 标签，而非删除原文，保留完整学术溯源。
2. **参考文献与外部链接核验纪律**：所有 M0 检索进入 T3 的论文与报告，必须由确定性链接/DOI 校验器验证元数据真实性（CrossRef / Semantic Scholar API 校验标题、年份、作者、arXiv 合法编号范围），彻底拦截 LLM 编造的伪 arXiv ID 或二手博客转引。
3. **双时态与 ACE 原子操作日志**：对 T1 的任何写入均以事件溯源（Event Sourcing）落盘，支持回放任意时间点 $t_k$ 的知识图快照，避免“上下文坍塌”。
4. **HAG 交互减负原则**：M0 交付给人类的校准包必须聚焦“**高杠杆决策**”（研究口径、核心因子增删、实证通道授权），限制在 1 屏可审阅的 5 张卡片内，避免甩给人类一份 2 万字冗长综述导致人工把关失效。
