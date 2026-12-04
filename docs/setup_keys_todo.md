# 科研知识库 · API Key 申请与环境配置 TODO 清单

> 按优先级从高到低排列。你只需要先完成 **「第一梯队（必选 / 强烈推荐）」** 就可以直接开始完整联调测试；后面的按你实际需要逐步补齐即可。
> 所有申请到的 Key 最终统一填进项目根目录的 `.env` 文件（从 `.env.example` 复制一份即可，`.env` 已被 `.gitignore` 忽略，不会误提交到 Git）。

---

## 第一梯队：必选 & 强烈推荐（全部免费或已有，约 5–10 分钟搞定）

- [ ] **1. DeepSeek API Key（主大模型 + 可选联网搜索）**
  - **用途**：驱动知识库的规划、精读摘录、因果建模、提问辩论与形式化编译（你刚才测试的 Key 正常可用，测试完记得换一把正式用的新 Key）。
  - **费用**：按量极低价。
  - **申请地址**：https://platform.deepseek.com/api_keys
  - **填入 `.env`**：
    - `RSI_PLLM_API_KEY`（主决策模型）
    - `RSI_QLLM_API_KEY`（隔离摘录模型，同账号可留空自动复用）
    - `RSI_SEARCH_LLM_API_KEY`（如启用 DeepSeek 联网搜索，可留空自动复用）

- [ ] **2. OpenAlex API Key（强烈推荐，全学科 2.5 亿+ 文献 + 引文滚雪球）**
  - **用途**：跨学科核心文献检索、参考文献向后追踪与被引向前追踪。
  - **为什么要领**：实测发现 OpenAlex 目前对无 Key 匿名请求按 IP 共享 \$0.10/天，极易触发 429 限流；**领一个免费 Key 立刻独享 \$1/天额度**（普通科研完全用不完）。
  - **费用**：**完全免费**。
  - **申请地址**：https://openalex.org/settings/api
  - **填入 `.env`**：`RSI_OPENALEX_API_KEY`（顺手填上 `RSI_OPENALEX_EMAIL` 作为联系邮箱）

- [ ] **3. Semantic Scholar API Key（强烈推荐，补全摘要与开放获取 PDF）**
  - **用途**：跨学科高质量论文摘要、被引数与 OA PDF 链接。
  - **为什么要领**：实测无 Key 时公共共享池几乎必中 HTTP 429 返回 0 条，申请免费 Key 后有独立速率配额。
  - **费用**：**完全免费**（填简单表格，通常很快发放）。
  - **申请地址**：https://www.semanticscholar.org/product/api#api-key-form
  - **填入 `.env`**：`RSI_SEMANTIC_SCHOLAR_API_KEY`

- [ ] **4. Unpaywall 联系邮箱（零门槛，大幅提升期刊合法全文命中率）**
  - **用途**：当论文只有 DOI 时，自动去全球大学机构库/开放仓库查找合法免费 PDF。
  - **费用**：**完全免费，无需注册 Key**，只需填一个你的真实常用邮箱即可。
  - **填入 `.env`**：`RSI_UNPAYWALL_EMAIL`（如果填了 `RSI_OPENALEX_EMAIL`，留空也会自动复用）

- [ ] **5. 本地向量服务 Ollama + `bge-m3`（无需申请任何 Key，永久免费）**
  - **用途**：提供高质量中英文跨词语义向量检索、主题树聚类和假设去重。
  - **状态**：我正在后台帮你安装 Ollama 到 `~/.local/bin/ollama` 并拉取 `bge-m3`（你的 RTX 3080 16GB 显存跑它绰绰有余）。
  - **备选云端免费方案**（如不想开本地服务）：去硅基流动（https://cloud.siliconflow.cn/ ）领一个免费 Key，直接用免费额度的 `BAAI/bge-m3`。

---

## 第二梯队：提升全文覆盖率 & 灰文献检索（均提供免费额度，按需申请）

- [ ] **6. CORE API Key（全球最大开放获取全文库）**
  - **用途**：覆盖全球上万个大学机构知识库的开放全文，特别适合作为 DOI 全文兜底源。
  - **费用**：**免费层**（注册账号即可生成 Key）。
  - **申请地址**：https://core.ac.uk/services/api
  - **填入 `.env`**：`RSI_CORE_API_KEY`

- [ ] **7. Tavily API Key（网页 / 行业报告 / 公开数据集补充检索）**
  - **用途**：补充学术库之外的行业白皮书、政策文件、技术博客、GitHub/Zenodo 公开数据集线索。
  - **费用**：**免费 1,000 次搜索/月**（无需绑卡）。
  - **申请地址**：https://app.tavily.com/
  - **填入 `.env`**：`RSI_TAVILY_API_KEY`

---

## 第三梯队：解决“商业付费期刊全文”的正规机构授权 API（有学校/机构订阅时申请）

- [ ] **8. Elsevier ScienceDirect TDM API Key（+ 可选机构 `InstToken`）**
  - **用途**：合法获取 *Cell*、*Joule*、*Energy Storage Materials*、*Journal of Energy Storage* 等 Elsevier（`10.1016/...`）期刊的完整结构化 XML 全文。
  - **前提**：你所在的学校/单位订阅了 ScienceDirect（在校园网/学校 VPN 下仅需 API Key 即可；若在校外网络使用，可向 Elsevier 开发者支持邮件申请绑定你所属机构的免费 `InstToken`）。
  - **费用**：**对订阅机构学者免费**。
  - **申请地址**：https://dev.elsevier.com/
  - **填入 `.env`**：`RSI_ELSEVIER_API_KEY` 和（可选）`RSI_ELSEVIER_INSTTOKEN`

- [ ] **9. Springer Nature API Key（OpenAccess / TDM）**
  - **用途**：合法获取 *Nature* 系列开放期刊、*Springer*、*BMC*（`10.1038/`、`10.1007/`、`10.1186/`）的干净 JATS XML 全文。
  - **费用**：**免费申请**。
  - **申请地址**：https://dev.springernature.com/
  - **填入 `.env`**：`RSI_SPRINGER_API_KEY`

---

## 无需任何 Key、已经开箱即用的源（不用管）

- **arXiv**：物理、数学、CS、交叉工程预印本，自带 HTML + PDF 全文。
- **Europe PMC**：生命科学 + 大量综合/化学/能源开放获取期刊（实测已能稳定拿到 4.5 万字干净 XML 全文）。
- **本地目录直通入库（`rsi kb ingest`）**：对极少数无法 API 获取的付费 PDF，直接下到本地目录一键无损入库。

---

## 申请完毕后的 `.env` 推荐配置模板

在项目根目录执行 `cp .env.example .env`，按你拿到的 Key 填好以下核心项即可一起联调测试：

```env
# 1. 大模型（DeepSeek）
RSI_PLLM_API_KEY=你的_deepseek_正式key
RSI_PLLM_BASE_URL=https://api.deepseek.com/v1
RSI_PLLM_MODEL=deepseek-chat

RSI_QLLM_BASE_URL=https://api.deepseek.com/v1
RSI_QLLM_MODEL=deepseek-chat

# 2. 本地免费向量服务（Ollama bge-m3）
RSI_EMBEDDING_BASE_URL=http://localhost:11434/v1
RSI_EMBEDDING_API_KEY=ollama
RSI_EMBEDDING_MODEL=bge-m3
RSI_EMBEDDING_DIM=1024

# 3. 学术索引与全文源（按你实际拿到的填写）
RSI_OPENALEX_EMAIL=你的常用邮箱
RSI_OPENALEX_API_KEY=
RSI_UNPAYWALL_EMAIL=你的常用邮箱
RSI_SEMANTIC_SCHOLAR_API_KEY=
RSI_CORE_API_KEY=
RSI_TAVILY_API_KEY=

# 4. 可选：机构授权商业期刊全文 TDM API
RSI_ELSEVIER_API_KEY=
RSI_ELSEVIER_INSTTOKEN=
RSI_SPRINGER_API_KEY=

# 5. 可选：启用 DeepSeek 联网搜索补充灰文献/数据集
RSI_SEARCH_LLM_ENABLED=true
RSI_SEARCH_LLM_PRESET=deepseek_tools
RSI_SEARCH_LLM_BASE_URL=https://api.deepseek.com
RSI_SEARCH_LLM_MODEL=deepseek-chat
```
