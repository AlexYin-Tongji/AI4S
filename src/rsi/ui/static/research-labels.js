/* Presentation-only names for research records. Identifiers remain unchanged in storage and form values. */
const ResearchLabels = (() => {
  const terms = {
    EXPERIMENTAL_CAUSAL: "实验因果研究", OBSERVATIONAL_ATTRIBUTION: "观测归因研究",
    QUASI_EXPERIMENTAL: "准实验研究", HYBRID_EMPIRICAL: "混合实证研究",
    CODE_SIM_SANDBOX: "计算实验", OFFLINE_DATA_QUERY: "观测数据分析", SURVEY_DCE_DISPATCH: "问卷与离散选择实验",
    NULL_BASELINE: "基线假设", COMPETING_MECHANISM: "竞争机理",
    CONTROLLABLE: "可控干预因素", observable: "可观测因素", controllable: "可控干预因素",
    latent_moderator: "潜在调节因素", outcome: "结果变量",
    design: "可控设计 (Design)", mechanism: "中间机制 (Mechanism)",
    regime: "边界条件 (Regime)", metric: "目标指标 (Metric)",
    CAUSAL_EFFECT: "因果机制", TRADE_OFF: "帕累托权衡", MODERATES: "边界调节",
    FULL_TEXT: "全文精读", ABSTRACT_ONLY: "仅摘要",
    PEER_REVIEWED: "顶会/期刊", PREPRINT: "预印本", GREY_LITERATURE: "灰文献/报告",
    GREY_VERIFIED: "灰文献可达",
    CONFLICT: "冲突分歧", BLIND_SPOT: "无知盲区", ANOMALY: "范式异常",
    OPEN: "待攻克", INVESTIGATING: "验证中", RESOLVED: "已解决", PARKED: "暂挂",
    PREREGISTERED: "已预注册", SUPPORTED: "实证支持", REFUTED: "已证伪", INCONCLUSIVE: "待继续验证", SUPERSEDED: "已演进取代",
    LOCKED: "已锁定", DRAFT_PENDING_HUMAN: "待确认", DEPRECATED: "已停用",
    M0_LIT_SKELETON: "文献建模", HUMAN_HAG: "人工校准", ANCHOR: "系统核验",
    ADD_NODE: "新增变量", DEL_NODE: "移除变量", MERGE_NODES: "合并变量",
    ADD_EDGE: "新增关系", DEL_EDGE: "移除关系", UPDATE_EDGE: "更新关系",
    UPSERT_EDGE_SKELETON: "登记文献关系", UPSERT_CLUSTER: "登记参数组",
    ADD_CLUSTER: "新增参数组", UPDATE_CLUSTER: "更新参数组", VERIFY: "核验",
    VERIFIED: "已核验", FORMAT_VALID_UNCHECKED: "待核验", FAILED: "核验未通过",
    GLOBAL: "全部条件", global: "全部条件", is_a: "属于",
    "1_CONVERGED_SUPPORT": "证据支持", "-1_CONVERGED_FALSIFIED": "假设被证伪",
    "0_INCONCLUSIVE_CONTINUE": "证据不足，继续探索", "2_PARADIGM_ANOMALY": "需要复核研究边界",
    "3_BUDGET_EXHAUSTED_PARTIAL": "阶段性结果",
    IN_SILICO: "计算仿真 (IN_SILICO)", EMPIRICAL: "真实观测 (EMPIRICAL)", LITERATURE_ONLY: "文献先验",
    CONVERGED_IN_SILICO: "仿真已收敛", MECHANISM_CLUSTER: "核心机制子图",
    "m0.scoper.system": "研究范围界定", "m0.search_planner.system": "文献检索计划",
    "m0.bootstrapper.system": "知识库初始化", "m0.qllm_extract.instruction": "文献证据提取",
    "m0.stop_report.system": "研究报告生成", "m1.framer.system": "研究问题界定",
    "m2.generator.system": "候选机理生成", "m2.reviser.system": "候选机理修订",
    "m2.adversary.system": "候选机理审查", "m3.proposer.system": "实验方案设计",
    "m3.skill_library": "实验方法", "m5.auditor.system": "实验结果审计",
  };
  const idKinds = {
    outcome: "结果变量", f: "研究因素", node: "变量", var: "变量", edge: "变量关系", od: "操作定义",
    opdef: "操作定义", axiom: "研究约束", ax: "研究约束", ds: "数据集", src: "文献",
    obj: "研究目标", hset: "候选组", proto: "实验方案", proj: "研究项目", run: "研究记录",
    draft: "候选草案", aud: "审计记录", tel: "实验结果", des: "候选实验", exec: "实验执行",
  };
  const candidate = (h, index = 0) => {
    const short = /^H(\d+)(?:$|[_-])/i.exec(String(h.hid || ""));
    return short ? "H" + short[1] : h.role === "NULL_BASELINE" ? "H0" : "候选 " + (index + 1);
  };
  function create({nodes = [], sources = [], definitions = [], sets = [], datasets = []} = {}) {
    const names = new Map(Object.entries(terms));
    function add(id, name) {
      if (typeof id === "string" && typeof name === "string" && name.trim() && id !== name) names.set(id, name);
    }
    nodes.forEach((n, i) => add(n.node_id, n.name && n.name !== n.node_id ? n.name : "研究变量 " + (i + 1)));
    definitions.forEach((d, i) => add(d.def_id, d.metric_name && d.metric_name !== d.def_id ? d.metric_name : "指标 " + (i + 1)));
    sources.forEach((s, i) => add(s.source_id, s.title || "文献 " + (i + 1)));
    datasets.forEach((d, i) => add(d.dataset_id, d.original_filename || d.name || "数据集 " + (i + 1)));
    sets.forEach((s, i) => {
      add(s.hypothesis_set_id, "第 " + (i + 1) + " 组候选");
      (s.competing_hypotheses || []).forEach((h, j) => add(h.hid, candidate(h, j)));
    });
    function token(value, fallback) {
      if (names.has(value)) return names.get(value);
      const hyp = /^H(\d+)[_-]/i.exec(value);
      if (hyp) return "H" + hyp[1];
      const alias = /^Candidate_([A-Z])$/i.exec(value);
      if (alias) return "候选 " + alias[1].toUpperCase();
      if (/^m\d+\.[a-z][\w.]+$/i.test(value)) return fallback || "研究策略";
      const kind = /^([a-z]+)_/i.exec(value);
      if (kind && Object.hasOwn(idKinds, kind[1].toLowerCase())) return idKinds[kind[1].toLowerCase()];
      // Multiword descriptive names without a registered label retain their words.
      // Short notation such as P_coop, x_i and C_grid stays intact.
      if (/^[a-z]{2,}(?:_[a-z][a-z0-9]*)+$/i.test(value) && !/_[A-Za-z0-9]$/.test(value)) {
        return value.toLowerCase() === value ? value.replaceAll("_", " ") : fallback || value.replaceAll("_", " ");
      }
      return value;
    }
    function prose(value, fallback = "") {
      const raw = String(value ?? "").replace(/([\u3400-\u9fff）])[（(]([a-z][a-z0-9]*(?:_[a-z0-9]+)+)[)）]/gi,
        (whole, end, key) => names.has(key) || Object.hasOwn(idKinds, key.split("_")[0]) ? end : whole);
      if (names.has(raw)) return names.get(raw);
      // URLs, filenames and explicitly delimited mathematics have their own syntax.
      return raw.replace(/https?:\/\/[^\s<>"，。；]+|\$\$[\s\S]*?\$\$|\$[^$\n]+\$|[A-Za-z0-9_./-]+\.(?:py|csv|json|md|pdf)\b|-?\d+_[A-Z][A-Z_]+|[A-Za-z][A-Za-z0-9]*(?:_[A-Za-z0-9]+)+|\bm\d+(?:\.[a-z][\w]*)+\b/g,
        part => token(part, fallback));
    }
    return {add, prose, label: (value, fallback = "") => prose(value, fallback) || fallback};
  }
  return {create, candidate};
})();
if (typeof module !== "undefined" && module.exports) module.exports = ResearchLabels;
