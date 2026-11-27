function createExperimentRecords({ api, escapeHtml: e, prose, table, disclosure, fact, fmt, pct, responseMeaning }) {
  const sourceOf = a => a.metrics?.data_source || a.data_source || a.dataset_id;
  const digestPattern = /^sha256:[a-f0-9]{64}$/;
  const sources = { real_uploaded_csv: "项目观测数据", public_observed_csv: "公开观测数据" };
  const groups = { project: "项目与报告", experiment: "实验文件", data: "数据", model: "候选模型", trace: "审查记录", run: "运行记录", knowledge: "知识库" };
  const checkNames = {
    response_mode:"预测概率定义", dataset_presence:"已取得所需数据", observed_choice_validation:"选择数据验证",
    survey_responses:"问卷作答", distinct_seeds:"种子互异", preregistered_program_execution:"执行预注册模型",
    numerical_program_and_files:"数值实验与复现文件", vault_sha256_integrity:"数据文件完整性", disjoint_holdout:"留出样本独立性",
  };
  const scoreLabels = {
    descriptive_mnl_holdout_accuracy:"多项 Logit 留出准确率", uniform_reference_log_score:"均匀基线对数分数",
    descriptive_mnl_log_score:"多项 Logit 留出对数分数", max_ri_hdi_width:"相对重要性区间最大宽度",
    top3_rank_stability_prob:"前三项排名稳定概率",
  };
  const text = value => e(prose(value));
  let panel = null;
  let panelId = null;
  let runDates = new Map();

  function number(v) {
    if (!Number.isFinite(v)) return "—";
    if (v && (Math.abs(v) < 0.0001 || Math.abs(v) >= 1e8)) return v.toExponential(5);
    return v.toLocaleString("zh-CN", { maximumSignificantDigits: 7 });
  }
  function signedFiles(a) {
    const m = a.metrics || {};
    const dir = m.experiment_directory;
    if (typeof dir !== "string" || !/^experiments\/proto_[\w-]+\/exec_[\w-]+$/.test(dir) ||
        dir.split("/")[1] !== a.protocol_id) return [];
    return Object.entries(m.artifact_files || {}).filter(([name, digest]) =>
      /^[\w-]+\.(?:py|json|md)$/.test(name) && digestPattern.test(digest));
  }
  function verified(a) {
    const source = sourceOf(a);
    const m = a.metrics || {};
    if (source === "preregistered_model_simulation") {
      const predictions = Object.values(m.per_hypothesis_predictions || {});
      const count = predictions[0]?.length;
      return Boolean(count) && predictions.every(row => Array.isArray(row) && row.length === count && row.every(Number.isFinite));
    }
    if (source === "computational_experiment") {
      const files = signedFiles(a).map(([name]) => name);
      const rows = Array.isArray(m.measurements) ? m.measurements : [];
      const basis = m.input_basis ?? (a.dataset_id || m.data_provenance ? "verified_observations" : "model_parameters");
      return ["results.json", "manifest.json", "inputs.json"].every(name => files.includes(name)) &&
        files.some(name => name.endsWith(".py")) && rows.some(row => row?.condition === m.baseline_condition) &&
        rows.every(row => Number.isFinite(row?.mean) && Number.isFinite(row.delta_from_baseline)) &&
        ((basis === "model_parameters" && !a.dataset_id && !m.data_provenance) || (basis === "verified_observations" &&
          a.dataset_sha256 && a.dataset_sha256 === m.data_provenance?.sha256));
    }
    const scores = Object.values(a.per_hypothesis_log_likelihoods || {});
    return Object.hasOwn(sources, source) && Boolean(a.dataset_sha256) && a.n_holdout > 0 &&
      m.model_scoring === "held_out_predictive_log_score" && scores.length > 0 && scores.every(Number.isFinite);
  }
  function href(pid, path) {
    return "/api/projects/" + encodeURIComponent(pid) + "/artifacts/" + path.split("/").map(encodeURIComponent).join("/");
  }
  function fileLink(pid, path, label) {
    return '<a download href="' + e(href(pid, path)) + '">' + e(label) + '</a>';
  }
  function fileList(p, a) {
    const m = a.metrics || {};
    const entries = signedFiles(a);
    if (!entries.length) return "";
    const dir = m.experiment_directory;
    return '<div class="execution-files"><h4>本次执行文件</h4><ul class="download-links">' + entries.map(([name]) => '<li>' +
        fileLink(p.project_id, dir + "/" + name, name) + '</li>').join("") + '</ul></div>';
  }
  function checks(a) {
    return disclosure("执行核验", table(["检查项", "状态", "依据"], (a.guard_checks || []).map(g =>
      [checkNames[g.check_name] || "执行条件", g.passed ? "通过" : "未通过",
        digestPattern.test(g.detail) ? "与已登记原件一致" : g.detail])));
  }
  function failed(a) {
    return '<p class="run-error" role="status">' + text(a.infeasible_reason || "实验方案不可执行") + '</p>';
  }
  function computational(a, p) {
    const m = a.metrics;
    const provenance = m.data_provenance;
    const program = { python_files: "Python 程序", numerical_equations: "数值方程" };
    const input = provenance ? (provenance.source_kind === "public_catalog" ? "公开观测数据" : "项目观测数据") : "模型参数";
    const success = a.status === "EXECUTED";
    const rows = Array.isArray(m.measurements) ? m.measurements : [];
    const verifiedResult = success && verified(a);
    const units = m.metric_units ? "（" + m.metric_units + "）" : "";
    const title = m.scientific_question ? '<p>' + text(m.scientific_question) + '</p>' : "";
    const stats = '<dl class="record-stats">' + fact("输入", input) + fact("基线条件", m.baseline_condition) +
      fact(success ? "随机种子数" : "计划种子数", m.seed_count) +
      (provenance ? fact("观测输入行数", provenance.rows_used) : "") + '</dl>';
    let results;
    if (!success) results = failed(a);
    else if (!verifiedResult) results = '<p class="journal-notice">计算记录缺少可核对的基线测量、输入或执行文件。</p>';
    else results = '<h4>' + text(m.metric_name || "测量指标") + e(units) + '</h4>' +
      table(["实验条件", "均值", "跨种子标准差", "相对基线的差值"], rows.map(row =>
        [row.condition, number(row.mean), m.seed_count > 1 ? number(row.sd) : "—", number(row.delta_from_baseline)])) +
      (m.interpretation ? '<p>' + text(m.interpretation) + '</p>' : "");
    const data = provenance ? disclosure("观测输入来源", '<p>' + e(provenance.source_title || "项目登记的观测数据") + '</p>' +
      table(["模型输入", "CSV 列", "单位"], Object.entries(provenance.columns || {}).map(([variable, col]) =>
        [variable, col, provenance.column_units?.[col] || "未记录"]), [1])) : "";
    return '<h4>计算实验 · ' + e(program[m.program_kind] || "计算程序") + '</h4>' + title + stats + results +
      data + fileList(p, a) + checks(a);
  }
  function render(a, p) {
    const m = a.metrics || {};
    const source = sourceOf(a);
    if (source === "computational_experiment") return computational(a, p);
    if (a.status === "PROTOCOL_INFEASIBLE") return failed(a) + fileList(p, a) + checks(a);
    if (!verified(a)) {
      return '<p class="journal-notice">历史执行记录缺少可核验的预测或观测评分，需要重新执行。</p>';
    }
    if (source === "preregistered_model_simulation") {
      const preds = Object.entries(m.per_hypothesis_predictions);
      const n = preds[0][1].length;
      const labels = m.row_labels?.length === n ? m.row_labels : Array.from({length:n}, (_,i) => "情境 " + (i + 1));
      return '<h4>预注册模型仿真</h4><p>' + e(m.seed_count) + ' 个随机种子</p>' +
        responseMeaning(m) + table(["候选模型", ...labels], preds.map(([id, values]) => [id, ...values.map(number)])) +
        (m.interpretation ? '<p>' + text(m.interpretation) + '</p>' : "") + disclosure("候选模型之间的差异",
          table(["模型 A", "模型 B", "JS 散度（bits）"], (m.pairwise_js_bits || []).map(d => [d.left, d.right, number(d.js_bits)])));
    }
    const scores = Object.entries(a.per_hypothesis_log_likelihoods || {});
    const metrics = Object.entries(scoreLabels).filter(([key])=>Number.isFinite(m[key]))
      .map(([key,name])=>[name, number(m[key])]);
    return '<h4>观测数据留出检验</h4><dl class="record-stats">' + fact("数据来源", sources[source]) +
      fact("训练样本", fmt(a.n_train)) + fact("留出样本", fmt(a.n_holdout)) + fact("实耗预算", fmt(a.cost_spent)) + '</dl>' +
      table(["候选模型", "留出对数预测分数"], scores.map(([id, value]) => [id, number(value)])) +
      table(["因素", "相对重要性", "95% HDI"], (a.ri_estimates || []).map(r => [r.factor_name, pct(r.mean_ri), pct(r.hdi_low) + " – " + pct(r.hdi_high)])) +
      disclosure("观测数据与指标", table(["指标", "观测值"], metrics)) + checks(a);
  }

  function projectPanel(p, runs) {
    runDates = new Map((runs || []).map(r=>[r.run_id,r.created_at]));
    if (panel && panelId === p.project_id) return panel;
    panelId = p.project_id;
    const el = document.createElement("details");
    panel = el;
    el.className = "record-section record-details project-files";
    el.innerHTML = '<summary>项目工作目录与文件</summary><div class="files-body"></div>';
    const body = el.querySelector(".files-body");
    let files = [];
    let loading = false;
    function nameFiles(entries) {
      const batches = new Map(), modelSets = new Map();
      const fileTypes = { "m0_session.json":"研究校准记录", "charter_v0.json":"已确认的研究章程", "rsi-project.json":"项目概要",
        "kb.sqlite3":"项目知识库", "manifest.json":"数据清单", "exploratory_evidence_report.md":"探索报告" };
      return entries.map((f,i)=>{
        const parts = f.path.split("/"), basename = parts.at(-1);
        let name = fileTypes[basename] || basename;
        if (f.kind === "experiment") {
          const folder = parts.slice(0,-1).join("/");
          if (!batches.has(folder)) batches.set(folder,batches.size+1);
          name = "实验 "+batches.get(folder)+" / "+basename;
        } else if (f.kind === "data" && basename !== "manifest.json") {
          name = f.original_filename || f.source_title || "观测数据 "+(i+1);
        } else if (f.kind === "run") {
          const at = runDates.get(basename.replace(/\.json$/i,""));
          name = at ? "运行记录 · "+new Date(at).toLocaleString("zh-CN",{month:"numeric",day:"numeric",hour:"2-digit",minute:"2-digit",second:"2-digit",hour12:false}) : "运行记录 "+(i+1);
        } else if (f.kind === "model") {
          const match = /^hset_([a-z0-9]+)_(.+)\.py$/i.exec(basename);
          if (match) {
            if (!modelSets.has(match[1])) modelSets.set(match[1],modelSets.size+1);
            name = "候选组 "+modelSets.get(match[1])+" / "+prose(match[2],"候选模型")+" 源码";
          } else name = "候选模型源码 "+(i+1);
        } else if (f.kind === "trace") name = (/^diff_/.test(basename)?"校准变更记录 ":"审查记录 ")+(i+1);
        else if (/^calibration_package_r\d+\.md$/.test(basename)) name = "研究校准报告 · 第 "+(Number(basename.match(/\d+/)[0])+1)+" 版";
        return {...f,name};
      });
    }
    function show(search) {
      const q = search.trim().toLowerCase();
      const rows = files.filter(f => [f.name, f.path, f.original_filename, f.source_title, groups[f.kind]].some(s => s?.toLowerCase().includes(q)));
      const list = body.querySelector("[data-files-list]");
      list.innerHTML = Object.entries(groups).map(([kind, title]) => {
        const group = rows.filter(f => f.kind === kind);
        return group.length ? '<h4>' + e(title) + '</h4><ul class="file-index">' + group.map(f => {
          const description = [f.source_title, f.license_id].filter(s=>s&&s!==f.name).join(" · ");
          const size = f.size_bytes < 1024 ? f.size_bytes + " B" : f.size_bytes < 1048576 ?
            fmt(f.size_bytes / 1024, 1) + " KB" : fmt(f.size_bytes / 1048576, 1) + " MB";
          return '<li>' + fileLink(p.project_id, f.path, f.name) + '<span>' + e(size) + '</span>' +
            (description ? '<small>' + e(description) + '</small>' : "") + '</li>';
        }).join("") + '</ul>' : "";
      }).join("") || '<p>' + (q ? "没有匹配的文件。" : "当前项目还没有可下载的文件。") + '</p>';
    }
    async function load() {
      if (loading) return;
      loading = true;
      const search = body.querySelector("input")?.value || "";
      body.innerHTML = '<p role="status">正在读取文件目录…</p>';
      try {
        const data = await api("/api/projects/" + encodeURIComponent(p.project_id) + "/artifacts");
        files = nameFiles(data.artifacts || []);
        body.innerHTML = (p.custom_workspace ? '<p>工作目录 <code>' + e(data.workspace_dir) + '</code></p>' :
          '<p>默认项目目录 <button type="button" class="link-control" data-path>查看路径</button></p>')+'<div class="files-tools">' +
          '<input aria-label="筛选项目文件" type="search" placeholder="筛选文件名或路径"><button type="button" class="btn btn-outline btn-sm">刷新文件</button>' +
          '</div><div data-files-list></div>';
        const input = body.querySelector("input");
        const pathButton = body.querySelector("[data-path]");
        if (pathButton) pathButton.onclick=()=>{pathButton.parentElement.textContent="工作目录 "+data.workspace_dir;};
        input.value = search;
        input.oninput = () => show(input.value);
        body.querySelector(".files-tools button").onclick = load;
        show(search);
      } catch (err) {
        body.innerHTML = '<p role="status">读取目录失败：' + e(err.message) +
          '</p><button type="button" class="btn btn-outline btn-sm">重新读取</button>';
        body.querySelector("button").onclick = load;
      } finally { loading = false; }
    }
    el.ontoggle = () => { if (el.open) load(); };
    return el;
  }
  return { render, verified, projectPanel };
}
