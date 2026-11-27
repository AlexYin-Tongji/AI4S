/* Research journal. The server owns runs and artifacts; polling can resume after a reload. */
function reviewTimeoutLabel(run) {
  const error = run?.error || "";
  if (run?.stage === "M2" && run.status === "failed" && /adversary|审核|审查/i.test(error) &&
      (run.stop_code === "MODEL_TIMEOUT" || /超时|秒内未完成|timed out/i.test(error))) {
    return run.can_resume_draft ? "审核超时 · 可继续" : "审核超时";
  }
  return "";
}

function createResearchJournal({ api, escapeHtml: e, renderMarkdown, currentProject, setView, syncProjects }) {
  const host = document.getElementById("discovery-workspace");
  let labels = ResearchLabels.create();
  const prose = (value, fallback) => labels.prose(String(value ?? "—"), fallback);
  const scientificTerms = {
    f_grid_capacity_idx:"电网与充电设施容量指数", congestion_idx:"拥堵指数",
    demand_uncertainty_idx:"需求不确定性指数", queue_cost_norm:"归一化排队成本",
    utilization_heterogeneity_idx:"设施利用率异质性指数", subsidy_rate:"补贴率", penalty_rate:"惩罚率",
    revenue_share_charging:"充电运营商收益分配比例", cost_share_charging:"充电运营商成本分担比例",
    horizon_years:"研究期（年）", slope_pre:"拐点前斜率", slope_post:"拐点后斜率",
    CODE_SIM_SANDBOX:"计算实验", OFFLINE_DATA_QUERY:"观测数据验证", SURVEY_DCE_DISPATCH:"问卷调查",
    m2_adversary:"候选审核", m2_reviser:"候选修订", m2_generator:"提出候选",
    MAJOR_REVISION_REQUIRED:"需要修订", MINOR_NOTES:"有补充意见", PASS:"通过",
  };
  const stages = { M0: "文献检索与建库", HAG: "研究校准", M1: "候选问题", M2: "竞争假设", DATA: "查找公开数据", M3: "实验设计", M4: "实验结果", M5: "判决与解释" };
  const kinds = { m0: "检索与建库", feedback: "研究校准", inner_loop: "内环研究" };
  const statuses = { queued: "排队中", running: "进行中", completed: "已结束", failed: "运行失败", interrupted: "运行中断", needs_revision: "候选待修订", archived: "历史记录" };
  const routes = {
    REQUEST_NEW_OBSERVATIONS: "需要独立观测", REQUEST_HUMAN_REVIEW: "研究章程需要复核",
    DELIVER_BUDGET_EXHAUSTED: "本次实验预算已用尽", DELIVER_ITERATION_LIMIT: "已达本次轮数上限",
    DELIVER_DESIGN_EXHAUSTED: "暂未找到可执行的新设计", DELIVER_SIMULATION_COMPARISON: "模型仿真比较",
    CONTINUE_TO_M3: "继续设计实验", REENTER_M1_ANOMALY: "重新界定问题", FALLBACK_M3_INFEASIBLE: "修订实验方案",
    FALLBACK_M1_CHANNEL: "重选实验通道", DELIVER_CONVERGED_SUPPORT: "证据支持假设", DELIVER_FALSIFIED_OR_REFRAME: "假设被证伪",
  };
  const channels = { CODE_SIM_SANDBOX: "代码仿真", OFFLINE_DATA_QUERY: "已挂载数据", SURVEY_DCE_DISPATCH: "调查数据" };
  const verdicts = {
    "1_CONVERGED_SUPPORT": "支持假设", "-1_CONVERGED_FALSIFIED": "假设被证伪",
    "0_INCONCLUSIVE_CONTINUE": "证据不足", "2_PARADIGM_ANOMALY": "发现范式异常",
    "3_BUDGET_EXHAUSTED_PARTIAL": "部分结果 · 已达预算或轮次上限",
  };
  let revision = 0;
  let timer = null;
  let runs = [];
  let archive = null;
  let selected = null;
  let iteration = null;
  let projectId = null;
  let busy = false;
  let signature = "";
  let failures = 0;
  const ongoing = (r) => r && ["queued", "running"].includes(r.status);
  function statusName(run) {
    return reviewTimeoutLabel(run) || statuses[run?.status] || "已记录";
  }
  const fmt = (x, digits = 2) => typeof x === "number" && Number.isFinite(x) ? x.toLocaleString("zh-CN", { maximumFractionDigits: digits }) : "—";
  const pct = (x) => typeof x === "number" && Number.isFinite(x) ? fmt(x * 100, 1) + "%" : "—";
  const time = (t) => {
    const d = t && new Date(t);
    return d && Number.isFinite(+d) ? d.toLocaleString("zh-CN", { month: "2-digit", day: "2-digit", hour: "2-digit", minute: "2-digit", hour12: false }) : "";
  };
  const text = (v) => e(prose(v));
  const experiment = createExperimentRecords({ api, escapeHtml: e, prose, table, disclosure, fact, fmt, pct, responseMeaning });
  const duration = (from) => {
    const secs = Math.max(0, Math.floor((Date.now() - Date.parse(from)) / 1000));
    return Number.isFinite(secs) ? (secs < 60 ? secs + " 秒" : Math.floor(secs / 60) + " 分 " + secs % 60 + " 秒") : "";
  };
  const isCurrent = (rev) => rev === revision && currentProject()?.project_id === projectId;
  function pause() { revision++; clearTimeout(timer); }
  function stateNote(message, retry = false) {
    host.innerHTML = '<div class="journal-notice" role="status"></div>';
    host.firstElementChild.textContent = message;
    if (retry) {
      const btn = document.createElement("button");
      btn.className = "btn btn-outline btn-sm";
      btn.textContent = "重新加载";
      btn.onclick = () => open(projectId);
      host.firstElementChild.append(" ", btn);
    }
  }
  async function legacy(pid) {
    const base = "/api/projects/" + encodeURIComponent(pid);
    const [objectives, hypotheses, evidence, calibration] = await Promise.all([
      api(base + "/m1/objectives"), api(base + "/m2"), api(base + "/inner-loop"), api(base + "/m0").catch(()=>null),
    ]);
    const records = [];
    const add = (stage, artifact, i) => { if (artifact) records.push({ stage, artifact, iteration: i, state: "completed" }); };
    let index = 0;
    (evidence.protocols || []).forEach(p => {
      const h = (hypotheses.hypothesis_sets || []).find(x => x.hypothesis_set_id === p.hypothesis_set_id);
      const objective = (objectives.objectives || []).find(x => x.objective_id === p.parent_objective_id);
      const executions = (evidence.telemetry || []).filter(x => x.protocol_id === p.protocol_id);
      for (const t of executions.length ? executions : [null]) {
        index++;
        add("M1", objective, index);
        add("M2", h && { hypothesis_set: h }, index);
        add("M3", p, index);
        add("M4", t, index);
        add("M5", t && (evidence.audits || []).find(x => x.telemetry_id === t.telemetry_id), index);
      }
    });
    for (const set of hypotheses.hypothesis_sets || []) {
      if (records.some(r => r.artifact.hypothesis_set?.hypothesis_set_id === set.hypothesis_set_id)) continue;
      index++;
      add("M1", (objectives.objectives || []).find(o => o.objective_id === set.parent_objective_id), index);
      add("M2", { hypothesis_set: set }, index);
    }
    const rest = (objectives.objectives || []).filter(o => !records.some(r => r.artifact.objective_id === o.objective_id));
    for (const obj of rest) {
      index++;
      add("M1", obj, index);
    }
    return records.length ? {
      run_id: "archive", status: "archived", kind: "inner_loop", events: records,
      sets: hypotheses.hypothesis_sets || [], probes: hypotheses.probe_experiments || [],
      objectives: objectives.objectives || [], calibration: calibration?.calibration_package,
    } : null;
  }
  async function open(pid, desired = null) {
    pause();
    const rev = revision;
    if (pid !== projectId || desired) {
      selected = null;
      iteration = null;
      runs = [];
      archive = null;
    }
    projectId = pid;
    failures = 0;
    signature = "";
    stateNote("正在读取研究记录…");
    try {
      const includeArchive = currentProject()?.charter_locked;
      const [data, history] = await Promise.all([
        api("/api/runs?project_id=" + encodeURIComponent(pid)),
        includeArchive ? legacy(pid) : Promise.resolve(null),
      ]);
      if (!isCurrent(rev)) return;
      archive = history;
      runs = (data.runs || []).concat(archive ? [archive] : []);
      selected = runs.find(r => r.run_id === (desired || selected?.run_id)) || runs[0] || null;
      if (selected && selected.run_id !== "archive") await refresh(rev);
      else draw();
    } catch (err) {
      if (isCurrent(rev)) stateNote("读取运行记录失败：" + err.message, true);
    }
  }
  async function refresh(rev) {
    if (!isCurrent(rev) || !selected) return;
    try {
      const id = selected.run_id;
      const { run } = await api("/api/runs/" + encodeURIComponent(id));
      if (!isCurrent(rev) || id !== selected?.run_id) return;
      const wasActive = ongoing(selected);
      selected = run;
      runs = runs.map(r => r.run_id === id ? run : r);
      failures = 0;
      if (wasActive && !ongoing(run)) {
        await syncProjects();
        if (!isCurrent(rev)) return;
      }
      const next = JSON.stringify([run.run_id, run.updated_at, run.status, run.stage, run.events?.length,
        run.draft_events?.length, run.error, currentProject()?.status]);
      if (next !== signature || host.querySelector("[data-reconnect]")) { signature = next; draw(); }
      const clock = host.querySelector("[data-elapsed]");
      if (clock) clock.textContent = duration(run.created_at);
      if (ongoing(run)) timer = setTimeout(() => refresh(rev), 1600);
    } catch (err) {
      if (!isCurrent(rev)) return;
      failures++;
      if (!host.querySelector("[data-reconnect]")) {
        const msg = document.createElement("div");
        msg.dataset.reconnect = "";
        msg.className = "journal-notice";
        msg.setAttribute("role", "status");
        msg.textContent = "暂时无法读取最新进度，将自动重新连接。" + err.message;
        host.prepend(msg);
      }
      timer = setTimeout(() => refresh(rev), Math.min(failures * 1800, 8000));
    }
  }
  function table(headings, rows, literalColumns=[]) {
    if (!rows.length) return "";
    return '<div class="table-wrap"><table class="clean-table"><thead><tr>' + headings.map(x=>'<th>'+text(x)+'</th>').join("") +
      '</tr></thead><tbody>' + rows.map(row=>'<tr>'+row.map((x,i)=>'<td>'+(literalColumns.includes(i)?e(x):text(x))+'</td>').join("")+'</tr>').join("") + '</tbody></table></div>';
  }
  function disclosure(title, contents) {
    return contents ? '<details class="record-details"><summary>'+e(title)+'</summary>'+contents+'</details>' : "";
  }
  function section(id, contents) {
    return '<article class="record-section" id="record-'+id+'"><div class="record-heading"><code>'+id+'</code><h3>'+stages[id]+'</h3></div>'+contents+'</article>';
  }
  function fact(label, val) { return '<div><dt>'+e(label)+'</dt><dd>'+text(val)+'</dd></div>'; }
  function reviewPassed(set) {
    const report = set?.critique_summary || {};
    const ids = set?.competing_hypotheses?.map(h => h.hid) || [];
    const aliases = Object.values(report.alias_map || {});
    return ["PASS", "MINOR_NOTES"].includes(report.verdict) && report.summary !== "Adversary disabled" &&
      ids.length > 0 && ids.length === aliases.length && ids.every(id => aliases.includes(id));
  }
  function renderHypotheses(hypotheses) {
    return hypotheses.map((h,i) => {
      const candidate = ResearchLabels.candidate(h,i);
      const summary = h.summary || "";
      const name = summary.split(/[：:。]/)[0];
      const shortName = name.length <= 36 ? name : name.slice(0, 34) + "…";
      const conditions = table(["指标", "证伪判据"], (h.falsifiable_predictions || []).map(p => [p.metric, p.severe_falsification_rule]));
      return '<details class="hypothesis-row record-details"><summary class="hypothesis-meta"><b>'+
        text(candidate)+(shortName?' · '+text(shortName):'')+'</b><span>先验 '+pct(h.prior_weight)+
        '</span></summary><p>'+text(summary)+'</p>'+conditions+'</details>';
    }).join("");
  }
  function responseMeaning(probe) {
    if (probe?.response_mode !== "conditional_binary") return "";
    const [no,yes] = probe.binary_outcome_labels || ["未发生","发生"];
    return '<p>各列显示对应情境下“'+text(yes)+'”的发生概率；另一结果是“'+text(no)+'”。各情境分别估计。</p>';
  }
  function renderProbe(probe) {
    const inputs = probe.probe;
    if (!inputs || !probe.predictions) return "";
    const rows = Object.entries(probe.predictions).map(([id, values]) => [id, ...values.map(v => fmt(v, 6))]);
    const conditions = inputs.rows.map((row, i) => [inputs.row_labels[i], ...row]);
    return '<section class="probe-result"><h4>候选自检 · '+text(probe.title)+'</h4>'+
      responseMeaning(inputs)+table(["候选模型", ...inputs.row_labels], rows)+'<p>'+text(probe.explanation)+'</p>'+
      disclosure("查看对照条件", table(["情境", ...inputs.columns], conditions))+'</section>';
  }
  function renderSet(set) {
    const report = set.critique_summary || {};
    const status = reviewPassed(set) ? "已通过反方审查" :
      report.verdict === "MAJOR_REVISION_REQUIRED" ? "反方审查要求重大修订" : "缺少完整审查记录";
    const probes = (archive?.probes || []).filter(p => p.hypothesis_set_id === set.hypothesis_set_id);
    const contract = set.dedup_summary?.probe;
    const binary = contract?.response_mode === "conditional_binary";
    return '<p><strong>'+e(status)+'</strong></p>'+renderHypotheses(set.competing_hypotheses || [])+
      disclosure("反方审查意见", '<p>'+text(report.summary)+'</p>'+table(["候选","问题","修订意见"],
        (report.findings || []).map(f => [f.candidate_alias,f.message,f.suggestion])))+
      (binary ? disclosure("预注册的逐情境发生概率",responseMeaning(contract)+table(
        ["候选模型", ...contract.row_labels], (set.competing_hypotheses||[]).map(h=>[h.hid, ...(h.probe_predictive_dist||[]).map(v=>fmt(v,6))]))) : "")+
      probes.map(renderProbe).join("");
  }
  function projectEvidence(run, artifacts) {
    if (!archive || run?.kind !== "inner_loop" || run.run_id === "archive" || artifacts.M2) return "";
    const objectiveId = artifacts.M1?.objective_id;
    const related = archive.sets.filter(s => s.parent_objective_id === objectiveId);
    const sets = objectiveId ? related : archive.sets;
    if (!sets.length) return "";
    const set = sets.at(-1);
    return '<article class="record-section"><div class="record-heading"><code>M2</code><h3>项目已有候选与自检</h3></div>'+
      renderSet(set)+'</article>';
  }
  function draftFor(run, objectiveId) {
    const prior = run.recovered_draft?.objective_id === objectiveId ? run.recovered_draft : null;
    if (prior?.hypothesis_set) return {hypothesis_set: prior.hypothesis_set, recovered: prior};
    const events = [...(prior?.events || []), ...(run.draft_events || [])].filter(ev => ev.payload?.objective_id === objectiveId);
    const proposal = events.filter(ev => ev.event_type === "CANDIDATE_DRAFT").at(-1);
    if (!proposal) return null;
    const review = events.filter(ev => ev.event_type === "REVISION_REQUIRED" &&
      ev.payload.attempt_id === proposal.payload.attempt_id && ev.payload.revision === proposal.payload.revision).at(-1);
    return { draft: proposal.payload.draft, review: review?.payload.critique, feedback: review?.payload.feedback, recovered: prior };
  }
  function sectionContent(id, a) {
    if (!a) return "";
    if (id === "M0" || id === "HAG") {
      const pkg = a.calibration_package;
      if (!pkg) return "";
      return '<dl class="record-stats">'+fact("变量", pkg.card3_t1?.nodes?.length)+fact("有效文献", pkg.card5_t3?.total_active_sources)+fact("待确认口径",pkg.card1_scope?.ambiguity_slots?.length)+'</dl>';
    }
    if (id === "M1") return '<h4>'+text(a.problem_statement || a.selected_subgraph_title)+'</h4><p>'+text(a.framing_rationale || "")+'</p>'+
      disclosure("候选问题及排序", table(["研究问题","优先分","无知度","冲突度"],(a.candidate_rankings||[]).map(c=>[c.title,fmt(c.tension?.priority_score,3),fmt(c.tension?.mean_u),fmt(c.tension?.mean_conflict)])))+
      (a.human_data_request ? '<p class="journal-notice">'+text(a.human_data_request.requested_data_description)+'</p>' : "");
    if (id === "M2") {
      const saved = a.recovered ? '<p class="journal-notice">来自上次已保存的候选 · '+text(time(a.recovered.as_of))+'</p>' : "";
      if (a.draft) return saved+'<p><strong>'+(a.review ? "待修订草案" : "候选草案 · 尚未预注册")+'</strong></p>'+
        renderHypotheses(a.draft.competing_hypotheses || [])+(a.review ? '<p>'+text(a.review.summary)+'</p>' : "")+
        disclosure("逐条审查及修订意见", table(["候选","发现","修改建议"],(a.review?.findings||[]).map(f=>[f.candidate_alias,f.message,f.suggestion])))+
        (!a.review?.findings?.length && a.feedback && !a.review ? disclosure("执行反馈",'<p>'+text(a.feedback)+'</p>') : "");
      return saved+renderSet(a.hypothesis_set || a);
    }
    if (id === "DATA") {
      const labels={ACQUIRED:"已取得数据",NO_MATCH:"尚无适用数据",UNAVAILABLE:"数据检索暂不可用"};
      return '<h4>'+text(labels[a.status]||a.status)+'</h4><p>'+text(a.message)+'</p>'+
        '<dl class="record-stats">'+fact("检索目录",(a.catalogs||[]).join("、")||"—")+
        (a.provenance?.source_title?fact("采用的数据",a.provenance.source_title):"")+(a.provenance?.license_id?fact("许可",a.provenance.license_id):"")+'</dl>'+
        disclosure("检索与筛选记录",table(["记录"],(a.attempts||[]).map(v=>[v])));
    }
    if (id === "M3") {
      if (!a.selected_design) return '<p class="journal-notice">'+text(a.reason || "当前无可执行方案")+'</p>'+
        table(["候选实验","筛选原因"], (a.all_scored_candidates || []).map(s => [s.candidate.title, s.safety_reason]));
      const d = a.selected_design || {};
        const spec = d.execution_spec || {};
        const eventPredictions = spec.response_mode === "conditional_binary" ? disclosure("逐情境事件概率与设计评分",
          responseMeaning(spec)+table(["候选模型", ...(spec.row_labels || [])],
            Object.entries(a.selected_score?.per_hypothesis_probs || {}).map(([id,v])=>[id,...v.map(p=>fmt(p,6))]))+
          '<p>设计信息增益按各情境等权，并同时纳入二元事件的两种结果。</p>') : "";
      return '<h4>'+text(d.title)+'</h4><p>'+text(d.description || "")+'</p><dl class="record-stats">'+fact("执行渠道",channels[d.channel]||d.channel)+fact("计划样本量",fmt(d.sample_size))+fact("预期信息增益",fmt(a.selected_score?.eig_total_bits,3)+" bits")+fact("预算成本",fmt(d.cost))+'</dl>'+
          (d.rationale?'<p>'+text(d.rationale)+'</p>':"")+eventPredictions+disclosure("比较候选实验",table(["实验","信息增益（bits）","成本","筛选结果"],(a.all_scored_candidates||[]).map(s=>[s.candidate?.title,fmt(s.eig_total_bits,3),fmt(s.candidate?.cost),s.candidate?.design_id===d.design_id?"已选中":s.safe?"可执行":s.safety_reason])));
    }
    if (id === "M4") return experiment.render(a, currentProject());
    if (id === "M5") {
      if (a.unverified_history) return '<p class="journal-notice">这份历史解释所引用的执行记录缺少可核验的观测依据。</p>'+
        disclosure("查看历史解释原文", '<p>'+text(a.explanation_markdown)+'</p>');
      const audit = a.blind_audit || {};
      const claimStates={SUPPORTED:"支持",UNSUPPORTED:"证据不足",CONTRADICTED:"矛盾"};
      const scopeLabels={IN_SILICO:"计算仿真 (IN_SILICO)",EMPIRICAL:"真实观测 (EMPIRICAL)",LITERATURE_ONLY:"文献先验"};
      const title = routes[a.next_route] || verdicts[a.verdict] || a.verdict;
      const scopeText = a.evidence_scope ? scopeLabels[a.evidence_scope] || a.evidence_scope : "";
      return '<h4>'+text(title)+(scopeText?' · '+e(scopeText):'')+'</h4>'+
        (a.explanation_markdown?'<div class="audit-prose">'+renderMarkdown(prose(a.explanation_markdown))+'</div>':'<p>该轮未生成文字解释。</p>')+
        '<dl class="record-stats">'+(scopeText?fact("证据层级",scopeText):"")+fact("盲审支持",audit.total_claims==null?"—":audit.supported_count+" / "+audit.total_claims)+(a.bf_best_vs_null==null?"":fact("相对零假设 BF",fmt(a.bf_best_vs_null)))+fact("知识库更新",fmt(a.ace_ops_applied_count))+'</dl>'+
        disclosure("逐条核对解释与证据",table(["主张","盲审","依据"],(audit.verdicts||[]).map(v=>[v.claim_text,claimStates[v.status]||v.status,[v.cited_metric_key,v.reason].filter(Boolean).join(" · ")])))+
        disclosure("假设后验",table(["假设","后验概率"],Object.entries(a.posterior_probs||{}).map(([k,v])=>[k,pct(v)])));
    }
    return "";
  }
  function artifactsFor(run, chosen) {
    const events=(run?.events||[]).filter(ev=>ev.artifact && (ev.state==="completed" ||
      (ev.stage==="M4" && ev.state==="failed" && ev.artifact.status==="PROTOCOL_INFEASIBLE")));
    const exact=events.filter(ev=>Number(ev.iteration||0)===chosen);
    const by=Object.fromEntries(exact.map(ev=>[ev.stage,ev.artifact]));
    // Later designs may reuse a frozen objective/hypothesis set. Follow its recorded IDs.
    const parent=by.M3||by.M4||by.M5;
    if (!by.M2 && parent?.hypothesis_set_id) by.M2=events.find(ev=>ev.stage==="M2"&&ev.artifact.hypothesis_set?.hypothesis_set_id===parent.hypothesis_set_id)?.artifact;
    const objId=by.M2?.parent_objective_id||by.M3?.parent_objective_id;
    if (!by.M1 && objId) by.M1=events.find(ev=>ev.stage==="M1"&&ev.artifact.objective_id===objId)?.artifact;
    if (!by.M2 && by.M1?.objective_id) {
      const draft = draftFor(run, by.M1.objective_id);
      if (draft) by.M2 = draft;
    }
    if (run?.run_id === "archive" && by.M5 && by.M4?.status === "EXECUTED") {
      if (!experiment.verified(by.M4)) by.M5 = { ...by.M5, unverified_history: true };
    }
    if (run?.result?.calibration_package) by[run.kind==="m0"?"M0":"HAG"] = run.result;
    return by;
  }
  function selectedIterations(run) {
    if (!run || run.kind!=="inner_loop") return [0];
    const indices = (run.events||[]).map(ev=>Number(ev.iteration||0));
    if (run.iteration) indices.push(Number(run.iteration));
    const positive = indices.filter(i=>i>0);
    if (positive.length) return [...new Set(positive)].sort((a,b)=>a-b);
    return [0];
  }
  function useResearchNames(artifacts) {
    const calibration = archive?.calibration || artifacts.M0?.calibration_package || artifacts.HAG?.calibration_package;
    const nodes = calibration?.card3_t1?.nodes || [];
    const definitions = calibration?.card2_t0?.operational_definitions || [];
    labels = ResearchLabels.create({
      nodes, definitions,
      sources:calibration?.card5_t3?.top_sources, datasets:calibration?.card5_t3?.mounted_private_datasets,
      sets:archive?.sets,
    });
    const registered = new Set([
      ...nodes.filter(n=>n.name && n.name!==n.node_id).map(n=>n.node_id),
      ...definitions.filter(d=>d.metric_name && d.metric_name!==d.def_id).map(d=>d.def_id),
    ]);
    for (const [id,name] of Object.entries(scientificTerms)) {
      if (!registered.has(id)) labels.add(id,name);
    }
    const pack = artifacts.M2?.hypothesis_set || artifacts.M2?.draft;
    const hypotheses = pack?.competing_hypotheses || [];
    const names = new Map(hypotheses.map((h,i)=>[h.hid,ResearchLabels.candidate(h,i)]));
    for (const [id,name] of names) labels.add(id,name);
    const aliasMap = (artifacts.M2?.review || pack?.critique_summary)?.alias_map || {};
    for (const [alias,id] of Object.entries(aliasMap)) {
      if (names.has(id)) labels.add(alias,names.get(id));
    }
    const probe = pack?.probe || pack?.dedup_summary?.probe;
    const columns = probe?.columns || [];
    columns.forEach((id,i)=>{
      const name = probe.column_labels?.length===columns.length ? probe.column_labels[i] : null;
      if (name?.trim() && name!==id) labels.add(id,name.trim());
      else if (!registered.has(id) && !scientificTerms[id] && /^(?:f|var|node|outcome)_/.test(id)) {
        const words = id.replace(/^[^_]+_/,"").replaceAll("_"," ").trim();
        labels.add(id,/^[A-Za-z][A-Za-z\d ]*$/.test(words) && !/^[a-f0-9]{7,}$/i.test(words) ?
          words : "探针变量 "+(i+1));
      }
    });
  }
  function reviewProgress(run, round) {
    if (run?.kind !== "inner_loop" || run?.run_id === "archive") return "";
    const events = (run.events || []).filter(ev=>ev.stage==="M2" && Number(ev.iteration)===round);
    if (!events.length) return "";
    const objective = (run.events||[]).findLast(ev=>ev.stage==="M1" && ev.artifact && ev.iteration <= round)?.artifact?.objective_id;
    const start = events[0].at;
    const next = (run.events||[]).find(ev=>ev.iteration>round)?.at;
    const drafts = (run.draft_events || []).filter(ev=>ev.payload?.objective_id===objective &&
      (!start || ev.timestamp>=start) && (!next || ev.timestamp<next));
    const proposals = drafts.filter(ev=>ev.event_type==="CANDIDATE_DRAFT");
    const versions = proposals.length;
    const revisions = drafts.filter(ev=>ev.event_type==="REVISION_REQUIRED").length;
    const latest = events.findLast(ev=>ev.state==="progress" && ev.detail);
    const stillAtReview = run.stage==="M2" && Number(run.iteration)===round;
    if (!versions && !latest && !revisions) return "";
    const counts = [versions ? "已保存 "+versions+" 版候选" : "", revisions ? "收到 "+revisions+" 次修订要求" : ""].filter(Boolean);
    const action = stillAtReview && latest && run.status!=="completed" ? '<p>'+text(latest.detail)+'</p>' : "";
    const history = proposals.map((proposal,i)=>{
      const outcome = drafts.find(ev=>ev.event_type==="REVISION_REQUIRED" &&
        ev.payload.attempt_id===proposal.payload.attempt_id && ev.payload.revision===proposal.payload.revision);
      const report = outcome?.payload?.critique;
      const checks = report?.checks || [];
      const signed = drafts.some(ev=>ev.event_type==="PREREGISTERED" && ev.payload.attempt_id===proposal.payload.attempt_id);
      const status = outcome ? "需要修订" : signed ? "通过审核" : "尚未收到审核结论";
      const evidence = checks.length ? "已解决 "+checks.filter(check=>check.status==="RESOLVED").length+" 项，仍待解决 "+
        checks.filter(check=>check.status==="OPEN").length+" 项。" : "";
      return ["第 "+(i+1)+" 版", status, evidence+(report?.summary || "") || "—"];
    });
    return '<div class="review-progress"><div role="status">'+(counts.length?'<p>'+counts.join(" · ")+'</p>':"")+action+'</div>'+
      (revisions ? disclosure("各版审核结果",table(["候选版本","审核结果","核验说明"],history)) : "")+'</div>';
  }
  function continuation(run) {
    const recorded = (run?.events || []).filter(ev => ev.stage === "M1" && ev.artifact).at(-1)?.artifact;
    const lastSet = archive?.sets.at(-1);
    const linked = archive?.objectives.find(o => o.objective_id === lastSet?.parent_objective_id);
    const obj = run?.run_id === "archive" ? linked || recorded : recorded || linked;
    const set = (archive?.sets || []).filter(h => h.parent_objective_id === obj?.objective_id).at(-1);
    const lastDraft = run && obj && draftFor(run,obj.objective_id);
    const awaitingReview = Boolean(run?.can_resume_draft && lastDraft?.draft && !lastDraft.review);
    return { objective: obj, awaitingReview, revise: Boolean(run?.can_resume_draft || run?.status === "needs_revision" || (set && !reviewPassed(set))),
      reframe: !(run?.draft_events?.length || run?.recovered_draft?.source === "previous_run") &&
        obj?.convergence_track === "PROPORTION_ESTIMATION" && !obj.target_parameter_cluster_id };
  }
  function controls(project, active) {
    if(project.demo_mode) return '<div class="journal-notice">历史演示项目 · 只读归档</div>';
    if(active) return "";
    if(project.charter_locked) {
      const next = continuation(selected);
      const title = next.reframe ? "重新界定机理问题" : next.awaitingReview ? "待审核的竞争假设" : next.revise ? "修订竞争假设" : "继续研究";
      const message = next.reframe ? "旧目标使用占比估计轨道，但未指定占比参数。可以重新界定机理问题。" :
        next.awaitingReview ? "最近一版候选已保存，可从该版本继续核验。" : next.revise ? "继续使用已有草案和反方审查意见。" : "按当前项目进度选择下一项研究任务。";
      const primary = next.reframe ? "重新界定研究问题" : next.awaitingReview ? "继续审核候选" : next.revise ? "继续修订候选" : selected?.kind === "inner_loop" ? "继续探索" : "启动研究";
      return '<form id="journal-run-form" class="run-controls"><div class="run-action"><div><h3>'+title+'</h3><p>'+message+
        '</p></div><button class="btn btn-primary" value="'+(next.reframe ? "reframe" : "resume")+'">'+primary+' →</button></div>'+
        (next.reframe && next.revise ? '<button class="link-control" type="submit" value="resume">沿用原目标，按审查意见修订</button>' : "")+
          '<details><summary>运行参数</summary><div class="parameter-grid"><label>实证预算<input name="budget" type="number" value="60" min="0.01" step="any" required></label><label>最大轮次<input name="iterations" type="number" value="10" min="10" max="50" required></label><label>目标区间宽度<input name="width" type="number" value="0.12" min="0.001" max=".999" step="any" required></label></div></details><p class="form-error" role="alert" hidden></p></form>';
    }
    if(project.status==="STOPPED_WITH_REPORT") return '<div class="journal-notice">研究已在校准阶段结束。<button class="link-control" data-to="hag">阅读探索报告 →</button></div>';
    if(project.status==="AWAITING_HAG" || selected?.result?.calibration_package) return '<div class="run-controls run-action"><div><h3>确认研究口径</h3><p>请校准研究问题、约束和证据来源，以启动实验。</p></div><button class="btn btn-primary" data-to="hag">前往校准　→</button></div>';
    if(selected?.kind==="m0" && ["failed","interrupted"].includes(selected.status)) return '<div class="journal-notice"><button class="btn btn-outline btn-sm" data-to="system">检查模型与检索设置</button> <button class="btn btn-primary btn-sm" data-to="welcome">重新发起研究</button></div>';
    return "";
  }
  function draw() {
    const p=currentProject();
    if(!p) return;
    const r=selected;
    const active=runs.find(ongoing);
    const rounds=selectedIterations(r);
    const candidateRound = r?.run_id === "archive" ? r.events.filter(ev => ev.stage === "M2").at(-1)?.iteration : null;
    const chosen=iteration!=null && rounds.includes(iteration) ? iteration : candidateRound || rounds.at(-1);
    const arts=artifactsFor(r,chosen);
    useResearchNames(arts);
    const stageIds=r?.kind==="inner_loop"?["M1","M2",...(arts.DATA || r.stage==="DATA"?["DATA"]:[]),"M3","M4","M5"]:r?.kind==="feedback"?["HAG"]:["M0"];
    const runLabel=kinds[r?.kind] || "研究记录";
    const failed=["failed","interrupted"].includes(r?.status);
    host.innerHTML=controls(p,active)+
      (r?'<div class="journal-head"><div><span class="section-kicker">运行记录</span><h2>'+e(runLabel)+'</h2></div><div class="journal-picker">'+
        (runs.length>1?'<label>运行历史<select id="journal-run-select">'+runs.map((x,i)=>'<option value="'+e(x.run_id)+'" '+(x.run_id===r.run_id?"selected":"")+'>'+text(x.run_id==="archive"?"项目归档":kinds[x.kind])+' · '+text(time(x.created_at)||statuses[x.status]||String(i+1))+'</option>').join("")+'</select></label>':"")+
        (rounds.length>1?'<label>实验轮次<select id="journal-round">'+rounds.map(i=>'<option value="'+i+'" '+(i===chosen?'selected':'')+'>第 '+i+' 轮</option>').join("")+'</select></label>':"")+'</div></div>'+
        '<div class="run-status '+(failed?"is-failed":ongoing(r)?"is-running":"")+'"><span class="status-line"><b>'+text(statusName(r))+'</b>'+ (r.stage?" · "+text(stages[r.stage]||r.stage):"")+'</span><span>'+text(time(r.created_at))+' '+(ongoing(r)?' · 已用 <span data-elapsed>'+duration(r.created_at)+'</span>':'')+'</span></div>'+
        (r.error?'<p class="run-error" role="alert">'+text(r.error)+'</p>':"")+
        (r.artifact_error?'<p class="run-error" role="alert">'+text(r.artifact_error)+'</p>':"")+
        (r.stop_reason || r.result?.stop_reason ? '<p class="journal-notice">'+text(r.stop_reason || r.result.stop_reason)+'</p>' : "")+
        reviewProgress(r,chosen)+
        (ongoing(r) && r.stage!=="M2" && r.events?.at(-1)?.detail ? '<p role="status">'+text(r.events.at(-1).detail)+'</p>' : "")+
        (r.result?.final_verdict?'<div class="result-summary"><strong>'+text(routes[r.result.final_route]||verdicts[r.result.final_verdict]||r.result.final_verdict)+'</strong><span>'+fmt(r.result.total_iterations)+' 轮实验 · 剩余预算 '+fmt(r.result.budget_remaining)+'</span></div>':"")+
        '<div class="record-nav">'+stageIds.map(id=>'<button type="button" class="'+(arts[id]?'available':ongoing(r)&&r.stage===id?'in-progress':'')+'" '+(!arts[id]?'disabled':'data-jump="'+id+'"')+'><code>'+id+'</code>'+e(stages[id])+'</button>').join("")+'</div>'+
        projectEvidence(r,arts)+
        stageIds.filter(id=>arts[id]).map(id=>section(id,sectionContent(id,arts[id]))).join("")+
        (stageIds.some(id=>arts[id])?"":'<div class="journal-empty">'+(ongoing(r)?"阶段完成后，产物会自动出现在这里。":failed?"本次运行尚未产生可展示的阶段产物。":"此运行没有已归档的阶段产物。")+'</div>')+
        disclosure("运行日志",table(["时间","阶段","事件"],(r.events||[]).map(ev=>[time(ev.at),stages[ev.stage]||ev.stage,ev.detail||ev.message||({ started:"开始",completed:"已完成",failed:"失败" }[ev.state]||ev.state)]))) :
        '<div class="journal-empty"><h3>暂无运行记录</h3><p>完成研究校准并启动实验后，这里将依次显示候选问题、实验与结果。</p></div>');
    host.append(experiment.projectPanel(p,runs));
    host.querySelectorAll("[data-to]").forEach(b=>b.onclick=()=>setView(b.dataset.to));
    host.querySelectorAll("[data-jump]").forEach(b=>b.onclick=()=>host.querySelector("#record-"+b.dataset.jump)?.scrollIntoView({behavior:"smooth",block:"start"}));
    const history=host.querySelector("#journal-run-select");
    if(history) history.onchange=()=>open(projectId,history.value);
    const chooser=host.querySelector("#journal-round");
    if(chooser) chooser.onchange=()=>{iteration=Number(chooser.value);draw();};
    const form=host.querySelector("#journal-run-form");
    if(form) form.onsubmit=async ev=>{
      ev.preventDefault();
      if(busy || !form.reportValidity()) return;
      const values=new FormData(form);
      const button=ev.submitter || form.querySelector("button");
      const rev=revision;
      busy=true;
      button.disabled=true;
      try {
        const next = continuation(selected);
        const body = {kind:"inner_loop", project_id:projectId, initial_budget:Number(values.get("budget")),
          max_iterations:Number(values.get("iterations")), target_ri_width:Number(values.get("width"))};
        if (button.value === "reframe") body.start_from_m1 = true;
        else if (next.revise && next.objective) body.resume_objective_id = next.objective.objective_id;
        const {run}=await api("/api/runs",{method:"POST",body});
        if(isCurrent(rev)) await open(projectId,run.run_id);
      } catch(err) {
        if(isCurrent(rev)) { const msg=form.querySelector(".form-error"); msg.hidden=false; msg.textContent=err.message; }
      } finally {busy=false;button.disabled=false;}
    };
  }
  return { open, pause };
}
