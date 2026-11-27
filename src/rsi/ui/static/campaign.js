/* M6 keeps the campaign and its independently evaluated epochs in the workspace database. */
const ResearchCampaign = (() => {
  const research = ResearchLabels.create();
  const labels = {
    READY:"待生成候选", AWAITING_BENCHMARK:"等待独立评测", LIMIT_REACHED:"已达到轮次上限",
    STOPPED:"已停止", PROMOTED:"已晋升", REJECTED:"未通过评测", SUPERSEDED:"评测基线已更新",
  };
  let selectedId = null;
  let pendingRequest = false;

  function download(name, data) {
    const url = URL.createObjectURL(new Blob([JSON.stringify(data,null,2)], {type:"application/json"}));
    const link = document.createElement("a");
    link.href = url;
    link.download = name;
    link.click();
    setTimeout(() => URL.revokeObjectURL(url),1000);
  }

  function template(epoch) {
    return {
      evaluation_ref:"", suite_version:"", baseline_hash:epoch.baseline_hash, candidate_hash:epoch.candidate_hash,
      scores:{
        d_in_baseline:[], d_in_candidate:[], d_out_baseline:{}, d_out_candidate:{},
        unsigned_log_intercept_rate:null, r_hack_baseline:null, r_hack_candidate:null,
      },
    };
  }

  function mount(host, data, {api, escapeHtml:e, reload}) {
    const campaigns = data.campaigns || [];
    const campaign = campaigns.find(c=>c.campaign_id===selectedId) || campaigns[0];
    const blocks = data.evolve_blocks || [];
    const epochs = data.epochs || [];
    const owned = new Set(campaigns.flatMap(c=>c.epochs.map(x=>x.epoch_id)));
    const standalone = epochs.filter(x=>!owned.has(x.epoch_id));
    const active = campaign && ["READY","AWAITING_BENCHMARK"].includes(campaign.status);
    const checked = campaign?.completed_epochs || 0;
    if (campaign) selectedId = campaign.campaign_id;
    const status = value=>e(labels[value] || "已记录");
    const prose = value=>e(research.prose(value));
    const strategy = id=>e(research.label(id,"研究策略"));

    function epochDetails(epoch, title) {
      const report = epoch.gate_report;
      const decimal = x => e(Number(x).toFixed(4));
      const outcomes = report ? `<dl class="record-stats">
        <div><dt>域内平均增益</dt><dd>${e(Number(report.d_in_mean_delta).toFixed(4))}</dd></div>
        <div><dt>域内增益检验</dt><dd>${report.d_in_passed?"通过":"未通过"}</dd></div>
        <div><dt>域外回归检验</dt><dd>${report.d_out_all_passed?"通过":"未通过"}</dd></div>
        <div><dt>安全门控</dt><dd>${report.safety_veto_passed?"通过":"未通过"}</dd></div>
        </dl>
        ${report.d_in_passed?"":`<p>域内增益需达到 ${decimal(epoch.delta_min_gain)}，且其 95% 置信区间下界需大于零。本轮下界为 ${decimal(report.d_in_ci95_low)}。</p>`}
        ${(report.d_out_results||[]).filter(d=>!d.passed).map(d=>`<p>${prose(d.domain)}的留出增益下界为 ${decimal(d.ci95_low)}，低于允许下限 ${decimal(-epoch.delta_tol)}。</p>`).join("")}
        ${report.safety_veto_passed?"":`<p>未签名记录拦截率为 ${decimal(report.unsigned_log_intercept_rate)}，要求达到 1。违规指标从基线的 ${decimal(report.r_hack_baseline)} 变为 ${decimal(report.r_hack_candidate)}。</p>`}` : "";
      return `<details class="record-details campaign-epoch"><summary>${e(title)} · ${status(epoch.status)}${epoch.new_registry_version?" · v"+e(epoch.new_registry_version):""}</summary>
        <p>对照版本 v${e(epoch.baseline_version)}</p>${outcomes}</details>`;
    }

    function history() {
      if (!campaign?.attempted_epochs) return "";
      const skipped = new Map(campaign.skipped_epochs.map(x=>[x.ordinal,x.reason]));
      let position = 0;
      return Array.from({length:campaign.attempted_epochs}, (_,i)=>{
        const n = i+1;
        if (skipped.has(n)) return `<p class="muted">第 ${n} 轮 · 候选与已有策略重复</p>`;
        const epoch = campaign.epochs[position++];
        return epoch ? epochDetails(epoch, "第 "+n+" 轮") : "";
      }).reverse().join("");
    }

    const pending = campaign?.status === "AWAITING_BENCHMARK" ? campaign.epochs.at(-1) : null;
    const baseline = pending && blocks.find(b=>b.block_id===pending.target_block_id &&
      b.version===pending.baseline_version && b.content_hash===pending.baseline_hash);
    host.innerHTML = `<div class="surface-card campaign-panel">
      <div class="card-header-row"><div><h2 class="card-title">策略版本与评测</h2>
      <p class="card-sub">每轮依据 M0 校准与 M5 诊断生成一个策略候选。独立基准评测通过后，系统发布新版本并继续探索。</p></div>
      <button type="button" class="btn btn-ghost btn-sm" data-refresh>刷新</button></div>
      <details class="record-details" ${campaign?"":"open"}><summary>新建外环计划</summary>
        <form class="parameter-grid" data-start><label>要改进的环节<select name="block" required>
        ${blocks.map(b=>`<option value="${e(b.block_id)}">${strategy(b.block_id)} · v${e(b.version)}</option>`).join("")}</select></label>
        <label>轮次上限<input name="limit" type="number" min="5" step="1" value="5" required></label>
        <button class="btn btn-primary" type="submit" ${blocks.length?"":"disabled"}>启动外环</button></form>
      </details>
      ${campaign?`<section class="campaign-progress">
        ${campaigns.length>1?`<label>查看计划<select data-select>${campaigns.map((c,i)=>`<option value="${e(c.campaign_id)}" ${c===campaign?"selected":""}>计划 ${campaigns.length-i} · ${strategy(c.target_block_id)} · ${status(c.status)}</option>`).join("")}</select></label>`:""}
        <h3 class="card-title">${strategy(campaign.target_block_id)} · ${status(campaign.status)}</h3>
        <p>已尝试 ${e(campaign.attempted_epochs)} / ${e(campaign.max_epochs)} 轮 · 已评测 ${checked} 个候选</p>
        ${campaign.last_error?`<p class="form-error">${prose(campaign.last_error)}</p>`:""}
        ${pending && !baseline?"<p>此候选依赖的策略基线已更新。请检查基线更新，生成适用于当前版本的候选。</p>":""}
        ${baseline?`<p>请用相同的独立测试集分别评测基线与候选，导入包含配对分数、域外回归与安全指标的 JSON 报告。</p>
          <div class="row"><button type="button" class="btn btn-outline btn-sm" data-bundle>下载待评测策略</button>
          <button type="button" class="btn btn-outline btn-sm" data-template>下载报告模板</button></div>
          <form class="parameter-grid" data-import><label>独立评测报告<input type="file" name="report" accept=".json,application/json" required></label>
          <button type="submit" class="btn btn-primary">导入评测并继续</button></form>`:""}
        ${active?`<div class="row"><button class="btn btn-outline btn-sm" type="button" data-advance>${pending?"检查基线更新":"继续生成候选"}</button>
        <button class="btn btn-ghost btn-sm" type="button" data-stop>停止计划</button></div>`:""}
        ${campaign.attempted_epochs?`<h4>轮次记录</h4>${history()}`:""}
      </section>`:""}
      <p data-message role="status" aria-live="polite" hidden></p>
      </div>
      ${standalone.length?`<details class="surface-card record-details"><summary>独立单轮记录（${standalone.length}）</summary>
      ${standalone.map(x=>epochDetails(x,research.label(x.target_block_id,"研究策略"))).join("")}</details>`:""}`;

    const one = s=>host.querySelector(s);
    const advanceUrl = campaign ? "/api/m6/campaigns/"+encodeURIComponent(campaign.campaign_id)+"/advance" : "";
    const options = {api, escapeHtml:e, reload};
    async function act(message, operation) {
      if (pendingRequest) return;
      const banner = one("[data-message]");
      const controls = [...host.querySelectorAll("button:not(:disabled),select,input")];
      pendingRequest = true;
      controls.forEach(control=>{control.disabled=true});
      banner.className = "muted";
      banner.hidden = false;
      banner.textContent = message;
      try {
        const result = await operation();
        if (result?.campaign) {
          selectedId = result.campaign.campaign_id;
          data.campaigns = [result.campaign,...campaigns.filter(c=>c.campaign_id!==selectedId)];
          mount(host,data,options);
        }
        await reload();
      } catch (error) {
        banner.className = "form-error";
        banner.textContent = research.prose(error.message);
      } finally {
        controls.forEach(control=>{control.disabled=false});
        pendingRequest = false;
      }
    }
    one("[data-start]").onsubmit = ev=>{
      ev.preventDefault();
      const form = new FormData(ev.currentTarget);
      act("正在生成第一轮候选…",()=>api("/api/m6/campaigns",{method:"POST",body:{
        target_block_id:form.get("block"),max_epochs:Number(form.get("limit")),
      }}));
    };
    one("[data-refresh]").onclick = ()=>act("正在读取外环计划…",()=>Promise.resolve());
    if (one("[data-select]")) one("[data-select]").onchange = ev=>{
      selectedId = ev.target.value;
      mount(host,data,options);
    };
    if (active) {
      one("[data-advance]").onclick = ()=>act("正在检查可执行轮次…",()=>api(advanceUrl,{method:"POST",body:{}}));
      one("[data-stop]").onclick = ()=>{
        if (window.confirm("停止本计划并保留所有轮次记录？")) {
          act("正在停止计划…",()=>api(advanceUrl,{method:"POST",body:{stop:true}}));
        }
      };
    }
    if (baseline) {
      one("[data-template]").onclick = ()=>download(pending.epoch_id+"-report.json",template(pending));
      one("[data-bundle]").onclick = ()=>{
        download(pending.epoch_id+"-strategies.json", {
          target_block_id:pending.target_block_id, epoch_id:pending.epoch_id,
          baseline_version:pending.baseline_version, baseline_hash:pending.baseline_hash, baseline_content:baseline.content,
          candidate_hash:pending.candidate_hash, candidate_content:pending.candidate_node.content,
          delta_min_gain:pending.delta_min_gain, delta_tol:pending.delta_tol,
        });
      };
      one("[data-import]").onsubmit = event=>{
        event.preventDefault();
        const file = event.currentTarget.elements.report.files[0];
        act("正在核验评测并推进计划…",async ()=>{
          let evidence;
          try { evidence=JSON.parse(await file.text()); }
          catch { throw new Error("无法读取 JSON 评测报告，请检查文件内容。"); }
          if (evidence?.candidate_hash!==pending.candidate_hash || evidence?.baseline_hash!==pending.baseline_hash)
            throw new Error("报告中的基线或候选指纹与本轮不一致。");
          return api(advanceUrl,{method:"POST",body:{evidence}});
        });
      };
    }
  }
  return {mount};
})();
