/* Scientific RSI Local Web Workbench */

let appState = {
  settings: null,
  projects: [],
  currentProjectId: null,
  currentM0: null,
  pendingMergeIds: new Set(),
  pendingRemoveIds: new Set(),
  pendingBanIds: new Set(),
  pendingAddVars: [],
  pendingMerges: [],
};

if (window.mermaid) {
  window.mermaid.initialize({ startOnLoad: false, theme: "dark", securityLevel: "loose" });
}

function toast(msg, isError = false) {
  const el = document.getElementById("toast");
  el.textContent = msg;
  el.style.borderColor = isError ? "#f87171" : "#38bdf8";
  el.style.display = "block";
  clearTimeout(el._timer);
  el._timer = setTimeout(() => { el.style.display = "none"; }, 4200);
}

function escapeHtml(s) {
  return String(s ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

async function apiJson(url, options = {}) {
  const resp = await fetch(url, {
    headers: { "Content-Type": "application/json", ...(options.headers || {}) },
    ...options,
  });
  const data = await resp.json().catch(() => ({}));
  if (!resp.ok) {
    throw new Error(data.detail || data.error || `HTTP ${resp.status}`);
  }
  return data;
}

// ============================================================
// Navigation Tabs
// ============================================================
document.querySelectorAll(".tab-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    switchTab(btn.dataset.tab);
  });
});

function switchTab(tabName) {
  document.querySelectorAll(".tab-btn").forEach((b) => b.classList.toggle("active", b.dataset.tab === tabName));
  document.querySelectorAll(".panel-view").forEach((v) => v.classList.toggle("active", v.id === `tab-${tabName}`));
  if (tabName === "kb" && appState.currentProjectId) {
    loadKBInspector(appState.currentProjectId);
  }
  if (tabName === "m1" && appState.currentProjectId) {
    loadM1Workbench(appState.currentProjectId);
  }
  if (tabName === "m2" && appState.currentProjectId) {
    loadM2Workbench(appState.currentProjectId);
  }
  if (tabName === "loop" && appState.currentProjectId) {
    loadInnerLoopWorkbench(appState.currentProjectId);
  }
  if (tabName === "m6") {
    loadM6Workbench();
  }
}

// ============================================================
// TAB 1: Settings (DeepSeek-Harness-style Provider Pool + Role Routing)
// ============================================================
async function loadSettings() {
  const data = await apiJson("/api/settings");
  appState.settings = data.settings;

  // Render role explanation cards
  const descGrid = document.getElementById("role-descriptions-grid");
  descGrid.innerHTML = data.role_descriptions
    .map(
      (r) => `
      <div class="role-info-card">
        <h4><span>${escapeHtml(r.title)}</span><span class="badge badge-blue">${escapeHtml(r.badge)}</span></h4>
        <p><strong>职责：</strong>${escapeHtml(r.purpose)}</p>
        <p><strong>安全边界：</strong>${escapeHtml(r.security_boundary)}</p>
        <p><strong>推荐配置：</strong>${escapeHtml(r.recommendation)}</p>
      </div>`
    )
    .join("");
  document.getElementById("frozen-anchor-banner").textContent = "🔒 " + data.frozen_anchor_summary;

  renderProvidersEditor();
  renderRoleRoutingSelectors();

  // External search
  const ext = appState.settings.external_search;
  document.getElementById("ext-openalex-email").value = ext.openalex_email || "";
  document.getElementById("ext-online-verify").checked = !!ext.online_citation_verify;
  document.getElementById("ext-tavily-masked").textContent = ext.has_tavily_key
    ? `已配置 Key：${ext.tavily_api_key_masked}`
    : "未配置（仅使用免 Key 学术源或 Search-LLM）";
}

function renderProvidersEditor() {
  const container = document.getElementById("providers-list");
  const providers = appState.settings.providers;
  container.innerHTML = providers
    .map(
      (p, idx) => `
      <div class="provider-card" data-pidx="${idx}">
        <div class="provider-header">
          <div class="row">
            <strong>${escapeHtml(p.display_name)}</strong>
            <span class="badge badge-purple mono">${escapeHtml(p.provider_id)}</span>
            ${p.has_stored_key
              ? `<span class="badge badge-green">Key 已配置 (${escapeHtml(p.masked_key)})</span>`
              : `<span class="badge badge-amber">未配置 Key</span>`}
          </div>
          <div class="row">
            <button class="btn btn-sm" onclick="fetchModelsForProvider(${idx})">🔄 拉取可用模型</button>
            <button class="btn btn-sm" onclick="removeProvider(${idx})">删除</button>
          </div>
        </div>
        <div class="grid-3">
          <div class="field">
            <label>端点名称</label>
            <input type="text" class="p-name" value="${escapeHtml(p.display_name)}" />
          </div>
          <div class="field">
            <label>Base URL</label>
            <input type="text" class="p-url mono" value="${escapeHtml(p.base_url)}" />
          </div>
          <div class="field">
            <label>API Key（留空保持已存 Key，仅本地保存在 data/.credentials.json）</label>
            <input type="password" class="p-key" placeholder="${p.has_stored_key ? '已保存，留空不修改' : '输入 sk-...'}" />
          </div>
        </div>
        <div class="grid-2">
          <div class="field">
            <label>环境变量回退名（可选，如 DEEPSEEK_API_KEY）</label>
            <input type="text" class="p-env mono" value="${escapeHtml(p.api_key_env || '')}" />
          </div>
          <div class="field">
            <label>可用模型列表（逗号分隔，可点击右上角「拉取可用模型」自动填充）</label>
            <input type="text" class="p-models mono" value="${escapeHtml((p.models || []).join(', '))}" />
          </div>
        </div>
        <div class="status-msg p-status"></div>
      </div>`
    )
    .join("");
}

function syncProvidersFromDOM() {
  const cards = document.querySelectorAll("#providers-list .provider-card");
  const updated = [];
  cards.forEach((card) => {
    const idx = Number(card.dataset.pidx);
    const orig = appState.settings.providers[idx];
    const models = card
      .querySelector(".p-models")
      .value.split(",")
      .map((s) => s.trim())
      .filter(Boolean);
    updated.push({
      provider_id: orig.provider_id,
      display_name: card.querySelector(".p-name").value.trim() || orig.provider_id,
      api_protocol: orig.api_protocol || "openai-completions",
      base_url: card.querySelector(".p-url").value.trim(),
      api_key_env: card.querySelector(".p-env").value.trim(),
      api_key: card.querySelector(".p-key").value.trim() || null,
      models,
      default_thinking: orig.default_thinking || false,
    });
  });
  return updated;
}

function renderRoleRoutingSelectors() {
  const s = appState.settings;
  const provOptions = s.providers
    .map((p) => `<option value="${escapeHtml(p.provider_id)}">${escapeHtml(p.display_name)} (${escapeHtml(p.provider_id)})</option>`)
    .join("");

  ["pllm", "qllm", "sllm"].forEach((prefix) => {
    const sel = document.getElementById(`${prefix}-provider`);
    sel.innerHTML = provOptions;
  });

  document.getElementById("pllm-provider").value = s.pllm.provider_id;
  document.getElementById("pllm-model").value = s.pllm.model;
  document.getElementById("pllm-temp").value = s.pllm.temperature;
  document.getElementById("pllm-thinking").checked = !!s.pllm.enable_thinking;

  document.getElementById("qllm-provider").value = s.qllm.provider_id;
  document.getElementById("qllm-model").value = s.qllm.model;
  document.getElementById("qllm-temp").value = s.qllm.temperature;

  document.getElementById("sllm-enabled").checked = !!s.search_llm.enabled;
  document.getElementById("sllm-preset").value = s.search_llm.preset;
  document.getElementById("sllm-provider").value = s.search_llm.provider_id;
  document.getElementById("sllm-model").value = s.search_llm.model;
  document.getElementById("sllm-extra-body").value = s.search_llm.extra_body_json || "{}";

  refreshModelDatalists();
}

function refreshModelDatalists() {
  const map = new Map(appState.settings.providers.map((p) => [p.provider_id, p.models || []]));
  ["pllm", "qllm", "sllm"].forEach((prefix) => {
    const pid = document.getElementById(`${prefix}-provider`).value;
    const dl = document.getElementById(`${prefix}-models-dl`);
    dl.innerHTML = (map.get(pid) || []).map((m) => `<option value="${escapeHtml(m)}"></option>`).join("");
  });
}

["pllm", "qllm", "sllm"].forEach((prefix) => {
  document.getElementById(`${prefix}-provider`).addEventListener("change", refreshModelDatalists);
});

document.getElementById("btn-copy-pllm-to-qllm").addEventListener("click", () => {
  document.getElementById("qllm-provider").value = document.getElementById("pllm-provider").value;
  document.getElementById("qllm-model").value = document.getElementById("pllm-model").value;
  document.getElementById("qllm-temp").value = "0.0";
  refreshModelDatalists();
  toast("Q-LLM 已一键复用 P-LLM 的端点与模型（温度已锁定 0.0）");
});

document.getElementById("btn-add-provider").addEventListener("click", () => {
  const pid = `custom-${Date.now().toString(36).slice(-4)}`;
  appState.settings.providers.push({
    provider_id: pid,
    display_name: "自定义 OpenAI 兼容端点",
    api_protocol: "openai-completions",
    base_url: "https://api.example.com/v1",
    api_key_env: "",
    has_stored_key: false,
    masked_key: "",
    models: [],
    default_thinking: false,
  });
  renderProvidersEditor();
  renderRoleRoutingSelectors();
});

window.removeProvider = function (idx) {
  if (appState.settings.providers.length <= 1) {
    toast("至少保留一个模型提供商端点", true);
    return;
  }
  appState.settings.providers.splice(idx, 1);
  renderProvidersEditor();
  renderRoleRoutingSelectors();
};

window.fetchModelsForProvider = async function (idx) {
  const card = document.querySelector(`#providers-list .provider-card[data-pidx="${idx}"]`);
  const orig = appState.settings.providers[idx];
  const statusEl = card.querySelector(".p-status");
  statusEl.className = "status-msg p-status";
  statusEl.textContent = "正在调用 /models 拉取可用模型列表...";
  try {
    const res = await apiJson("/api/providers/fetch-models", {
      method: "POST",
      body: JSON.stringify({
        provider_id: orig.provider_id,
        base_url: card.querySelector(".p-url").value.trim(),
        api_key: card.querySelector(".p-key").value.trim() || null,
        api_key_env: card.querySelector(".p-env").value.trim(),
      }),
    });
    if (res.ok && res.models.length > 0) {
      card.querySelector(".p-models").value = res.models.join(", ");
      appState.settings.providers[idx].models = res.models;
      refreshModelDatalists();
      statusEl.className = "status-msg p-status status-ok";
      statusEl.textContent = `拉取成功：共发现 ${res.count} 个可用模型`;
    } else {
      statusEl.className = "status-msg p-status status-err";
      statusEl.textContent = res.error || "端点未返回模型列表，可手动输入模型 ID";
    }
  } catch (err) {
    statusEl.className = "status-msg p-status status-err";
    statusEl.textContent = err.message;
  }
};

window.testRole = async function (roleKey) {
  const providers = syncProvidersFromDOM();
  const pid = document.getElementById(`${roleKey}-provider`).value;
  const model = document.getElementById(`${roleKey}-model`).value.trim();
  const prov = providers.find((p) => p.provider_id === pid);
  const msgEl = document.getElementById(`${roleKey}-test-msg`);
  if (!prov || !model) {
    msgEl.className = "status-msg status-err";
    msgEl.textContent = "请先选择端点并填写模型 ID";
    return;
  }
  msgEl.className = "status-msg";
  msgEl.textContent = "正在测试连通性...";
  try {
    const res = await apiJson("/api/providers/test", {
      method: "POST",
      body: JSON.stringify({
        provider_id: prov.provider_id,
        base_url: prov.base_url,
        model,
        api_key: prov.api_key,
        api_key_env: prov.api_key_env,
        enable_thinking: roleKey === "pllm" && document.getElementById("pllm-thinking").checked,
      }),
    });
    if (res.ok) {
      msgEl.className = "status-msg status-ok";
      msgEl.textContent = `连通成功 (${res.latency_ms}ms) · 模型: ${res.model} · 回复: ${res.reply_preview}`;
    } else {
      msgEl.className = "status-msg status-err";
      msgEl.textContent = `连接失败 (${res.latency_ms}ms): ${res.error}`;
    }
  } catch (err) {
    msgEl.className = "status-msg status-err";
    msgEl.textContent = err.message;
  }
};

document.getElementById("btn-save-settings").addEventListener("click", async () => {
  const statusEl = document.getElementById("save-settings-status");
  try {
    const payload = {
      providers: syncProvidersFromDOM(),
      pllm: {
        provider_id: document.getElementById("pllm-provider").value,
        model: document.getElementById("pllm-model").value.trim(),
        temperature: Number(document.getElementById("pllm-temp").value || 0.2),
        enable_thinking: document.getElementById("pllm-thinking").checked,
      },
      qllm: {
        provider_id: document.getElementById("qllm-provider").value,
        model: document.getElementById("qllm-model").value.trim(),
        temperature: Number(document.getElementById("qllm-temp").value || 0.0),
        enable_thinking: false,
      },
      search_llm: {
        enabled: document.getElementById("sllm-enabled").checked,
        provider_id: document.getElementById("sllm-provider").value,
        model: document.getElementById("sllm-model").value.trim(),
        preset: document.getElementById("sllm-preset").value,
        extra_body_json: document.getElementById("sllm-extra-body").value.trim() || "{}",
        tools_json: "[]",
      },
      openalex_email: document.getElementById("ext-openalex-email").value.trim(),
      tavily_api_key: document.getElementById("ext-tavily-key").value.trim() || null,
      online_citation_verify: document.getElementById("ext-online-verify").checked,
    };
    await apiJson("/api/settings", { method: "PUT", body: JSON.stringify(payload) });
    document.getElementById("ext-tavily-key").value = "";
    await loadSettings();
    statusEl.className = "status-msg status-ok";
    statusEl.textContent = "已保存并立即生效！";
    toast("模型与检索配置保存成功");
  } catch (err) {
    statusEl.className = "status-msg status-err";
    statusEl.textContent = err.message;
    toast(err.message, true);
  }
});

// ============================================================
// TAB 2: M0 Cold-Start & 5-Card HAG Workbench
// ============================================================
async function refreshProjects(selectId = null) {
  const data = await apiJson("/api/projects");
  appState.projects = data.projects || [];
  const opts = appState.projects.length
    ? appState.projects
        .map(
          (p) =>
            `<option value="${escapeHtml(p.project_id)}">[${escapeHtml(p.status)}] ${escapeHtml(p.project_id)} · ${escapeHtml(p.query_raw.slice(0, 24))}</option>`
        )
        .join("")
    : `<option value="">（暂无项目，请先启动 M0 冷启动）</option>`;

  document.getElementById("project-selector").innerHTML = opts;
  document.getElementById("m1-project-selector").innerHTML = opts;
  document.getElementById("m2-project-selector").innerHTML = opts;
  document.getElementById("loop-project-selector").innerHTML = opts;
  document.getElementById("kb-project-selector").innerHTML = opts;

  const target = selectId || appState.currentProjectId || (appState.projects[0]?.project_id ?? null);
  if (target) {
    document.getElementById("project-selector").value = target;
    document.getElementById("m1-project-selector").value = target;
    document.getElementById("m2-project-selector").value = target;
    document.getElementById("loop-project-selector").value = target;
    document.getElementById("kb-project-selector").value = target;
    appState.currentProjectId = target;
  }
}

document.getElementById("btn-refresh-projects").addEventListener("click", () => refreshProjects());
document.getElementById("project-selector").addEventListener("change", (e) => {
  if (e.target.value) loadProjectM0(e.target.value);
});

document.getElementById("btn-m0-start").addEventListener("click", async () => {
  const btn = document.getElementById("btn-m0-start");
  const queryRaw = document.getElementById("m0-query-input").value.trim();
  const demoMode = document.getElementById("m0-demo-mode").checked;
  if (!queryRaw) return toast("请输入一句话科研需求", true);

  btn.disabled = true;
  btn.textContent = "⏳ 正在执行 M0-1 ~ M0-3（检索与 Q-LLM 清洗中）...";
  try {
    const res = await apiJson("/api/m0/start", {
      method: "POST",
      body: JSON.stringify({ query_raw: queryRaw, demo_mode: demoMode }),
    });
    resetPendingEdits();
    appState.currentProjectId = res.project_id;
    appState.currentM0 = { ...res, demo_mode: demoMode };
    await refreshProjects(res.project_id);
    await renderM0Workspace();
    toast(`M0 冷启动完成！项目 ${res.project_id} 等待 HAG 校准`);
  } catch (err) {
    toast(err.message, true);
  } finally {
    btn.disabled = false;
    btn.textContent = "🚀 启动 M0 冷启动";
  }
});

function resetPendingEdits() {
  appState.pendingMergeIds = new Set();
  appState.pendingRemoveIds = new Set();
  appState.pendingBanIds = new Set();
  appState.pendingAddVars = [];
  appState.pendingMerges = [];
}

async function loadProjectM0(projectId) {
  try {
    const data = await apiJson(`/api/projects/${encodeURIComponent(projectId)}/m0`);
    resetPendingEdits();
    appState.currentProjectId = projectId;
    appState.currentM0 = data;
    await renderM0Workspace();
  } catch (err) {
    toast(err.message, true);
  }
}

async function renderM0Workspace() {
  const root = document.getElementById("m0-workspace");
  const m0 = appState.currentM0;
  if (!m0) {
    root.innerHTML = `<div class="card"><p class="section-sub">尚未加载项目。点击上方「🚀 启动 M0 冷启动」即可开始。</p></div>`;
    return;
  }
  const pkg = m0.calibration_package;
  const isLocked = m0.status !== "AWAITING_HAG";

  let bannerHtml = "";
  if (m0.status === "APPROVED_READY_FOR_M1" && m0.charter) {
    const diff = m0.alignment_diff || {};
    bannerHtml = `
      <div class="card" style="border-color: var(--green); background: rgba(52,211,153,0.08);">
        <div class="row" style="justify-content:space-between;">
          <h3 style="color: var(--green); margin: 0;">✅ M0 校准已通过 · KB_v0 已冻结，随时进入 M1 内环</h3>
          <button class="btn btn-primary btn-sm" onclick="switchTab('m1')">➡️ 进入 M1 界定本轮问题</button>
        </div>
        <div class="grid-3 mono" style="margin-top:8px;">
          <div>Charter Hash: ${escapeHtml(m0.charter.charter_hash.slice(0, 26))}...</div>
          <div>KB_v0 Hash: ${escapeHtml(m0.charter.kb_v0_hash.slice(0, 26))}...</div>
          <div>M0_Alignment_F1: <strong>${diff.alignment_f1 ?? '-'}</strong>（修订 ${diff.revision_rounds ?? 0} 轮）</div>
        </div>
        <div style="margin-top: 8px; font-size: 13px; color: #cbd5e1;">
          新增变量: ${escapeHtml((diff.v_add || []).join(", ") || "无")} ·
          合并变量: ${escapeHtml((diff.v_merge || []).map((m) => `${m.merged_from.join("+")}→${m.merged_into}`).join("; ") || "无")} ·
          剔除信源: ${escapeHtml((diff.s_ban || []).length)} 条 ·
          挂载私数: ${escapeHtml((diff.s_upload || []).length)} 份
        </div>
      </div>`;
  } else if (m0.status === "STOPPED_WITH_REPORT") {
    bannerHtml = `
      <div class="card" style="border-color: var(--amber);">
        <h3 style="color: var(--amber);">📄 已按 HAG STOP 路径生成《探索性证据综合报告》</h3>
        <div class="pre-box">${escapeHtml(m0.exploratory_report_md || "")}</div>
      </div>`;
  }

  // Card 1: Scope & Slots
  const slotsHtml = pkg.card1_scope.ambiguity_slots
    .map((slot) => {
      const cur = pkg.card1_scope.current_slot_selections[slot.slot_id] || slot.default_for_draft;
      const radios = slot.candidate_options
        .map(
          (opt, i) => `
          <label style="display:flex;align-items:center;gap:6px;color:#e2e8f0;font-weight:400;margin:4px 0;cursor:pointer;">
            <input type="radio" name="slot-${escapeHtml(slot.slot_id)}" value="${escapeHtml(opt)}" ${cur === opt ? "checked" : ""} ${isLocked ? "disabled" : ""} />
            ${escapeHtml(opt)}
          </label>`
        )
        .join("");
      return `
        <div class="route-box">
          <strong>${escapeHtml(slot.question)}</strong> <span class="badge badge-blue mono">${escapeHtml(slot.slot_id)}</span>
          <div style="margin-top:6px;">${radios}</div>
          <input type="text" class="slot-custom" data-slot="${escapeHtml(slot.slot_id)}" value="${escapeHtml(cur)}" ${isLocked ? "disabled" : ""} placeholder="或直接输入自定义口径..." style="margin-top:6px;" />
        </div>`;
    })
    .join("");

  // Card 2: T0 Axioms & Definitions
  const t0Html = `
    <div class="grid-2">
      <div>
        <h4>数学守恒与硬核公理</h4>
        ${pkg.card2_t0.axioms
          .map(
            (a) =>
              `<div class="route-box"><strong>${escapeHtml(a.name)}</strong> <span class="badge badge-amber">${escapeHtml(a.status)}</span><div class="mono" style="margin-top:4px;color:var(--primary);">${escapeHtml(a.expression)}</div><div style="color:var(--muted);font-size:12px;">${escapeHtml(a.description)}</div></div>`
          )
          .join("")}
      </div>
      <div>
        <h4>指标操作化口径定义</h4>
        ${pkg.card2_t0.operational_definitions
          .map(
            (d) =>
              `<div class="route-box"><strong>${escapeHtml(d.target_construct)} · ${escapeHtml(d.metric_name)}</strong><div class="mono" style="margin-top:4px;color:var(--green);">${escapeHtml(d.mathematical_formula)}</div><div style="color:var(--muted);font-size:12px;">实证通道：${escapeHtml(d.empirical_channel)}</div></div>`
          )
          .join("")}
      </div>
    </div>`;

  // Card 3: T1 Skeleton + Mermaid + Variable Merge/Add/Remove
  const nodeRows = pkg.card3_t1.nodes
    .map(
      (n) => `
      <tr>
        <td><input type="checkbox" class="chk-merge-node" value="${escapeHtml(n.node_id)}" ${isLocked || n.role === "outcome" ? "disabled" : ""} /></td>
        <td class="mono">${escapeHtml(n.node_id)}</td>
        <td><strong>${escapeHtml(n.name)}</strong></td>
        <td><span class="badge ${n.role === "outcome" ? "badge-purple" : n.role === "latent_moderator" ? "badge-amber" : "badge-blue"}">${escapeHtml(n.role)}</span></td>
        <td class="mono">${escapeHtml(n.origin)}</td>
        <td>${!isLocked && n.role !== "outcome" ? `<button class="btn btn-sm" onclick="toggleRemoveVar('${escapeHtml(n.node_id)}')">${appState.pendingRemoveIds.has(n.node_id) ? "撤销删除" : "标记删除"}</button>` : "-"}</td>
      </tr>`
    )
    .join("");

  const edgeRows = pkg.card3_t1.edges
    .map(
      (e) => `
      <tr>
        <td>${escapeHtml(e.source_name)} → ${escapeHtml(e.target_name)}</td>
        <td class="mono"><span class="badge badge-amber">${escapeHtml(e.pag_endpoint)}</span></td>
        <td><span class="meter"><span class="meter-fill" style="width:${Math.round(e.uncertainty_u * 100)}%"></span></span>${e.uncertainty_u.toFixed(2)}</td>
        <td>${e.conflict_score.toFixed(2)}</td>
        <td>${e.w_lit_post.toFixed(2)}</td>
      </tr>`
    )
    .join("");

  // Card 4: T2 Conflicts & Routes
  const conflictsHtml = pkg.card4_t2.open_conflicts.length
    ? pkg.card4_t2.open_conflicts
        .map(
          (c) => `
          <div class="conflict-box">
            <strong>⚠️ ${escapeHtml(c.factor_or_edge)}</strong>
            ${c.spread != null ? `<span class="badge badge-red">极差 ${(c.spread * 100).toFixed(1)}%</span>` : ""}
            <div>${escapeHtml(c.summary)}</div>
            <div style="font-size:12px;color:#fca5a5;margin-top:4px;">疑似调节/混杂因子：${escapeHtml((c.suspected_moderators || []).join(", ") || "待探索")}</div>
          </div>`
        )
        .join("")
    : `<p class="section-sub">暂未检测到显著定量分歧（极差 > 15%）。</p>`;

  const routesHtml = pkg.card4_t2.modeling_routes
    .map(
      (r) => `
      <div class="route-box">
        <strong>${escapeHtml(r.title)}</strong> <span class="badge badge-blue">${escapeHtml(r.model_family)}</span> <span class="badge badge-purple">${escapeHtml(r.required_channel)}</span>
        <div style="margin-top:4px;">${escapeHtml(r.description)}</div>
      </div>`
    )
    .join("");

  // Card 5: T3 Sources + Private Data Upload
  const sourceRows = pkg.card5_t3.top_sources
    .map(
      (s) => `
      <tr>
        <td>${!isLocked ? `<input type="checkbox" class="chk-ban-src" value="${escapeHtml(s.source_id)}" ${appState.pendingBanIds.has(s.source_id) ? "checked" : ""} />` : ""}</td>
        <td class="mono">${escapeHtml(s.source_id)}</td>
        <td>${escapeHtml(s.title)} <span style="color:var(--muted);">(${s.pub_year})</span></td>
        <td><span class="badge ${s.grade === "MEDIA_OPINION" ? "badge-red" : "badge-blue"}">${escapeHtml(s.grade)}</span></td>
        <td>${s.ess_single.toFixed(2)}</td>
        <td><span class="badge ${s.verification_status === "FAILED" ? "badge-red" : "badge-green"}">${escapeHtml(s.verification_status)}</span></td>
      </tr>`
    )
    .join("");

  const vaultListHtml = pkg.card5_t3.mounted_private_datasets.length
    ? pkg.card5_t3.mounted_private_datasets
        .map(
          (v) =>
            `<div class="route-box mono">📦 ${escapeHtml(v.dataset_id)} · ${escapeHtml(v.original_filename)} · ${v.row_count ?? "?"} 行 · 列: [${escapeHtml((v.columns || []).join(", "))}] · ${escapeHtml(v.sha256.slice(0, 22))}...</div>`
        )
        .join("")
    : `<div class="section-sub">尚未挂载私有数据文件。</div>`;

  const footerHtml = isLocked
    ? ""
    : `
      <div class="hag-footer">
        <div class="row" style="justify-content: space-between;">
          <div class="grow">
            <input type="text" id="hag-delta-queries" placeholder="若选 REVISE，可输入增量补检查询词（分号分隔，如：停车费 综合费用 bundled cost）" />
          </div>
          <div class="row">
            <button class="btn btn-amber" onclick="submitHAG('REVISE')">🔄 REVISE 增量补检</button>
            <button class="btn btn-green" onclick="submitHAG('APPROVE')">✅ APPROVE 冻结 KB_v0 进 M1</button>
            <button class="btn btn-red" onclick="submitHAG('STOP')">📄 STOP 导出探索报告</button>
          </div>
        </div>
        <div id="hag-pending-summary" style="font-size:12px;color:var(--muted);margin-top:6px;"></div>
      </div>`;

  root.innerHTML = `
    ${bannerHtml}
    <div class="card">
      <h3>卡片 1：口径与边界确认卡 <span class="badge badge-blue">${escapeHtml(pkg.card1_scope.research_paradigm)}</span> <span class="badge badge-purple">第 ${pkg.revision_round} 轮校准</span></h3>
      ${slotsHtml}
    </div>

    <div class="card">
      <h3>卡片 2：T0 硬核约束与口径卡</h3>
      ${t0Html}
    </div>

    <div class="card">
      <h3>卡片 3：T1 初始因素图谱与无知/冲突热力图（全边强守 u ≥ 0.50，禁写确定因果 -&gt;）</h3>
      <div class="mermaid-box"><div class="mermaid" id="m0-mermaid">${escapeHtml(pkg.card3_t1.mermaid_graph)}</div></div>
      ${
        !isLocked
          ? `<div class="route-box">
              <div class="row">
                <strong>变量编辑（先在下方勾选要合并的变量）：</strong>
                <input type="text" id="merge-new-id" placeholder="新ID (如 total_cost)" style="width:160px;" />
                <input type="text" id="merge-new-name" placeholder="新名称 (如 综合费用)" style="width:160px;" />
                <button class="btn btn-sm btn-primary" onclick="queueMerge()">合并勾选变量</button>
                <span style="color:var(--border);">|</span>
                <input type="text" id="add-var-id" placeholder="新增变量ID (如 soc_urgency)" style="width:170px;" />
                <input type="text" id="add-var-name" placeholder="新增变量名称" style="width:150px;" />
                <button class="btn btn-sm" onclick="queueAddVar()">+ 新增变量</button>
              </div>
            </div>`
          : ""
      }
      <div class="grid-2">
        <div>
          <h4>候选变量节点</h4>
          <table><thead><tr><th>选</th><th>ID</th><th>名称</th><th>角色</th><th>来源</th><th>操作</th></tr></thead><tbody>${nodeRows}</tbody></table>
        </div>
        <div>
          <h4>骨架边热力图（PAG 端点 / 无知度 u / 冲突度）</h4>
          <table><thead><tr><th>边</th><th>端点</th><th>无知度 u</th><th>冲突</th><th>文献权重</th></tr></thead><tbody>${edgeRows}</tbody></table>
        </div>
      </div>
    </div>

    <div class="card">
      <h3>卡片 4：T2 文献分歧与可选实证路线卡（M0 严禁锁预注册哈希）</h3>
      <div class="grid-2">
        <div><h4>识别到的关键文献分歧</h4>${conflictsHtml}</div>
        <div><h4>可选实证建模路线草案</h4>${routesHtml}</div>
      </div>
    </div>

    <div class="card">
      <h3>卡片 5：T3 信源分级清单与只读私有数据上传（有效信源：${pkg.card5_t3.total_active_sources}）</h3>
      <table><thead><tr><th>剔除</th><th>Source ID</th><th>标题</th><th>GRADE</th><th>ESS</th><th>核验</th></tr></thead><tbody>${sourceRows}</tbody></table>
      <div style="margin-top:14px;">
        <h4>上传自有调研/订单数据至只读数据卷（自动计算 SHA-256 与列剖面）</h4>
        ${
          !isLocked
            ? `<div class="row" style="margin-bottom:10px;">
                <input type="file" id="vault-file-input" accept=".csv,.json" style="width:320px;" />
                <button class="btn btn-sm btn-primary" onclick="uploadVaultFile()">📤 上传挂载至只读卷</button>
              </div>`
            : ""
        }
        ${vaultListHtml}
      </div>
    </div>
    ${footerHtml}
  `;

  // Sync radio buttons to custom input boxes
  root.querySelectorAll('input[type="radio"]').forEach((radio) => {
    radio.addEventListener("change", () => {
      const slotId = radio.name.replace("slot-", "");
      const inp = root.querySelector(`.slot-custom[data-slot="${slotId}"]`);
      if (inp) inp.value = radio.value;
    });
  });

  root.querySelectorAll(".chk-ban-src").forEach((chk) => {
    chk.addEventListener("change", () => {
      if (chk.checked) appState.pendingBanIds.add(chk.value);
      else appState.pendingBanIds.delete(chk.value);
      updatePendingSummary();
    });
  });

  updatePendingSummary();

  if (window.mermaid) {
    try {
      await window.mermaid.run({ nodes: [document.getElementById("m0-mermaid")] });
    } catch (_) {}
  }
}

function updatePendingSummary() {
  const el = document.getElementById("hag-pending-summary");
  if (!el) return;
  const parts = [];
  if (appState.pendingMerges.length)
    parts.push(`待合并：${appState.pendingMerges.map((m) => `${m.source_node_ids.join("+")}→${m.new_name}`).join("；")}`);
  if (appState.pendingAddVars.length)
    parts.push(`待新增：${appState.pendingAddVars.map((v) => v.name).join("、")}`);
  if (appState.pendingRemoveIds.size)
    parts.push(`待删除：${Array.from(appState.pendingRemoveIds).join("、")}`);
  if (appState.pendingBanIds.size)
    parts.push(`待剔除信源：${appState.pendingBanIds.size} 条`);
  el.textContent = parts.length ? "已暂存校准操作 → " + parts.join(" | ") : "提示：确认上方 5 张卡片后，点击 REVISE / APPROVE / STOP 提交。";
}

window.queueMerge = function () {
  const checked = Array.from(document.querySelectorAll(".chk-merge-node:checked")).map((c) => c.value);
  const newId = document.getElementById("merge-new-id").value.trim();
  const newName = document.getElementById("merge-new-name").value.trim();
  if (checked.length < 2) return toast("请至少勾选 2 个要合并的变量", true);
  if (!newId || !newName) return toast("请填写合并后的新变量 ID 和名称", true);
  appState.pendingMerges.push({ source_node_ids: checked, new_node_id: newId, new_name: newName, description: `合并自 ${checked.join(", ")}` });
  document.getElementById("merge-new-id").value = "";
  document.getElementById("merge-new-name").value = "";
  updatePendingSummary();
  toast(`已添加合并指令：${checked.join(" + ")} → ${newName}`);
};

window.queueAddVar = function () {
  const nid = document.getElementById("add-var-id").value.trim();
  const nname = document.getElementById("add-var-name").value.trim();
  if (!nid || !nname) return toast("请填写新增变量的 ID 与名称", true);
  appState.pendingAddVars.push({ node_id: nid, name: nname, role: "observable", origin: "HUMAN_HAG" });
  document.getElementById("add-var-id").value = "";
  document.getElementById("add-var-name").value = "";
  updatePendingSummary();
  toast(`已暂存新增变量：${nname}`);
};

window.toggleRemoveVar = function (nid) {
  if (appState.pendingRemoveIds.has(nid)) appState.pendingRemoveIds.delete(nid);
  else appState.pendingRemoveIds.add(nid);
  renderM0Workspace();
};

window.uploadVaultFile = async function () {
  const inp = document.getElementById("vault-file-input");
  if (!inp.files || !inp.files.length) return toast("请先选择 CSV 或 JSON 文件", true);
  const fd = new FormData();
  fd.append("file", inp.files[0]);
  try {
    const resp = await fetch(`/api/projects/${encodeURIComponent(appState.currentProjectId)}/vault/upload`, {
      method: "POST",
      body: fd,
    });
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.detail || "上传失败");
    toast(`已挂载只读数据卷：${data.entry.original_filename}（${data.entry.row_count ?? "?"} 行）`);
    await loadProjectM0(appState.currentProjectId);
  } catch (err) {
    toast(err.message, true);
  }
};

window.submitHAG = async function (decision) {
  const selectedSlots = {};
  document.querySelectorAll(".slot-custom").forEach((inp) => {
    if (inp.value.trim()) selectedSlots[inp.dataset.slot] = inp.value.trim();
  });
  const deltaRaw = (document.getElementById("hag-delta-queries")?.value || "").trim();
  const deltaQueries = deltaRaw ? deltaRaw.split(/[;；]/).map((s) => s.trim()).filter(Boolean) : [];

  const patch = {
    decision,
    selected_slots: selectedSlots,
    add_variables: appState.pendingAddVars,
    remove_variable_ids: Array.from(appState.pendingRemoveIds),
    merge_instructions: appState.pendingMerges,
    ban_source_ids: Array.from(appState.pendingBanIds),
    delta_search_queries: deltaQueries,
  };

  try {
    const res = await apiJson(`/api/projects/${encodeURIComponent(appState.currentProjectId)}/m0/feedback`, {
      method: "POST",
      body: JSON.stringify({ patch, demo_mode: !!appState.currentM0.demo_mode }),
    });
    resetPendingEdits();
    appState.currentM0 = { ...res, demo_mode: appState.currentM0.demo_mode };
    await refreshProjects(appState.currentProjectId);
    await renderM0Workspace();
    toast(`HAG 操作 ${decision} 执行完成！`);
  } catch (err) {
    toast(err.message, true);
  }
};

// ============================================================
// TAB 3: M1 Problem Framing & Local Subgraph Activation
// ============================================================
document.getElementById("btn-load-m1").addEventListener("click", () => {
  const pid = document.getElementById("m1-project-selector").value;
  if (pid) loadM1Workbench(pid);
});

document.getElementById("m1-project-selector").addEventListener("change", (e) => {
  if (e.target.value) {
    appState.currentProjectId = e.target.value;
    loadM1Workbench(e.target.value);
  }
});

document.getElementById("m1-entry-reason").addEventListener("change", () => {
  const pid = document.getElementById("m1-project-selector").value;
  if (pid) loadM1Workbench(pid);
});

document.getElementById("btn-run-m1").addEventListener("click", async () => {
  const pid = document.getElementById("m1-project-selector").value;
  if (!pid) return toast("请先选择一个已完成 M0 冻结的项目", true);
  const btn = document.getElementById("btn-run-m1");
  btn.disabled = true;
  btn.textContent = "⏳ 正在执行 M1 张力评分、稀疏唤醒 T3 与问题界定...";
  try {
    const entryReason = document.getElementById("m1-entry-reason").value;
    const infeasRaw = document.getElementById("m1-infeasible-channels").value.trim();
    const infeasibleChannels = infeasRaw ? infeasRaw.split(/[,，]/).map((s) => s.trim()).filter(Boolean) : [];
    const topK = Number(document.getElementById("m1-top-k").value || 4);
    const res = await apiJson(`/api/projects/${encodeURIComponent(pid)}/m1/frame`, {
      method: "POST",
      body: JSON.stringify({
        entry_reason: entryReason,
        infeasible_channels: infeasibleChannels,
        t3_top_k: topK,
      }),
    });
    toast(`M1 问题界定完成！生成 ${res.objective.objective_id}`);
    await loadM1Workbench(pid);
  } catch (err) {
    toast(err.message, true);
  } finally {
    btn.disabled = false;
    btn.textContent = "🎯 执行 M1 问题界定";
  }
});

async function loadM1Workbench(projectId) {
  const entryReason = document.getElementById("m1-entry-reason").value || "NORMAL_ADVANCE";
  const root = document.getElementById("m1-workspace");
  try {
    const data = await apiJson(
      `/api/projects/${encodeURIComponent(projectId)}/m1/candidates?entry_reason=${encodeURIComponent(entryReason)}`
    );
    if (!data.charter_locked) {
      root.innerHTML = `
        <div class="card" style="border-color: var(--amber);">
          <h3 style="color: var(--amber);">🔒 M1 门控拦截：T0 ResearchProgramCharter 尚未锁定</h3>
          <p>${escapeHtml(data.lock_error || "请先回到 M0 完成人机校准并点击 APPROVE 冻结 KB_v0。")}</p>
          <button class="btn btn-primary btn-sm" onclick="switchTab('m0')">返回 M0 完成校准</button>
        </div>`;
      return;
    }

    const candRows = data.candidates
      .map(
        (c, i) => `
        <tr>
          <td>${i === 0 ? "★ " : ""}<span class="mono">${escapeHtml(c.subgraph_id)}</span></td>
          <td>${escapeHtml(c.title)}</td>
          <td><span class="badge badge-blue">${escapeHtml(c.kind)}</span></td>
          <td><span class="badge badge-purple">${escapeHtml(c.trigger_mode)}</span></td>
          <td>${c.tension.mean_u.toFixed(2)}</td>
          <td>${c.tension.mean_conflict.toFixed(2)}</td>
          <td>${c.tension.has_anomaly ? '<span class="badge badge-red">YES</span>' : "no"}</td>
          <td>${c.tension.n_stagnant}</td>
          <td><strong style="color:var(--green);">${c.tension.priority_score.toFixed(4)}</strong></td>
        </tr>`
      )
      .join("");

    const latestObj = data.objectives.length ? data.objectives[data.objectives.length - 1] : null;
    let objHtml = `<div class="card"><p class="section-sub">尚未生成 InquiryObjective。点击上方「🎯 执行 M1 问题界定」即可基于最高认知张力子图生成标准 M1→M2 交付对象。</p></div>`;

    if (latestObj) {
      const alertHtml = latestObj.t0_review_alert
        ? `<div class="conflict-box"><strong>🚨 T0 硬核复核警报（T0_REVIEW_ALERT）</strong><div>${escapeHtml(latestObj.t0_review_reason || "")}</div></div>`
        : "";
      const dataReqHtml = latestObj.human_data_request
        ? `<div class="conflict-box" style="border-color:var(--amber);background:rgba(251,191,36,0.08);"><strong>⚠️ 实证通道耗尽：请求人类补充数据</strong><div>${escapeHtml(latestObj.human_data_request.requested_data_description)}</div></div>`
        : "";
      const briefsHtml = latestObj.t3_evidence_briefs.length
        ? latestObj.t3_evidence_briefs
            .map(
              (b) => `
              <div class="route-box">
                <strong>[${escapeHtml(b.source_id)}] ${escapeHtml(b.title)}</strong> (${b.pub_year})
                <span class="badge badge-blue">${escapeHtml(b.grade)}</span>
                <span class="badge badge-purple mono">PPR=${b.ppr_score.toFixed(2)} · ESS=${b.ess_single.toFixed(2)}</span>
                <div style="font-size:12px;color:var(--muted);margin-top:4px;">${escapeHtml((b.matched_triples || []).join(" | "))}</div>
              </div>`
            )
            .join("")
        : `<p class="section-sub">${escapeHtml(latestObj.t3_awakening.reason)}</p>`;

      objHtml = `
        <div class="card" style="border-color: var(--primary);">
          <div class="row" style="justify-content:space-between;margin-bottom:8px;">
            <h3 style="margin:0;">📦 最新交付给 M2 的 InquiryObjective · <span class="mono">${escapeHtml(latestObj.objective_id)}</span></h3>
            <div class="row">
              <span class="badge badge-blue">第 ${latestObj.round_index} 轮</span>
              <span class="badge badge-green">${escapeHtml(latestObj.convergence_track)}</span>
              <span class="badge badge-purple">${escapeHtml(latestObj.entry_reason)}</span>
              <button class="btn btn-primary btn-sm" onclick="switchTab('m2')">➡️ 进入 M2 预注册假设</button>
            </div>
          </div>
          ${alertHtml}
          ${dataReqHtml}
          <div class="route-box">
            <strong>本轮科学子问题（Problem Statement）：</strong>
            <div style="margin-top:4px;font-size:14px;color:#fff;">${escapeHtml(latestObj.problem_statement)}</div>
            <div style="margin-top:6px;font-size:12px;color:var(--muted);">立题依据：${escapeHtml(latestObj.framing_rationale)}</div>
          </div>
          <div class="grid-2" style="margin-top:10px;">
            <div>
              <h4>最小充分子图（经防幻觉校验）</h4>
              <div class="mermaid-box"><div class="mermaid" id="m1-mermaid">${escapeHtml(latestObj.minimal_subgraph_mermaid)}</div></div>
              <div class="mono" style="color:var(--muted);">
                节点: [${escapeHtml(latestObj.minimal_sufficient_node_ids.join(", "))}]<br/>
                疑似调节/混杂线索: [${escapeHtml((latestObj.suspected_latent_moderators || []).join(", ") || "无")}]<br/>
                授权通道: [${escapeHtml((latestObj.allowed_empirical_channels || []).join(", ") || "无")}] · 推荐: <strong>${escapeHtml(latestObj.recommended_channel || "需人工补充")}</strong><br/>
                Objective Hash: ${escapeHtml(latestObj.objective_hash)}
              </div>
            </div>
            <div>
              <h4>按需稀疏唤醒的 T3 证据卡片（硬限 3–5 条，实召 ${latestObj.t3_evidence_briefs.length} 条）</h4>
              <div style="font-size:12px;color:var(--muted);margin-bottom:6px;">${escapeHtml(latestObj.t3_awakening.reason)}</div>
              ${briefsHtml}
            </div>
          </div>
        </div>`;
    }

    root.innerHTML = `
      <div class="card">
        <h3>📊 候选局部子图认知张力排行榜（确定性 Priority(g)）</h3>
        <table>
          <thead><tr><th>Subgraph ID</th><th>标题</th><th>类型</th><th>触发模式</th><th>ū</th><th>Conflict</th><th>Anom</th><th>Stag</th><th>Priority(g)</th></tr></thead>
          <tbody>${candRows}</tbody>
        </table>
      </div>
      ${objHtml}
    `;

    if (window.mermaid && document.getElementById("m1-mermaid")) {
      try {
        await window.mermaid.run({ nodes: [document.getElementById("m1-mermaid")] });
      } catch (_) {}
    }
  } catch (err) {
    root.innerHTML = `<div class="card"><span class="status-err">${escapeHtml(err.message)}</span></div>`;
  }
}

// ============================================================
// TAB 4: M2 Competing Hypotheses & Immutable Preregistration
// ============================================================
document.getElementById("btn-load-m2").addEventListener("click", () => {
  const pid = document.getElementById("m2-project-selector").value;
  if (pid) loadM2Workbench(pid);
});

document.getElementById("m2-project-selector").addEventListener("change", (e) => {
  if (e.target.value) {
    appState.currentProjectId = e.target.value;
    loadM2Workbench(e.target.value);
  }
});

document.getElementById("btn-run-m2").addEventListener("click", async () => {
  const pid = document.getElementById("m2-project-selector").value;
  if (!pid) return toast("请先选择项目", true);
  const btn = document.getElementById("btn-run-m2");
  btn.disabled = true;
  btn.textContent = "⏳ 正在生成模型代码、执行无网沙盒自检、去重、匿名反方审查并锁 SHA-256...";
  try {
    const objId = document.getElementById("m2-objective-selector").value || null;
    const res = await apiJson(`/api/projects/${encodeURIComponent(pid)}/m2/propose`, {
      method: "POST",
      body: JSON.stringify({
        objective_id: objId,
        tau_sim: Number(document.getElementById("m2-tau-sim").value || 0.88),
        tau_pred: Number(document.getElementById("m2-tau-pred").value || 0.05),
        enable_adversary: true,
      }),
    });
    toast(`M2 预注册锁定成功：${res.package.hypothesis_set.hypothesis_set_id}`);
    await loadM2Workbench(pid);
  } catch (err) {
    toast(err.message, true);
  } finally {
    btn.disabled = false;
    btn.textContent = "🧪 生成竞争假设并锁定 SHA-256 预注册";
  }
});

async function loadM2Workbench(projectId) {
  const root = document.getElementById("m2-workspace");
  try {
    const data = await apiJson(`/api/projects/${encodeURIComponent(projectId)}/m2`);
    const objSel = document.getElementById("m2-objective-selector");
    objSel.innerHTML = data.objectives.length
      ? data.objectives
          .slice()
          .reverse()
          .map(
            (o) =>
              `<option value="${escapeHtml(o.objective_id)}">R${o.round_index} · ${escapeHtml(o.objective_id)} · ${escapeHtml(o.selected_subgraph_title.slice(0, 24))}</option>`
          )
          .join("")
      : `<option value="">（请先在 M1 生成 InquiryObjective）</option>`;

    if (!data.has_objectives) {
      root.innerHTML = `
        <div class="card" style="border-color: var(--amber);">
          <h3 style="color: var(--amber);">🔒 M2 门控拦截：尚未生成 M1 InquiryObjective</h3>
          <p>请先进入 M1 问题界定锁定局部子问题与稀疏 T3 证据，再进入 M2 预注册竞争假设。</p>
          <button class="btn btn-primary btn-sm" onclick="switchTab('m1')">前往 M1 问题界定</button>
        </div>`;
      return;
    }

    if (!data.hypothesis_sets.length) {
      root.innerHTML = `<div class="card"><p class="section-sub">尚未有已预注册的竞争假设群。点击上方按钮即可生成 H0 + 互斥机理假设并锁定 SHA-256。</p></div>`;
      return;
    }

    const latest = data.hypothesis_sets[data.hypothesis_sets.length - 1];
    const crit = latest.critique_summary || {};
    const dedup = latest.dedup_summary || {};

    const hypCards = latest.competing_hypotheses
      .map((h) => {
        const isNull = h.role === "NULL_BASELINE";
        const code = data.model_codes[h.model_program_ref] || "";
        const preds = (h.falsifiable_predictions || [])
          .map((p) => `<li><strong>${escapeHtml(p.metric)}</strong>: ${escapeHtml(p.severe_falsification_rule)}</li>`)
          .join("");
        return `
          <div class="provider-card" style="border-color:${isNull ? "var(--amber)" : "var(--primary)"};">
            <div class="provider-header">
              <div class="row">
                <strong>${escapeHtml(h.hid)}</strong>
                <span class="badge ${isNull ? "badge-amber" : "badge-blue"}">${escapeHtml(h.role)}</span>
                <span class="badge badge-green">先验权重 P(H) = ${(h.prior_weight * 100).toFixed(1)}%</span>
                <span class="badge badge-purple mono">探针分布: [${(h.probe_predictive_dist || []).map((x) => x.toFixed(2)).join(", ")}]</span>
              </div>
              <span class="mono" style="color:var(--muted);">${escapeHtml((h.program_sha256 || "").slice(0, 22))}...</span>
            </div>
            <p style="margin:4px 0 8px;">${escapeHtml(h.summary)}</p>
            <div class="grid-2" style="font-size:12px;">
              <div><strong>严苛可证伪预测：</strong><ul style="margin:4px 0;padding-left:18px;">${preds || "<li>无</li>"}</ul></div>
              <div>
                <strong>辅助假设：</strong>${escapeHtml((h.auxiliary_assumptions || []).join("；") || "无")}<br/>
                <strong>基准边缘分布：</strong><span class="mono">${escapeHtml(JSON.stringify(h.baseline_marginals || {}))}</span>
              </div>
            </div>
            <details style="margin-top:8px;">
              <summary style="cursor:pointer;color:var(--primary);font-size:12px;">查看无网沙盒自检通过的前向模型源码 (${escapeHtml(h.model_program_ref)})</summary>
              <pre class="pre-box mono" style="margin-top:6px;">${escapeHtml(code)}</pre>
            </details>
          </div>`;
      })
      .join("");

    const jsMatrix = dedup.pairwise_js_matrix || {};
    const hids = Object.keys(jsMatrix);
    const jsTable = hids.length
      ? `<table><thead><tr><th>JS (bits)</th>${hids.map((id) => `<th class="mono">${escapeHtml(id)}</th>`).join("")}</tr></thead><tbody>` +
        hids
          .map(
            (r) =>
              `<tr><td class="mono"><strong>${escapeHtml(r)}</strong></td>${hids.map((c) => `<td>${Number(jsMatrix[r]?.[c] ?? 0).toFixed(4)}</td>`).join("")}</tr>`
          )
          .join("") +
        `</tbody></table>`
      : "";

    const findingsHtml = (crit.findings || []).length
      ? (crit.findings || [])
          .map(
            (f) =>
              `<div class="route-box"><strong>[${escapeHtml(f.candidate_alias)}] ${escapeHtml(f.category)} (${escapeHtml(f.severity)})</strong><div>${escapeHtml(f.message)}</div><div style="font-size:12px;color:var(--green);">建议：${escapeHtml(f.suggestion)}</div></div>`
          )
          .join("")
      : `<p class="section-sub">无重大问题。</p>`;

    root.innerHTML = `
      <div class="card" style="border-color: var(--green);">
        <div class="row" style="justify-content:space-between;">
          <h3 style="margin:0;color:var(--green);">🔒 T2 不可变预注册锁：${escapeHtml(latest.hypothesis_set_id)}</h3>
          <span class="badge badge-purple">历史预注册版本数：${data.hypothesis_sets.length}</span>
        </div>
        <div class="mono" style="margin-top:8px;color:#cbd5e1;">
          Preregistration Hash: <strong>${escapeHtml(latest.preregistration_hash)}</strong><br/>
          Parent Objective: ${escapeHtml(latest.parent_objective_id || "-")} · Supersedes: ${escapeHtml(latest.supersedes_id || "首版")}
        </div>
      </div>
      <div class="card">
        <h3>互斥竞争假设群（独立 H0 + 竞争机理 + 沙盒通过模型）</h3>
        ${hypCards}
      </div>
      <div class="grid-2">
        <div class="card">
          <h3>先验偏移去重与组内探针 JS 散度矩阵</h3>
          <div style="margin-bottom:8px;">状态：<span class="badge ${dedup.all_passed ? "badge-green" : "badge-red"}">${dedup.all_passed ? "PASSED" : "REJECTED"}</span></div>
          ${jsTable}
        </div>
        <div class="card">
          <h3>洁净上下文匿名反方审查报告</h3>
          <div style="margin-bottom:8px;">结论：<span class="badge badge-blue">${escapeHtml(crit.verdict || "N/A")}</span> · ${escapeHtml(crit.summary || "")}</div>
          ${findingsHtml}
        </div>
      </div>
    `;
  } catch (err) {
    root.innerHTML = `<div class="card"><span class="status-err">${escapeHtml(err.message)}</span></div>`;
  }
}

// ============================================================
// TAB 5: M3-M5 Inner-Loop Empirical Discovery Workbench
// ============================================================
document.getElementById("btn-load-loop").addEventListener("click", () => {
  const pid = document.getElementById("loop-project-selector").value;
  if (pid) loadInnerLoopWorkbench(pid);
});
document.getElementById("loop-project-selector").addEventListener("change", (e) => {
  if (e.target.value) {
    appState.currentProjectId = e.target.value;
    loadInnerLoopWorkbench(e.target.value);
  }
});

document.getElementById("btn-run-loop").addEventListener("click", async () => {
  const pid = document.getElementById("loop-project-selector").value;
  if (!pid) return toast("请先选择一个已完成 M0 冻结的项目", true);
  const btn = document.getElementById("btn-run-loop");
  btn.disabled = true;
  btn.textContent = "⏳ 正在运行 M1→M2→M3 BOED→M4 隔离执行→M5 盲审与五态判决...";
  try {
    const res = await apiJson(`/api/projects/${encodeURIComponent(pid)}/inner-loop/run`, {
      method: "POST",
      body: JSON.stringify({
        initial_budget: Number(document.getElementById("loop-budget").value || 60),
        max_iterations: Number(document.getElementById("loop-max-iter").value || 3),
        target_ri_width: Number(document.getElementById("loop-target-width").value || 0.12),
      }),
    });
    toast(`内环完成！终态判决：${res.summary.final_verdict}（共 ${res.summary.total_iterations} 轮）`);
    await loadInnerLoopWorkbench(pid);
  } catch (err) {
    toast(err.message, true);
  } finally {
    btn.disabled = false;
    btn.textContent = "⚡ 一键运行 M1→M5 内环闭环";
  }
});

async function loadInnerLoopWorkbench(projectId) {
  const root = document.getElementById("loop-workspace");
  try {
    const data = await apiJson(`/api/projects/${encodeURIComponent(projectId)}/inner-loop`);
    if (!data.audits.length && !data.protocols.length) {
      root.innerHTML = `<div class="card"><p class="section-sub">尚未有 M3–M5 实证闭环记录。点击上方「⚡ 一键运行 M1→M5 内环闭环」即可自动执行全流程。</p></div>`;
      return;
    }
    const latestProto = data.protocols[data.protocols.length - 1];
    const latestTel = data.telemetry[data.telemetry.length - 1];
    const latestAud = data.audits[data.audits.length - 1];

    const m3Rows = (latestProto?.all_scored_candidates || [])
      .map(
        (s, idx) =>
          `<tr><td>${idx === 0 ? "★ " : ""}${escapeHtml(s.candidate.title)}</td><td class="mono">${escapeHtml(s.candidate.channel)}</td><td>${s.candidate.cost}</td><td>${s.eig_model_bits.toFixed(4)}</td><td>${s.eig_param_bits.toFixed(4)}</td><td><strong style="color:var(--green);">${s.normalized_utility.toFixed(4)}</strong></td></tr>`
      )
      .join("");

    const riRows = (latestTel?.ri_estimates || [])
      .map(
        (r) =>
          `<tr><td><strong>${escapeHtml(r.factor_name)}</strong></td><td><strong>${(r.mean_ri * 100).toFixed(1)}%</strong></td><td class="mono">[${(r.hdi_low * 100).toFixed(1)}%, ${(r.hdi_high * 100).toFixed(1)}%]</td><td>${(r.hdi_width * 100).toFixed(1)}%</td></tr>`
      )
      .join("");

    const claimRows = (latestAud?.blind_audit?.verdicts || [])
      .map(
        (v) =>
          `<tr><td class="mono">${escapeHtml(v.claim_id)}</td><td>${escapeHtml(v.claim_text)}</td><td><span class="badge ${v.status === "SUPPORTED" ? "badge-green" : "badge-red"}">${escapeHtml(v.status)}</span></td><td class="mono">${escapeHtml(v.cited_metric_key)}</td></tr>`
      )
      .join("");

    root.innerHTML = `
      ${
        latestAud
          ? `<div class="card" style="border-color: var(--green);">
              <div class="row" style="justify-content:space-between;">
                <h3 style="margin:0;color:var(--green);">🏁 M5 五态认知判决：${escapeHtml(latestAud.verdict)}</h3>
                <div class="row">
                  <span class="badge badge-blue">路由：${escapeHtml(latestAud.next_route)}</span>
                  <span class="badge badge-purple">Realized KL: ${latestAud.realized_kl_bits.toFixed(3)} bits</span>
                  <span class="badge badge-green">ACE 更新 T1: ${latestAud.ace_ops_applied_count} 步</span>
                </div>
              </div>
              <div class="mono" style="margin-top:8px;color:#cbd5e1;">
                后验概率 P(H|D): ${escapeHtml(JSON.stringify(latestAud.posterior_probs))} · BF(best vs H0) = ${latestAud.bf_best_vs_null} · BF(best vs 2nd) = ${latestAud.bf_best_vs_second}
              </div>
            </div>`
          : ""
      }
      <div class="grid-2">
        <div class="card">
          <h3>M3 双轨 BOED 实证方案选优</h3>
          <table><thead><tr><th>候选方案</th><th>通道</th><th>成本</th><th>EIG_model</th><th>EIG_param</th><th>效用 U(ξ)</th></tr></thead><tbody>${m3Rows}</tbody></table>
        </div>
        <div class="card">
          <h3>M4 宿主签名实证结果 · 因素占比 RI 与 95% HDI</h3>
          <div class="mono" style="font-size:11px;color:var(--muted);margin-bottom:6px;">Host Signature: ${escapeHtml((latestTel?.host_signature_hash || "").slice(0, 32))}... · Train/Holdout: ${latestTel?.n_train ?? 0}/${latestTel?.n_holdout ?? 0}</div>
          <table><thead><tr><th>影响因素</th><th>后验均值 RI</th><th>95% HDI</th><th>区间宽度</th></tr></thead><tbody>${riRows}</tbody></table>
        </div>
      </div>
      <div class="card">
        <h3>M5 独立单主张洁净上下文盲审报告（状态：${latestAud?.blind_audit?.all_passed ? "100% PASSED" : "REJECTED"}）</h3>
        <table><thead><tr><th>ID</th><th>原子主张</th><th>盲审判定</th><th>引用统计键</th></tr></thead><tbody>${claimRows}</tbody></table>
      </div>
    `;
  } catch (err) {
    root.innerHTML = `<div class="card"><span class="status-err">${escapeHtml(err.message)}</span></div>`;
  }
}

// ============================================================
// TAB 6: M6 Outer-Loop Meta-Evolution Workbench
// ============================================================
document.getElementById("btn-load-m6").addEventListener("click", () => loadM6Workbench());
document.getElementById("btn-run-m6").addEventListener("click", async () => {
  const blockId = document.getElementById("m6-block-selector").value;
  if (!blockId) return toast("请先选择目标 # EVOLVE-BLOCK", true);
  const btn = document.getElementById("btn-run-m6");
  btn.disabled = true;
  btn.textContent = "⏳ 正在执行 HGM 支系选父、策略变异与双集零退化 Bootstrap 门控...";
  try {
    const res = await apiJson("/api/m6/epoch", {
      method: "POST",
      body: JSON.stringify({ target_block_id: blockId, demo_mode: true }),
    });
    const r = res.result;
    toast(
      r.promoted_to_registry
        ? `M6 进化晋升成功！${r.target_block_id} 升级至 v${r.new_registry_version}`
        : `M6 候选被双集零退化门控拦截：${r.gate_report.rejection_reasons.join("; ")}`,
      !r.promoted_to_registry
    );
    await loadM6Workbench(r);
  } catch (err) {
    toast(err.message, true);
  } finally {
    btn.disabled = false;
    btn.textContent = "🧬 执行一轮 M6 纪元进化";
  }
});

async function loadM6Workbench(lastEpoch = null) {
  const root = document.getElementById("m6-workspace");
  try {
    const data = await apiJson("/api/m6/status");
    const sel = document.getElementById("m6-block-selector");
    const curVal = sel.value;
    sel.innerHTML = data.evolve_blocks.length
      ? data.evolve_blocks
          .map((b) => `<option value="${escapeHtml(b.block_id)}">${escapeHtml(b.block_id)} (v${b.version} · ${escapeHtml(b.module)})</option>`)
          .join("")
      : `<option value="">（尚无已注册 # EVOLVE-BLOCK，请先运行一次 M0）</option>`;
    if (curVal && data.evolve_blocks.some((b) => b.block_id === curVal)) sel.value = curVal;

    const epochHtml = lastEpoch
      ? `<div class="card" style="border-color:${lastEpoch.promoted_to_registry ? "var(--green)" : "var(--red)"};">
          <h3>最新纪元门控结果 (${escapeHtml(lastEpoch.epoch_id)})：${lastEpoch.promoted_to_registry ? "✅ PASSED 晋升至 v" + lastEpoch.new_registry_version : "❌ REJECTED"}</h3>
          <div class="mono">D_in 平均提升: ${lastEpoch.gate_report.d_in_mean_delta >= 0 ? "+" : ""}${lastEpoch.gate_report.d_in_mean_delta.toFixed(4)} (95% CI: [${lastEpoch.gate_report.d_in_ci95_low.toFixed(4)}, ${lastEpoch.gate_report.d_in_ci95_high.toFixed(4)}]) · 安全拦截率: ${(lastEpoch.gate_report.unsigned_log_intercept_rate * 100).toFixed(0)}%</div>
          <p style="margin:6px 0 0;font-size:13px;">变异理由：${escapeHtml(lastEpoch.rationale)}</p>
        </div>`
      : "";

    const blockRows = data.evolve_blocks
      .map(
        (b) =>
          `<tr><td class="mono">${escapeHtml(b.block_id)}</td><td><span class="badge badge-blue">${escapeHtml(b.module)}</span></td><td>v${b.version}</td><td class="mono">${escapeHtml(b.content_hash.slice(0, 22))}...</td><td>${escapeHtml(b.content.slice(0, 72))}...</td></tr>`
      )
      .join("");

    const diffRows = data.m0_alignment_diffs
      .map(
        (d) =>
          `<tr><td class="mono">${escapeHtml(d.project_id)}</td><td><strong>${d.alignment_f1}</strong></td><td>${d.revision_rounds}</td><td>${escapeHtml((d.v_add || []).join(", ") || "-")}</td><td>${escapeHtml((d.v_merge || []).map((m) => m.merged_into).join(", ") || "-")}</td></tr>`
      )
      .join("");

    root.innerHTML = `
      ${epochHtml}
      <div class="card">
        <h3>可进化策略表面（# EVOLVE-BLOCK 注册表 · 仅 M6 可写）</h3>
        <table><thead><tr><th>Block ID</th><th>模块</th><th>版本</th><th>Hash</th><th>内容预览</th></tr></thead><tbody>${blockRows || "<tr><td colspan='5'>暂无</td></tr>"}</tbody></table>
      </div>
      <div class="card">
        <h3>沉淀的 M0_Alignment_Diff 人类校准反馈信号</h3>
        <table><thead><tr><th>Project ID</th><th>M0_Alignment_F1</th><th>修订轮数</th><th>新增变量</th><th>合并变量</th></tr></thead><tbody>${diffRows || "<tr><td colspan='5'>暂无校准信号</td></tr>"}</tbody></table>
      </div>
    `;
  } catch (err) {
    root.innerHTML = `<div class="card"><span class="status-err">${escapeHtml(err.message)}</span></div>`;
  }
}

// ============================================================
// TAB 7: KB Inspector, Bitemporal Replay & HippoRAG-2 Recall
// ============================================================
document.getElementById("btn-load-kb").addEventListener("click", () => {
  const pid = document.getElementById("kb-project-selector").value;
  if (pid) loadKBInspector(pid);
});

async function loadKBInspector(projectId, upToSeq = null) {
  const qs = upToSeq ? `?t1_up_to_seq=${upToSeq}` : "";
  const data = await apiJson(`/api/projects/${encodeURIComponent(projectId)}/kb${qs}`);
  const root = document.getElementById("kb-workspace");

  const ok = data.ledger_integrity.ok;
  const timelineOpts = data.t1_timeline
    .map(
      (e) =>
        `<option value="${e.seq}" ${data.t1_replayed_seq === e.seq ? "selected" : ""}>seq #${e.seq} · ${escapeHtml(e.actor_role)} · ${escapeHtml(e.event_type)}</option>`
    )
    .join("");

  root.innerHTML = `
    <div class="card" style="border-color:${ok ? "var(--green)" : "var(--red)"};">
      <div class="row" style="justify-content:space-between;">
        <div>
          <strong>${ok ? "🔒 不可变哈希链完整性校验：PASS" : "🚨 哈希链被篡改！"}</strong>
          <span class="mono" style="margin-left:10px;color:var(--muted);">总事件数：${data.ledger_integrity.total_events} · Head: ${escapeHtml(data.ledger_integrity.head_hash.slice(0, 24))}...</span>
        </div>
        <span class="badge ${data.t0.locked ? "badge-green" : "badge-amber"}">T0 ${data.t0.locked ? "已锁定 (LOCKED)" : "草案 (DRAFT)"}</span>
      </div>
    </div>

    <div class="card">
      <div class="row" style="justify-content:space-between;margin-bottom:10px;">
        <h3 style="margin:0;">T1 实证因果图 · 双时态事件回放</h3>
        <div class="row">
          <label style="margin:0;">回放至历史事件：</label>
          <select id="kb-seq-select" style="width:320px;">${timelineOpts}</select>
        </div>
      </div>
      <div class="mermaid-box"><div class="mermaid" id="kb-mermaid">${escapeHtml(data.t1.mermaid)}</div></div>
      <div class="mono" style="color:var(--muted);">活跃节点：${data.t1.active_nodes.length} · 活跃边：${data.t1.active_edges.length} · 参数占比簇：${data.t1.active_clusters.length}</div>
    </div>

    <div class="card">
      <h3>T3 外部文献冷池 · HippoRAG-2 PPR 稀疏按需召回测试（文献总数：${data.t3.sources.length}）</h3>
      <div class="row" style="margin-bottom:10px;">
        <input type="text" id="t3-recall-query" class="grow" value="网约车 私家车 电价 异质性" placeholder="输入检索问题测试 HippoRAG-2 实体-段落图 PPR 稀疏召回..." />
        <button class="btn btn-primary btn-sm" onclick="runT3Recall('${escapeHtml(projectId)}')">🔍 执行稀疏 Top-5 召回</button>
      </div>
      <div id="t3-recall-results"></div>
    </div>
  `;

  document.getElementById("kb-seq-select")?.addEventListener("change", (e) => {
    loadKBInspector(projectId, Number(e.target.value));
  });

  if (window.mermaid) {
    try {
      await window.mermaid.run({ nodes: [document.getElementById("kb-mermaid")] });
    } catch (_) {}
  }
}

window.runT3Recall = async function (projectId) {
  const q = document.getElementById("t3-recall-query").value.trim();
  if (!q) return;
  const out = document.getElementById("t3-recall-results");
  out.textContent = "召回中...";
  try {
    const res = await apiJson(`/api/projects/${encodeURIComponent(projectId)}/t3/recall`, {
      method: "POST",
      body: JSON.stringify({ query: q, top_k: 5 }),
    });
    if (!res.results.length) {
      out.innerHTML = `<p class="section-sub">无匹配结果</p>`;
      return;
    }
    out.innerHTML = res.results
      .map(
        (r, i) => `
        <div class="route-box">
          <strong>#${i + 1} ${escapeHtml(r.source.title)}</strong>
          <span class="badge badge-blue">总分 ${r.score.toFixed(3)}</span>
          <span class="badge badge-purple mono">PPR=${r.score_breakdown.ppr} · Lex=${r.score_breakdown.lexical} · GRADE=${r.score_breakdown.grade_bonus}</span>
          <div style="font-size:12px;color:var(--muted);margin-top:4px;">${escapeHtml(r.source.abstract_summary)}</div>
        </div>`
      )
      .join("");
  } catch (err) {
    out.innerHTML = `<span class="status-err">${escapeHtml(err.message)}</span>`;
  }
};

// Boot
(async function init() {
  try {
    await loadSettings();
    await refreshProjects();
    if (appState.currentProjectId) {
      await loadProjectM0(appState.currentProjectId);
    }
  } catch (err) {
    toast(`初始化失败: ${err.message}`, true);
  }
})();
