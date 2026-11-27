/* Scientific RSI V2.0 — Interactive Knowledge Base & Research Studio */
(() => {
  "use strict";

  // ==================== GLOBAL STATE ====================
  const state = {
    view: "welcome", // welcome | kb | hag | discovery | system
    kbTab: "t1", // t1 | t0 | t2 | t3
    sysTab: "models", // models | m6
    drawerTab: "copilot", // copilot | inspector
    projects: [],
    currentProjectId: null,
    kbData: null,
    m0Data: null,
    m6Data: null,
    settingsData: null,
    roleDescriptions: [],
    frozenAnchorSummary: "",
    // Interactive T1 graph state
    graphPositions: {},
    graphZoom: 1.0,
    selectedElement: null, // { type: 'node' | 'edge', id: string }
    // T3 filters & search
    t3GradeFilter: "ALL",
    t3RecallHits: null,
    t3HighlightId: null,
    // HAG staged edits
    hagDraft: {
      selectedSlots: {},
      addVariables: [],
      removeVariableIds: [],
      mergeInstructions: [],
      banSourceIds: [],
    },
    // Copilot chat history per project
    chatByProject: {},
  };

  // ==================== UTILITIES ====================
  function $(id) {
    return document.getElementById(id);
  }

  function escapeHtml(str) {
    if (str === null || str === undefined) return "";
    return String(str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  let studyNames = ResearchLabels.create();
  function rebuildStudyNames() {
    const kb = state.kbData, cards = state.m0Data?.calibration_package;
    studyNames = ResearchLabels.create({
      nodes: [...(cards?.card3_t1?.nodes || []), ...(kb?.t1?.active_nodes || [])],
      sources: kb?.t3?.sources || cards?.card5_t3?.sources || [],
      definitions: kb?.t0?.definitions || cards?.card2_t0?.operational_definitions || [],
      sets: kb?.t2?.hypothesis_sets || [], datasets: kb?.vault || [],
    });
    (cards?.card1_scope?.ambiguity_slots || []).forEach(slot => studyNames.add(slot.slot_id, slot.question));
  }
  // Only use this for visible study text. Form values, file names and formulas keep their contracts.
  const studyText = (value, fallback) => escapeHtml(studyNames.label(value, fallback));

  function toast(msg, isError = false) {
    const el = $("toast");
    el.textContent = msg;
    el.className = isError ? "toast toast-err" : "toast";
    el.style.display = "block";
    clearTimeout(toast._timer);
    toast._timer = setTimeout(() => {
      el.style.display = "none";
    }, 3800);
  }

  async function api(url, options = {}) {
    const opts = { ...options };
    if (opts.body && !(opts.body instanceof FormData) && typeof opts.body === "object") {
      opts.headers = { "Content-Type": "application/json", ...(opts.headers || {}) };
      opts.body = JSON.stringify(opts.body);
    }
    const resp = await fetch(url, opts);
    const data = await resp.json().catch(() => ({}));
    if (!resp.ok) {
      const detail = data.detail || data.error;
      throw new Error(Array.isArray(detail) ? detail.map(x=>[x.loc?.slice(1).join("."), x.msg].filter(Boolean).join(" ")).join("；") : detail || `请求失败 (${resp.status})`);
    }
    return data;
  }

  function renderSimpleMarkdown(md) {
    if (!md) return "";
    const lines = escapeHtml(md).split("\n");
    const out = [];
    let inList = false;
    for (const raw of lines) {
      let line = raw
        .replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>")
        .replace(/`([^`]+)`/g, "<code>$1</code>");
      if (line.startsWith("### ")) {
        if (inList) { out.push("</ul>"); inList = false; }
        out.push(`<h4>${line.slice(4)}</h4>`);
      } else if (line.startsWith("## ")) {
        if (inList) { out.push("</ul>"); inList = false; }
        out.push(`<h3>${line.slice(3)}</h3>`);
      } else if (/^\s*[-*]\s+/.test(line)) {
        if (!inList) { out.push("<ul>"); inList = true; }
        out.push(`<li>${line.replace(/^\s*[-*]\s+/, "")}</li>`);
      } else if (/^\s*\d+\.\s+/.test(line)) {
        if (!inList) { out.push("<ul>"); inList = true; }
        out.push(`<li>${line.replace(/^\s*\d+\.\s+/, "")}</li>`);
      } else if (line.trim() === "") {
        if (inList) { out.push("</ul>"); inList = false; }
      } else {
        if (inList) { out.push("</ul>"); inList = false; }
        out.push(`<p style="margin:4px 0;">${line}</p>`);
      }
    }
    if (inList) out.push("</ul>");
    return out.join("");
  }

  const GRADE_LABELS = {
    SYSTEMATIC_REVIEW_RCT_DCE: { text: "顶刊综述 / RCT / DCE", cls: "badge-green" },
    LARGE_OBSERVATIONAL_ECONOMETRIC: { text: "大样本计量研究", cls: "badge-blue" },
    SURVEY_INDUSTRY_REPORT: { text: "行业报告 / 问卷调研", cls: "badge-amber" },
    MEDIA_OPINION: { text: "媒体综述 / 观点", cls: "badge-slate" },
  };

  const ROLE_LABELS = {
    design: { text: "可控设计 (Design)", cls: "badge-green" },
    mechanism: { text: "中间机制 (Mechanism)", cls: "badge-blue" },
    regime: { text: "边界条件 (Regime)", cls: "badge-purple" },
    metric: { text: "目标指标 (Metric)", cls: "badge-teal" },
    outcome: { text: "目标因变量", cls: "badge-teal" },
    observable: { text: "可观测因子", cls: "badge-blue" },
    controllable: { text: "可控干预因子", cls: "badge-green" },
    latent_moderator: { text: "潜在调节/混杂", cls: "badge-purple" },
  };

  const STATUS_META = {
    SIMULATION_COMPLETE: { text: "仿真对照已完成" },
    CONVERGED_IN_SILICO: { text: "仿真已收敛 (IN_SILICO)", dot: "dot-blue", badge: "badge-blue" },
    AWAITING_DATA: { text: "待补充观测数据" },
    PARTIAL_RESULT: { text: "已有阶段结果" },
    LEGACY_RESULT: { text: "历史结果待核实" },
    CONVERGED: { text: "实证已收敛", dot: "dot-green", badge: "badge-green" },
    APPROVED_READY_FOR_M1: { text: "已锁版·待发现", dot: "dot-blue", badge: "badge-blue" },
    AWAITING_HAG: { text: "待人机校准", dot: "dot-amber", badge: "badge-amber" },
    STOPPED_WITH_REPORT: { text: "已出探索报告", dot: "dot-slate", badge: "badge-slate" },
  };

  const project = () => state.projects.find(p => p.project_id === state.currentProjectId);
  const titles = { welcome: "新建研究", discovery: "研究记录", hag: "研究校准", kb: "知识库", system: "设置与元进化" };
  const journal = createResearchJournal({ api, escapeHtml, renderMarkdown: renderSimpleMarkdown, currentProject: project, setView, syncProjects });
  const storeKey = "scientific-rsi.selected-project";
  function closeSidebar() {
    $("sidebar").classList.add("hidden-mobile");
    $("sidebar-scrim").hidden = true;
  }
  function setView(viewName, runId = null) {
    journal.pause();
    closeSidebar();
    if (viewName === "welcome") {
      state.currentProjectId = null;
      localStorage.removeItem(storeKey);
      if (location.hash) history.replaceState(null, "", location.pathname + location.search);
      renderSidebarProjects();
    }
    state.view = viewName;
    document.querySelectorAll(".nav-item").forEach(b => {
      b.classList.toggle("active", b.dataset.view === viewName);
      if(b.dataset.view === viewName) b.setAttribute("aria-current","page");
      else b.removeAttribute("aria-current");
    });
    document.querySelectorAll(".view-panel").forEach(p => p.classList.toggle("active", p.id === "view-" + viewName));
    $("stage-scroll").scrollTop = 0;
    $("right-drawer").classList.add("collapsed");
    updateHeader();
    if (viewName === "kb" && project()) loadKB(state.currentProjectId);
    if (viewName === "hag" && project()) loadM0(state.currentProjectId);
    if (viewName === "discovery" && project()) journal.open(state.currentProjectId, runId);
    if (viewName === "system") { loadSettings(); if(state.sysTab === "m6") loadM6(); }
    if (viewName === "welcome") $("welcome-query-input").focus();
  }

  function setKBTab(tab) {
    state.kbTab = tab;
    document.querySelectorAll("#kb-subtabs .subtab-btn").forEach((b) => {
      b.classList.toggle("active", b.dataset.kbtab === tab);
    });
    document.querySelectorAll(".kb-subpanel").forEach((p) => {
      p.classList.toggle("active", p.id === `kb-panel-${tab}`);
    });
  }

  function setDrawerTab(tab, ensureOpen = true) {
    state.drawerTab = tab;
    if (ensureOpen) {
      $("right-drawer").classList.remove("collapsed");
    }
    document.querySelectorAll(".drawer-tab").forEach((b) => {
      b.classList.toggle("active", b.dataset.dtab === tab);
    });
    document.querySelectorAll(".drawer-body").forEach((p) => {
      p.classList.toggle("active", p.id === `drawer-${tab}`);
    });
  }

  // ==================== PROJECTS LIST & SELECTION ====================
  async function syncProjects() {
    const data = await api("/api/projects");
    state.projects = data.projects || [];
    renderSidebarProjects();
    updateHeader();
  }
  async function loadProjects() {
    try {
      await syncProjects();
      const linked = new URLSearchParams(location.hash.slice(1)).get("project");
      const saved = linked || localStorage.getItem(storeKey);
      const first = state.projects.find(p=>p.project_id === saved) || state.projects.find(p=>!p.demo_mode);
      if(first) selectProject(first.project_id);
      else setView("welcome");
    } catch (err) {
      setView("welcome");
      $("sidebar-project-list").textContent = "无法读取项目。请刷新重试。";
      toast(err.message,true);
    }
  }
  function renderSidebarProjects() {
    const list = $("sidebar-project-list");
    const projectButton = p => {
      const current = p.project_id === state.currentProjectId;
      const status = p.latest_run?.status;
      const labels = {queued:"排队中", running:"进行中", failed:"运行失败", interrupted:"运行中断", needs_revision:"候选待修订"};
      const summary = reviewTimeoutLabel(p.latest_run) || labels[status] || STATUS_META[p.status]?.text || "研究项目";
      return '<button class="project-card-item '+(current?'active':'')+'" data-pid="'+escapeHtml(p.project_id)+'" '+(current?'aria-current="true"':'')+'><span class="proj-item-title">'+escapeHtml(p.query_raw||"未命名研究")+'</span><span class="proj-item-meta">'+escapeHtml(summary)+'</span></button>';
    };
    const live = state.projects.filter(p=>!p.demo_mode);
    const archive = state.projects.filter(p=>p.demo_mode);
    list.innerHTML = live.map(projectButton).join("") || '<p class="project-empty">暂无研究项目</p>';
    if(archive.length) list.innerHTML += '<details class="archive-projects" '+(project()?.demo_mode?'open':'')+'><summary>历史演示归档 ('+archive.length+')</summary>'+archive.map(projectButton).join("")+'</details>';
    list.querySelectorAll("[data-pid]").forEach(b=>b.onclick=()=>selectProject(b.dataset.pid));
  }
  function selectProject(id, runId = null) {
    state.currentProjectId = id;
    localStorage.setItem(storeKey,id);
    const fragment = "#project=" + encodeURIComponent(id);
    if (location.hash !== fragment) history.replaceState(null, "", fragment);
    state.selectedElement = state.t3RecallHits = state.t3HighlightId = state.kbData = state.m0Data = null;
    rebuildStudyNames();
    state.hagDraft = {selectedSlots:{},addVariables:[],removeVariableIds:[],mergeInstructions:[],banSourceIds:[]};
    state.graphPositions = {};
    $("hag-workspace").textContent = "正在读取校准记录…";
    renderSidebarProjects();
    renderCopilotChat();
    setView("discovery",runId);
  }
  function updateHeader() {
    const p=project(), name=titles[state.view] || "研究记录";
    $("header-view-label").textContent=name;
    $("header-project-title").textContent=p && ["discovery","hag","kb"].includes(state.view) ? (p.query_raw || name) : name;
    $("header-project-meta").textContent=p && ["discovery","hag","kb"].includes(state.view) ? name : "";
    $("btn-toggle-drawer").hidden=state.view!=="kb";
    $("header-anchor-seal").hidden=state.view!=="kb" || !state.kbData;
    document.querySelectorAll("#main-nav [data-view]").forEach(b=>{
      const wantsDocs = ["hag","kb"].includes(b.dataset.view);
      const preparing = !p?.charter_locked && p?.latest_run?.kind==="m0" && p.latest_run.status!=="completed";
      b.disabled = b.dataset.view!=="system" && (!p || (wantsDocs && preparing));
    });
  }
  async function startNewResearch(ev) {
    ev.preventDefault();
    const field=$("welcome-query-input"), btn=$("btn-welcome-start"), msg=$("welcome-error");
    const query=field.value.trim();
    if(!query) {field.focus();return;}
    btn.disabled=true;
    msg.hidden=true;
    try {
      const folder=$("welcome-workspace").value.trim();
      const body={kind:"m0",query_raw:query};
      if(folder) body.workspace_dir=folder;
      const {run}=await api("/api/runs",{method:"POST",body});
      await syncProjects();
      selectProject(run.project_id,run.run_id);
      field.value="";
      $("welcome-workspace").value="";
    } catch(err) {msg.textContent=err.message;msg.hidden=false;}
    finally {btn.disabled=false;}
  }

  // ==================== VIEW 1: KNOWLEDGE BASE STUDIO (T0-T3) ====================
  async function loadKB(projectId, upToSeq = null) {
    if (!projectId) return;
    try {
      const qs = upToSeq ? `?t1_up_to_seq=${encodeURIComponent(upToSeq)}` : "";
      const data = await api(`/api/projects/${encodeURIComponent(projectId)}/kb${qs}`);
      if (state.currentProjectId !== projectId) return;
      state.kbData = data;
      rebuildStudyNames();
      updateHeader();
      renderKBStudio();
    } catch (err) {
      toast(`加载知识库失败：${err.message}`, true);
    }
  }

  function renderKBStudio() {
    const kb = state.kbData;
    if (!kb) return;

    // Update top anchor seal
    const seal = $("header-anchor-seal");
    if (kb.ledger_integrity?.ok) {
      seal.className = "anchor-seal";
      $("header-seal-text").textContent = `SHA-256 账本完好 · ${kb.ledger_integrity.total_events} 事件`;
    } else {
      seal.className = "anchor-seal warn";
      $("header-seal-text").textContent = "账本完整性告警";
    }

    const activeSources = (kb.t3.sources || []).filter((s) => !(s.tags || []).includes("BANNED_BY_HUMAN"));
    const fullTextCount = activeSources.filter((s) => s.reading_depth === "FULL_TEXT").length;
    const openIssues = (kb.t2.issues || []).filter((i) => i.status === "OPEN");
    const v3Hyps = kb.t2.hypotheses || [];
    const openConflicts = (kb.t2.conflicts || []).filter((c) => !c.resolved);
    const openAnomalies = (kb.t2.anomalies || []).filter((a) => !a.resolved);
    const charterVer = kb.t0.charter?.version || 0;
    const snapCount = (kb.snapshots || []).length;

    // 1. Top 4-Tier KPI Ribbon (V3 CS-First)
    $("kb-ribbon").innerHTML = `
      <div class="kpi-tile kpi-t0" data-jump-kbtab="t0">
        <div class="kpi-head">
          <span>T0 研究起点与宪法</span>
          <span class="badge ${kb.t0.locked ? "badge-green" : "badge-amber"}">${kb.t0.locked ? `Charter v${charterVer}` : "草案待校准"}</span>
        </div>
        <div class="kpi-value">${(kb.t0.axioms || []).length} 公理 · ${(kb.t0.glossary || []).length} 统一术语</div>
        <div class="kpi-sub">${escapeHtml(kb.t0.scope?.scenario || kb.t0.scope?.population || "研究边界待定")}</div>
      </div>

      <div class="kpi-tile kpi-t1" data-jump-kbtab="t1">
        <div class="kpi-head">
          <span>T1 PAG 机制因果图</span>
          <span class="badge badge-teal">${kb.latest_audit ? "含实证更新" : "文献先验骨架"}</span>
        </div>
        <div class="kpi-value">${kb.t1.active_nodes.length} 节点 · ${kb.t1.active_edges.length} 因果边</div>
        <div class="kpi-sub">事件 #${kb.t1_replayed_seq || 0} · ${snapCount} 纪元快照</div>
      </div>

      <div class="kpi-tile kpi-t2" data-jump-kbtab="t2">
        <div class="kpi-head">
          <span>T2 议题与假说账本</span>
          <span class="badge ${openAnomalies.length ? "badge-red" : "badge-amber"}">${openIssues.length ? `${openIssues.length} 活跃议题` : `${openConflicts.length} 文献分歧`}</span>
        </div>
        <div class="kpi-value">${v3Hyps.length || (kb.t2.hypothesis_sets || []).length} 预注册假说${v3Hyps.length ? "卡" : "群"}</div>
        <div class="kpi-sub">${(kb.t2.hypothesis_sets || []).length} 组竞争对比 · ${openAnomalies.length} 范式异常</div>
      </div>

      <div class="kpi-tile kpi-t3" data-jump-kbtab="t3">
        <div class="kpi-head">
          <span>T3 文献精读与资产卷</span>
          <span class="badge badge-purple">${fullTextCount} 全文精读</span>
        </div>
        <div class="kpi-value">${activeSources.length} 论文卡 · ${(kb.vault || []).length} 资产卷</div>
        <div class="kpi-sub">${(kb.t3.public_datasets || []).length} 个公开数据集索引</div>
      </div>
    `;

    $("kb-ribbon").querySelectorAll(".kpi-tile").forEach((tile) => {
      tile.addEventListener("click", () => setKBTab(tile.dataset.jumpKbtab));
    });

    // 2. Render each tier panel
    renderT1GraphAndStats(kb);
    renderT0Panel(kb);
    renderT2Panel(kb);
    renderT3Panel(kb);

    // Refresh inspector if an element is selected
    if (state.selectedElement) {
      renderInspector();
    }
  }

  // -------------------- T1 INTERACTIVE SVG CAUSAL GRAPH --------------------
  function computeInitialLayout(nodes, width, height) {
    const outcomes = nodes.filter((n) => n.role === "outcome" || n.role === "metric");
    const moderators = nodes.filter((n) => n.role === "latent_moderator" || n.role === "regime");
    const designs = nodes.filter((n) => n.role === "design" || n.role === "controllable");
    const mechanisms = nodes.filter(
      (n) => !["outcome", "metric", "latent_moderator", "regime", "design", "controllable"].includes(n.role)
    );

    const pos = {};
    outcomes.forEach((n, i) => {
      pos[n.node_id] = {
        x: width - 140,
        y: ((i + 1) / (outcomes.length + 1)) * (height - 90) + 55,
      };
    });

    const topPad = moderators.length ? 110 : 48;
    const availH = height - topPad - 36;
    if (designs.length && mechanisms.length) {
      designs.forEach((n, i) => {
        pos[n.node_id] = { x: 135, y: topPad + ((i + 0.5) / designs.length) * availH };
      });
      mechanisms.forEach((n, i) => {
        pos[n.node_id] = { x: Math.round(width * 0.48), y: topPad + ((i + 0.5) / mechanisms.length) * availH };
      });
    } else {
      const factors = [...designs, ...mechanisms];
      const leftCount = Math.ceil(factors.length / 2);
      factors.forEach((n, i) => {
        const col = factors.length > 5 && i >= leftCount ? 1 : 0;
        const idxInCol = col === 0 ? i : i - leftCount;
        const totalInCol = col === 0 ? (factors.length > 5 ? leftCount : factors.length) : factors.length - leftCount;
        const x = factors.length > 5 ? (col === 0 ? 135 : 370) : 165;
        pos[n.node_id] = { x, y: topPad + ((idxInCol + 0.5) / Math.max(1, totalInCol)) * availH };
      });
    }

    moderators.forEach((n, i) => {
      const x = 180 + ((i + 0.5) / Math.max(1, moderators.length)) * (width - 360);
      pos[n.node_id] = { x, y: 52 };
    });

    return pos;
  }

  function renderT1GraphAndStats(kb) {
    const svg = $("t1-svg-canvas");
    const nodes = kb.t1.active_nodes || [];
    const edges = kb.t1.active_edges || [];
    const width = Math.max(760, $("t1-svg-viewport").clientWidth || 860);
    const height = 440;

    // Ensure every active node has a position
    const defaults = computeInitialLayout(nodes, width, height);
    for (const n of nodes) {
      if (!state.graphPositions[n.node_id]) {
        state.graphPositions[n.node_id] = defaults[n.node_id] || { x: width / 2, y: height / 2 };
      }
    }

    const ns = "http://www.w3.org/2000/svg";
    svg.setAttribute("viewBox", `0 0 ${width} ${height}`);
    svg.innerHTML = "";

    // Defs for PAG arrowheads and circle endpoints
    const defs = document.createElementNS(ns, "defs");
    defs.innerHTML = `
      <marker id="arrow-green" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
        <path d="M 0 1 L 10 5 L 0 9 z" fill="#059669"></path>
      </marker>
      <marker id="arrow-amber" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
        <path d="M 0 1 L 10 5 L 0 9 z" fill="#d97706"></path>
      </marker>
      <marker id="arrow-indigo" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
        <path d="M 0 1 L 10 5 L 0 9 z" fill="#6366f1"></path>
      </marker>
      <marker id="circle-end" viewBox="0 0 10 10" refX="5" refY="5" markerWidth="7" markerHeight="7" orient="auto">
        <circle cx="5" cy="5" r="3.4" fill="#ffffff" stroke="#475569" stroke-width="1.8"></circle>
      </marker>
    `;
    svg.appendChild(defs);

    const rootG = document.createElementNS(ns, "g");
    const cx = width / 2;
    const cy = height / 2;
    rootG.setAttribute(
      "transform",
      `translate(${cx * (1 - state.graphZoom)}, ${cy * (1 - state.graphZoom)}) scale(${state.graphZoom})`
    );
    svg.appendChild(rootG);

    const edgeLayer = document.createElementNS(ns, "g");
    const nodeLayer = document.createElementNS(ns, "g");
    rootG.appendChild(edgeLayer);
    rootG.appendChild(nodeLayer);

    const nodeW = 152;
    const nodeH = 52;

    // Draw Edges
    edges.forEach((e, eIdx) => {
      const p1 = state.graphPositions[e.source_id];
      const p2 = state.graphPositions[e.target_id];
      if (!p1 || !p2) return;

      // Determine epistemic color & dash
      let stroke = "#6366f1";
      let dash = "5 4";
      let markerKey = "arrow-indigo";
      if (e.opinion_u < 0.25) {
        stroke = "#059669";
        dash = "";
        markerKey = "arrow-green";
      } else if (e.conflict_score >= 0.30) {
        stroke = "#d97706";
        dash = "7 4";
        markerKey = "arrow-amber";
      }

      // Compute anchor points on node bounding box edges
      const dx = p2.x - p1.x;
      const dy = p2.y - p1.y;
      const dist = Math.hypot(dx, dy) || 1;
      const sx = p1.x + (dx / dist) * (nodeW * 0.5 + 4);
      const sy = p1.y + (dy / dist) * (nodeH * 0.5 + 4);
      const tx = p2.x - (dx / dist) * (nodeW * 0.5 + 8);
      const ty = p2.y - (dy / dist) * (nodeH * 0.5 + 8);

      const curveOffset = (eIdx % 2 === 0 ? -1 : 1) * (Math.abs(dy) < 45 ? 20 : 10);
      const mx = (sx + tx) / 2;
      const my = (sy + ty) / 2 + curveOffset;

      const dStr = `M ${sx.toFixed(1)} ${sy.toFixed(1)} Q ${mx.toFixed(1)} ${my.toFixed(1)} ${tx.toFixed(1)} ${ty.toFixed(1)}`;
      const isSelected = state.selectedElement?.type === "edge" && state.selectedElement?.id === e.edge_id;

      const g = document.createElementNS(ns, "g");
      g.setAttribute("class", `svg-edge-group ${isSelected ? "selected" : ""}`);

      // Wide transparent hit area
      const hit = document.createElementNS(ns, "path");
      hit.setAttribute("d", dStr);
      hit.setAttribute("fill", "none");
      hit.setAttribute("stroke", "transparent");
      hit.setAttribute("stroke-width", "16");
      hit.setAttribute("class", "svg-edge-hit");
      g.appendChild(hit);

      const path = document.createElementNS(ns, "path");
      path.setAttribute("d", dStr);
      path.setAttribute("fill", "none");
      path.setAttribute("stroke", stroke);
      path.setAttribute("stroke-width", e.emp_n > 0 ? "2.6" : "2");
      if (dash) path.setAttribute("stroke-dasharray", dash);
      path.setAttribute("class", "svg-edge-path");

      // PAG endpoint markers
      const ep = e.pag_endpoint;
      if (ep === "->") {
        path.setAttribute("marker-end", `url(#${markerKey})`);
      } else if (ep === "o->") {
        path.setAttribute("marker-start", "url(#circle-end)");
        path.setAttribute("marker-end", `url(#${markerKey})`);
      } else if (ep === "<-o") {
        path.setAttribute("marker-start", `url(#${markerKey})`);
        path.setAttribute("marker-end", "url(#circle-end)");
      } else if (ep === "<->") {
        path.setAttribute("marker-start", `url(#${markerKey})`);
        path.setAttribute("marker-end", `url(#${markerKey})`);
      } else if (ep === "o-o") {
        path.setAttribute("marker-start", "url(#circle-end)");
        path.setAttribute("marker-end", "url(#circle-end)");
      }
      g.appendChild(path);

      // Staggered pill label along the bezier curve to prevent label collisions
      const t = 0.44 + (eIdx % 3) * 0.08;
      const omt = 1 - t;
      const lx = omt * omt * sx + 2 * omt * t * mx + t * t * tx;
      const ly = omt * omt * sy + 2 * omt * t * my + t * t * ty;
      const labelBg = document.createElementNS(ns, "rect");
      labelBg.setAttribute("x", (lx - 42).toFixed(1));
      labelBg.setAttribute("y", (ly - 10).toFixed(1));
      labelBg.setAttribute("width", "84");
      labelBg.setAttribute("height", "19");
      labelBg.setAttribute("rx", "9");
      labelBg.setAttribute("fill", isSelected ? "#eff6ff" : "#ffffff");
      labelBg.setAttribute("stroke", isSelected ? "#2563eb" : "#e2e8f0");
      labelBg.setAttribute("stroke-width", "1");
      labelBg.style.cursor = "pointer";
      g.appendChild(labelBg);

      const labelTxt = document.createElementNS(ns, "text");
      labelTxt.setAttribute("x", lx.toFixed(1));
      labelTxt.setAttribute("y", (ly + 3).toFixed(1));
      labelTxt.setAttribute("text-anchor", "middle");
      labelTxt.setAttribute("font-size", "10.5");
      labelTxt.setAttribute("font-weight", "600");
      labelTxt.setAttribute("fill", stroke);
      labelTxt.style.cursor = "pointer";
      labelTxt.textContent = `${ep} u=${e.opinion_u.toFixed(2)}`;
      g.appendChild(labelTxt);

      g.addEventListener("click", (ev) => {
        ev.stopPropagation();
        state.selectedElement = { type: "edge", id: e.edge_id };
        renderT1GraphAndStats(kb);
        setDrawerTab("inspector", true);
        renderInspector();
      });

      edgeLayer.appendChild(g);
    });

    // Build quick proportion lookup for factor badges on nodes
    const propLookup = {};
    const empiricalRIs = kb.latest_audit?.remaining_uncertainty_summary?.ri_estimates || [];
    if (empiricalRIs.length) {
      empiricalRIs.forEach((r) => {
        propLookup[r.factor_name] = { val: r.mean_ri, empirical: true };
      });
    } else if (kb.t1.active_clusters?.length) {
      const cl = kb.t1.active_clusters[0];
      cl.factor_node_ids.forEach((fid, idx) => {
        const nd = nodes.find((n) => n.node_id === fid);
        if (nd && cl.posterior_proportions[idx] !== undefined) {
          propLookup[nd.name] = { val: cl.posterior_proportions[idx], empirical: false };
        }
      });
    }

    // Draw Nodes
    nodes.forEach((n) => {
      const p = state.graphPositions[n.node_id];
      const isSelected = state.selectedElement?.type === "node" && state.selectedElement?.id === n.node_id;
      const g = document.createElementNS(ns, "g");
      g.setAttribute("class", `svg-node ${isSelected ? "selected" : ""}`);
      g.setAttribute("transform", `translate(${(p.x - nodeW / 2).toFixed(1)}, ${(p.y - nodeH / 2).toFixed(1)})`);

      let fill = "#ffffff";
      let stroke = "#2563eb";
      let dash = "";
      let textFill = "#0f172a";
      if (n.role === "outcome") {
        fill = "#0d9488";
        stroke = "#0f766e";
        textFill = "#ffffff";
      } else if (n.role === "latent_moderator") {
        fill = "#f5f3ff";
        stroke = "#6366f1";
        dash = "4 3";
      } else if (n.role === "controllable") {
        fill = "#ecfdf5";
        stroke = "#059669";
      }

      const rect = document.createElementNS(ns, "rect");
      rect.setAttribute("width", String(nodeW));
      rect.setAttribute("height", String(nodeH));
      rect.setAttribute("rx", "11");
      rect.setAttribute("fill", fill);
      rect.setAttribute("stroke", stroke);
      rect.setAttribute("stroke-width", isSelected ? "3" : "1.8");
      if (dash) rect.setAttribute("stroke-dasharray", dash);
      g.appendChild(rect);

      // Node Title
      const title = document.createElementNS(ns, "text");
      title.setAttribute("x", String(nodeW / 2));
      title.setAttribute("y", "22");
      title.setAttribute("text-anchor", "middle");
      title.setAttribute("font-size", "12.5");
      title.setAttribute("font-weight", "700");
      title.setAttribute("fill", textFill);
      const displayName = studyNames.label(n.name, "研究变量");
      const shortName = displayName.length > 12 ? displayName.slice(0, 11) + "…" : displayName;
      title.textContent = shortName;
      g.appendChild(title);

      // Subtitle (role or proportion)
      const sub = document.createElementNS(ns, "text");
      sub.setAttribute("x", String(nodeW / 2));
      sub.setAttribute("y", "39");
      sub.setAttribute("text-anchor", "middle");
      sub.setAttribute("font-size", "10.5");
      sub.setAttribute("fill", n.role === "outcome" ? "rgba(255,255,255,0.88)" : "#64748b");
      const propInfo = propLookup[n.name];
      if (propInfo) {
        sub.textContent = `${propInfo.empirical ? "实证占比" : "先验占比"} ${(propInfo.val * 100).toFixed(1)}%`;
      } else {
        sub.textContent = ROLE_LABELS[n.role]?.text || n.role;
      }
      g.appendChild(sub);

      // Drag & click support
      let dragging = false;
      let moved = false;
      let startX = 0;
      let startY = 0;
      let origX = p.x;
      let origY = p.y;

      g.addEventListener("pointerdown", (ev) => {
        dragging = true;
        moved = false;
        startX = ev.clientX;
        startY = ev.clientY;
        origX = state.graphPositions[n.node_id].x;
        origY = state.graphPositions[n.node_id].y;
        g.setPointerCapture(ev.pointerId);
      });

      g.addEventListener("pointermove", (ev) => {
        if (!dragging) return;
        const ddx = (ev.clientX - startX) / state.graphZoom;
        const ddy = (ev.clientY - startY) / state.graphZoom;
        if (Math.abs(ddx) > 3 || Math.abs(ddy) > 3) moved = true;
        state.graphPositions[n.node_id] = {
          x: Math.max(85, Math.min(width - 85, origX + ddx)),
          y: Math.max(35, Math.min(height - 35, origY + ddy)),
        };
        if (moved) {
          g.setAttribute(
            "transform",
            `translate(${(state.graphPositions[n.node_id].x - nodeW / 2).toFixed(1)}, ${(state.graphPositions[n.node_id].y - nodeH / 2).toFixed(1)})`
          );
        }
      });

      g.addEventListener("pointerup", (ev) => {
        if (!dragging) return;
        dragging = false;
        try { g.releasePointerCapture(ev.pointerId); } catch (_) {}
        if (moved) {
          renderT1GraphAndStats(kb);
        } else {
          state.selectedElement = { type: "node", id: n.node_id };
          renderT1GraphAndStats(kb);
          setDrawerTab("inspector", true);
          renderInspector();
        }
      });

      nodeLayer.appendChild(g);
    });

    // Render Bitemporal Timeline Scrubber
    const timeline = kb.t1_timeline || [];
    const tBar = $("t1-timeline-bar");
    if (timeline.length > 0) {
      const maxIdx = timeline.length - 1;
      const curIdx = Math.max(
        0,
        timeline.findIndex((e) => e.seq === kb.t1_replayed_seq)
      );
      const curEvt = timeline[curIdx >= 0 ? curIdx : maxIdx];
      tBar.innerHTML = `
        <div class="timeline-top">
          <div>
            <span class="badge badge-teal">图谱变更记录</span>
            <strong style="margin-left:6px;font-size:13px;">事件 #${curEvt.seq} · ${studyText(curEvt.event_type)}</strong>
            <span class="badge badge-slate" style="margin-left:4px;">${studyText(curEvt.actor_role)}</span>
            <span style="color:var(--ink-muted);font-size:12px;margin-left:6px;">${studyText(curEvt.reason || "")}</span>
          </div>
          <div class="row" style="gap:6px;">
            <button class="btn btn-outline btn-sm" id="btn-tl-prev" ${curIdx <= 0 ? "disabled" : ""}>← 上一事件</button>
            <button class="btn btn-outline btn-sm" id="btn-tl-next" ${curIdx >= maxIdx ? "disabled" : ""}>下一事件 →</button>
            <button class="btn btn-primary btn-sm" id="btn-tl-latest" ${curIdx >= maxIdx ? "disabled" : ""}>最新快照</button>
          </div>
        </div>
        <div class="timeline-slider-row">
          <span class="mono" style="color:var(--ink-muted);">#${timeline[0].seq}</span>
          <input type="range" id="tl-range" min="0" max="${maxIdx}" value="${curIdx >= 0 ? curIdx : maxIdx}" />
          <span class="mono" style="color:var(--ink-muted);">#${timeline[maxIdx].seq} (${timeline.length}步)</span>
        </div>
      `;
      $("tl-range").addEventListener("change", (ev) => {
        const idx = Number(ev.target.value);
        loadKB(state.currentProjectId, timeline[idx].seq);
      });
      $("btn-tl-prev").addEventListener("click", () => {
        if (curIdx > 0) loadKB(state.currentProjectId, timeline[curIdx - 1].seq);
      });
      $("btn-tl-next").addEventListener("click", () => {
        if (curIdx < maxIdx) loadKB(state.currentProjectId, timeline[curIdx + 1].seq);
      });
      $("btn-tl-latest").addEventListener("click", () => {
        loadKB(state.currentProjectId, null);
      });
    } else {
      tBar.innerHTML = `<div class="empty-hint" style="padding:4px;">暂无图谱变更记录。</div>`;
    }

    // Render Proportions Card (Empirical RI 95% HDI vs T1 Dirichlet Prior)
    const propCard = $("t1-proportions-card");
    const nodeNameMap = Object.fromEntries(nodes.map((n) => [n.node_id, n.name]));
    if (empiricalRIs.length) {
      const sorted = [...empiricalRIs].sort((a, b) => b.mean_ri - a.mean_ri);
      const maxPct = Math.max(50, ...sorted.map((r) => r.hdi_high * 100));
      propCard.innerHTML = `
        <div class="card-header-row">
          <div>
            <h3 class="card-title">因素贡献占比（效用相对重要性 RI & 95% HDI）</h3>
            <p class="card-sub">来自 M4/M5 留出折 MNL/Mixed Logit 实证后验，权威等级高于 T3 文献先验。</p>
          </div>
          <span class="badge badge-green">实证确证后验</span>
        </div>
        ${sorted
          .map((r) => {
            const pct = (r.mean_ri * 100).toFixed(1);
            const lo = (r.hdi_low * 100).toFixed(1);
            const hi = (r.hdi_high * 100).toFixed(1);
            const fillW = Math.min(100, (r.mean_ri * 100 / maxPct) * 100);
            const loLeft = Math.min(100, (r.hdi_low * 100 / maxPct) * 100);
            const hiLeft = Math.min(100, (r.hdi_high * 100 / maxPct) * 100);
            return `
              <div class="prop-row">
                <div class="prop-row-head">
                  <strong>${studyText(r.factor_name)}</strong>
                  <span><strong>${pct}%</strong> <span style="color:var(--ink-muted);font-size:11.5px;">(95% HDI: ${lo}% – ${hi}%)</span></span>
                </div>
                <div class="prop-track">
                  <div class="prop-fill" style="width:${fillW.toFixed(1)}%;"></div>
                  <div class="prop-hdi-whisker" style="left:${loLeft.toFixed(1)}%;width:${Math.max(1, hiLeft - loLeft).toFixed(1)}%;"></div>
                  <div class="prop-hdi-cap-l" style="left:${loLeft.toFixed(1)}%;"></div>
                  <div class="prop-hdi-cap-r" style="left:${hiLeft.toFixed(1)}%;"></div>
                </div>
              </div>
            `;
          })
          .join("")}
      `;
    } else if (kb.t1.active_clusters?.length) {
      const cl = kb.t1.active_clusters[0];
      const items = cl.factor_node_ids
        .map((fid, i) => ({
          fid,
          name: nodeNameMap[fid] || fid,
          prop: cl.posterior_proportions[i] || 0,
          sd: cl.posterior_sd[i] || 0,
        }))
        .sort((a, b) => b.prop - a.prop);
      propCard.innerHTML = `
        <div class="card-header-row">
          <div>
            <h3 class="card-title">${escapeHtml(cl.name)}</h3>
            <p class="card-sub">口径：${studyText(cl.operationalization)} · 文献权重 ${cl.w_lit_post.toFixed(2)}（尚待实证更新）</p>
          </div>
          <span class="badge badge-purple">T1 文献先验</span>
        </div>
        ${items
          .map((it) => {
            const pct = (it.prop * 100).toFixed(1);
            const sdPct = (it.sd * 100).toFixed(1);
            return `
              <div class="prop-row">
                <div class="prop-row-head">
                  <strong>${studyText(it.name)}</strong>
                  <span><strong>${pct}%</strong> <span style="color:var(--ink-muted);font-size:11.5px;">± ${sdPct}%</span></span>
                </div>
                <div class="prop-track">
                  <div class="prop-fill prior-only" style="width:${Math.min(100, it.prop * 100 * 1.8).toFixed(1)}%;"></div>
                </div>
              </div>
            `;
          })
          .join("")}
      `;
    } else {
      const diff = kb.t1_diff_from_v0;
      const snaps = kb.snapshots || [];
      propCard.innerHTML = `
        <div class="card-header-row">
          <div>
            <h3 class="card-title">时间演化差分与检查点快照</h3>
            <p class="card-sub">基于哈希链账本与四层统一 Merkle 快照追踪自 KB_v0 以来的图谱演进。</p>
          </div>
          <span class="badge badge-teal">${snaps.length} 个快照</span>
        </div>
        ${
          diff
            ? `<div style="font-size:12.5px;display:flex;flex-direction:column;gap:6px;margin-bottom:10px;">
                <div><strong>区间：</strong>事件 #${diff.from_seq} → #${diff.to_seq} · 新增节点 ${diff.added_nodes.length} · 新增边 ${diff.added_edges.length}</div>
                ${(diff.endpoint_transitions || []).map((t) => `<div class="lit-card" style="margin:0;padding:6px 10px;">⚡ 端点跃迁：<code>${escapeHtml(t.edge_id)}</code> (${escapeHtml(t.from)} → <strong>${escapeHtml(t.to)}</strong>)</div>`).join("")}
                ${(diff.regime_splits || []).map((s) => `<div class="lit-card" style="margin:0;padding:6px 10px;">🔀 条件分裂：<code>${escapeHtml(s.parent_edge_id)}</code> → ${escapeHtml((s.conditions || []).join(" / "))}</div>`).join("")}
                ${(diff.discounted_literature_edges || []).map((d) => `<div class="lit-card" style="margin:0;padding:6px 10px;">📉 卸载冲突文献边：<code>${escapeHtml(d.edge_id)}</code> (BF=${d.bf_conflict.toFixed(1)})</div>`).join("")}
              </div>`
            : `<div class="empty-hint" style="padding:8px 0;">冻结 KB_v0 后将自动追踪跨轮次 PAG 端点跃迁、无知度变化与条件分裂。</div>`
        }
        ${
          snaps.length
            ? `<div style="font-size:12px;">
                <div class="inspector-label" style="margin-bottom:4px;">已冻结四层统一快照（含 Merkle 根哈希）</div>
                ${snaps.slice(-5).reverse().map((s) => `<div class="lit-card" style="margin-bottom:6px;padding:8px;">
                  <div class="row" style="justify-content:space-between;">
                    <strong>${escapeHtml(s.label)}</strong>
                    <span class="badge badge-slate mono">#${s.head_event_seq}</span>
                  </div>
                  <div class="mono" style="font-size:11px;color:var(--ink-muted);margin-top:2px;">Root: ${escapeHtml((s.content_hash || "").slice(0, 28))}…</div>
                </div>`).join("")}
              </div>`
            : ""
        }
      `;
    }

    // Render Edge Epistemic Table (clickable rows -> open Inspector)
    const edgeCard = $("t1-edges-summary-card");
    const sortedEdges = [...edges].sort((a, b) => b.conflict_score - a.conflict_score || b.opinion_u - a.opinion_u);
    edgeCard.innerHTML = `
      <div class="card-header-row">
        <div>
          <h3 class="card-title">因果边认知张力排行（主观逻辑 b / d / u）</h3>
          <p class="card-sub">点击任意一行在右侧查看 rMAP 详情与支撑文献。</p>
        </div>
      </div>
      <table class="clean-table">
        <thead>
          <tr><th>关系边</th><th>端点</th><th>主观逻辑 (b / d / u)</th><th>冲突 c</th></tr>
        </thead>
        <tbody>
          ${
            sortedEdges
              .map((e) => {
                const sn = nodeNameMap[e.source_id] || e.source_id;
                const tn = nodeNameMap[e.target_id] || e.target_id;
                return `
                  <tr class="clickable-row" data-edge-id="${escapeHtml(e.edge_id)}">
                    <td><strong>${studyText(sn)}</strong> → ${studyText(tn)}</td>
                    <td><span class="badge badge-slate mono">${escapeHtml(e.pag_endpoint)}</span></td>
                    <td style="min-width:130px;">
                      <div class="sl-bar" title="b=${e.opinion_b.toFixed(2)}, d=${e.opinion_d.toFixed(2)}, u=${e.opinion_u.toFixed(2)}">
                        <div class="sl-b" style="width:${(e.opinion_b * 100).toFixed(1)}%"></div>
                        <div class="sl-d" style="width:${(e.opinion_d * 100).toFixed(1)}%"></div>
                        <div class="sl-u" style="width:${(e.opinion_u * 100).toFixed(1)}%"></div>
                      </div>
                      <div style="font-size:11px;color:var(--ink-muted);margin-top:2px;">
                        b=${e.opinion_b.toFixed(2)} · u=${e.opinion_u.toFixed(2)}
                      </div>
                    </td>
                    <td><span class="badge ${e.conflict_score >= 0.3 ? "badge-amber" : "badge-slate"}">${e.conflict_score.toFixed(2)}</span></td>
                  </tr>
                `;
              })
              .join("") || `<tr><td colspan="4" class="empty-hint">暂无活跃因果边</td></tr>`
          }
        </tbody>
      </table>
    `;
    edgeCard.querySelectorAll("tr[data-edge-id]").forEach((tr) => {
      tr.addEventListener("click", () => {
        state.selectedElement = { type: "edge", id: tr.dataset.edgeId };
        renderT1GraphAndStats(kb);
        setDrawerTab("inspector", true);
        renderInspector();
      });
    });
  }

  // -------------------- T0 HARD CORE PANEL --------------------
  function renderT0Panel(kb) {
    const t0 = kb.t0;
    const scope = t0.scope || {};
    const charter = t0.charter;
    const panel = $("kb-panel-t0");
    panel.innerHTML = `
      <div class="surface-card" style="border-left:4px solid var(--t0);">
        <div class="card-header-row">
          <div>
            <h2 class="card-title">研究假定与章程</h2>
            <p class="card-sub">确认章程后，后续的候选和实验沿用这些研究边界。</p>
          </div>
          <span class="badge ${t0.locked ? "badge-green" : "badge-amber"}">
            ${t0.locked ? "已冻结" : "待确认草案"}
          </span>
        </div>
        ${
          charter
            ? `<div class="prose-box" style="margin-bottom:12px;">
                <div><strong>冻结时间：</strong>${escapeHtml(charter.locked_at)} · <strong>关联数据：</strong>${(charter.attached_dataset_ids || []).map(id => studyText(id, "研究数据")).join("、") || "无"}</div>
              </div>`
            : `<div class="row" style="margin-bottom:12px;">
                <span style="color:var(--amber);font-size:13px;">当前 T0 仍为冷启动草案，尚未解锁内环实证探索。</span>
                <button class="btn btn-primary btn-sm" id="btn-t0-goto-hag">前往 HAG 人机校准 →</button>
              </div>`
        }
        <div class="grid-3">
          <div class="surface-card" style="margin:0;background:var(--bg-subtle);">
            <div class="inspector-label">目标人群 (Population)</div>
            <strong>${studyText(scope.population || "未指定")}</strong>
          </div>
          <div class="surface-card" style="margin:0;background:var(--bg-subtle);">
            <div class="inspector-label">研究场景 (Scenario)</div>
            <strong>${studyText(scope.scenario || "未指定")}</strong>
          </div>
          <div class="surface-card" style="margin:0;background:var(--bg-subtle);">
            <div class="inspector-label">地域与时间窗口</div>
            <strong>${escapeHtml(scope.region || "未指定")} · ${escapeHtml(scope.time_window || "2024-2026")}</strong>
          </div>
        </div>
      </div>

      <div class="split-2col">
        <div class="surface-card">
          <h3 class="card-title">统一术语与符号词典 (${(t0.glossary || []).length})</h3>
          <p class="card-sub">消除跨论文符号打架，下游假说与实验强制对齐此词典。</p>
          ${
            (t0.glossary || [])
              .map(
                (g) => `
              <div class="lit-card" style="margin-bottom:8px;">
                <div class="row" style="justify-content:space-between;margin-bottom:4px;">
                  <strong>${escapeHtml(g.canonical_name)}</strong>
                  ${g.symbol ? `<span class="badge badge-teal mono">${escapeHtml(g.symbol)}</span>` : ""}
                </div>
                <div style="font-size:12.5px;color:var(--ink-secondary);">${escapeHtml(g.definition)}</div>
                ${g.aliases?.length ? `<div style="font-size:11.5px;color:var(--ink-muted);margin-top:3px;">原文献别名：${escapeHtml(g.aliases.join("、"))}</div>` : ""}
              </div>
            `
              )
              .join("") || `<div class="empty-hint">暂无独立符号词典，冷启动提炼后将自动归并跨论文术语。</div>`
          }
        </div>
        <div class="surface-card">
          <h3 class="card-title">本次研究认定的核心公理与前提 (${(t0.axioms || []).length})</h3>
          ${
            (t0.axioms || [])
              .map(
                (a) => `
              <div class="lit-card" style="margin-bottom:8px;">
                <div class="row" style="justify-content:space-between;margin-bottom:4px;">
                  <strong>${studyText(a.name)}</strong>
                  <div class="row" style="gap:4px;">
                    ${a.premise_type ? `<span class="badge badge-blue">${escapeHtml(a.premise_type)}</span>` : ""}
                    <span class="badge ${a.status === "LOCKED" ? "badge-green" : "badge-amber"}">${studyText(a.status)}</span>
                  </div>
                </div>
                ${a.expression ? `<div class="scientific-formula formula-axiom">${ResearchMath.render(a.expression, escapeHtml)}</div>` : ""}
                <div style="font-size:12.5px;color:var(--ink-muted);">${studyText(a.description)}</div>
              </div>
            `
              )
              .join("") || `<div class="empty-hint">暂无公理</div>`
          }
        </div>
      </div>

      <div class="surface-card" style="margin-top:12px;">
        <div class="card-header-row">
          <div>
            <h3 class="card-title">编译后的大模型宪法注入块（V1 Prompt Block）</h3>
            <p class="card-sub">直接作为前缀注入 M1 / M2 / M3 等下游大模型，保持全程术语与前提一致。</p>
          </div>
          <span class="badge badge-teal">${(t0.charter_versions || []).length || (t0.locked ? 1 : 0)} 个版本</span>
        </div>
        <pre style="white-space:pre-wrap;font-size:12px;background:var(--bg-subtle);padding:12px;border-radius:8px;max-height:280px;overflow:auto;">${escapeHtml(t0.compiled_prompt_block || "尚未编译")}</pre>
      </div>

      ${
        (t0.definitions || []).length
          ? `<div class="surface-card" style="margin-top:12px;">
              <h3 class="card-title">指标操作化定义 (${(t0.definitions || []).length})</h3>
              ${(t0.definitions || [])
                .map(
                  (d) => `
                <div class="lit-card" style="margin-bottom:8px;">
                  <div class="row" style="justify-content:space-between;margin-bottom:4px;">
                    <strong>${studyText(d.target_construct)}</strong>
                    <span class="badge badge-blue">${studyText(d.empirical_channel)}</span>
                  </div>
                  <div style="font-size:13px;font-weight:600;margin-bottom:4px;">${studyText(d.metric_name)}</div>
                  <div class="scientific-formula">${ResearchMath.render(d.mathematical_formula, escapeHtml)}</div>
                </div>
              `
                )
                .join("")}
            </div>`
          : ""
      }
    `;
    const btn = $("btn-t0-goto-hag");
    if (btn) btn.addEventListener("click", () => setView("hag"));
  }

  // -------------------- T2 SIMPLIFIED GRAPH-ANCHORED ISSUES & HYPOTHESES --------------------
  function renderT2Panel(kb) {
    const issues = kb.t2.issues || [];
    const v3Hyps = kb.t2.hypotheses || [];
    const conflicts = kb.t2.conflicts || [];
    const hsets = kb.t2.hypothesis_sets || [];
    const anomalies = kb.t2.anomalies || [];
    const routes = kb.t2.route_drafts || [];

    const panel = $("kb-panel-t2");
    panel.innerHTML = `
      <div class="surface-card" style="border-left:4px solid var(--t2);">
        <div class="card-header-row">
          <div>
            <h2 class="card-title">统一研究议题与张力池 (${issues.length})</h2>
            <p class="card-sub">统一汇聚 PAG 高无知盲区、文献冲突与实证范式异常，实证收敛后自动关闭。</p>
          </div>
        </div>
        ${
          issues
            .map(
              (iss) => `
            <div class="lit-card" style="margin-bottom:8px;">
              <div class="row" style="justify-content:space-between;margin-bottom:4px;">
                <div>
                  <span class="badge ${iss.kind === "ANOMALY" ? "badge-red" : iss.kind === "CONFLICT" ? "badge-amber" : "badge-blue"}">${studyText(iss.kind)}</span>
                  <strong style="margin-left:6px;">${escapeHtml(iss.title)}</strong>
                </div>
                <span class="badge ${iss.status === "RESOLVED" ? "badge-green" : "badge-slate"}">${studyText(iss.status)}</span>
              </div>
              <div style="font-size:12.5px;color:var(--ink-secondary);">${escapeHtml(iss.summary)}</div>
              ${(iss.target_edge_ids || []).length ? `<div style="font-size:11.5px;color:var(--ink-muted);margin-top:4px;">锚定 PAG 边：${iss.target_edge_ids.map((eid) => `<code>${escapeHtml(eid)}</code>`).join(" ")}</div>` : ""}
            </div>
          `
            )
            .join("") || `<div class="empty-hint">暂无活跃研究议题。</div>`
        }
      </div>

      ${
        v3Hyps.length
          ? `<div class="surface-card">
              <div class="card-header-row">
                <div>
                  <h2 class="card-title">图锚定预注册假说卡 (${v3Hyps.length})</h2>
                  <p class="card-sub">每条假说对应一次明确的 PAG 局部改写提案 + 公平基线 + SHA-256 锁定证伪契约。</p>
                </div>
              </div>
              ${v3Hyps
                .slice()
                .reverse()
                .map(
                  (hc) => `
                <div class="lit-card" style="border-left:3px solid var(--t2);margin-bottom:10px;">
                  <div class="row" style="justify-content:space-between;margin-bottom:4px;">
                    <div>
                      <strong>${escapeHtml(hc.title)}</strong>
                      <span class="badge badge-teal" style="margin-left:6px;">${escapeHtml(hc.proposed_pag_patch?.patch_type || "PAG_PATCH")}</span>
                    </div>
                    <div class="row" style="gap:6px;">
                      <span class="badge ${hc.status === "SUPPORTED" ? "badge-green" : hc.status === "REFUTED" ? "badge-red" : "badge-blue"}">${studyText(hc.status)}</span>
                      <button class="btn btn-outline btn-sm btn-trace-lineage" data-entity-id="${escapeHtml(hc.hypothesis_id)}">🔍 空间血缘</button>
                    </div>
                  </div>
                  <div style="font-size:12.5px;margin-bottom:4px;">${escapeHtml(hc.mechanism_statement)}</div>
                  <div style="font-size:12px;color:var(--ink-muted);">
                    <strong>基线：</strong>${escapeHtml(hc.baseline_ref)} · <strong>证伪判据：</strong>${escapeHtml(hc.falsifiable_criteria)}
                  </div>
                </div>
              `
                )
                .join("")}
            </div>`
          : ""
      }

      ${
        anomalies.length
          ? `<div class="surface-card" style="border-left:4px solid var(--red);background:var(--red-soft);">
              <h3 class="card-title" style="color:var(--red);">残差异常 (${anomalies.length})</h3>
              ${anomalies
                .map(
                  (a) => `
                <div class="lit-card" style="margin-bottom:8px;">
                  <div class="row" style="justify-content:space-between;">
                    <strong>残差异常 · ${studyText(a.hypothesis_set_id, "候选组")}</strong>
                    <span class="badge badge-red">PPC p=${a.ppc_pvalue.toFixed(4)} · 冲突贝叶斯因子 ${a.bf_conflict.toFixed(2)}</span>
                  </div>
                  <div style="font-size:13px;margin-top:4px;">${studyText(a.description)}</div>
                </div>
              `
                )
                .join("")}
            </div>`
          : ""
      }

      <div class="surface-card">
        <div class="card-header-row">
          <div>
            <h2 class="card-title">文献定量分歧池 (${conflicts.length})</h2>
            <p class="card-sub">不同文献对同一影响因素的占比估计极差 &gt; 15% 时自动检出，揭示潜在调节变量/混杂因子。</p>
          </div>
        </div>
        ${
          conflicts
            .map((c) => {
              const lo = (c.min_estimate ?? 0) * 100;
              const hi = (c.max_estimate ?? 0) * 100;
              return `
                <div class="conflict-card">
                  <div class="row" style="justify-content:space-between;">
                    <strong>${studyText(c.factor_or_edge)}</strong>
                    <span class="badge badge-amber">估计区间 ${lo.toFixed(1)}% – ${hi.toFixed(1)}%（极差 ${((c.spread || 0) * 100).toFixed(1)}%）</span>
                  </div>
                  <div style="font-size:13px;margin-top:4px;">${studyText(c.summary)}</div>
                  <div class="range-bar-wrap">
                    <div class="range-bar-span" style="left:${Math.min(95, lo)}%;width:${Math.max(4, hi - lo)}%;"></div>
                  </div>
                  <div class="row" style="margin-top:6px;font-size:12px;">
                    <span style="color:var(--ink-muted);">疑似调节/混杂因子：</span>
                    ${(c.suspected_moderators || []).map((m) => `<span class="badge badge-purple">${studyText(m)}</span>`).join("") || `<span class="badge badge-slate">待排查</span>`}
                  </div>
                </div>
              `;
            })
            .join("") || `<div class="empty-hint">暂未检出跨文献显著分歧。</div>`
        }
      </div>

      <div class="surface-card">
        <div class="card-header-row">
          <div>
            <h2 class="card-title">已预注册的候选组 (${hsets.length})</h2>
            <p class="card-sub">每轮实验前强制锁定独立正权重零假设 H0 + ≥2 个互斥机理，M5 审计评分仅追加不覆盖。</p>
          </div>
          ${!hsets.length ? `<button class="btn btn-primary btn-sm" id="btn-t2-goto-disc">前往 M1–M5 生成假设 →</button>` : ""}
        </div>
        ${
          hsets
            .slice()
            .reverse()
            .map((hs) => {
              const lastScore = (hs.audit_scores || []).slice(-1)[0];
              return `
                <div class="lit-card" style="border-left:3px solid var(--t2);margin-bottom:12px;">
                  <div class="row" style="justify-content:space-between;margin-bottom:8px;">
                    <div>
                      <strong>${studyText(hs.hypothesis_set_id)}</strong>
                      <span class="badge badge-blue" style="margin-left:6px;">${studyText(hs.paradigm)}</span>
                      ${hs.supersedes_id ? `<span class="badge badge-slate" style="margin-left:4px;">修订自${studyText(hs.supersedes_id, "前一组候选")}</span>` : ""}
                    </div>
                    <span class="badge badge-green">已登记</span>
                  </div>
                  <table class="clean-table">
                    <thead><tr><th>候选</th><th>角色</th><th>机理摘要与证伪预测</th><th>先验 P(H)</th><th>最新后验 P(H|D)</th></tr></thead>
                    <tbody>
                      ${hs.competing_hypotheses
                        .map((h, index) => {
                          const postP = lastScore?.posterior_probs?.[h.hid];
                          return `
                            <tr>
                              <td class="mono"><strong>${escapeHtml(ResearchLabels.candidate(h, index))}</strong></td>
                              <td><span class="badge ${h.role === "NULL_BASELINE" ? "badge-slate" : "badge-teal"}">${h.role === "NULL_BASELINE" ? "零假设 H0" : "竞争机理"}</span></td>
                              <td>
                                <div>${studyText(h.summary)}</div>
                                ${(h.falsifiable_predictions || [])
                                  .map((fp) => `<div style="font-size:11.5px;color:var(--ink-muted);margin-top:2px;">证伪判据 [${studyText(fp.metric)}]：${studyText(fp.severe_falsification_rule)}</div>`)
                                  .join("")}
                              </td>
                              <td><strong>${(h.prior_weight * 100).toFixed(1)}%</strong></td>
                              <td>${postP !== undefined ? `<strong style="color:var(--primary);">${(postP * 100).toFixed(1)}%</strong>` : `<span style="color:var(--ink-muted);">待实证</span>`}</td>
                            </tr>
                          `;
                        })
                        .join("")}
                    </tbody>
                  </table>
                </div>
              `;
            })
            .join("") || `<div class="empty-hint">尚未进入 M2 预注册阶段。</div>`
        }
      </div>

      ${
        routes.length
          ? `<div class="surface-card">
              <h3 class="card-title">M0 候选实证建模路线草案 (${routes.length})</h3>
              <div class="split-2col">
                ${routes
                  .map(
                    (r) => `
                  <div class="lit-card" style="margin:0;">
                    <div class="row" style="justify-content:space-between;margin-bottom:4px;">
                      <strong>${studyText(r.title)}</strong>
                      <span class="badge badge-blue">${studyText(r.required_channel)}</span>
                    </div>
                    <div style="font-size:12.5px;color:var(--ink-secondary);margin-bottom:6px;">${studyText(r.description)}</div>
                    <div style="font-size:11.5px;color:var(--green);">优点：${studyText((r.pros || []).join("；"))}</div>
                    <div style="font-size:11.5px;color:var(--amber);">局限：${studyText((r.cons || []).join("；"))}</div>
                  </div>
                `
                  )
                  .join("")}
              </div>
            </div>`
          : ""
      }
    `;
    const btn = $("btn-t2-goto-disc");
    if (btn) btn.addEventListener("click", () => setView("discovery"));
    panel.querySelectorAll(".btn-trace-lineage").forEach((el) => {
      el.addEventListener("click", () => openEntityLineage(el.dataset.entityId));
    });
  }

  // -------------------- T3 COLD LITERATURE POOL + HIPPORAG-2 + VAULT --------------------
  function renderT3Panel(kb) {
    const allSources = kb.t3.sources || [];
    const pubDs = kb.t3.public_datasets || [];
    const vault = kb.vault || [];
    const panel = $("kb-panel-t3");

    const filteredSources = allSources.filter((s) => {
      const isBanned = (s.tags || []).includes("BANNED_BY_HUMAN");
      if (state.t3GradeFilter === "BANNED") return isBanned;
      if (isBanned && state.t3GradeFilter !== "ALL") return false;
      if (state.t3GradeFilter === "ALL") return true;
      return s.grade === state.t3GradeFilter;
    });

    panel.innerHTML = `
      <div class="surface-card">
        <div class="card-header-row">
          <div>
            <h2 class="card-title">检索文献证据</h2>
            <p class="card-sub">输入研究概念、变量或争议点，查看相关文献及证据。</p>
          </div>
        </div>
        <div class="t3-search-bar">
          <input type="text" id="t3-recall-query" placeholder="例如：网约车 电价 异质性 排队时间 低温…" />
          <button class="btn btn-primary" id="btn-t3-recall">查找文献</button>
          ${state.t3RecallHits ? `<button class="btn btn-ghost" id="btn-t3-clear-recall">清除结果</button>` : ""}
        </div>
        <div id="t3-recall-results">
          ${
            state.t3RecallHits
              ? state.t3RecallHits
                  .map(
                    (h, idx) => `
                  <div class="lit-card" style="border-left:3px solid var(--t3);background:var(--t3-soft);">
                    <div class="row" style="justify-content:space-between;margin-bottom:4px;">
                      <div>
                        <span class="badge badge-purple">#${idx + 1} 综合分 ${h.score.toFixed(3)}</span>
                        <strong style="margin-left:6px;">${escapeHtml(h.source.title)}</strong>
                        <span style="color:var(--ink-muted);font-size:12px;">(${h.source.pub_year})</span>
                      </div>
                      <div class="row" style="gap:4px;">
                        <span class="badge badge-blue">PPR ${(h.score_breakdown?.ppr || 0).toFixed(2)}</span>
                        <span class="badge badge-teal">Lex ${(h.score_breakdown?.lexical || 0).toFixed(2)}</span>
                        <span class="badge badge-slate">ESS ${h.source.ess_single.toFixed(2)}</span>
                      </div>
                    </div>
                    <div>
                      ${(h.matched_triples || [])
                        .map(
                          (t) =>
                            `<span class="triple-chip">${studyText(t.subject)} <strong>${studyText(t.predicate)}</strong> ${studyText(t.obj)}${t.quantitative_value !== null && t.quantitative_value !== undefined ? ` = <strong>${t.quantitative_value}</strong>` : ""}</span>`
                        )
                        .join("")}
                    </div>
                  </div>
                `
                  )
                  .join("")
              : ""
          }
        </div>
      </div>

      <div class="surface-card">
        <div class="card-header-row">
          <div>
            <h2 class="card-title">分级文献库 (${allSources.length} 篇 · 单源 ESS 上限 2.0)</h2>
            <p class="card-sub">可以按证据等级筛选文献，或将不适用的文献移出后续检索。</p>
          </div>
        </div>
        <div class="filter-pills" id="t3-grade-filters">
          ${[
            ["ALL", `全部 (${allSources.length})`],
            ["SYSTEMATIC_REVIEW_RCT_DCE", "顶刊综述/RCT/DCE"],
            ["LARGE_OBSERVATIONAL_ECONOMETRIC", "大样本计量"],
            ["SURVEY_INDUSTRY_REPORT", "行业报告/问卷"],
            ["MEDIA_OPINION", "媒体/观点"],
            ["BANNED", "已人工屏蔽"],
          ]
            .map(
              ([k, lbl]) =>
                `<button class="filter-pill ${state.t3GradeFilter === k ? "active" : ""}" data-grade="${k}">${lbl}</button>`
            )
            .join("")}
        </div>
        <div id="t3-source-list">
          ${
            filteredSources
              .map((s) => {
                const gm = GRADE_LABELS[s.grade] || { text: s.grade, cls: "badge-slate" };
                const isBanned = (s.tags || []).includes("BANNED_BY_HUMAN");
                const isConflict = (s.tags || []).includes("CONFLICTS_WITH_LOCAL_DOMAIN");
                const hl = state.t3HighlightId === s.source_id ? "highlighted" : "";
                return `
                  <div class="lit-card ${isBanned ? "banned" : ""} ${hl}" id="lit-${escapeHtml(s.source_id)}">
                    <div class="row" style="justify-content:space-between;align-items:flex-start;margin-bottom:6px;">
                      <div style="flex:1;min-width:220px;">
                        <div class="lit-title">${escapeHtml(s.title)}</div>
                        <div style="font-size:12px;color:var(--ink-muted);">
                          ${s.pub_year} · ${escapeHtml(s.venue || "外部来源")}
                          ${s.sample_size ? ` · 样本量 N=${s.sample_size}` : ""}
                          ${s.doi ? ` · DOI: ${escapeHtml(s.doi)}` : ""}
                        </div>
                      </div>
                      <div class="row" style="gap:5px;">
                        <span class="badge ${s.reading_depth === "FULL_TEXT" ? "badge-green" : "badge-slate"}">${studyText(s.reading_depth || "ABSTRACT_ONLY")}</span>
                        <span class="badge ${gm.cls}">${studyText(s.source_tier || s.grade)}</span>
                        <span class="badge badge-slate">ESS ${s.ess_single.toFixed(2)}</span>
                        <button class="btn btn-outline btn-sm btn-trace-paper" data-entity-id="${escapeHtml(s.source_id)}">🔍 追踪影响</button>
                        ${isConflict ? `<span class="badge badge-red">与本域实证冲突</span>` : ""}
                        ${
                          isBanned
                            ? `<span class="badge badge-red">已屏蔽</span>`
                            : `<button class="btn btn-red btn-sm btn-ban-source" data-sid="${escapeHtml(s.source_id)}">屏蔽信源</button>`
                        }
                      </div>
                    </div>
                    ${s.problem_summary || s.method_summary ? `<div style="font-size:12px;color:var(--ink-secondary);margin-bottom:4px;">${s.problem_summary ? `<strong>问题：</strong>${escapeHtml(s.problem_summary)} ` : ""}${s.method_summary ? `<strong>机制：</strong>${escapeHtml(s.method_summary)}` : ""}</div>` : ""}
                    ${s.abstract_summary ? `<div style="font-size:12.5px;color:var(--ink-secondary);margin-bottom:6px;">${escapeHtml(s.abstract_summary)}</div>` : ""}
                    ${(s.limitations || []).length ? `<div style="font-size:11.5px;color:var(--amber);margin-bottom:6px;">局限：${escapeHtml(s.limitations.join("；"))}</div>` : ""}
                    <div>
                      ${(s.triples || [])
                        .map(
                          (t) =>
                            `<span class="triple-chip" title="${escapeHtml(t.quote || "")}">${t.evidence_loc ? `[${escapeHtml(t.evidence_loc)}] ` : ""}${studyText(t.statement || `${t.subject} · ${t.predicate} · ${t.obj}`)}${t.quantitative_summary ? ` (<strong>${escapeHtml(t.quantitative_summary)}</strong>)` : t.quantitative_value !== null && t.quantitative_value !== undefined ? ` (<strong>${t.quantitative_value}</strong>)` : ""}</span>`
                        )
                        .join("")}
                    </div>
                  </div>
                `;
              })
              .join("") || `<div class="empty-hint">该筛选条件下暂无文献。</div>`
          }
        </div>
      </div>

      <div class="split-2col">
        <div class="surface-card">
          <div class="card-header-row">
            <div>
              <h3 class="card-title">只读私有数据卷 (${vault.length})</h3>
              <p class="card-sub">上传你的调研/订单 CSV，自动计算 SHA-256 指纹供 M4 读取实证数据。</p>
            </div>
          </div>
          <div class="row" style="margin-bottom:12px;">
            <input type="file" id="t3-vault-file" accept=".csv,.json" style="flex:1;" />
            <button class="btn btn-primary btn-sm" id="btn-t3-upload-vault">上传至只读数据卷</button>
          </div>
          ${
            vault
              .map(
                (v) => `
              <div class="lit-card" style="margin-bottom:8px;">
                <div class="row" style="justify-content:space-between;">
                  <strong>📄 ${escapeHtml(v.original_filename)}</strong>
                  <span class="badge badge-green">${v.row_count ?? "?"} 行 · ${(v.columns || []).length} 列</span>
                </div>
                <div style="font-size:11.5px;color:var(--ink-secondary);margin-top:3px;">字段：${escapeHtml((v.columns || []).join(", "))}</div>
              </div>
            `
              )
              .join("") || `<div class="empty-hint">暂未挂载私有数据文件。</div>`
          }
        </div>

        <div class="surface-card">
          <h3 class="card-title">公开数据集索引 (${pubDs.length})</h3>
          ${
            pubDs
              .map(
                (d) => `
              <div class="lit-card" style="margin-bottom:8px;">
                <strong>${escapeHtml(d.name)}</strong>
                <div style="font-size:12.5px;color:var(--ink-secondary);margin:3px 0;">${escapeHtml(d.description)}</div>
                <div style="font-size:11.5px;color:var(--ink-muted);">变量：${escapeHtml((d.variables || []).join(", ") || "未标注")}</div>
              </div>
            `
              )
              .join("") || `<div class="empty-hint">暂无公开数据集索引。</div>`
          }
        </div>
      </div>
    `;

    // Bind T3 interactions
    $("btn-t3-recall").addEventListener("click", async () => {
      const q = $("t3-recall-query").value.trim();
      if (!q) return toast("请输入检索词", true);
      try {
        const res = await api(`/api/projects/${encodeURIComponent(state.currentProjectId)}/t3/recall`, {
          method: "POST",
          body: { query: q, top_k: 5 },
        });
        state.t3RecallHits = res.results || [];
        renderT3Panel(state.kbData);
      } catch (err) {
        toast(err.message, true);
      }
    });
    const clearBtn = $("btn-t3-clear-recall");
    if (clearBtn) {
      clearBtn.addEventListener("click", () => {
        state.t3RecallHits = null;
        renderT3Panel(state.kbData);
      });
    }
    $("t3-grade-filters").querySelectorAll(".filter-pill").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.t3GradeFilter = btn.dataset.grade;
        renderT3Panel(state.kbData);
      });
    });
    panel.querySelectorAll(".btn-trace-paper").forEach((btn) => {
      btn.addEventListener("click", () => openEntityLineage(btn.dataset.entityId));
    });
    panel.querySelectorAll(".btn-ban-source").forEach((btn) => {
      btn.addEventListener("click", async () => {
        try {
          await api(
            `/api/projects/${encodeURIComponent(state.currentProjectId)}/t3/${encodeURIComponent(btn.dataset.sid)}/tag`,
            { method: "POST", body: { tag: "BANNED_BY_HUMAN" } }
          );
          toast("已屏蔽这条文献");
          await loadKB(state.currentProjectId);
        } catch (err) {
          toast(err.message, true);
        }
      });
    });
    $("btn-t3-upload-vault").addEventListener("click", async () => {
      const f = $("t3-vault-file").files[0];
      if (!f) return toast("请先选择 CSV 或 JSON 文件", true);
      const fd = new FormData();
      fd.append("file", f);
      try {
        const res = await api(`/api/projects/${encodeURIComponent(state.currentProjectId)}/vault/upload`, {
          method: "POST",
          body: fd,
        });
        toast(`已安全挂载 ${res.entry.original_filename}（${res.entry.row_count ?? "?"} 行，SHA-256 已校验）`);
        await loadKB(state.currentProjectId);
      } catch (err) {
        toast(err.message, true);
      }
    });
  }

  // ==================== RIGHT DRAWER: LIVE INSPECTOR ====================
  function renderInspector() {
    const container = $("inspector-content");
    const kb = state.kbData;
    const sel = state.selectedElement;
    if (!kb || !sel) {
      container.innerHTML = `
        <div class="inspector-empty">
          <div class="inspector-empty-icon">◈</div>
          <h4>点击知识库元素查看透视详情</h4>
          <p>在 T1 因果图谱中点击任意<strong>节点</strong>或<strong>因果边</strong>，查看主观逻辑、rMAP 博弈权重与文献溯源。</p>
        </div>`;
      return;
    }

    const nodes = kb.t1.active_nodes || [];
    const edges = kb.t1.active_edges || [];
    const sourcesMap = Object.fromEntries((kb.t3.sources || []).map((s) => [s.source_id, s]));
    const nodeNameMap = Object.fromEntries(nodes.map((n) => [n.node_id, n.name]));

    if (sel.type === "node") {
      const node = nodes.find((n) => n.node_id === sel.id);
      if (!node) return;
      const rm = ROLE_LABELS[node.role] || { text: node.role, cls: "badge-slate" };
      const incident = edges.filter((e) => e.source_id === node.node_id || e.target_id === node.node_id);
      const relatedSources = [...new Set(incident.flatMap((e) => e.supporting_source_ids || []))];

      container.innerHTML = `
        <div class="inspector-section">
          <div class="row" style="justify-content:space-between;margin-bottom:6px;">
            <span class="badge ${rm.cls}">${rm.text}</span>
          </div>
          <h3 style="margin:0 0 6px;font-size:17px;">${studyText(node.name)}</h3>
          <p style="margin:0;font-size:13px;color:var(--ink-secondary);">${studyText(node.description || "暂无详细描述")}</p>
          <div style="margin-top:8px;font-size:12px;color:var(--ink-muted);">
            来源：<code>${studyText(node.origin)}</code>
            ${node.unit ? ` · 单位：<code>${escapeHtml(node.unit)}</code>` : ""}
            ${node.merged_from?.length ? `<div style="margin-top:4px;">合并自：${node.merged_from.map((m) => `<span class="badge badge-slate">${studyText(m, "原变量")}</span>`).join(" ")}</div>` : ""}
          </div>
        </div>

        <div class="inspector-section">
          <div class="inspector-label">关联因果边 (${incident.length})</div>
          ${
            incident
              .map((e) => {
                const sn = nodeNameMap[e.source_id] || e.source_id;
                const tn = nodeNameMap[e.target_id] || e.target_id;
                return `
                  <div class="lit-card" style="padding:10px;margin-bottom:8px;cursor:pointer;" data-inspect-edge="${escapeHtml(e.edge_id)}">
                    <div class="row" style="justify-content:space-between;margin-bottom:4px;">
                      <strong style="font-size:12.5px;">${studyText(sn)} ${escapeHtml(e.pag_endpoint)} ${studyText(tn)}</strong>
                      <span class="badge ${e.opinion_u < 0.25 ? "badge-green" : "badge-amber"}">u=${e.opinion_u.toFixed(2)}</span>
                    </div>
                    <div class="sl-bar">
                      <div class="sl-b" style="width:${(e.opinion_b * 100).toFixed(1)}%"></div>
                      <div class="sl-d" style="width:${(e.opinion_d * 100).toFixed(1)}%"></div>
                      <div class="sl-u" style="width:${(e.opinion_u * 100).toFixed(1)}%"></div>
                    </div>
                  </div>
                `;
              })
              .join("") || `<div class="empty-hint">暂无活跃因果边</div>`
          }
        </div>

        <div class="inspector-section">
          <div class="inspector-label">关联 T3 文献溯源 (${relatedSources.length})</div>
          ${
            relatedSources
              .map((sid) => {
                const s = sourcesMap[sid];
                return `<button class="cite-chip" style="margin:3px 4px 3px 0;" data-jump-src="${escapeHtml(sid)}">📄 ${escapeHtml(s ? s.title.slice(0, 26) : "来源文献")}</button>`;
              })
              .join("") || `<div style="font-size:12px;color:var(--ink-muted);">暂无直接挂载文献，可在「知识库对话」中执行 HippoRAG-2 溯源。</div>`
          }
        </div>

        <div class="inspector-section">
          <button class="btn btn-primary btn-block btn-sm" id="btn-ask-about-node">💬 向知识库追问「${studyText(node.name)}」的证据</button>
        </div>
      `;

      container.querySelectorAll("[data-inspect-edge]").forEach((el) => {
        el.addEventListener("click", () => {
          state.selectedElement = { type: "edge", id: el.dataset.inspectEdge };
          renderT1GraphAndStats(kb);
          renderInspector();
        });
      });
      container.querySelectorAll("[data-jump-src]").forEach((el) => {
        el.addEventListener("click", () => jumpToT3Source(el.dataset.jumpSrc));
      });
      $("btn-ask-about-node").addEventListener("click", () => {
        setDrawerTab("copilot", true);
        askCopilot(`请结合 T1 因果图谱、T2 文献分歧和 T3 文献证据，详细分析「${node.name}」的影响机制与不确定性。`);
      });
    } else if (sel.type === "edge") {
      const edge = edges.find((e) => e.edge_id === sel.id);
      if (!edge) return;
      const sn = nodeNameMap[edge.source_id] || edge.source_id;
      const tn = nodeNameMap[edge.target_id] || edge.target_id;
      const vec = edge.causal_r_vec || [0, 0, 0, 0, 0];
      const vecLabels = ["u → v (直接因果)", "v → u (反向因果)", "u ↔ v (纯潜混杂)", "因果与混杂并存", "∅ 无直接关系"];
      const vecTotal = vec.reduce((a, b) => a + b, 0) + 5.0;

      container.innerHTML = `
        <div class="inspector-section">
          <div class="row" style="justify-content:space-between;margin-bottom:6px;">
            <span class="badge badge-teal">PAG 边 · ${escapeHtml(edge.pag_endpoint)}</span>
            <span class="badge badge-slate">${studyText(edge.origin)}</span>
          </div>
          <h3 style="margin:0 0 4px;font-size:16px;">${studyText(sn)} → ${studyText(tn)}</h3>
          <div style="font-size:12px;color:var(--ink-muted);">条件上下文：<code>${studyText(edge.condition_context)}</code></div>
        </div>

        <div class="inspector-section">
          <div class="inspector-label">主观逻辑观点元组 (Subjective Logic)</div>
          <div class="sl-bar" style="height:14px;">
            <div class="sl-b" style="width:${(edge.opinion_b * 100).toFixed(1)}%"></div>
            <div class="sl-d" style="width:${(edge.opinion_d * 100).toFixed(1)}%"></div>
            <div class="sl-u" style="width:${(edge.opinion_u * 100).toFixed(1)}%"></div>
          </div>
          <div class="sl-legend">
            <span>信念 b = <strong>${edge.opinion_b.toFixed(3)}</strong></span>
            <span>反驳 d = <strong>${edge.opinion_d.toFixed(3)}</strong></span>
            <span>无知 u = <strong>${edge.opinion_u.toFixed(3)}</strong></span>
          </div>
          <div style="margin-top:8px;font-size:12.5px;">
            冲突度 <code>2·min(b,d)</code> = <strong style="color:${edge.conflict_score >= 0.3 ? "var(--amber)" : "var(--ink)"};">${edge.conflict_score.toFixed(3)}</strong>
          </div>
        </div>

        <div class="inspector-section">
          <div class="inspector-label">rMAP 先验-实证分离记账</div>
          <div style="font-size:12.5px;display:grid;grid-template-columns:1fr 1fr;gap:8px;margin-bottom:8px;">
            <div class="lit-card" style="margin:0;padding:8px;">
              <div style="font-size:11px;color:var(--ink-muted);">文献后验权重</div>
              <strong style="font-size:15px;">${(edge.w_lit_post * 100).toFixed(1)}%</strong>
            </div>
            <div class="lit-card" style="margin:0;padding:8px;">
              <div style="font-size:11px;color:var(--ink-muted);">先验-数据冲突 BF</div>
              <strong style="font-size:15px;color:${edge.bf_conflict > 20 ? "var(--red)" : "var(--ink)"};">${edge.bf_conflict.toFixed(2)}</strong>
            </div>
          </div>
          <div style="font-size:12px;color:var(--ink-secondary);">
            文献先验：<code>Beta(${edge.alpha_lit.toFixed(2)}, ${edge.beta_lit.toFixed(2)})</code> (w_V=${edge.w_vague})<br/>
            仿真/代理账：<code>k=${(edge.sim_k || 0).toFixed(1)} / n=${(edge.sim_n || 0).toFixed(1)}</code><br/>
            真实实证账：<code>k=${edge.emp_k.toFixed(1)} / n=${edge.emp_n.toFixed(1)}</code>
          </div>
          ${edge.recommend_regime_split ? `<div class="badge badge-amber" style="margin-top:6px;">⚡ 数学引擎建议按 Regime 条件分裂</div>` : ""}
        </div>

        ${
          (edge.experiment_refs || []).length
            ? `<div class="inspector-section">
                <div class="inspector-label">本系统实证依据 (${edge.experiment_refs.length})</div>
                ${edge.experiment_refs
                  .map(
                    (er) => `<div class="lit-card" style="padding:8px;margin-bottom:6px;font-size:12px;">
                      <strong>${escapeHtml(er.telemetry_id)}</strong> <span class="badge badge-teal">${escapeHtml(er.evidence_scope)}</span>
                      <div style="color:var(--ink-secondary);margin-top:2px;">${escapeHtml(er.effect_summary)}</div>
                    </div>`
                  )
                  .join("")}
              </div>`
            : ""
        }

        ${
          (edge.claim_refs || []).length
            ? `<div class="inspector-section">
                <div class="inspector-label">精确原文主张血缘 (${edge.claim_refs.length})</div>
                ${edge.claim_refs
                  .map(
                    (cr) => `<div class="lit-card" style="padding:8px;margin-bottom:6px;font-size:12px;">
                      <div class="row" style="justify-content:space-between;">
                        <button class="cite-chip" data-jump-src="${escapeHtml(cr.paper_id)}">📄 ${escapeHtml(sourcesMap[cr.paper_id]?.title?.slice(0, 28) || cr.paper_id)}</button>
                        ${cr.evidence_loc ? `<span class="badge badge-slate">${escapeHtml(cr.evidence_loc)}</span>` : ""}
                      </div>
                      ${cr.quote ? `<div style="color:var(--ink-secondary);margin-top:4px;font-style:italic;">“${escapeHtml(cr.quote)}”</div>` : ""}
                    </div>`
                  )
                  .join("")}
              </div>`
            : ""
        }

        <div class="inspector-section">
          <button class="btn btn-outline btn-block btn-sm" id="btn-edge-full-lineage">🔍 展开完整双向空间血缘</button>
        </div>

        <div class="inspector-section">
          <div class="inspector-label">底层 5 态因果 Dirichlet 分布</div>
          ${vecLabels
            .map((lbl, idx) => {
              const prob = (vec[idx] + 1.0) / vecTotal;
              return `
                <div style="margin-bottom:6px;">
                  <div style="display:flex;justify-content:space-between;font-size:11.5px;">
                    <span>${lbl}</span><span>${(prob * 100).toFixed(1)}%</span>
                  </div>
                  <div class="prop-track" style="height:7px;">
                    <div class="prop-fill" style="width:${(prob * 100).toFixed(1)}%;"></div>
                  </div>
                </div>
              `;
            })
            .join("")}
        </div>

        <div class="inspector-section">
          <div class="inspector-label">支撑文献 (${(edge.supporting_source_ids || []).length})</div>
          ${
            (edge.supporting_source_ids || [])
              .map((sid) => {
                const s = sourcesMap[sid];
                return `<button class="cite-chip" style="margin:3px 4px 3px 0;" data-jump-src="${escapeHtml(sid)}">📄 ${escapeHtml(s ? s.title.slice(0, 26) : "来源文献")}</button>`;
              })
              .join("") || `<div style="font-size:12px;color:var(--ink-muted);">暂无关联文献。</div>`
          }
        </div>
      `;
      container.querySelectorAll("[data-jump-src]").forEach((el) => {
        el.addEventListener("click", () => jumpToT3Source(el.dataset.jumpSrc));
      });
      const lineageBtn = $("btn-edge-full-lineage");
      if (lineageBtn) {
        lineageBtn.addEventListener("click", () => openEntityLineage(edge.edge_id));
      }
    }
  }

  async function openEntityLineage(entityId) {
    if (!state.currentProjectId || !entityId) return;
    setDrawerTab("inspector", true);
    const container = $("inspector-content");
    container.innerHTML = `<div class="empty-hint">正在追踪「${escapeHtml(entityId)}」的双向空间血缘…</div>`;
    try {
      const rep = await api(
        `/api/projects/${encodeURIComponent(state.currentProjectId)}/kb/lineage/${encodeURIComponent(entityId)}`
      );
      const renderItems = (items, emptyText) =>
        (items || [])
          .map(
            (it) => `<div class="lit-card" style="padding:8px;margin-bottom:6px;font-size:12px;">
              <div class="row" style="justify-content:space-between;">
                <strong>${escapeHtml(it.title)}</strong>
                <span class="badge badge-slate">${escapeHtml(it.entity_type)}</span>
              </div>
              ${it.detail ? `<div style="color:var(--ink-secondary);margin-top:3px;">${escapeHtml(it.detail)}</div>` : ""}
              ${it.meta?.evidence_loc ? `<div style="font-size:11px;color:var(--ink-muted);margin-top:2px;">原文位置：${escapeHtml(it.meta.evidence_loc)}</div>` : ""}
            </div>`
          )
          .join("") || `<div class="empty-hint" style="padding:4px 0;">${emptyText}</div>`;
      container.innerHTML = `
        <div class="inspector-section">
          <span class="badge badge-teal">双向空间血缘 · ${escapeHtml(rep.entity_type)}</span>
          <h3 style="margin:6px 0 2px;font-size:16px;">${escapeHtml(rep.title)}</h3>
          <div class="mono" style="font-size:11px;color:var(--ink-muted);">${escapeHtml(rep.entity_id)}</div>
        </div>
        <div class="inspector-section">
          <div class="inspector-label">⬆ 上游来源依据 (${(rep.upstream || []).length})</div>
          ${renderItems(rep.upstream, "无更上游记录")}
        </div>
        <div class="inspector-section">
          <div class="inspector-label">⬇ 下游影响与演化 (${(rep.downstream || []).length})</div>
          ${renderItems(rep.downstream, "暂未触发下游结构或假说")}
        </div>
      `;
    } catch (err) {
      container.innerHTML = `<div class="empty-hint">血缘追踪失败：${escapeHtml(err.message)}</div>`;
    }
  }

  async function openProjectorPreview(stage = "M1_FRAME") {
    if (!state.currentProjectId) return;
    setDrawerTab("inspector", true);
    const container = $("inspector-content");
    container.innerHTML = `<div class="empty-hint">正在生成 ${escapeHtml(stage)} 阶段上下文投影…</div>`;
    try {
      const data = await api(
        `/api/projects/${encodeURIComponent(state.currentProjectId)}/kb/project?stage=${encodeURIComponent(stage)}`
      );
      const stages = ["M1_FRAME", "M2_PROPOSE", "M3_DESIGN", "M5_AUDIT", "M5_REFINE"];
      container.innerHTML = `
        <div class="inspector-section">
          <div class="inspector-label">知识库上下文投影器（Context Projector）</div>
          <div class="row" style="flex-wrap:wrap;gap:4px;margin:6px 0;">
            ${stages.map((s) => `<button class="btn ${s === stage ? "btn-primary" : "btn-outline"} btn-sm btn-proj-stage" data-stage="${s}">${s}</button>`).join("")}
          </div>
          <div style="font-size:12px;color:var(--ink-muted);">包含视图：${(data.views_included || []).map((v) => `<code>${escapeHtml(v)}</code>`).join(" ")} · 字符数 ${data.char_count}</div>
        </div>
        <div class="inspector-section">
          <pre style="white-space:pre-wrap;font-size:11.5px;background:var(--bg-subtle);padding:10px;border-radius:8px;max-height:520px;overflow:auto;">${escapeHtml(data.rendered_prompt || "")}</pre>
        </div>
      `;
      container.querySelectorAll(".btn-proj-stage").forEach((b) => {
        b.addEventListener("click", () => openProjectorPreview(b.dataset.stage));
      });
    } catch (err) {
      container.innerHTML = `<div class="empty-hint">投影加载失败：${escapeHtml(err.message)}</div>`;
    }
  }

  function jumpToT3Source(sourceId) {
    state.t3HighlightId = sourceId;
    state.t3GradeFilter = "ALL";
    setView("kb");
    setKBTab("t3");
    if (state.kbData) renderT3Panel(state.kbData);
    setTimeout(() => {
      const el = document.getElementById(`lit-${sourceId}`);
      if (el) el.scrollIntoView({ behavior: "smooth", block: "center" });
    }, 60);
  }

  // ==================== RIGHT DRAWER: INTERACTIVE KB COPILOT ====================
  function renderCopilotChat() {
    const box = $("copilot-messages");
    const msgs = state.chatByProject[state.currentProjectId] || [];
    if (!msgs.length) {
      box.innerHTML = `
        <div class="chat-msg chat-assistant">
          <div class="chat-role">四层知识库科研助手</div>
          <div class="chat-bubble">
            已连接当前项目的 <strong>T0–T3 知识库</strong> 与 <strong>HippoRAG-2 稀疏召回引擎</strong>。你可以点击下方快捷问题，或输入任何关于因素占比、文献冲突、因果不确定性与下一步实验建议的问题。
          </div>
        </div>`;
      return;
    }
    box.innerHTML = msgs
      .map((m) => {
        if (m.role === "user") {
          return `
            <div class="chat-msg chat-user">
              <div class="chat-role">我</div>
              <div class="chat-bubble">${escapeHtml(m.text)}</div>
            </div>`;
        }
        const t3Chips = (m.cited_t3 || [])
          .slice(0, 4)
          .map(
            (h) =>
              `<button class="cite-chip" data-jump-src="${escapeHtml(h.source.source_id)}">📄 ${escapeHtml(h.source.title.slice(0, 20))}…</button>`
          )
          .join("");
        const nodeChips = (m.cited_t1_nodes || [])
          .slice(0, 4)
          .map(
            (n) =>
              `<button class="cite-chip node-chip" data-jump-node="${escapeHtml(n.node_id)}">◈ ${studyText(n.name)}</button>`
          )
          .join("");
        const actionBtns = (m.suggested_actions || [])
          .map(
            (a) =>
              `<button class="btn btn-outline btn-sm" style="margin-top:6px;" data-copilot-act="${escapeHtml(a.action)}">${escapeHtml(a.label)}</button>`
          )
          .join("");
        return `
          <div class="chat-msg chat-assistant">
            <div class="chat-role">知识库助手 · ${m.mode === "pllm_kb_grounded" ? "结合项目证据生成" : "确定性知识库综合"}</div>
            <div class="chat-bubble">
              ${renderSimpleMarkdown(studyNames.prose(m.answer_markdown))}
              ${t3Chips || nodeChips ? `<div class="chat-citations">${nodeChips}${t3Chips}</div>` : ""}
              ${actionBtns ? `<div style="margin-top:6px;">${actionBtns}</div>` : ""}
            </div>
          </div>`;
      })
      .join("");
    box.scrollTop = box.scrollHeight;

    box.querySelectorAll("[data-jump-src]").forEach((el) => {
      el.addEventListener("click", () => jumpToT3Source(el.dataset.jumpSrc));
    });
    box.querySelectorAll("[data-jump-node]").forEach((el) => {
      el.addEventListener("click", () => {
        state.selectedElement = { type: "node", id: el.dataset.jumpNode };
        setView("kb");
        setKBTab("t1");
        if (state.kbData) renderT1GraphAndStats(state.kbData);
        setDrawerTab("inspector", true);
        renderInspector();
      });
    });
    box.querySelectorAll("[data-copilot-act]").forEach((el) => {
      el.addEventListener("click", () => {
        const act = el.dataset.copilotAct;
        if (act === "goto_hag") setView("hag");
        else if (act === "goto_discovery" || act === "run_inner_loop") setView("discovery");
      });
    });
  }

  async function askCopilot(question) {
    if (!state.currentProjectId) {
      toast("请先选择或创建一个研究项目", true);
      return;
    }
    const q = (question || "").trim();
    if (!q) return;
    const pid = state.currentProjectId;
    state.chatByProject[pid] = state.chatByProject[pid] || [];
    state.chatByProject[pid].push({ role: "user", text: q });
    renderCopilotChat();

    const btn = $("btn-copilot-send");
    btn.disabled = true;
    btn.textContent = "检索中…";
    try {
      const res = await api(`/api/projects/${encodeURIComponent(pid)}/kb/ask`, {
        method: "POST",
        body: { question: q, top_k: 5 },
      });
      state.chatByProject[pid].push({
        role: "assistant",
        mode: res.mode,
        answer_markdown: res.answer_markdown,
        cited_t3: res.cited_t3 || [],
        cited_t1_nodes: res.cited_t1_nodes || [],
        suggested_actions: res.suggested_actions || [],
      });
      renderCopilotChat();
    } catch (err) {
      toast(`提问失败：${err.message}`, true);
    } finally {
      btn.disabled = false;
      btn.textContent = "发送";
    }
  }

  // ==================== VIEW 2: M0 HAG 5-CARD CALIBRATION STUDIO ====================
  async function loadM0(projectId) {
    if (!projectId) return;
    try {
      const data = await api(`/api/projects/${encodeURIComponent(projectId)}/m0`);
      if (state.currentProjectId !== projectId) return;
      state.m0Data = data;
      rebuildStudyNames();
      // Initialize draft slots from current selections
      const scope = data.calibration_package?.card1_scope;
      state.hagDraft.selectedSlots = Object.fromEntries((scope?.ambiguity_slots || []).map(slot => [slot.slot_id, scope.current_slot_selections?.[slot.slot_id] ?? slot.default_for_draft]));
      renderHAGStudio();
    } catch (err) {
      toast(`加载校准包失败：${err.message}`, true);
    }
  }

  function renderHAGStudio() {
    const data = state.m0Data;
    const ws = $("hag-workspace");
    if (!data) {
      ws.innerHTML = `<div class="surface-card empty-hint">请先从左侧选择项目或发起新研究。</div>`;
      return;
    }
    const pkg = data.calibration_package;
    const frozen = data.status === "APPROVED_READY_FOR_M1";
    const isLocked = frozen || data.demo_mode || data.status === "STOPPED_WITH_REPORT";
    const isStopped = data.status === "STOPPED_WITH_REPORT";
    const c1 = pkg.card1_scope;
    const c2 = pkg.card2_t0;
    const c3 = pkg.card3_t1;
    const c4 = pkg.card4_t2;
    const c5 = pkg.card5_t3;

    ws.innerHTML = `
      ${
        frozen
          ? `<div class="verdict-banner verdict-support">
              <div class="row" style="justify-content:space-between;">
                <div>
                  <strong>研究边界已确认并冻结</strong>
                  <div style="font-size:12.5px;margin-top:4px;">
                    ${data.alignment_diff ? `校准一致性 F1 = <strong>${data.alignment_diff.alignment_f1}</strong>` : ""}
                  </div>
                </div>
                <div class="row">
                  <button class="btn btn-outline btn-sm" id="btn-hag-go-kb">查看知识库</button>
                  <button class="btn btn-green btn-sm" id="btn-hag-go-disc">查看研究记录 →</button>
                </div>
              </div>
            </div>`
          : ""
      }
      ${
        isStopped && data.exploratory_report_md
          ? `<div class="surface-card" style="border-left:4px solid var(--primary);">
              <h2 class="card-title">📄 M0 探索性证据综合报告（STOP 交付）</h2>
              <div class="prose-box">${renderSimpleMarkdown(studyNames.prose(data.exploratory_report_md))}</div>
            </div>`
          : ""
      }

      <!-- CARD 1: Scope & Ambiguity Slots -->
      <div class="hag-card">
        <div class="card-header-row">
          <div>
            <h3 class="card-title"><span class="hag-card-num">1</span>研究口径</h3>
            <p class="card-sub">选择每项口径后，系统会将它们写入研究宪章。</p>
          </div>
          <span class="badge badge-blue">${studyText(c1.research_paradigm, "研究设计")} · 已修订 ${data.revision_rounds} 次</span>
        </div>
        ${(c1.ambiguity_slots || [])
          .map((slot) => {
            const curVal = state.hagDraft.selectedSlots[slot.slot_id] || slot.default_for_draft;
            return `
              <div style="margin-bottom:14px;">
                <div class="field-label">${studyText(slot.question)}</div>
                <div class="slot-option-grid">
                  ${(slot.candidate_options || [])
                    .map(
                      (opt) => `
                    <div class="slot-option-card ${curVal === opt ? "selected" : ""}" data-slot-id="${escapeHtml(slot.slot_id)}" data-slot-val="${escapeHtml(opt)}">
                      ${curVal === opt ? "✓ " : ""}${studyText(opt)}
                    </div>`
                    )
                    .join("")}
                </div>
              </div>
            `;
          })
          .join("")}
      </div>

      <!-- CARD 2: T0 Hard Core -->
      <div class="hag-card">
        <h3 class="card-title"><span class="hag-card-num">2</span>研究约束与定义</h3>
        <div class="split-2col hag-formulas">
          <div>
            <div class="inspector-label">待锁定公理</div>
            ${(c2.axioms || [])
              .map(
                (a) => `<div class="lit-card" style="padding:10px;margin-bottom:6px;"><strong>${studyText(a.name)}</strong><div class="scientific-formula formula-axiom">${ResearchMath.render(a.expression, escapeHtml)}</div></div>`
              )
              .join("")}
          </div>
          <div>
            <div class="inspector-label">操作化定义</div>
            ${(c2.operational_definitions || [])
              .map(
                (d) => `<div class="lit-card" style="padding:10px;margin-bottom:6px;"><strong>${studyText(d.metric_name)}</strong><div class="scientific-formula">${ResearchMath.render(d.mathematical_formula, escapeHtml)}</div></div>`
              )
              .join("")}
          </div>
        </div>
      </div>

      <!-- CARD 3: T1 Skeleton Interactive Editing -->
      <div class="hag-card">
        <div class="card-header-row">
          <div>
            <h3 class="card-title"><span class="hag-card-num">3</span>变量与因素</h3>
            <p class="card-sub">${isLocked ? "本次研究采用的结果变量和影响因素。" : "可添加、移除或合并因素，确认校准后生效。"}</p>
          </div>
        </div>
        <div class="filter-pills" style="margin-bottom:12px;">
          ${(c3.nodes || [])
            .map((n) => {
              const markedDel = state.hagDraft.removeVariableIds.includes(n.node_id);
              const rm = ROLE_LABELS[n.role] || { text: n.role, cls: "badge-slate" };
              return `
                <div class="lit-card" style="padding:8px 12px;margin:0;display:inline-flex;align-items:center;gap:8px;${markedDel ? "opacity:0.45;text-decoration:line-through;" : ""}">
                  <span class="badge ${rm.cls}">${rm.text}</span>
                  <strong>${studyText(n.name)}</strong>
                  ${
                    !isLocked && n.role !== "outcome"
                      ? `<button class="icon-btn btn-hag-toggle-rm" data-nid="${escapeHtml(n.node_id)}" title="${markedDel ? "撤销删除" : "标记移除"}">${markedDel ? "↩" : "✕"}</button>`
                      : ""
                  }
                </div>
              `;
            })
            .join("")}
        </div>

        ${
          !isLocked
            ? `<div class="row" style="background:var(--bg-subtle);padding:10px 12px;border-radius:8px;border:1px solid var(--border);margin-bottom:10px;">
                <input type="text" id="hag-add-name" placeholder="新变量名称" class="grow" />
                <select id="hag-add-role" style="width:150px;">
                  <option value="observable">可观测因子</option>
                  <option value="controllable">可控干预因子</option>
                  <option value="latent_moderator">潜在调节/混杂</option>
                </select>
                <button class="btn btn-outline btn-sm" id="btn-hag-add-var">＋ 添加变量</button>
              </div>`
            : ""
        }

        ${!isLocked && c3.nodes.length > 1 ? `<details class="record-details"><summary>合并变量</summary>
          <div class="merge-inputs"><label>选择要合并的变量<select id="hag-merge-sources" multiple size="4">
            ${c3.nodes.filter(n=>n.role!=="outcome").map(n=>`<option value="${escapeHtml(n.node_id)}">${studyText(n.name)}</option>`).join("")}</select></label>
          <label>合并后名称<input id="hag-merge-name"></label>
          <button type="button" class="btn btn-outline btn-sm" id="btn-hag-merge">暂存合并</button></div></details>` : ""}
        <div id="hag-staged-summary" style="font-size:12.5px;color:var(--primary);">
          ${renderStagedSummary()}
        </div>
      </div>

      <!-- CARD 4: T2 Conflicts & Routes -->
      <div class="hag-card">
        <h3 class="card-title"><span class="hag-card-num">4</span>文献分歧与建模方案</h3>
        ${(c4.open_conflicts || [])
          .map(
            (c) => `<div class="conflict-card"><strong>${studyText(c.factor_or_edge)}：</strong>${studyText(c.summary)}</div>`
          )
          .join("") || `<div style="font-size:13px;color:var(--ink-muted);margin-bottom:8px;">当前未发现跨文献显著冲突。</div>`}
        <div class="split-2col">
          ${(c4.modeling_routes || [])
            .map(
              (r) => `<div class="lit-card" style="margin:0;"><strong>${studyText(r.title)}</strong> <span class="badge badge-blue">${studyText(r.required_channel)}</span><div style="font-size:12.5px;color:var(--ink-secondary);margin-top:4px;">${studyText(r.description)}</div></div>`
            )
            .join("")}
        </div>
      </div>

      <!-- CARD 5: T3 Sources & Private Vault -->
      <div class="hag-card">
        <div class="card-header-row">
          <div>
            <h3 class="card-title"><span class="hag-card-num">5</span>证据来源与研究数据</h3>
            <p class="card-sub">当前有效文献 ${c5.total_active_sources} 篇；可勾选剔除低质信源，或上传你的调研/订单 CSV 至不可变只读数据卷。</p>
          </div>
          ${
            !isLocked
              ? `<div class="row">
                  <input type="file" id="hag-vault-file" accept=".csv,.json" style="width:220px;" />
                  <button class="btn btn-outline btn-sm" id="btn-hag-upload">上传私有数据</button>
                </div>`
              : ""
          }
        </div>
        <table class="clean-table">
          <thead><tr>${!isLocked ? "<th style='width:55px;'>屏蔽</th>" : ""}<th>文献标题</th><th>年份</th><th>GRADE</th><th>ESS</th></tr></thead>
          <tbody>
            ${(c5.top_sources || [])
              .map((s) => {
                const gm = GRADE_LABELS[s.grade] || { text: s.grade, cls: "badge-slate" };
                const checked = state.hagDraft.banSourceIds.includes(s.source_id) ? "checked" : "";
                return `
                  <tr>
                    ${!isLocked ? `<td><input type="checkbox" class="hag-ban-cb" data-sid="${escapeHtml(s.source_id)}" ${checked} style="width:auto;" /></td>` : ""}
                    <td><strong>${escapeHtml(s.title)}</strong></td>
                    <td>${s.pub_year}</td>
                    <td><span class="badge ${gm.cls}">${gm.text}</span></td>
                    <td>${s.ess_single.toFixed(2)}</td>
                  </tr>
                `;
              })
              .join("")}
          </tbody>
        </table>
      </div>

      <!-- STICKY HAG DECISION BAR -->
      ${
        !isLocked
          ? `<div class="hag-sticky-bar">
              <div class="row" style="justify-content:space-between;">
                <div class="grow">
                  <input type="text" id="hag-delta-queries" placeholder="定向补检关键词（可选，用逗号分隔）" />
                </div>
                <div class="row">
                  <button class="btn btn-amber" id="btn-hag-revise">修订并补检</button>
                  <button class="btn btn-outline" id="btn-hag-stop">结束并生成报告</button>
                  <button class="btn btn-green" id="btn-hag-approve">确认并锁定研究边界</button>
                </div>
              </div>
            </div>`
          : ""
      }
    `;

    // Bind HAG interactions
    const goKb = $("btn-hag-go-kb");
    if (goKb) goKb.addEventListener("click", () => setView("kb"));
    const goDisc = $("btn-hag-go-disc");
    if (goDisc) goDisc.addEventListener("click", () => setView("discovery"));

    if (!isLocked) {
      ws.querySelectorAll(".slot-option-card").forEach((card) => {
        card.addEventListener("click", () => {
          state.hagDraft.selectedSlots[card.dataset.slotId] = card.dataset.slotVal;
          renderHAGStudio();
        });
      });

      const merge = $("btn-hag-merge");
      if(merge) merge.onclick = () => {
        const ids = [...$("hag-merge-sources").selectedOptions].map(o=>o.value);
        const name = $("hag-merge-name").value.trim();
        if(ids.length<2 || !name) return toast("请选择至少两个变量，并填写合并后名称", true);
        state.hagDraft.mergeInstructions.push({source_node_ids:ids,new_node_id:newVariableId(),new_name:name,description:name});
        renderHAGStudio();
      };
      ws.querySelectorAll(".btn-hag-toggle-rm").forEach((btn) => {
        btn.addEventListener("click", () => {
          const nid = btn.dataset.nid;
          const idx = state.hagDraft.removeVariableIds.indexOf(nid);
          if (idx >= 0) state.hagDraft.removeVariableIds.splice(idx, 1);
          else state.hagDraft.removeVariableIds.push(nid);
          renderHAGStudio();
        });
      });

      $("btn-hag-add-var").addEventListener("click", () => {
        const name = $("hag-add-name").value.trim();
        const role = $("hag-add-role").value;
        if (!name) return toast("请填写变量名称", true);
        state.hagDraft.addVariables.push({ node_id: newVariableId(), name, role, description: "人类校准新增变量" });
        toast(`已暂存新增变量「${name}」`);
        renderHAGStudio();
      });

      ws.querySelectorAll(".hag-ban-cb").forEach((cb) => {
        cb.addEventListener("change", () => {
          const sid = cb.dataset.sid;
          if (cb.checked && !state.hagDraft.banSourceIds.includes(sid)) {
            state.hagDraft.banSourceIds.push(sid);
          } else if (!cb.checked) {
            state.hagDraft.banSourceIds = state.hagDraft.banSourceIds.filter((x) => x !== sid);
          }
          $("hag-staged-summary").innerHTML = renderStagedSummary();
        });
      });

      $("btn-hag-upload").addEventListener("click", async () => {
        const f = $("hag-vault-file").files[0];
        if (!f) return toast("请选择要上传的 CSV/JSON 文件", true);
        const fd = new FormData();
        fd.append("file", f);
        try {
          const res = await api(`/api/projects/${encodeURIComponent(state.currentProjectId)}/vault/upload`, {
            method: "POST",
            body: fd,
          });
          toast(`已挂载私数：${res.entry.original_filename} (${res.entry.row_count ?? "?"} 行)`);
          await loadM0(state.currentProjectId);
        } catch (err) {
          toast(err.message, true);
        }
      });

      $("btn-hag-revise").addEventListener("click", () => submitHAGDecision("REVISE"));
      $("btn-hag-stop").addEventListener("click", () => submitHAGDecision("STOP"));
      $("btn-hag-approve").addEventListener("click", () => submitHAGDecision("APPROVE"));
    }
  }

  function newVariableId() {
    const bytes = crypto.getRandomValues(new Uint8Array(12));
    return "var_" + Array.from(bytes, b => b.toString(16).padStart(2, "0")).join("");
  }

  function renderStagedSummary() {
    const parts = [];
    if (state.hagDraft.addVariables.length)
      parts.push(`待新增变量：${state.hagDraft.addVariables.map((v) => v.name).join("、")}`);
    if (state.hagDraft.removeVariableIds.length)
      parts.push(`待移除变量：${state.hagDraft.removeVariableIds.map(id => studyNames.label(id, "变量")).join("、")}`);
    if (state.hagDraft.mergeInstructions.length)
      parts.push(
        `待合并变量：${state.hagDraft.mergeInstructions.map((m) => `${m.source_node_ids.map(id => studyNames.label(id, "变量")).join("、")}→${m.new_name}`).join("；")}`
      );
    if (state.hagDraft.banSourceIds.length) parts.push(`待屏蔽信源：${state.hagDraft.banSourceIds.length} 篇`);
    return parts.length ? `已暂存：${escapeHtml(parts.join(" ｜ "))}` : "";
  }

  async function submitHAGDecision(decision) {
    const deltaRaw = ($("hag-delta-queries")?.value || "").trim();
    const deltaQueries = deltaRaw ? deltaRaw.split(/[,，]/).map((s) => s.trim()).filter(Boolean) : [];
    const patch = {
      decision,
      selected_slots: state.hagDraft.selectedSlots,
      add_variables: state.hagDraft.addVariables,
      remove_variable_ids: state.hagDraft.removeVariableIds,
      merge_instructions: state.hagDraft.mergeInstructions,
      ban_source_ids: state.hagDraft.banSourceIds,
      delta_search_queries: deltaQueries,
    };
    const pid=state.currentProjectId;
    const buttons=[...$("hag-workspace").querySelectorAll(".hag-sticky-bar button")];
    buttons.forEach(b=>b.disabled=true);
    try {
      const {run}=await api("/api/runs",{method:"POST",body:{kind:"feedback",project_id:pid,patch}});
      if(state.currentProjectId===pid) {
        await syncProjects();
        setView("discovery",run.run_id);
      }
    } catch(err) {toast(err.message,true);}
    finally {buttons.forEach(b=>b.disabled=false);}
  }

  // ==================== VIEW 4: SETTINGS & M6 META-EVOLUTION ====================
  async function loadSettings() {
    try {
      const data = await api("/api/settings");
      state.settingsData = data.settings;
      state.roleDescriptions = data.role_descriptions || [];
      state.frozenAnchorSummary = data.frozen_anchor_summary || "";
      renderSettingsPanel();
    } catch (err) {
      toast(`加载系统配置失败：${err.message}`, true);
    }
  }

  function renderSettingsPanel() {
    const s = state.settingsData;
    const panel = $("sys-panel-models");
    if (!s) return;

    const providerOpts = (selectedId) =>
      s.providers
        .map((p) => `<option value="${escapeHtml(p.provider_id)}" ${p.provider_id === selectedId ? "selected" : ""}>${escapeHtml(p.display_name)}</option>`)
        .join("");

    panel.innerHTML = `
      <div class="surface-card" style="background:var(--green-soft);border-color:rgba(5,150,105,0.28);">
        <strong style="color:var(--green);">🛡️ 冻结外部锚点保障：</strong>
        <span style="font-size:13px;color:#065f46;">${escapeHtml(state.frozenAnchorSummary)}</span>
      </div>

      <div class="surface-card">
        <div class="card-header-row">
          <div>
            <h2 class="card-title">模型提供商</h2>
            <p class="card-sub">统一填写 Base URL 与 API Key，支持一键拉取可用模型；凭证单独保存在本地 <code>data/.credentials.json</code>。</p>
          </div>
          <button class="btn btn-outline btn-sm" id="btn-add-provider">＋ 新增自定义端点</button>
        </div>
        <div id="settings-providers-list">
          ${s.providers
            .map(
              (p, idx) => `
            <div class="lit-card" style="margin-bottom:10px;" data-pidx="${idx}">
              <div class="row" style="justify-content:space-between;margin-bottom:8px;">
                <div>
                  <strong>${escapeHtml(p.display_name)}</strong>
                  ${p.has_stored_key ? `<span class="badge badge-green" style="margin-left:6px;">已存 Key: ${escapeHtml(p.masked_key)}</span>` : `<span class="badge badge-slate" style="margin-left:6px;">未配置 Key</span>`}
                </div>
                <button class="btn btn-outline btn-sm btn-fetch-models" data-pidx="${idx}">🔄 拉取可用模型</button>
              </div>
              <div class="grid-3">
                <div>
                  <label class="field-label">Base URL</label>
                  <input type="text" class="prov-url" data-pidx="${idx}" value="${escapeHtml(p.base_url)}" />
                </div>
                <div>
                  <label class="field-label">API Key（留空保留已存）</label>
                  <input type="password" class="prov-key" data-pidx="${idx}" placeholder="${p.has_stored_key ? p.masked_key : "sk-..."}" />
                </div>
                <div>
                  <label class="field-label">可用模型（逗号分隔）</label>
                  <input type="text" class="prov-models" data-pidx="${idx}" value="${escapeHtml((p.models || []).join(", "))}" />
                </div>
              </div>
            </div>
          `
            )
            .join("")}
        </div>
      </div>

      <div class="surface-card">
        <h2 class="card-title">角色与模型</h2>
        <p class="card-sub">证据提取模型可复用研究推理模型的服务地址和凭据。</p>
        <div class="grid-3">
          <div class="lit-card" style="margin:0;">
            <div class="row" style="justify-content:space-between;margin-bottom:8px;">
              <strong>P-LLM · 研究推理</strong><span class="badge badge-blue">必配</span>
            </div>
            <label class="field-label">端点</label>
            <select id="cfg-pllm-prov">${providerOpts(s.pllm.provider_id)}</select>
            <label class="field-label" style="margin-top:8px;">模型 ID</label>
            <input type="text" id="cfg-pllm-model" value="${escapeHtml(s.pllm.model)}" />
            <div class="row" style="margin-top:8px;">
              <div class="grow">
                <label class="field-label">温度</label>
                <input type="number" id="cfg-pllm-temp" step="0.05" min="0" max="1.5" value="${s.pllm.temperature}" />
              </div>
              <label class="toggle-chip" style="padding-top:18px;">
                <input type="checkbox" id="cfg-pllm-think" ${s.pllm.enable_thinking ? "checked" : ""} />思考模式
              </label>
            </div>
            <details class="record-details" style="margin-top:10px;">
              <summary>候选审核限额</summary>
              <label class="field-label" for="cfg-review-seconds">每次审核总时限（秒，含格式修复）</label>
              <input id="cfg-review-seconds" type="number" min="1" step="any" required value="${s.candidate_review?.total_seconds ?? 240}" />
              <label class="field-label" for="cfg-review-tokens">每份报告的输出上限（词元）</label>
              <input id="cfg-review-tokens" type="number" min="256" max="65536" required value="${s.candidate_review?.max_output_tokens ?? 4096}" />
            </details>
            <button class="btn btn-outline btn-sm" style="margin-top:10px;" id="btn-test-pllm">⚡ 测试 P-LLM</button>
          </div>

          <div class="lit-card" style="margin:0;">
            <div class="row" style="justify-content:space-between;margin-bottom:8px;">
              <strong>Q-LLM · 证据清洗</strong><span class="badge badge-green">无工具权限</span>
            </div>
            <label class="field-label">端点</label>
            <select id="cfg-qllm-prov">${providerOpts(s.qllm.provider_id)}</select>
            <label class="field-label" style="margin-top:8px;">模型 ID</label>
            <input type="text" id="cfg-qllm-model" value="${escapeHtml(s.qllm.model)}" />
            <label class="field-label" style="margin-top:8px;">温度（推荐 0.0）</label>
            <input type="number" id="cfg-qllm-temp" step="0.05" min="0" max="1.0" value="${s.qllm.temperature}" />
            <div class="row" style="margin-top:10px;">
              <button class="btn btn-outline btn-sm" id="btn-copy-p2q">复用 P-LLM</button>
              <button class="btn btn-outline btn-sm" id="btn-test-qllm">⚡ 测试 Q-LLM</button>
            </div>
          </div>

          <div class="lit-card" style="margin:0;">
            <div class="row" style="justify-content:space-between;margin-bottom:8px;">
              <strong>🌐 Search-LLM 联网搜索</strong><span class="badge badge-purple">可选增强</span>
            </div>
            <label class="toggle-chip" style="margin-bottom:8px;">
              <input type="checkbox" id="cfg-sllm-enabled" ${s.search_llm.enabled ? "checked" : ""} />启用原生联网搜索
            </label>
            <label class="field-label">协议预设</label>
            <select id="cfg-sllm-preset">
              <option value="deepseek_tools" ${s.search_llm.preset === "deepseek_tools" ? "selected" : ""}>DeepSeek 原生搜索</option>
              <option value="dashscope_enable_search" ${s.search_llm.preset === "dashscope_enable_search" ? "selected" : ""}>阿里云 DashScope / 通义千问</option>
              <option value="openai_web_search" ${s.search_llm.preset === "openai_web_search" ? "selected" : ""}>OpenAI Web Search</option>
              <option value="custom" ${s.search_llm.preset === "custom" ? "selected" : ""}>自定义检索配置</option>
            </select>
            <label class="field-label" style="margin-top:8px;">端点 & 模型</label>
            <div class="row">
              <select id="cfg-sllm-prov" style="width:48%;">${providerOpts(s.search_llm.provider_id)}</select>
              <input type="text" id="cfg-sllm-model" value="${escapeHtml(s.search_llm.model)}" style="width:48%;" />
            </div>
          </div>
        </div>
      </div>

      <div class="surface-card">
        <h2 class="card-title">3. 免费学术源与在线引文核验</h2>
        <div class="grid-3">
          <div>
            <label class="field-label">OpenAlex 礼貌池邮箱（可选）</label>
            <input type="text" id="cfg-openalex" value="${escapeHtml(s.external_search.openalex_email)}" placeholder="researcher@example.edu" />
          </div>
          <div>
            <label class="field-label">Tavily API Key（可选）</label>
            <input type="password" id="cfg-tavily" placeholder="${s.external_search.has_tavily_key ? s.external_search.tavily_api_key_masked : "tvly-..."}" />
          </div>
          <p class="card-sub">文献入库时自动在线核验题名与出版元数据。</p>
        </div>
        <div style="margin-top:14px;">
          <button class="btn btn-primary" id="btn-save-settings">💾 保存全部配置并立即生效</button>
        </div>
      </div>
    `;

    // Bind settings events
    $("btn-add-provider").addEventListener("click", () => {
      const id = `custom-${Date.now().toString(36)}`;
      s.providers.push({
        provider_id: id,
        display_name: "自定义 OpenAI 兼容端点",
        api_protocol: "openai-completions",
        base_url: "https://api.example.com/v1",
        api_key_env: "",
        has_stored_key: false,
        masked_key: "",
        models: ["gpt-4o"],
        default_thinking: false,
      });
      renderSettingsPanel();
    });

    panel.querySelectorAll(".btn-fetch-models").forEach((btn) => {
      btn.addEventListener("click", async () => {
        const idx = Number(btn.dataset.pidx);
        const p = s.providers[idx];
        const url = panel.querySelector(`.prov-url[data-pidx="${idx}"]`).value.trim();
        const key = panel.querySelector(`.prov-key[data-pidx="${idx}"]`).value.trim();
        btn.disabled = true;
        try {
          const res = await api("/api/providers/fetch-models", {
            method: "POST",
            body: { provider_id: p.provider_id, base_url: url, api_key: key || null, api_key_env: p.api_key_env },
          });
          if (res.ok && res.models?.length) {
            panel.querySelector(`.prov-models[data-pidx="${idx}"]`).value = res.models.join(", ");
            toast(`成功拉取 ${res.count} 个模型！`);
          } else {
            toast(res.error || "未获取到模型列表", true);
          }
        } catch (err) {
          toast(err.message, true);
        } finally {
          btn.disabled = false;
        }
      });
    });

    $("btn-copy-p2q").addEventListener("click", () => {
      $("cfg-qllm-prov").value = $("cfg-pllm-prov").value;
      $("cfg-qllm-model").value = $("cfg-pllm-model").value;
      toast("已将 P-LLM 端点与模型复制到 Q-LLM（底层自动隔离工具权限）");
    });

    const testRole = async (role) => {
      const pid = $(`cfg-${role}-prov`).value;
      const model = $(`cfg-${role}-model`).value.trim();
      const idx = s.providers.findIndex((p) => p.provider_id === pid);
      const url = idx >= 0 ? panel.querySelector(`.prov-url[data-pidx="${idx}"]`).value.trim() : "";
      const key = idx >= 0 ? panel.querySelector(`.prov-key[data-pidx="${idx}"]`).value.trim() : "";
      toast(`正在测试 ${role.toUpperCase()} (${model}) 连通性…`);
      try {
        const res = await api("/api/providers/test", {
          method: "POST",
          body: {
            provider_id: pid,
            base_url: url,
            model,
            api_key: key || null,
            api_key_env: idx >= 0 ? s.providers[idx].api_key_env : "",
            enable_thinking: role === "pllm" ? $("cfg-pllm-think").checked : false,
          },
        });
        if (res.ok) toast(`✓ ${role.toUpperCase()} 连通正常 (${res.latency_ms} ms)`);
        else toast(`✕ 测试失败：${res.error}`, true);
      } catch (err) {
        toast(err.message, true);
      }
    };
    $("btn-test-pllm").addEventListener("click", () => testRole("pllm"));
    $("btn-test-qllm").addEventListener("click", () => testRole("qllm"));

    $("btn-save-settings").addEventListener("click", async () => {
      const providersPayload = s.providers.map((p, idx) => ({
        provider_id: p.provider_id,
        display_name: p.display_name,
        api_protocol: p.api_protocol,
        base_url: panel.querySelector(`.prov-url[data-pidx="${idx}"]`).value.trim(),
        api_key_env: p.api_key_env,
        api_key: panel.querySelector(`.prov-key[data-pidx="${idx}"]`).value.trim() || null,
        models: panel
          .querySelector(`.prov-models[data-pidx="${idx}"]`)
          .value.split(/[,，]/)
          .map((x) => x.trim())
          .filter(Boolean),
        default_thinking: p.default_thinking,
      }));
      try {
        const res = await api("/api/settings", {
          method: "PUT",
          body: {
            providers: providersPayload,
            candidate_review: {
              total_seconds: Number($("cfg-review-seconds").value),
              max_output_tokens: Number($("cfg-review-tokens").value),
            },
            pllm: {
              provider_id: $("cfg-pllm-prov").value,
              model: $("cfg-pllm-model").value.trim(),
              temperature: Number($("cfg-pllm-temp").value || 0.2),
              enable_thinking: $("cfg-pllm-think").checked,
            },
            qllm: {
              provider_id: $("cfg-qllm-prov").value,
              model: $("cfg-qllm-model").value.trim(),
              temperature: Number($("cfg-qllm-temp").value) || 0.0,
              enable_thinking: false,
            },
            search_llm: {
              enabled: $("cfg-sllm-enabled").checked,
              provider_id: $("cfg-sllm-prov").value,
              model: $("cfg-sllm-model").value.trim(),
              preset: $("cfg-sllm-preset").value,
              extra_body_json: s.search_llm.extra_body_json || "{}",
              tools_json: s.search_llm.tools_json || "[]",
            },
            openalex_email: $("cfg-openalex").value.trim(),
            tavily_api_key: $("cfg-tavily").value.trim() || null,
            online_citation_verify: true,
          },
        });
        state.settingsData = res.settings;
        toast("全部模型与检索配置已保存并立即生效！");
        renderSettingsPanel();
      } catch (err) {
        toast(err.message, true);
      }
    });
  }

  async function loadM6() {
    try {
      state.m6Data = await api("/api/m6/status");
      renderM6Panel();
    } catch (err) {
      toast(`加载 M6 状态失败：${err.message}`, true);
    }
  }

  function renderM6Panel() {
    const m6 = state.m6Data;
    const panel = $("sys-panel-m6");
    if (!m6) return;
    const diffs = m6.m0_alignment_diffs || [];
    const traces = m6.m5_diagnostic_traces || [];
    const archive = m6.archive_nodes || [];
    const projectTitle = id => state.projects.find(p => p.project_id === id)?.query_raw || "历史研究";
    const archiveVersion = id => {
      const index = archive.findIndex(n => n.node_id === id);
      return index < 0 ? "此前版本" : "版本 " + (index + 1);
    };

    panel.innerHTML = `
      <div id="m6-campaign-workspace"></div>
      <details class="surface-card record-details"><summary>校准信号与演化档案 · ${diffs.length} 次校准，${traces.length} 份诊断</summary>
      <div class="split-2col">
        <div class="surface-card">
          <h3 class="card-title">人类对齐信号 校准记录 (${diffs.length})</h3>
          <table class="clean-table">
            <thead><tr><th>项目</th><th>对齐 F1</th><th>修订轮数</th><th>变量修正</th></tr></thead>
            <tbody>
              ${diffs
                .slice()
                .reverse()
                .slice(0, 8)
                .map(
                  (d) => `
                <tr>
                  <td class="mono">${escapeHtml(projectTitle(d.project_id))}</td>
                  <td><strong>${d.alignment_f1}</strong></td>
                  <td>${d.revision_rounds}</td>
                  <td style="font-size:12px;">+${d.v_add.length} / -${d.v_del.length} / 合并 ${d.v_merge.length}</td>
                </tr>
              `
                )
                .join("") || `<tr><td colspan="4" class="empty-hint">确认研究边界后将显示校准结果。</td></tr>`}
            </tbody>
          </table>
        </div>

        <div class="surface-card">
          <h3 class="card-title">M5 内环跨轮诊断轨迹 (${traces.length})</h3>
          <table class="clean-table">
            <thead><tr><th>项目</th><th>五态判决</th><th>KL (bits)</th><th>盲审</th></tr></thead>
            <tbody>
              ${traces
                .slice()
                .reverse()
                .slice(0, 8)
                .map(
                  (t) => `
                <tr>
                  <td class="mono">${escapeHtml(projectTitle(t.project_id))}</td>
                  <td><span class="badge badge-blue">${studyText(t.verdict)}</span></td>
                  <td>${t.realized_kl_bits.toFixed(3)}</td>
                  <td><span class="badge ${t.blind_audit_passed ? "badge-green" : "badge-red"}">${t.blind_audit_passed ? "通过" : "拦截"}</span></td>
                </tr>
              `
                )
                .join("") || `<tr><td colspan="4" class="empty-hint">运行 M1–M5 闭环后自动沉淀诊断轨迹。</td></tr>`}
            </tbody>
          </table>
        </div>
      </div>

      <div class="surface-card">
        <h3 class="card-title">HGM 支架演化档案树 (${archive.length} 节点)</h3>
        <table class="clean-table">
          <thead><tr><th>版本</th><th>上个版本</th><th>策略块</th><th>得分</th><th>状态</th></tr></thead>
          <tbody>
            ${archive
              .slice()
              .reverse()
              .slice(0, 10)
              .map(
                (n) => `
              <tr>
                <td class="mono">${escapeHtml(archiveVersion(n.node_id))}</td>
                <td class="mono">${escapeHtml(n.parent_id ? archiveVersion(n.parent_id) : "初始版本")}</td>
                <td class="mono">${studyText(n.block_id, "研究策略")}</td>
                <td><strong>${n.score.toFixed(3)}</strong></td>
                <td><span class="badge ${n.promoted ? "badge-green" : "badge-slate"}">${n.promoted ? "已晋升" : "候选归档"}</span></td>
              </tr>
            `
              )
              .join("") || `<tr><td colspan="5" class="empty-hint">尚未执行纪元进化。</td></tr>`}
            </tbody>
          </table>
        </div>
      </details>`;
    ResearchCampaign.mount($("m6-campaign-workspace"), m6, {api, escapeHtml, reload:loadM6});
  }

  // ==================== GLOBAL EVENT BINDINGS & INIT ====================
  function bindStaticEvents() {
    // Sidebar main navigation
    document.querySelectorAll("#main-nav .nav-item").forEach((btn) => {
      btn.addEventListener("click", () => {
        const target = btn.dataset.view;
        if (!state.currentProjectId && target !== "system") {
          setView("welcome");
          toast("请先发起一个新研究项目");
          return;
        }
        setView(target);
      });
    });

    // KB subtabs
    document.querySelectorAll("#kb-subtabs .subtab-btn").forEach((btn) => {
      btn.addEventListener("click", () => setKBTab(btn.dataset.kbtab));
    });

    // System subtabs
    document.querySelectorAll("#sys-subtabs .subtab-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.sysTab = btn.dataset.systab;
        if(state.sysTab==="m6") loadM6();
        document.querySelectorAll("#sys-subtabs .subtab-btn").forEach((b) =>
          b.classList.toggle("active", b.dataset.systab === state.sysTab)
        );
        document.querySelectorAll(".sys-subpanel").forEach((p) =>
          p.classList.toggle("active", p.id === `sys-panel-${state.sysTab}`)
        );
      });
    });

    // Drawer tabs & toggle
    document.querySelectorAll(".drawer-tab").forEach((btn) => {
      btn.addEventListener("click", () => setDrawerTab(btn.dataset.dtab, true));
    });
    $("btn-toggle-drawer").addEventListener("click", () => {
      $("right-drawer").classList.toggle("collapsed");
    });
    $("btn-close-drawer").addEventListener("click", () => {
      $("right-drawer").classList.add("collapsed");
    });
    $("btn-toggle-sidebar").addEventListener("click", () => {
      $("sidebar").classList.toggle("hidden-mobile");
      $("sidebar-scrim").hidden = $("sidebar").classList.contains("hidden-mobile");
    });

    // Graph zoom & context projector controls
    const projBtn = $("btn-preview-projector");
    if (projBtn) {
      projBtn.addEventListener("click", () => openProjectorPreview("M1_FRAME"));
    }
    $("btn-graph-zoom-in").addEventListener("click", () => {
      state.graphZoom = Math.min(1.6, +(state.graphZoom + 0.15).toFixed(2));
      if (state.kbData) renderT1GraphAndStats(state.kbData);
    });
    $("btn-graph-zoom-out").addEventListener("click", () => {
      state.graphZoom = Math.max(0.65, +(state.graphZoom - 0.15).toFixed(2));
      if (state.kbData) renderT1GraphAndStats(state.kbData);
    });
    $("btn-graph-reset").addEventListener("click", () => {
      state.graphZoom = 1.0;
      state.graphPositions = {};
      if (state.kbData) renderT1GraphAndStats(state.kbData);
    });

    $("welcome-form").addEventListener("submit",startNewResearch);
    $("btn-open-new-project").onclick=()=>setView("welcome");
    $("btn-close-sidebar").onclick=closeSidebar;
    $("sidebar-scrim").onclick=closeSidebar;
    $("btn-refresh-projects").onclick=()=>syncProjects().catch(err=>toast(err.message,true));
    document.addEventListener("keydown",ev=>{
      if(ev.key==="Escape") {closeSidebar();$("right-drawer").classList.add("collapsed");}
    });
    // Copilot form & quick prompts
    $("copilot-form").addEventListener("submit", (ev) => {
      ev.preventDefault();
      const input = $("copilot-input");
      const q = input.value.trim();
      input.value = "";
      askCopilot(q);
    });
    document.querySelectorAll(".quick-q").forEach((btn) => {
      btn.addEventListener("click", () => askCopilot(btn.dataset.q));
    });
  }

  document.addEventListener("DOMContentLoaded", async () => {
    bindStaticEvents();
    window.addEventListener("hashchange", () => {
      const linked = new URLSearchParams(location.hash.slice(1)).get("project");
      if (linked && state.projects.some(p => p.project_id === linked)) selectProject(linked);
    });
    await loadProjects();
  });
})();
