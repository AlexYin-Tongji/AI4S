const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");

const asset = name => fs.readFileSync(path.join(__dirname,"../../src/rsi/ui/static",name),"utf8");
const plainText = html => html.replace(/<[^>]*>/g, "");

test("the journal shows saved review progress and uses the active project's scientific names", async () => {
  const host = {firstElementChild:{}, querySelector:()=>null, querySelectorAll:()=>[], append(){}};
  const sandbox = {document:{getElementById:()=>host}, clearTimeout, setTimeout,
    createExperimentRecords:()=>({verified:()=>true, projectPanel:()=>null})};
  vm.createContext(sandbox);
  vm.runInContext(asset("research-labels.js")+asset("journal.js"),sandbox);

  const project = {project_id:"proj_test",charter_locked:true};
  const objective = {objective_id:"obj_test",problem_statement:"合作稳定性（outcome_coop_game）",
    framing_rationale:"f_grid_capacity_idx、f_other_value 与 outcome_coop_game"};
  const draft = {probe:{columns:["f_grid_capacity_idx","f_other_value"],column_labels:["有效供给指数","外生扰动强度"]},
    competing_hypotheses:[{hid:"H0_registered_null",summary:"基线模型：f_grid_capacity_idx 改变时检验 P_coop。",prior_weight:0.4}]};
  const run = {run_id:"run_test",kind:"inner_loop",stage:"M2",status:"failed",stop_code:"MODEL_TIMEOUT",
    error:"m2_adversary 在 90 秒内未完成。",can_resume_draft:true,iteration:1,
    events:[{stage:"M1",iteration:1,state:"completed",artifact:objective,at:"2026-01-01T00:00:00Z"},
      {stage:"M2",iteration:1,state:"progress",detail:"正在审核第 1 版候选",at:"2026-01-01T00:01:00Z"}],
    draft_events:[{event_type:"CANDIDATE_DRAFT",timestamp:"2026-01-01T00:02:00Z",
      payload:{objective_id:objective.objective_id,revision:0,attempt_id:"draft_test",draft}}]};
  const api = async url => {
    if (url.startsWith("/api/runs?")) return {runs:[run]};
    if (url.startsWith("/api/runs/")) return {run};
    if (url.endsWith("/m1/objectives")) return {objectives:[objective]};
    if (url.endsWith("/m0")) return {calibration_package:{card3_t1:{nodes:[
      {node_id:"outcome_coop_game",name:"项目合作指标"},{node_id:"f_grid_capacity_idx",name:"现场供给指数"}]}}};
    return {};
  };
  const journal = sandbox.createResearchJournal({api,escapeHtml:String,renderMarkdown:String,currentProject:()=>project});
  await journal.open(project.project_id);
  let view = plainText(host.innerHTML);
  assert.match(view,/审核超时 · 可继续/);
  assert.match(view,/已保存 1 版候选/);
  assert.match(view,/正在审核第 1 版候选/);
  assert.match(view,/继续审核候选/);
  assert.match(view,/有效供给指数、外生扰动强度 与 项目合作指标/);
  assert.match(view,/P_coop/);
  assert.doesNotMatch(view,/m2_adversary|outcome_coop_game|f_other_value|H0_registered_null/);

  draft.probe.column_labels = [];
  await journal.open(project.project_id);
  view = plainText(host.innerHTML);
  assert.match(view,/现场供给指数、other value 与 项目合作指标/);
});
