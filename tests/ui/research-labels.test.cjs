const test = require("node:test");
const assert = require("node:assert/strict");
const labels = require("../../src/rsi/ui/static/research-labels.js");

test("research names are scoped to the current project and identifiers remain usable", () => {
  const node = {node_id: "outcome_coop_game", name: "运营商合作结果"};
  const view = labels.create({
    nodes: [node],
    definitions: [{def_id: "od_stability", metric_name: "合作稳定概率"}],
    sources: [{source_id: "src_7961", title: "收益共享与运营商协作"}],
    sets: [{hypothesis_set_id: "hset_7632", competing_hypotheses: [{hid: "H2_spline", role: "COMPETING_MECHANISM"}]}],
  });
  assert.equal(view.prose("对 outcome_coop_game 的观察见 src_7961"), "对 运营商合作结果 的观察见 收益共享与运营商协作");
  assert.equal(view.prose("合作结果（outcome_coop_game）"), "合作结果");
  assert.equal(view.prose("hset_7632 / H2_spline / od_stability"), "第 1 组候选 / H2 / 合作稳定概率");
  assert.equal(view.prose("CODE_SIM_SANDBOX"), "计算实验");
  assert.equal(view.prose("m0.qllm_extract.instruction"), "文献证据提取");
  assert.equal(labels.create().label(node.node_id), "结果变量");
  assert.equal(node.node_id, "outcome_coop_game");
});

test("scientific notation, citation URLs and original workspace filenames survive presentation", () => {
  const view = labels.create();
  const evidence = "P_coop + x_i，$f_grid \u2265 0$。https://archive.org/raw/f_grid；analysis_inputs.csv";
  assert.equal(view.prose(evidence), evidence);
  assert.equal(view.label("well-defined English term"), "well-defined English term");
  assert.equal(view.label("untitled_condition"), "untitled condition");
});
