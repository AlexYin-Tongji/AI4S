const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const test = require("node:test");
const vm = require("node:vm");

const assets = path.resolve(__dirname, "../../src/rsi/ui/static");
const katex = require(path.join(assets, "vendor/katex/katex.min.js"));
const {render} = vm.runInNewContext(
  fs.readFileSync(path.join(assets, "formula.js"), "utf8") + "\nResearchMath", {katex}
);
const escape = s => s.replaceAll("&", "&amp;").replaceAll("<", "&lt;").replaceAll(">", "&gt;");

test("archived mixed Chinese and Unicode expressions retain prose and typeset complete variable names", () => {
  const result = render("定义：p_sys^C=(1/(2T))Σ_{i∈{H,C}}Σ_{t=1}^T 1[s_i(t)=C]；公平偏差 G=|α_H-α_H^fair|", escape);
  assert.match(result, /^定义：/);
  assert.match(result, /；公平偏差 /);
  assert.match(result, /<mfrac>/);
  assert.match(result, /<msubsup>/);
  assert.match(result, /\\mathrm\{sys\}/);
  assert.match(result, /\\mathrm\{fair\}/);
  assert.match(result, /\\sum/);
  assert.match(result, /<mo[^>]*>∑<\/mo>/);
  assert.doesNotMatch(result, /<mspace linebreak="newline"/);
  assert.match(result, /\\\{H,C\\\}/);
});

test("explicit TeX, plain text and invalid expressions can coexist", () => {
  const result = render("均值：\\(\\frac{1}{n}\\sum_i x_i\\)；说明；$\\unknown{a<b}$", escape);
  assert.match(result, /<math /);
  assert.match(result, /<mfrac>/);
  assert.ok(result.endsWith("；说明；$\\unknown{a&lt;b}$"));
  assert.equal(render("该指标由研究者确认。", escape), "该指标由研究者确认。");
});
