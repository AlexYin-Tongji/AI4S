"""Compile, execute and archive the M3-signed scalar numerical experiment."""

from __future__ import annotations

import ast
import csv
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from uuid import uuid4

import numpy as np
from scipy.stats import chi2

from rsi.anchor import numerical_python
from rsi.m2.prior_sandbox import PriorSyntaxSandbox
from rsi.m3.computational import ComputationalExperiment, FUNCTIONS, PythonExperiment
from rsi.types import EvidenceScope


def _sha(path):
    return "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()


def _write_json(path, payload):
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


class _NumericalNames(ast.NodeTransformer):
    def visit_Name(self, node):
        if node.id in FUNCTIONS:
            return node
        return ast.Subscript(value=ast.Name(id="values", ctx=ast.Load()),
                             slice=ast.Constant(node.id), ctx=ast.Load())

    def visit_Constant(self, node):
        return ast.Constant(float(node.value))


def _python(source):
    return ast.unparse(_NumericalNames().visit(ast.parse(source, mode="eval")))


def compile_script(spec: ComputationalExperiment) -> str:
    """Emit plain, replayable Python from already validated expressions, with no eval."""
    code = [
        '"""M3 numerical experiment. Run python -I experiment.py with inputs.json alongside it."""',
        "from math import sin, cos, exp, log, sqrt, tanh, pi, isfinite, fsum",
        "import json", "import random", "import statistics", "from pathlib import Path", "",
    ]
    for fn, expressions in [("initial_state", spec.initial_state), ("update_state", spec.update_state)]:
        code.extend([f"def {fn}(values):", "    return {"])
        for key, expression in expressions.items():
            code.append(f"        {key!r}: {_python(expression)},")
        code.extend(["    }", ""])
    code.extend(["def measure(values):", "    return " + _python(spec.metric.expression), "", _RUNNER])
    return "\n".join(code)


_RUNNER = '''
def finite(value):
    value = float(value)
    if not isfinite(value):
        raise ValueError("Experiment produced a non-finite state or measurement.")
    return value


def run_condition(inputs, condition, seed):
    cells, steps = inputs["cells"], inputs["steps"]
    rng = random.Random(seed)
    values = dict(condition["parameters"], pi=pi, cells=cells, steps=steps, step=0)
    sources = inputs["data_series"]
    values.update({k: seq[0] for k, seq in sources.items()})
    states = []
    for i in range(cells):
        values.update(cell=i, noise=rng.uniform(-1, 1))
        states.append({k: finite(v) for k, v in initial_state(values).items()})
    totals = []
    low, high = float("inf"), float("-inf")
    trajectory = []
    for step in range(steps):
        values["step"] = step
        values.update({k: seq[step] for k, seq in sources.items()})
        next_states = []
        for i in range(cells):
            values.update(states[i], cell=i, noise=rng.uniform(-1, 1))
            values.update({"left_" + k: v for k, v in states[(i-1) % cells].items()})
            values.update({"right_" + k: v for k, v in states[(i+1) % cells].items()})
            next_states.append({k: finite(v) for k, v in update_state(values).items()})
        states = next_states
        measurements = []
        for i in range(cells):
            values.update(states[i], cell=i, noise=rng.uniform(-1, 1))
            values.update({"left_" + k: v for k, v in states[(i-1) % cells].items()})
            values.update({"right_" + k: v for k, v in states[(i+1) % cells].items()})
            measurements.append(finite(measure(values)))
        average = fsum(measurements) / cells
        if step >= inputs["warmup_steps"]:
            totals.append(average)
            low, high = min(low, min(measurements)), max(high, max(measurements))
        if step % max(1, (steps + 23) // 24) == 0 or step == steps - 1:
            trajectory.append({"step": step + 1, "spatial_mean": average})
    result = {"mean": fsum(totals)/len(totals), "last_mean": totals[-1],
              "minimum": low, "maximum": high}[inputs["aggregation"]]
    return {"seed": seed, "value": finite(result), "trajectory": trajectory}


def main():
    folder = Path(__file__).resolve().parent
    inputs = json.loads((folder / "inputs.json").read_text(encoding="utf-8"))
    results = []
    for c in inputs["conditions"]:
        samples = [run_condition(inputs, c, seed) for seed in inputs["seeds"]]
        values = [s["value"] for s in samples]
        results.append({"condition": c["name"], "parameters": c["parameters"],
                        "mean": statistics.mean(values), "sd": statistics.stdev(values) if len(values)>1 else 0.0,
                        "replicates": samples})
    baseline = next(r for r in results if r["condition"] == inputs["baseline_condition"])
    for r in results:
        r["delta_from_baseline"] = r["mean"] - baseline["mean"]
    out = {"metric": inputs["metric_name"], "units": inputs["metric_units"], "measurements": results}
    (folder / "results.json").write_text(json.dumps(out, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
'''


def _bootstrap_hdi(diffs: list[float], seed: int, credible_mass: float = 0.95) -> tuple[float, float]:
    arr = np.asarray(diffs, dtype=float)
    if arr.size == 0:
        return (0.0, 0.0)
    if arr.size == 1:
        val = float(arr[0])
        return (round(val, 6), round(val, 6))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(1000, arr.size))
    means = np.sort(np.mean(arr[idx], axis=1))
    win = max(1, min(len(means) - 1, int(math.floor(credible_mass * len(means)))))
    widths = means[win:] - means[: len(means) - win]
    best = int(np.argmin(widths))
    return (round(float(means[best]), 6), round(float(means[best + win]), 6))


def _score_in_silico_experiment(
    ctx,
    protocol,
    model_sources: dict[str, str],
    null_hid: str,
    target_edge_ids: list[str],
    spec,
    results: dict,
    seeds: list[int],
) -> dict:
    """Frozen Anchor deterministic hypothesis scoring for aligned computational simulations (Mode A & Mode B)."""
    design = protocol.selected_design
    scoring_mode = getattr(spec, "scoring_mode", "prediction_vs_simulation")
    measurements = results.get("measurements") or []
    mech_measurements = results.get("mechanism_measurements") or {}
    response_mode = design.execution_spec.get("response_mode", "categorical")
    sigma_floor = 0.08

    if scoring_mode == "mechanism_ablation" and mech_measurements and set(mech_measurements) == set(model_sources):
        hids = list(model_sources.keys())
        per_ll: dict[str, float] = {h: 0.0 for h in hids}
        ppc_pvals: dict[str, float] = {}
        n_conds = len(next(iter(mech_measurements.values())))
        for c_idx in range(n_conds):
            cond_means = {h: float(mech_measurements[h][c_idx]["mean"]) for h in hids}
            cond_sds = {h: float(mech_measurements[h][c_idx]["sd"]) for h in hids}
            best_c = max(cond_means.values())
            for h in hids:
                sigma_c = max(cond_sds[h], sigma_floor)
                err = best_c - cond_means[h]
                per_ll[h] += -0.5 * ((err / sigma_c) ** 2) - math.log(sigma_c)
        # Seed-reproducibility PPC & paired effect HDI vs NULL_BASELINE
        non_null = [h for h in hids if h != null_hid]
        best_mech = max(non_null, key=lambda h: per_ll[h]) if non_null else null_hid
        for h in hids:
            cvs = [
                float(row["sd"]) / max(abs(float(row["mean"])), 0.25)
                for row in mech_measurements[h]
            ]
            # Higher cross-seed instability lowers PPC p-value; consistent replicates pass cleanly.
            chi2_stat = sum((cv / 0.35) ** 2 for cv in cvs)
            ppc_pvals[h] = round(float(chi2.sf(chi2_stat, max(1, len(cvs)))), 6)
        paired_diffs: list[float] = []
        for row_best, row_null in zip(mech_measurements[best_mech], mech_measurements[null_hid]):
            for rb, rn in zip(row_best.get("replicates", []), row_null.get("replicates", [])):
                paired_diffs.append(float(rb["value"]) - float(rn["value"]))
        effect_hdi = _bootstrap_hdi(paired_diffs, seeds[0])
        has_structured_residual = all(p < 0.01 for h, p in ppc_pvals.items() if h != null_hid)
        edge_updates = _derive_edge_updates(
            target_edge_ids=target_edge_ids,
            per_ll=per_ll,
            null_hid=null_hid,
            effect_hdi=effect_hdi,
            n_units=n_conds,
            evidence_scope=EvidenceScope.IN_SILICO,
        )
        return {
            "scored": True,
            "model_scoring": "in_silico_mechanism_ablation",
            "per_hypothesis_log_likelihoods": {h: round(v, 6) for h, v in per_ll.items()},
            "ppc_pvals_mechanistic": ppc_pvals,
            "has_structured_residual": has_structured_residual,
            "effect_hdi": effect_hdi,
            "empirical_edge_updates": edge_updates,
            "per_hypothesis_predictions": {
                h: [round(float(r["mean"]), 6) for r in mech_measurements[h]] for h in hids
            },
        }

    # Mode A: prediction_vs_simulation — requires aligned condition vectors + multi-hypothesis linkage
    if len(spec.hypothesis_links) < 2 and not design.execution_spec.get("condition_design_aligned"):
        return {"scored": False}

    eval_matrix: list[list[float]] | None = None
    input_columns = design.execution_spec.get("input_columns") or []
    if input_columns and all(all(col in row["parameters"] for col in input_columns) for row in measurements):
        eval_matrix = [[float(row["parameters"][col]) for col in input_columns] for row in measurements]
    elif len(measurements) == len(design.design_matrix):
        eval_matrix = [list(map(float, r)) for r in design.design_matrix]

    if not eval_matrix or len(eval_matrix) < 2:
        return {"scored": False}

    sandbox = PriorSyntaxSandbox(timeout_seconds=15.0)
    preds: dict[str, list[float]] = {}
    for hid, code in model_sources.items():
        try:
            preds[hid] = sandbox.predict_designs(ctx, code, [eval_matrix], 200, seeds[0], response_mode)[0]
        except (ValueError, OSError):
            return {"scored": False}

    obs_raw = np.asarray([float(row["mean"]) for row in measurements], dtype=float)
    obs_sds = np.asarray([float(row["sd"]) for row in measurements], dtype=float)
    n_reps = max(1, min(len(row.get("replicates", [])) for row in measurements))

    # Align scale cleanly when response_mode is categorical or unbounded scalar
    if response_mode == "categorical" and np.all(obs_raw >= 0) and float(np.sum(obs_raw)) > 0:
        scale_div = float(np.sum(obs_raw))
        obs_eval = obs_raw / scale_div
        sd_eval = obs_sds / scale_div
    elif np.all(obs_raw >= -0.25) and np.all(obs_raw <= 1.25):
        obs_eval = obs_raw
        sd_eval = obs_sds
    else:
        obs_std = float(np.std(obs_raw)) or 1.0
        obs_eval = (obs_raw - float(np.mean(obs_raw))) / obs_std
        sd_eval = obs_sds / obs_std
        preds = {
            hid: ((np.asarray(p, dtype=float) - float(np.mean(p))) / (float(np.std(p)) or 1.0)).tolist()
            for hid, p in preds.items()
        }

    per_ll = {}
    ppc_pvals = {}
    best_residuals: dict[str, np.ndarray] = {}
    df = max(1, len(measurements) - 1)
    for hid, pred_list in preds.items():
        pred_arr = np.asarray(pred_list, dtype=float)
        resid = obs_eval - pred_arr
        best_residuals[hid] = resid
        sigmas = np.maximum(sd_eval, sigma_floor)
        ll = float(np.sum(-0.5 * ((resid / sigmas) ** 2) - np.log(sigmas) - 0.5 * math.log(2.0 * math.pi)))
        per_ll[hid] = round(ll, 6)
        ses = np.maximum(sd_eval / math.sqrt(n_reps), 0.04)
        chi2_stat = float(np.sum((resid / ses) ** 2))
        ppc_pvals[hid] = round(float(chi2.sf(chi2_stat, df)), 6)

    non_null = [h for h in per_ll if h != null_hid]
    best_mech = max(non_null, key=lambda h: per_ll[h]) if non_null else null_hid
    best_res = best_residuals[best_mech]
    ses_best = np.maximum(sd_eval / math.sqrt(n_reps), 0.04)
    z_max = float(np.max(np.abs(best_res / ses_best)))
    same_sign_bias = len(best_res) >= 3 and (bool(np.all(best_res > 0)) or bool(np.all(best_res < 0))) and float(np.mean(np.abs(best_res))) > 0.10
    has_structured_residual = bool(z_max >= 3.0 or same_sign_bias)

    baseline_row = next((r for r in measurements if r["condition"] == spec.baseline_condition), measurements[0])
    alt_rows = [r for r in measurements if r["condition"] != baseline_row["condition"]] or [measurements[-1]]
    top_alt = max(alt_rows, key=lambda r: abs(float(r.get("delta_from_baseline", 0.0))))
    paired_diffs = [
        float(ra["value"]) - float(rb["value"])
        for ra, rb in zip(top_alt.get("replicates", []), baseline_row.get("replicates", []))
    ]
    effect_hdi = _bootstrap_hdi(paired_diffs, seeds[0])

    edge_updates = _derive_edge_updates(
        target_edge_ids=target_edge_ids,
        per_ll=per_ll,
        null_hid=null_hid,
        effect_hdi=effect_hdi,
        n_units=len(measurements),
        evidence_scope=EvidenceScope.IN_SILICO,
    )
    return {
        "scored": True,
        "model_scoring": "in_silico_prediction_vs_simulation",
        "per_hypothesis_log_likelihoods": per_ll,
        "ppc_pvals_mechanistic": ppc_pvals,
        "has_structured_residual": has_structured_residual,
        "effect_hdi": effect_hdi,
        "empirical_edge_updates": edge_updates,
        "per_hypothesis_predictions": {h: [round(float(v), 6) for v in p] for h, p in preds.items()},
    }


def _derive_edge_updates(
    target_edge_ids: list[str],
    per_ll: dict[str, float],
    null_hid: str,
    effect_hdi: tuple[float, float] | None,
    n_units: int,
    evidence_scope: EvidenceScope,
    rope: tuple[float, float] = (-0.05, 0.05),
) -> dict[str, dict]:
    """Deterministically convert signed test results into bounded T1 ACE sufficient-statistics updates."""
    if not target_edge_ids or not per_ll:
        return {}
    non_null = [h for h in per_ll if h != null_hid]
    if not non_null:
        return {}
    best_ll = max(per_ll[h] for h in non_null)
    null_ll = per_ll.get(null_hid, best_ll)
    log_bf = best_ll - null_ll
    grade_weight = 0.65 if evidence_scope == EvidenceScope.IN_SILICO else 1.0
    n_cap = 12.0 if evidence_scope == EvidenceScope.IN_SILICO else 20.0
    n_eff = min(n_cap, float(max(2, n_units)))
    out_of_rope = effect_hdi is not None and (effect_hdi[1] < rope[0] or effect_hdi[0] > rope[1])
    in_rope = effect_hdi is not None and (effect_hdi[0] >= rope[0] and effect_hdi[1] <= rope[1])

    if log_bf > 1.1 and out_of_rope:
        k_val = round(n_eff * 0.90, 4)
        r_delta = (round(n_eff * grade_weight, 4), 0.0, 0.0, 0.0, 0.0)
    elif in_rope or log_bf < -1.1:
        k_val = round(n_eff * 0.10, 4)
        r_delta = (0.0, 0.0, 0.0, 0.0, round(n_eff * grade_weight, 4))
    else:
        k_val = round(n_eff * 0.50, 4)
        r_delta = (round(n_eff * 0.20 * grade_weight, 4), 0.0, 0.0, round(n_eff * 0.15 * grade_weight, 4), round(n_eff * 0.15 * grade_weight, 4))

    return {
        eid: {
            "k": k_val,
            "n": n_eff,
            "grade_weight": grade_weight,
            "evidence_scope": evidence_scope.value,
            "causal_r_delta": list(r_delta),
        }
        for eid in target_edge_ids
    }


def execute_computational_experiment(
    project_dir, ctx, protocol, model_sources, vault, req,
    *, null_hid: str = "", target_edge_ids: list[str] | None = None,
):
    design = protocol.selected_design
    multifile = "python_experiment" in design.execution_spec
    if multifile:
        spec = PythonExperiment.model_validate(design.execution_spec["python_experiment"])
        row_limit = spec.data_rows
        metric_name, units = spec.metric_name, spec.metric_units
        metric_definition = {"expression": spec.metric_definition, "entrypoint": "experiment.run"}
        expected_source = spec.files
        driver_name = "replay.py"
    else:
        spec = ComputationalExperiment.model_validate(design.execution_spec["computational_experiment"])
        row_limit = spec.steps
        metric_name, units = spec.metric.name, spec.metric.units
        metric_definition = spec.metric.model_dump()
        expected_source = {"experiment.py": compile_script(spec)}
        driver_name = "experiment.py"
    if set(spec.hypothesis_links) - set(model_sources):
        raise ValueError("此计算方案引用了未预注册的候选 ID。")
    seeds = req.seeds
    if len(set(seeds)) != len(seeds):
        raise ValueError("实验复现种子必须互异。")
    if not multifile and spec.cells * spec.steps * len(spec.conditions) * len(spec.initial_state) * len(seeds) > 3_000_000:
        raise ValueError("各随机种子合计超过 3000000 次状态计算的执行上限。")
    series = {alias: [] for alias in spec.data_columns}
    provenance = None
    if bool(spec.data_columns) != bool(req.dataset_id):
        raise ValueError("引用数据时必须同时签入 dataset_id 和 data_columns。")
    if req.dataset_id:
        path = vault.get_verified_path(ctx, req.dataset_id)
        entry = next(e for e in vault.list_entries(ctx) if e.dataset_id == req.dataset_id)
        with path.open(encoding="utf-8-sig", newline="") as src:
            reader = csv.DictReader(src)
            if not set(spec.data_columns.values()) <= set(reader.fieldnames or []):
                raise ValueError("观测数据中缺少实验指定的数值列。")
            for row in reader:
                for alias, column in spec.data_columns.items():
                    value = float(row[column])
                    if not math.isfinite(value):
                        raise ValueError(f"观测数据列 {column} 出现非有限值。")
                    series[alias].append(value)
                if len(next(iter(series.values()))) == row_limit:
                    break
            if len(next(iter(series.values()))) != row_limit:
                raise ValueError("CSV 有效行数不足以覆盖签名实验步数。")
        provenance = {"dataset_id": req.dataset_id, "sha256": entry.sha256, "columns": spec.data_columns,
                      "rows_used": row_limit, "source_kind": getattr(entry, "source_kind", "user_upload"),
                      "column_units":getattr(entry, "column_units", {}), "source_title":getattr(entry, "source_title", ""),
                      "catalog_url":getattr(entry,"catalog_url",None)}

    base = project_dir.resolve()
    if not protocol.protocol_id.startswith("proto_") or not protocol.protocol_id.isidentifier():
        raise ValueError("协议标识无法用作实验归档路径。")
    folder = base / "experiments" / protocol.protocol_id
    if not folder.resolve().is_relative_to(base):
        raise ValueError("计算实验归档路径越过项目根目录。")
    folder.mkdir(parents=True, exist_ok=True)
    dest = folder / ("exec_" + uuid4().hex[:16])
    with tempfile.TemporaryDirectory(dir=folder, prefix=".pending-") as tmp:
        stage = Path(tmp) / "output"
        stage.mkdir()
        for name, code in expected_source.items():
            (stage/name).write_text(code, encoding="utf-8")
        if multifile:
            (stage/driver_name).write_bytes(Path(numerical_python.__file__).read_bytes())
        inputs = {**spec.model_dump(exclude={"metric", "files"}), "data_series": series, "data_provenance": provenance,
                  "metric_name": metric_name, "metric_units": units,
                  "source_files":list(expected_source), "seeds": seeds}
        if not multifile:
            inputs["aggregation"] = spec.metric.aggregation
        _write_json(stage / "inputs.json", inputs)
        # Model arithmetic is compiled from an allowlisted grammar. Only this host-authored
        # driver receives filesystem capabilities for these two fixed JSON paths.
        env = {k:v for k,v in os.environ.items() if k.upper() in {"SYSTEMROOT", "WINDIR", "TMP", "TEMP"}}
        error = ""
        try:
            proc = subprocess.run([sys.executable, "-I", "-S", "-B", driver_name], cwd=stage,
                                  env=env, capture_output=True, timeout=30, encoding="utf-8", errors="replace")
            if proc.returncode:
                tail = (proc.stderr.strip().splitlines() or ["unknown error"])[-1][:400]
                frames = [(Path(file).name,line) for file,line in re.findall(r'File "([^"]+)", line (\d+)',proc.stderr)
                          if Path(file).name in expected_source]
                location = f"{frames[-1][0]}:{frames[-1][1]} · " if frames and "At " not in tail else ""
                error = "计算实验执行失败：" + location + tail
        except subprocess.TimeoutExpired:
            error = "计算实验超过 30 秒，需减少步数或计算规模。"
        if error:
            _write_json(stage/"results.json", {"status":"failed", "error":error, "measurements":[]})
        results = json.loads((stage / "results.json").read_text(encoding="utf-8"))
        (stage / "README.md").write_text(
            f"# {design.title}\n\n{spec.scientific_question}\n\n"
            f"在本目录执行 `python -I -S {driver_name}`，将使用 inputs.json 重算 results.json。"
            "每对实验条件共享随机种子。"
            "结果为模型计算值。输入中使用的观测列及来源哈希见 inputs.json。\n",
            encoding="utf-8")
        hashes = {path.name: _sha(path) for path in sorted(stage.iterdir())}
        manifest = {"protocol_id": protocol.protocol_id, "protocol_hash": protocol.protocol_hash, "execution_id":dest.name,
                    "objective_id": protocol.parent_objective_id, "hypothesis_set_id": protocol.hypothesis_set_id,
                    "preregistration_hash": protocol.preregistration_hash, "evidence_kind": "computational_experiment",
                    "status":"failed" if error else "completed", "error":error, "replay_entrypoint":driver_name,
                    "hypothesis_links": spec.hypothesis_links, "experiment": spec.model_dump(),
                    "model_source_sha256": {hid: hashlib.sha256(code.encode()).hexdigest() for hid, code in model_sources.items()},
                    "runtime": sys.version, "files": hashes}
        _write_json(stage/"manifest.json", manifest)
        hashes["manifest.json"] = _sha(stage/"manifest.json")
        stage.rename(dest)
    measurements = [{k:v for k,v in row.items() if k != "replicates"} for row in results["measurements"]]
    scoring = (
        _score_in_silico_experiment(
            ctx=ctx,
            protocol=protocol,
            model_sources=model_sources,
            null_hid=null_hid or next(iter(model_sources), ""),
            target_edge_ids=target_edge_ids or [],
            spec=spec,
            results=results,
            seeds=seeds,
        )
        if not error
        else {"scored": False}
    )
    condition_hashes = sorted(
        hashlib.sha256(
            json.dumps(
                [getattr(spec, "scoring_mode", "prediction_vs_simulation"), row["parameters"], hashes.get("experiment.py", "")],
                sort_keys=True,
            ).encode()
        ).hexdigest()
        for row in results["measurements"]
    ) if not error else []
    if scoring.get("scored"):
        interpretation = (
            "【仿真内评分 · IN_SILICO】冻结锚点已在多随机种子下完成签名计算仿真并与预注册竞争假设确定性对标；"
            "统计后验、PPC 与效应区间在已声明仿真公理内有效，但仍不等同于真实世界现场观测。"
        )
    elif provenance:
        interpretation = (
            f"程序使用经哈希核验的 {provenance['rows_used']} 行观测作为输入。每个情形的指标来自签名算法在这些数据上的计算；"
            "与基线的差值本身不能确认候选机理，也不能直接更新实证后验。"
        )
    else:
        interpretation = "测量值来自签名数值模型在不同条件下的计算。它们描述给定模型的行为，不能直接判定现场因果关系或更新竞争假设的实证后验。"
    metrics_payload = {
        "data_source": "computational_experiment",
        "evidence_scope": EvidenceScope.IN_SILICO.value,
        "scoring_mode": getattr(spec, "scoring_mode", "prediction_vs_simulation"),
        "model_scoring": scoring.get("model_scoring", "descriptive_computational"),
        "scientific_question": spec.scientific_question,
        "program_kind": "python_files" if multifile else "numerical_equations",
        "baseline_condition": spec.baseline_condition,
        "metric_name": metric_name,
        "metric_units": units,
        "metric_definition": metric_definition,
        "measurements": measurements,
        "seed_count": len(seeds),
        "data_provenance": provenance,
        "input_basis": "verified_observations" if provenance else "model_parameters",
        "hypothesis_links": spec.hypothesis_links,
        "assumptions": spec.assumptions,
        "interpretation": interpretation,
        "experiment_directory": dest.relative_to(base).as_posix(),
        "artifact_files": hashes,
        "computational_condition_hashes": condition_hashes,
    }
    if scoring.get("per_hypothesis_predictions"):
        metrics_payload["per_hypothesis_predictions"] = scoring["per_hypothesis_predictions"]
    if results.get("mechanism_measurements"):
        metrics_payload["mechanism_measurements"] = {
            hid: [{k: v for k, v in row.items() if k != "replicates"} for row in rows]
            for hid, rows in results["mechanism_measurements"].items()
        }
    return {
        "status": "PROTOCOL_INFEASIBLE" if error else "EXECUTED",
        "evidence_scope": EvidenceScope.IN_SILICO,
        "infeasible_reason": error or None,
        "seeds_used": [] if error else seeds,
        "dataset_id": req.dataset_id,
        "dataset_sha256": provenance["sha256"] if provenance else None,
        "n_holdout": len(measurements) * len(seeds) if scoring.get("scored") else 0,
        "guard_checks": [
            {
                "check_name": "numerical_program_and_files",
                "passed": not error,
                "detail": error or f"{len(measurements)} conditions × {len(seeds)} seeds",
            }
        ],
        "per_hypothesis_log_likelihoods": scoring.get("per_hypothesis_log_likelihoods", {}),
        "ppc_pvals_mechanistic": scoring.get("ppc_pvals_mechanistic", {}),
        "has_structured_residual": bool(scoring.get("has_structured_residual", False)),
        "effect_hdi": scoring.get("effect_hdi"),
        "empirical_edge_updates": scoring.get("empirical_edge_updates", {}),
        "metrics": metrics_payload,
    }
