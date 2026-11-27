"""Deterministic Multi-Channel Empirical Execution Adapters (Offline Data, DCE Survey, Code Sim)."""

from __future__ import annotations

import csv
import hashlib
import math
from itertools import combinations
from typing import Any, Dict, List, Optional, Protocol

import numpy as np
from scipy.optimize import minimize
from scipy.stats import chi2

from rsi.anchor.data_vault import ReadOnlyDataVault
from rsi.anchor.probe_response import joint_probe_distribution
from rsi.anchor.math_engine import compute_relative_importance_hdi, compute_ri_ranking_stability
from rsi.m2.prior_sandbox import PriorSyntaxSandbox
from rsi.m2.deduplicator import jensen_shannon_divergence_bits
from rsi.m3.schemas import SignedEmpiricalProtocol
from rsi.m4.schemas import GuardCheckOutcome, M4RunRequest, RIEstimateItem
from rsi.types import CallerContext


def _fit_mnl_laplace_posterior(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_holdout: np.ndarray,
    y_holdout: np.ndarray,
    reg_lambda: float = 0.25,
    seed: int = 42,
) -> Dict[str, Any]:
    """Fit L2-regularized Multinomial Logit via L-BFGS-B + Laplace posterior covariance on train, evaluate on holdout.

    X_*: shape (N, J, K), y_*: integer choice index in [0, J-1], shape (N,)
    """
    n_train, J, K = X_train.shape
    n_holdout = X_holdout.shape[0]

    def neg_log_post(beta: np.ndarray) -> float:
        logits = np.einsum("njk,k->nj", X_train, beta)
        logits = logits - np.max(logits, axis=1, keepdims=True)
        log_probs = logits - np.log(np.sum(np.exp(logits), axis=1, keepdims=True))
        nll = -float(np.sum(log_probs[np.arange(n_train), y_train]))
        penalty = 0.5 * reg_lambda * float(np.sum(beta ** 2))
        return nll + penalty

    def grad(beta: np.ndarray) -> np.ndarray:
        logits = np.einsum("njk,k->nj", X_train, beta)
        logits = logits - np.max(logits, axis=1, keepdims=True)
        probs = np.exp(logits)
        probs /= np.sum(probs, axis=1, keepdims=True)
        probs[np.arange(n_train), y_train] -= 1.0
        g = np.einsum("nj,njk->k", probs, X_train) + reg_lambda * beta
        return g

    res = minimize(neg_log_post, np.zeros(K), jac=grad, method="L-BFGS-B")
    if not res.success or not np.isfinite(res.fun) or not np.isfinite(res.x).all():
        raise ValueError(f"选择模型拟合未收敛：{res.message}")
    beta_hat = res.x

    # Exact Fisher / Hessian at MAP for Laplace covariance
    logits_tr = np.einsum("njk,k->nj", X_train, beta_hat)
    logits_tr -= np.max(logits_tr, axis=1, keepdims=True)
    probs_tr = np.exp(logits_tr)
    probs_tr /= np.sum(probs_tr, axis=1, keepdims=True)
    H = reg_lambda * np.eye(K)
    for i in range(n_train):
        p_i = probs_tr[i]
        W_i = np.diag(p_i) - np.outer(p_i, p_i)
        H += X_train[i].T @ W_i @ X_train[i]
    cov_post = np.linalg.inv(H + 1e-6 * np.eye(K))

    # Draw posterior particles for deterministic RI + 95% HDI
    rng = np.random.default_rng(seed)
    beta_samples = rng.multivariate_normal(mean=beta_hat, cov=cov_post, size=800, check_valid="raise")

    # Holdout out-of-sample log-likelihood & split PPC chi-square goodness-of-fit p-value
    logits_ho = np.einsum("njk,k->nj", X_holdout, beta_hat)
    logits_ho -= np.max(logits_ho, axis=1, keepdims=True)
    probs_ho = np.exp(logits_ho)
    probs_ho /= np.sum(probs_ho, axis=1, keepdims=True)
    ll_holdout = float(np.sum(np.log(np.clip(probs_ho[np.arange(n_holdout), y_holdout], 1e-12, 1.0))))
    ll_null = float(-n_holdout * math.log(J))

    return {
        "beta_hat": beta_hat,
        "cov_post": cov_post,
        "beta_samples": beta_samples,
        "ll_holdout": ll_holdout,
        "ll_null": ll_null,
        "holdout_accuracy": float(np.mean(np.argmax(probs_ho, axis=1) == y_holdout)),
    }


def _evaluate_choice_experiment(
    X: np.ndarray, y: np.ndarray, factor_names: List[str], train: np.ndarray,
    holdout: np.ndarray, seed: int,
) -> Dict[str, Any]:
    """Descriptive homogeneous choice-model attribution, separate from hypothesis scoring."""
    X_tr, X_ho = X[train], X[holdout]
    attr_ranges = np.max(np.ptp(X_tr, axis=1), axis=0)
    differences = X_tr - X_tr.mean(axis=1, keepdims=True)
    scale = np.std(differences.reshape(-1, X.shape[-1]), axis=0)
    if not np.isfinite(scale).all() or np.any(scale == 0) or np.any(attr_ranges == 0):
        raise ValueError("训练集中属性缺少选择组内变化，无法识别其相对重要性。")
    standardized = differences / scale
    if np.linalg.matrix_rank(standardized.reshape(-1, X.shape[-1])) != X.shape[-1]:
        raise ValueError("训练集组内属性共线，无法分别识别各属性的相对重要性。")
    fit_h1 = _fit_mnl_laplace_posterior(standardized, y[train],
                                       (X_ho - X_ho.mean(axis=1, keepdims=True)) / scale,
                                       y[holdout], seed=seed)
    beta_samples_best = fit_h1["beta_samples"] / scale
    # Deterministic Relative Importance (RI_k) + 95% HDI & Top-3 Ranking Stability via frozen anchor
    K = X.shape[2]
    ri_raw = compute_relative_importance_hdi(beta_samples_best, attr_ranges, credible_mass=0.95)
    rank_stab = compute_ri_ranking_stability(beta_samples_best, attr_ranges, top_k=3, rope_margin=0.03)
    names = factor_names[:K] + [f"factor_{i}" for i in range(len(factor_names), K)]
    ri_items = [
        RIEstimateItem(
            factor_name=names[i],
            mean_ri=round(ri_raw[i]["mean_ri"], 4),
            hdi_low=round(ri_raw[i]["hdi_low"], 4),
            hdi_high=round(ri_raw[i]["hdi_high"], 4),
            hdi_width=round(ri_raw[i]["hdi_width"], 4),
        )
        for i in range(K)
    ]
    max_width = max((r.hdi_width for r in ri_items), default=1.0)

    # Export Laplace posterior mean & covariance so sequential M3 BOED adapts dynamically
    post_beta_mean = (fit_h1["beta_hat"] / scale).tolist()
    post_beta_cov = (fit_h1["cov_post"] / np.outer(scale, scale)).tolist()

    return {
        "n_train": len(train),
        "n_holdout": len(holdout),
        "ri_estimates": ri_items,
        "max_ri_hdi_width": round(max_width, 4),
        "top3_rank_stability_prob": float(rank_stab["rank_stability_prob"]),
        "rank_stability_passed": bool(rank_stab["rank_stability_passed"]),
        "metrics": {
            "descriptive_mnl_holdout_accuracy": round(fit_h1["holdout_accuracy"], 4),
            "uniform_reference_log_score": round(fit_h1["ll_null"], 4),
            "descriptive_mnl_log_score": round(fit_h1["ll_holdout"], 4),
            "max_ri_hdi_width": round(max_width, 4),
            "top3_rank_stability_prob": float(rank_stab["rank_stability_prob"]),
            "beta_posterior_mean": post_beta_mean,
            "beta_posterior_cov": post_beta_cov,
            "ri_attribute_ranges": attr_ranges.tolist(),
        },
    }



def _choice_data(rows: list[dict], feature_columns: Optional[list[str]] = None):
    if not rows or None in rows[0]:
        raise ValueError("请提供 UTF-8 长表 CSV。每组至少两个选项，一行一个选项。")
    headers = {col.strip().lower(): col for col in rows[0]}
    def column(*names):
        return next((headers[name] for name in names if name in headers), None)
    group = column("choice_set_id", "task_id", "question_id", "set_id")
    chosen = column("chosen", "choice", "selected", "target", "y")
    respondent = column("respondent_id", "user_id")
    moderator = column("soc_urgent", "is_urgent", "moderator", "group")
    if not group or not chosen:
        raise ValueError("请提供 choice_set_id 和 chosen 两列，chosen 为 0/1。")
    excluded = {group, chosen, respondent, moderator, column("id"), column("option_id", "alt_id")}
    factors = feature_columns or [h for h in rows[0] if h not in excluded]
    if not factors or any(f in excluded or f not in rows[0] for f in factors) or len(set(factors)) != len(factors):
        raise ValueError("协议的 feature_columns 必须指定实际存在且互不重复的数值属性列。")
    groups = {}
    for row in rows:
        key = (row.get(respondent, ""), row[group])
        if not key[1] or (respondent and not key[0]):
            raise ValueError("观测行缺少任务/受访者 ID。")
        groups.setdefault(key, []).append(row)
    if len(groups) < 40:
        raise ValueError(f"至少需要 40 个独立选择任务，实际有 {len(groups)} 个。")
    X, y, moderators, units = [], [], [], []
    outcomes = len(next(iter(groups.values())))
    for key, alternatives in groups.items():
        if len(alternatives) != outcomes or outcomes < 2:
            raise ValueError("每组的选项数需相同且至少为 2。")
        labels = [str(r[chosen]).strip().lower() for r in alternatives]
        if any(v not in {"0", "1", "true", "false", "yes", "no"} for v in labels):
            raise ValueError("chosen 列含有非法值。")
        selected = [j for j, v in enumerate(labels) if v in {"1", "true", "yes"}]
        if len(selected) != 1:
            raise ValueError("每个任务需要恰好一个 chosen=1 的选项。")
        X.append([[float(row[c]) for c in factors] for row in alternatives])
        y.append(selected[0])
        units.append(key[0] if respondent else key[1])
        if moderator:
            moderators.append(float(alternatives[0][moderator]))
    X = np.asarray(X, dtype=float)
    if not np.all(np.isfinite(X)):
        raise ValueError("属性列含非有限数值。")
    return X, np.asarray(y), np.asarray(moderators) if moderator else None, factors, np.asarray(units)


def _try_parse_real_choice_csv(rows: list[dict], default_factor_names: list[str]):
    """Read legacy choice-upload callers while preserving original feature units."""
    try:
        return _choice_data(rows)[:4]
    except (TypeError, ValueError, KeyError):
        return None


def _blocked(check: str, message: str) -> dict:
    return {"status": "PROTOCOL_INFEASIBLE", "infeasible_reason": message,
            "guard_checks": [GuardCheckOutcome(check_name=check, passed=False, detail=message)]}


def _choice_record_hashes(X, y):
    """Return the dataset digest and task digests, invariant to IDs and row order."""
    tasks = []
    for alternatives, selected in zip(X, y):
        rows = sorted(np.asarray(np.where(row == 0, 0, row), dtype=">f8").tobytes()
                      + bytes([int(i == selected)]) for i,row in enumerate(alternatives))
        tasks.append(hashlib.sha256(b"".join(rows)).digest())
    dimensions = f"{X.shape[1]}x{X.shape[2]}:".encode()
    digest = "sha256:" + hashlib.sha256(dimensions + b"".join(sorted(tasks))).hexdigest()
    return digest, tasks


class EmpiricalChannelAdapter(Protocol):
    def execute(self, m4_ctx: CallerContext, protocol: SignedEmpiricalProtocol,
                model_sources: dict[str, str], vault: ReadOnlyDataVault, req: M4RunRequest) -> dict: ...


class OfflineDataQueryAdapter:
    """Validate frozen forward models against independently observed choices."""
    def execute(self, m4_ctx, protocol, model_sources, vault, req):
        dataset = req.dataset_id
        if protocol.selected_design.execution_spec.get("response_mode", "categorical") != "categorical":
            return _blocked("response_mode", "独立二元事件概率不能作为单一选择集内的互斥类别概率评分。")
        if not dataset:
            return _blocked("dataset_presence", "请挂载协议对应的真实选择数据 CSV。")
        try:
            path = vault.get_verified_path(m4_ctx, dataset)
            if path.suffix.lower() != ".csv":
                raise ValueError("当前观测执行器支持 UTF-8 长表选择数据 CSV。")
            features = protocol.selected_design.execution_spec.get("feature_columns")
            if not isinstance(features, list) or not features:
                raise ValueError("M3 协议需按预注册模型输入顺序指定 feature_columns。")
            with path.open("r", encoding="utf-8-sig", newline="") as source:
                X, y, _, names, units = _choice_data(list(csv.DictReader(source)), features)
            if X.shape[1:] != np.asarray(protocol.selected_design.design_matrix).shape:
                raise ValueError("数据的备选项数或属性数与 M3 签名设计矩阵不一致。")
            observed_records_sha256, record_hashes = _choice_record_hashes(X,y)
            seed = req.seeds[0]
            rng = np.random.default_rng(seed)
            available_tasks = len(X)
            design_size = protocol.selected_design.sample_size
            if design_size > len(X):
                raise ValueError(f"签名协议要求 {design_size} 个选择任务，数据中有 {len(X)} 个。请调整样本量或补充观测。")
            if design_size < 40:
                raise ValueError("观测验证的签名样本量至少应为 40 个任务。")
            indices = rng.choice(len(X), size=design_size, replace=False)
            X, y, units = X[indices], y[indices], units[indices]
            unique_units = np.unique(units)
            if len(unique_units) < 2:
                raise ValueError("至少需要两组独立样本才能按受访者或任务划分留出集。")
            order = rng.permutation(len(unique_units))
            train_count = min(len(order)-1, max(1, int(0.8*len(order))))
            train_mask = np.isin(units, unique_units[order[:train_count]])
            train, test = np.flatnonzero(train_mask), np.flatnonzero(~train_mask)
            if not len(train) or not len(test):
                raise ValueError("签名样本量不足以含有训练和独立留出样本。")
            with np.errstate(invalid="raise", divide="raise", over="raise"):
                stats = _evaluate_choice_experiment(X, y, names, train, test, seed)
            likelihoods, checks = {}, {}
            for hid, code in model_sources.items():
                probs = np.asarray(PriorSyntaxSandbox(timeout_seconds=30).predict_designs(
                    m4_ctx, code, X[test].tolist(), 200, seed,
                ))
                likelihoods[hid] = float(np.log(np.clip(probs[np.arange(len(test)), y[test]], 1e-15, 1)).sum())
                counts = np.bincount(y[test], minlength=X.shape[1])
                expected = probs.sum(axis=0)
                statistic = np.sum((counts-expected)**2 / np.maximum(expected, 1e-12))
                checks[hid] = float(chi2.sf(statistic, X.shape[1]-1))
            entry = next(e for e in vault.list_entries(m4_ctx) if e.dataset_id == dataset)
        except (ValueError, OSError, TypeError, KeyError, RuntimeError, FloatingPointError, np.linalg.LinAlgError) as exc:
            return _blocked("observed_choice_validation", str(exc))
        def unit_hashes(indexes):
            return sorted({hashlib.sha256(f"{protocol.project_id}\0{u}".encode()).hexdigest() for u in units[indexes]})
        provenance = getattr(entry, "source_kind", "user_upload")
        stats["metrics"].update(data_source="public_observed_csv" if provenance == "public_catalog" else "real_uploaded_csv",
                                source_kind=provenance, feature_columns=names,
                                observed_records_sha256=observed_records_sha256,
                                observed_task_hashes=sorted({record_hashes[i].hex() for i in indices}),
                                observed_task_hash_scope="tasks_used_in_this_experiment",
                                holdout_unit_hashes=unit_hashes(test), train_unit_hashes=unit_hashes(train),
                                requested_tasks=design_size, available_tasks=available_tasks,
                                split_unit="respondent_or_choice_task", model_scoring="held_out_predictive_log_score")
        ri_items = stats.get("ri_estimates") or []
        eff_prop_n = min(float(len(test)), 40.0)
        prop_counts = [round(r.mean_ri * eff_prop_n, 4) for r in ri_items] if ri_items else []
        return dict(status="EXECUTED", dataset_id=dataset, dataset_sha256=entry.sha256,
                    seeds_used=[seed], per_hypothesis_log_likelihoods=likelihoods,
                    ppc_pvals_mechanistic=checks, empirical_proportion_counts=prop_counts, guard_checks=[
                        GuardCheckOutcome(check_name="vault_sha256_integrity", passed=True, detail=entry.sha256),
                        GuardCheckOutcome(check_name="disjoint_holdout", passed=True, detail=f"{len(test)} tasks"),
                    ], **stats)


class SurveyDCEDispatchAdapter:
    """A new survey requires a collection service and observed responses."""
    def execute(self, m4_ctx, protocol, model_sources, vault, req):
        return _blocked("survey_responses", "尚未接入问卷发放服务。请收集真实作答并挂载 CSV，再选择观测验证。")


class CodeSimSandboxAdapter:
    """Run each preregistered mechanism on the signed design, with replicates across seeds."""
    def execute(self, m4_ctx, protocol, model_sources, vault, req):
        design = protocol.selected_design
        mode = design.execution_spec.get("response_mode", "categorical")
        if len(req.seeds) != len(set(req.seeds)):
            return _blocked("distinct_seeds", "仿真随机种子列表包含重复值。")
        predictions = {}
        for hid, code in model_sources.items():
            try:
                predictions[hid] = [PriorSyntaxSandbox().predict_designs(
                    m4_ctx, code, [design.design_matrix], design.sample_size, seed, mode,
                )[0] for seed in req.seeds]
            except (OSError, ValueError) as exc:
                return _blocked("preregistered_program_execution", f"{hid}: {exc}")
        means = {hid: np.mean(values, axis=0).tolist() for hid, values in predictions.items()}
        differences = [{"left": left, "right": right,
                        "js_bits": jensen_shannon_divergence_bits(joint_probe_distribution(means[left], mode),
                                                                 joint_probe_distribution(means[right], mode))}
                       for left, right in combinations(means, 2)]
        return {
            "status": "EXECUTED", "seeds_used": req.seeds,
            "guard_checks": [GuardCheckOutcome(check_name="preregistered_program_execution", passed=True,
                                                detail=f"{len(means)} models × {len(req.seeds)} seeds")],
            "metrics": {
                "data_source": "preregistered_model_simulation",
                "response_mode":mode,
                "binary_outcome_labels":design.execution_spec.get("binary_outcome_labels",[]) if mode=="conditional_binary" else [],
                "interpretation": ("每行显示该情境中事件发生的概率。JS 按各情境等权并同时纳入事件发生与未发生计算。"
                                   if mode=="conditional_binary" else "各情境的相对预测权重合计为 1。")
                                  + "本轮没有独立观测，不能判定哪种机理符合现实。",
                "seed_count": len(req.seeds), "samples_requested_per_call": design.sample_size,
                "design_matrix": design.design_matrix, "per_hypothesis_predictions": means,
                "input_columns": design.execution_spec.get("input_columns", []),
                "row_labels": design.execution_spec.get("row_labels", []),
                "predictions_by_seed": predictions, "pairwise_js_bits": differences,
                "max_pairwise_js_bits": max((row["js_bits"] for row in differences), default=0.0),
            },
        }
