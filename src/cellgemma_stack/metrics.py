"""CellGemma evaluation metrics and baseline computations.

Core definitions match ``cellgemma_benchmark.metrics`` (reproduction) and are
verified numerically against it in tests/scripts.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np


def pearson_delta(a: np.ndarray, b: np.ndarray) -> float:
    """Compute Pearson correlation between two 1-D delta vectors (0.0 if constant)."""
    x = np.asarray(a, dtype=np.float64).ravel()
    y = np.asarray(b, dtype=np.float64).ravel()
    if x.shape != y.shape or x.size < 2:
        raise ValueError(f"Shape mismatch or too few elements: {x.shape} vs {y.shape}")
    xm = x - x.mean()
    ym = y - y.mean()
    denom = float(np.sqrt(np.dot(xm, xm) * np.dot(ym, ym)))
    if not np.isfinite(denom) or denom < 1e-12:
        return 0.0
    val = float(np.dot(xm, ym) / denom)
    return val if np.isfinite(val) else 0.0


def empirical_upper_bounds(
    treated_pbs: np.ndarray,
    control_pbs: np.ndarray,
    *,
    seed: int = 42,
) -> dict[str, float]:
    """Compute split-half ``ub_sh`` and half-vs-full upper bounds (§M.3.1)."""
    t = np.asarray(treated_pbs, dtype=np.float64)
    c = np.asarray(control_pbs, dtype=np.float64)
    m_t, m_c = len(t), len(c)
    if m_t < 2 or m_c < 1:
        return {
            "ub_hvf": float("nan"),
            "ub_hvf_ic": float("nan"),
            "ub_sh": float("nan"),
        }
    rng = np.random.default_rng(seed)
    t_perm = rng.permutation(m_t)
    t_mid = m_t // 2
    t1 = t[t_perm[:t_mid]].mean(axis=0)
    t2 = t[t_perm[t_mid : 2 * t_mid]].mean(axis=0)
    t_all = t.mean(axis=0)
    c_all = c.mean(axis=0)
    ub_hvf = pearson_delta(t1 - c_all, t_all - c_all)
    ub_sh = pearson_delta(t1 - c_all, t2 - c_all)
    if m_c >= 2:
        c_perm = rng.permutation(m_c)
        c_mid = m_c // 2
        c1 = c[c_perm[:c_mid]].mean(axis=0)
        c2 = c[c_perm[c_mid : 2 * c_mid]].mean(axis=0)
        ub_hvf_ic = pearson_delta(t1 - c1, t_all - c2)
    else:
        ub_hvf_ic = float("nan")
    return {"ub_hvf": ub_hvf, "ub_hvf_ic": ub_hvf_ic, "ub_sh": ub_sh}


def direction_match_topk(
    pred_delta: np.ndarray, true_delta: np.ndarray, k: int = 100
) -> float:
    pd_arr = np.asarray(pred_delta, dtype=np.float64).ravel()
    td_arr = np.asarray(true_delta, dtype=np.float64).ravel()
    idx = np.argsort(np.abs(td_arr))[::-1][: min(k, td_arr.size)]
    nz = td_arr[idx] != 0.0
    if not np.any(nz):
        return 0.0
    return float(np.mean(np.sign(pd_arr[idx][nz]) == np.sign(td_arr[idx][nz])))


def deg_r2_topk(
    pred_expr: np.ndarray,
    true_expr: np.ndarray,
    ctrl_expr: np.ndarray,
    *,
    top_idx: np.ndarray,
    k: int | None = None,
) -> dict[str, float]:
    pred = np.asarray(pred_expr, dtype=np.float64).ravel()
    true = np.asarray(true_expr, dtype=np.float64).ravel()
    np.asarray(ctrl_expr, dtype=np.float64).ravel()
    kk = len(top_idx) if k is None else min(int(k), len(top_idx))
    idx = np.asarray(top_idx, dtype=np.int64)[:kk]
    y_t = true[idx]
    y_p = pred[idx]
    r = pearson_delta(y_p, y_t)
    ss_res = float(np.sum((y_t - y_p) ** 2))
    ss_tot = float(np.sum((y_t - y_t.mean()) ** 2))
    cod = 1.0 - ss_res / ss_tot if ss_tot >= 1e-12 else 0.0
    return {
        f"r2_{kk}_pearson": float(r * r),
        f"r2_{kk}_cod_direct": float(cod),
        "r2_pearson": float(r * r),
        "r2_cod_direct": float(cod),
    }


def evaluate_condition_predictions(
    pred_exprs: np.ndarray,
    ctrl_exprs: np.ndarray,
    baseline_exprs: np.ndarray,
    true_treated_mean: np.ndarray,
    true_ctrl_mean: np.ndarray,
    *,
    prior_delta_raw: np.ndarray | None = None,
    all_control_pbs: np.ndarray | None = None,
    top20_deg_idx: np.ndarray | None = None,
    top100_deg_idx: np.ndarray | None = None,
    m_curve_points: Sequence[int] = (1, 2, 4, 8, 16),
) -> dict[str, Any]:
    """Evaluate ``M`` decoded predictions for one condition (reproduction definitions)."""
    preds = np.asarray(pred_exprs, dtype=np.float64)
    ctrls = np.asarray(ctrl_exprs, dtype=np.float64)
    bases = np.asarray(baseline_exprs, dtype=np.float64)
    mu_t = np.asarray(true_treated_mean, dtype=np.float64)
    mu_c = np.asarray(true_ctrl_mean, dtype=np.float64)
    true_delta = mu_t - mu_c

    m_total = len(preds)
    paired_deltas = preds - ctrls
    prior_paired_deltas = bases - ctrls

    pred_paired_mean = paired_deltas.mean(axis=0)
    cg_paired = pearson_delta(pred_paired_mean, true_delta)
    prior_paired = pearson_delta(prior_paired_deltas.mean(axis=0), true_delta)

    pred_pop_mean = preds.mean(axis=0)
    cg_pop = pearson_delta(pred_pop_mean - mu_c, true_delta)
    prior_pop = pearson_delta(bases.mean(axis=0) - mu_c, true_delta)

    m_curve: dict[int, float] = {}
    m_curve_pop: dict[int, float] = {}
    for m in m_curve_points:
        if m <= m_total:
            m_curve[int(m)] = pearson_delta(paired_deltas[:m].mean(axis=0), true_delta)
            m_curve_pop[int(m)] = pearson_delta(
                preds[:m].mean(axis=0) - mu_c, true_delta
            )

    out: dict[str, Any] = {
        "m_samples": m_total,
        "cg_pop": cg_pop,
        "prior_pop": prior_pop,
        "cg_minus_prior_pop": cg_pop - prior_pop,
        "cg_paired": cg_paired,
        "prior_paired": prior_paired,
        "cg_minus_prior_paired": cg_paired - prior_paired,
        "dir_match_100": direction_match_topk(pred_pop_mean - mu_c, true_delta, k=100),
        "m_curve": m_curve,
        "m_curve_pop": m_curve_pop,
    }
    if top20_deg_idx is not None and len(top20_deg_idx) > 0:
        out.update(deg_r2_topk(pred_pop_mean, mu_t, mu_c, top_idx=top20_deg_idx))
    if top100_deg_idx is not None and len(top100_deg_idx) > 0:
        out.update(deg_r2_topk(pred_pop_mean, mu_t, mu_c, top_idx=top100_deg_idx))
    if prior_delta_raw is not None:
        pd_raw = np.asarray(prior_delta_raw, dtype=np.float64)
        out["ms_raw"] = pearson_delta(pd_raw, true_delta)
        if all_control_pbs is not None and len(all_control_pbs) > 0:
            c_all = np.asarray(all_control_pbs, dtype=np.float64)
            clamped_pred = np.maximum(0.0, c_all + pd_raw[None, :]).mean(axis=0)
            out["ms_paired"] = pearson_delta(
                clamped_pred - c_all.mean(axis=0), true_delta
            )
        else:
            out["ms_paired"] = pearson_delta(
                np.maximum(0.0, mu_c + pd_raw) - mu_c, true_delta
            )
    return out


NUMERIC_KEYS = (
    "cg_pop",
    "prior_pop",
    "cg_minus_prior_pop",
    "cg_paired",
    "prior_paired",
    "cg_minus_prior_paired",
    "ms_raw",
    "ms_paired",
    "ms_raw_bundle",
    "ms_paired_bundle",
    "prior_delta",
    "ub_sh",
    "ub_hvf",
    "ub_hvf_ic",
    "r2_20_pearson",
    "r2_20_cod_direct",
    "r2_100_pearson",
    "r2_100_cod_direct",
    "dir_match_100",
    "eos_rate",
    "wrong_sign_frac",
    "duplicate_frac",
    "mean_tokens",
    "max_tokens",
    "n_tokens",
)


def summarize_setting(condition_rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate per-condition metric dictionaries into mean & SEM (reproduction style)."""
    n = len(condition_rows)
    if n == 0:
        return {"n": 0}
    summary: dict[str, Any] = {"n": n}
    for key in NUMERIC_KEYS:
        vals = [
            float(r[key]) for r in condition_rows if key in r and np.isfinite(r[key])
        ]
        if not vals:
            continue
        arr = np.asarray(vals, dtype=np.float64)
        summary[key] = float(arr.mean())
        summary[f"{key}_sem"] = (
            float(arr.std(ddof=1) / np.sqrt(len(arr))) if len(arr) > 1 else 0.0
        )
        summary[f"{key}_n"] = len(vals)
    if all("cg_paired" in r and "prior_paired" in r for r in condition_rows):
        summary["cg_gt_prior_paired_frac"] = (
            sum(r["cg_paired"] > r["prior_paired"] for r in condition_rows) / n
        )
    if all("cg_pop" in r and "prior_pop" in r for r in condition_rows):
        summary["cg_gt_prior_pop_frac"] = (
            sum(r["cg_pop"] > r["prior_pop"] for r in condition_rows) / n
        )
    for m_key, out_key in (("m_curve", "m_curve"), ("m_curve_pop", "m_curve_pop")):
        ms = sorted({int(m) for r in condition_rows for m in (r.get(m_key) or {})})
        if ms:
            summary[out_key] = {}
            for m in ms:
                vals = [
                    float(r[m_key][m])
                    for r in condition_rows
                    if m_key in r and m in r[m_key] and np.isfinite(r[m_key][m])
                ]
                if vals:
                    arr = np.asarray(vals, dtype=np.float64)
                    summary[out_key][str(m)] = {
                        "mean": float(arr.mean()),
                        "sem": float(arr.std(ddof=1) / np.sqrt(len(arr)))
                        if len(arr) > 1
                        else 0.0,
                        "n": len(vals),
                    }
    return summary


def bootstrap_mean_ci(
    values: Sequence[float],
    *,
    n_boot: int = 10000,
    seed: int = 20261223,
    alpha: float = 0.05,
) -> dict[str, float]:
    """Percentile bootstrap CI for the mean over conditions (plus mean, SEM, n)."""
    arr = np.asarray([float(v) for v in values if np.isfinite(v)], dtype=np.float64)
    n = int(arr.size)
    if n == 0:
        return {
            "n": 0,
            "mean": float("nan"),
            "sem": float("nan"),
            "ci_low": float("nan"),
            "ci_high": float("nan"),
        }
    mean = float(arr.mean())
    sem = float(arr.std(ddof=1) / np.sqrt(n)) if n > 1 else 0.0
    if n == 1:
        return {"n": 1, "mean": mean, "sem": 0.0, "ci_low": mean, "ci_high": mean}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = arr[idx].mean(axis=1)
    lo, hi = np.quantile(boot_means, [alpha / 2.0, 1.0 - alpha / 2.0])
    return {
        "n": n,
        "mean": mean,
        "sem": sem,
        "ci_low": float(lo),
        "ci_high": float(hi),
        "bootstrap_n": int(n_boot),
    }


def paired_bootstrap_ci(
    a: Sequence[float],
    b: Sequence[float],
    *,
    n_boot: int = 10000,
    seed: int = 20261223,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Paired mean difference ``a - b`` with percentile bootstrap CI and sign counts."""
    x = np.asarray(a, dtype=np.float64)
    y = np.asarray(b, dtype=np.float64)
    if x.shape != y.shape:
        raise ValueError(f"Shape mismatch: {x.shape} vs {y.shape}")
    mask = np.isfinite(x) & np.isfinite(y)
    x, y = x[mask], y[mask]
    n = int(x.size)
    if n == 0:
        return {
            "n": 0,
            "mean_diff": float("nan"),
            "ci_low": float("nan"),
            "ci_high": float("nan"),
        }
    diffs = x - y
    mean_diff = float(diffs.mean())
    if n == 1:
        return {
            "n": 1,
            "mean_diff": mean_diff,
            "sem_diff": 0.0,
            "ci_low": mean_diff,
            "ci_high": mean_diff,
            "n_a_gt_b": int(diffs[0] > 0),
            "n_a_lt_b": int(diffs[0] < 0),
            "n_equal": int(diffs[0] == 0),
        }
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot = diffs[idx].mean(axis=1)
    lo, hi = np.quantile(boot, [alpha / 2.0, 1.0 - alpha / 2.0])
    return {
        "n": n,
        "mean_diff": mean_diff,
        "sem_diff": float(diffs.std(ddof=1) / np.sqrt(n)),
        "ci_low": float(lo),
        "ci_high": float(hi),
        "n_a_gt_b": int(np.sum(diffs > 0)),
        "n_a_lt_b": int(np.sum(diffs < 0)),
        "n_equal": int(np.sum(diffs == 0)),
    }


def bundle_baseline_rows(
    bundle: Any, *, m_use: int | None = None
) -> list[dict[str, Any]]:
    """Compute per-condition prior baselines directly from an EvalBundle."""
    m = bundle.m_samples if m_use is None else min(int(m_use), bundle.m_samples)
    rows: list[dict[str, Any]] = []
    for i in range(bundle.n_conditions):
        cid = str(bundle.conditions.iloc[i]["condition_id"])
        mu_t = bundle.true_treated_mean[i].astype(np.float64)
        mu_c = bundle.true_ctrl_mean[i].astype(np.float64)
        true_delta = mu_t - mu_c
        ctrls = bundle.sampled_ctrls[i, :m].astype(np.float64)
        bases = bundle.sampled_baselines[i, :m].astype(np.float64)
        pd_vec = bundle.prior_delta[i].astype(np.float64)
        prior_pop = pearson_delta(bases.mean(axis=0) - mu_c, true_delta)
        prior_paired = pearson_delta((bases - ctrls).mean(axis=0), true_delta)
        prior_delta = pearson_delta(pd_vec, true_delta)
        ms_paired_mu = pearson_delta(np.maximum(0.0, mu_c + pd_vec) - mu_c, true_delta)
        # Paired-draw M-curve for the prior baseline (first-M draws)
        prior_m_curve = {}
        for mm in (1, 2, 4, 8, 16):
            if mm <= m:
                prior_m_curve[str(mm)] = pearson_delta(
                    (bases[:mm] - ctrls[:mm]).mean(axis=0), true_delta
                )
        row: dict[str, Any] = {
            "condition_id": cid,
            "prior_pop": prior_pop,
            "prior_paired": prior_paired,
            "prior_delta": prior_delta,
            "ms_raw": prior_delta,
            "ms_paired_mu": ms_paired_mu,
            "prior_m_curve": prior_m_curve,
        }
        cond_row = bundle.conditions.iloc[i]
        for col in (
            "ub_sh",
            "ub_hvf",
            "ub_hvf_ic",
            "ms_raw",
            "ms_paired",
            "n_pb_pert",
            "n_pb_ctrl",
        ):
            if col in cond_row and cond_row[col] is not None:
                try:
                    val = float(cond_row[col])
                    if np.isfinite(val):
                        row[f"bundle_{col}"] = val
                except (TypeError, ValueError):
                    pass
        rows.append(row)
    return rows


def summarize_baselines(
    rows: Sequence[dict[str, Any]], *, n_boot: int = 10000, seed: int = 20261223
) -> dict[str, Any]:
    def _stat(key: str) -> dict[str, float]:
        vals = [float(r[key]) for r in rows if key in r and np.isfinite(r[key])]
        return bootstrap_mean_ci(vals, n_boot=n_boot, seed=seed) if vals else {"n": 0}

    ms_vals = []
    for r in rows:
        if "bundle_ms_paired" in r:
            ms_vals.append(float(r["bundle_ms_paired"]))
        else:
            ms_vals.append(float(r["ms_paired_mu"]))
    out: dict[str, Any] = {
        "prior_pop_m16": _stat("prior_pop"),
        "prior_paired_m16": _stat("prior_paired"),
        "prior_delta": _stat("prior_delta"),
        "ms_raw": _stat("ms_raw"),
        "ms_paired_mu_clamp": _stat("ms_paired_mu"),
        "ms_paired_bundle_all_ctrl_pbs": bootstrap_mean_ci(
            ms_vals, n_boot=n_boot, seed=seed
        ),
        "bundle_ub_sh": _stat("bundle_ub_sh"),
        "bundle_ub_hvf": _stat("bundle_ub_hvf"),
        "bundle_ub_hvf_ic": _stat("bundle_ub_hvf_ic"),
        "per_condition": list(rows),
    }
    return out
