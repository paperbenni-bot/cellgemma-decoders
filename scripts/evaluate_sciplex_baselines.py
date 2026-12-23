#!/usr/bin/env python3
"""Evaluate no-decoder SciPlex baselines on the held-out oracle sequences.

Baselines (all on the same condition-level ground truth, Table M.4 DE masks,
split-appropriate task slots, and ``zero_policy="drop"`` as the decoder
evaluation):
- ``x_base_only``: ``max(0, true_ctrl_mean + train-only prior_delta)`` (no decoder).
- ``split_mean_profile``: every condition predicted by the split mean true
  treated profile (in-sample, transductive oracle-style baseline).
- ``split_mean_delta_on_ctrl``: ``max(0, ctrl + split mean(true treated - ctrl))``
  (transductive split baseline on the no-decoder control baseline).
- ``ctrl_only``: condition's true control profile.

Also writes paired baseline comparisons (variant minus ``x_base``) using the
committed primary per-condition evaluation, if present.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True

SCIPLEX_SPLITS = ("unseen_drug", "unseen_moa", "unseen_pert_cell")
PRIMARY_METRICS = [
    "r_full",
    "r2_full",
    "r2_pearson_full",
    "r_seq",
    "r2_seq",
    "r2_pearson_seq",
    "r_top100",
    "r2_top100",
    "r2_pearson_top100",
    "r_res",
    "r2_res",
    "r_delta_full",
    "r2_delta_full",
    "r_delta_seq",
    "r2_delta_seq",
    "rmse_full",
    "mae_full",
    "bias_full",
    "rmse_seq",
    "mae_seq",
    "bias_seq",
    "rmse_res",
    "mae_res",
    "bias_res",
    "overpred_ratio",
    "overpred_ratio_full",
    "frac_overpred",
    "sign_acc",
    "wrong_sign_frac",
    "rank_corr_res",
    "rank_corr_delta_full",
    "r_base_full",
    "r2_base_full",
    "r_base_seq",
    "r2_base_seq",
    "n_seq_genes",
    "duplicate_frac",
]
BASELINE_NAMES = (
    "x_base_only",
    "split_mean_profile",
    "split_mean_delta_on_ctrl",
    "ctrl_only",
)
VARIANT_TAGS = {
    "official": "official",
    "a50": "a50",
    "a1": "a1",
    "cm1": "cm1",
    "drop": "drop",
}


def bootstrap_ci(values: np.ndarray, n_boot: int = 5000, seed: int = 20261223) -> tuple[float, float]:
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return float("nan"), float("nan")
    if arr.size == 1:
        return float(arr[0]), float(arr[0])
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
    means = arr[idx].mean(axis=1)
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def _top100_metrics(
    out: dict[str, float],
    true_expr: np.ndarray,
    pred_expr: np.ndarray,
    ctrl_expr: np.ndarray,
    x_base: np.ndarray,
    top_idx: np.ndarray,
) -> None:
    from cellgemma_decoders.evaluate import _cod, _pearson

    out["r_top100"] = _pearson(true_expr[top_idx], pred_expr[top_idx])
    out["r2_top100"] = _cod(true_expr[top_idx], pred_expr[top_idx])
    out["r2_pearson_top100"] = out["r_top100"] ** 2 if np.isfinite(out["r_top100"]) else float("nan")
    out["r_base_top100"] = _pearson(true_expr[top_idx], x_base[top_idx])


def _metric_rows(records: list[dict], baseline: str) -> list[dict]:
    from cellgemma_decoders.evaluate import compute_condition_metrics

    rows: list[dict] = []
    for split in SCIPLEX_SPLITS:
        sp_recs = [r for r in records if r["split"] == split]
        if not sp_recs:
            continue
        mean_profile = np.mean(
            np.stack([r["true_expr"] for r in sp_recs], axis=0), axis=0
        ).astype(np.float32)
        mean_delta = np.mean(
            np.stack([r["true_expr"] - r["ctrl_expr"] for r in sp_recs], axis=0), axis=0
        )
        for rec in sp_recs:
            sf = rec["seq"]
            idx = rec["seq_gene_indices"]
            top = rec["top100_idx"]
            true_expr = rec["true_expr"]
            ctrl_expr = rec["ctrl_expr"]
            x_base = rec["x_base"]
            delta_true = (true_expr[idx] - x_base[idx]).astype(np.float32)
            if baseline == "x_base_only":
                pred = x_base.astype(np.float32)
                metrics = compute_condition_metrics(
                    true_expr=true_expr,
                    pred_expr=pred,
                    ctrl_expr=ctrl_expr,
                    x_base=x_base,
                    delta_target=np.zeros_like(sf.delta_target),
                    delta_pred=np.zeros_like(sf.delta_target),
                    gene_indices=idx,
                    include_full_rank_corr=False,
                )
            elif baseline == "split_mean_profile":
                pred = mean_profile
                metrics = compute_condition_metrics(
                    true_expr=true_expr,
                    pred_expr=pred,
                    ctrl_expr=ctrl_expr,
                    x_base=pred,
                    delta_target=np.zeros_like(sf.delta_target),
                    delta_pred=np.zeros_like(sf.delta_target),
                    gene_indices=idx,
                    include_full_rank_corr=False,
                )
            elif baseline == "split_mean_delta_on_ctrl":
                pred = np.maximum(0.0, ctrl_expr + mean_delta).astype(np.float32)
                metrics = compute_condition_metrics(
                    true_expr=true_expr,
                    pred_expr=pred,
                    ctrl_expr=ctrl_expr,
                    x_base=x_base,
                    delta_target=delta_true,
                    delta_pred=(pred[idx] - x_base[idx]).astype(np.float32),
                    gene_indices=idx,
                    include_full_rank_corr=False,
                )
            elif baseline == "ctrl_only":
                pred = ctrl_expr.astype(np.float32)
                metrics = compute_condition_metrics(
                    true_expr=true_expr,
                    pred_expr=pred,
                    ctrl_expr=ctrl_expr,
                    x_base=x_base,
                    delta_target=delta_true,
                    delta_pred=(pred[idx] - x_base[idx]).astype(np.float32),
                    gene_indices=idx,
                    include_full_rank_corr=False,
                )
            else:
                raise ValueError(f"Unknown baseline {baseline!r}")
            _top100_metrics(metrics, true_expr, pred, ctrl_expr, x_base, top)
            rows.append(
                {
                    "baseline": baseline,
                    "split": split,
                    "slot": int(rec["slot"]),
                    "condition_id": rec["condition_id"],
                    **metrics,
                }
            )
    return rows


def _summarize(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (baseline, split), sub in df.groupby(["baseline", "split"], sort=True):
        for metric in PRIMARY_METRICS:
            if metric not in sub:
                continue
            vals = sub[metric].to_numpy(dtype=np.float64)
            vals = vals[np.isfinite(vals)]
            if vals.size == 0:
                continue
            mean = float(vals.mean())
            lo, hi = bootstrap_ci(vals, n_boot=5000, seed=20261223)
            rows.append(
                {
                    "variant": str(baseline).replace("_only", "") if baseline == "x_base_only" else str(baseline),
                    "split": str(split),
                    "metric": metric,
                    "mean": mean,
                    "sem": float(vals.std(ddof=1) / np.sqrt(vals.size)) if vals.size > 1 else 0.0,
                    "ci95_low": lo,
                    "ci95_high": hi,
                    "n_conditions": int(vals.size),
                    "n_seeds": 1,
                    "seed_mean_sd": 0.0,
                    "seed_means": json.dumps([mean]),
                }
            )
    return pd.DataFrame(rows)


def _paired_vs_xbase(
    eval_primary_path: Path,
    baseline_df: pd.DataFrame,
) -> pd.DataFrame:
    if not eval_primary_path.exists():
        return pd.DataFrame()
    df = pd.read_parquet(eval_primary_path)
    df = df[df["slot_routing"] == "appropriate"].copy()
    df["variant"] = df["decoder"].map(
        lambda x: "official" if x == "official" else x.rpartition("_s")[0]
    )
    df["seed"] = df["decoder"].map(
        lambda x: None if x == "official" else x.rpartition("_s")[2]
    )
    xb = df[df["variant"] == "x_base"]
    if xb.empty:
        # x_base baseline comes from baseline_df ("x_base" variant rows).
        xb = baseline_df[baseline_df["baseline"] == "x_base_only"].copy()
        xb["variant"] = "x_base"
    rows = []
    metrics = [
        "r2_full",
        "r2_seq",
        "r2_top100",
        "rmse_seq",
        "r2_res",
        "sign_acc",
        "r_full",
        "r_seq",
        "r_top100",
        "r_res",
        "r_delta_full",
        "bias_full",
        "frac_overpred",
    ]
    for tag in VARIANT_TAGS.values():
        sub = df[df["variant"] == tag]
        if sub.empty:
            continue
        if tag != "official":
            sub = (
                sub.groupby(["split", "condition_id"], as_index=False)[metrics]
                .mean()
            )
        for split in SCIPLEX_SPLITS:
            a = sub[sub["split"] == split].set_index("condition_id")
            b = baseline_df[(baseline_df["baseline"] == "x_base_only") & (baseline_df["split"] == split)]
            b = b.set_index("condition_id")
            idx = a.index.intersection(b.index)
            if len(idx) == 0:
                continue
            for metric in metrics:
                if metric not in a.columns or metric not in b.columns:
                    continue
                d = (a.loc[idx, metric].to_numpy(dtype=np.float64) - b.loc[idx, metric].to_numpy(dtype=np.float64))
                d = d[np.isfinite(d)]
                if d.size == 0:
                    continue
                lo, hi = bootstrap_ci(d, n_boot=5000, seed=20261246)
                rows.append(
                    {
                        "variant": tag,
                        "split": split,
                        "metric": metric,
                        "mean_diff": float(d.mean()),
                        "sem_diff": float(d.std(ddof=1) / np.sqrt(d.size)) if d.size > 1 else 0.0,
                        "ci95_low": lo,
                        "ci95_high": hi,
                        "n_conditions": int(d.size),
                        "n_variant_gt_base": int(np.sum(d > 0)),
                        "n_base_gt_variant": int(np.sum(d < 0)),
                    }
                )
    return pd.DataFrame(rows)


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--prepared-dir", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--eval-primary", type=Path, default=None)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from cellgemma_decoders.evaluate_sciplex import build_sciplex_oracle_sequences

    records = build_sciplex_oracle_sequences(
        args.prepared_dir,
        args.work_dir,
        protocol="clean",
        slot_routing="appropriate",
        zero_policy="drop",
    )
    all_rows = []
    for baseline in BASELINE_NAMES:
        all_rows.extend(_metric_rows(records, baseline))
    baseline_df = pd.DataFrame(all_rows)
    baseline_df.to_parquet(args.out_dir / "baselines_per_condition.parquet", index=False)
    summary = _summarize(baseline_df)
    summary.to_csv(args.out_dir / "baselines_metrics.csv", index=False)
    (args.out_dir / "baselines_metrics.json").write_text(
        json.dumps(summary.to_dict(orient="records"), indent=2) + "\n"
    )
    eval_primary = args.eval_primary
    if eval_primary is None:
        eval_primary = args.out_dir / "per_condition_metrics_primary.parquet"
    paired = _paired_vs_xbase(eval_primary, baseline_df)
    if not paired.empty:
        paired.to_csv(args.out_dir / "baseline_paired_diff_vs_xbase.csv", index=False)
        (args.out_dir / "baseline_paired_diff_vs_xbase.json").write_text(
            json.dumps(paired.to_dict(orient="records"), indent=2) + "\n"
        )
    print(
        json.dumps(
            {
                "baselines": list(BASELINE_NAMES),
                "per_condition_rows": int(len(baseline_df)),
                "summary_rows": int(len(summary)),
                "paired_rows": int(len(paired)),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
