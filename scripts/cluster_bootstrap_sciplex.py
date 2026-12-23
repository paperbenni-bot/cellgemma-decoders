#!/usr/bin/env python3
"""Cluster-aware bootstrap sensitivity for SciPlex held-out comparisons.

The primary condition-level bootstrap treats conditions as independent even
though doses/cell lines of the same compound (or cell-drug pair) are
correlated. This script resamples the effective perturbation clusters instead:
- unseen_drug: 65 drug clusters (3 cell lines x 4 doses each),
- unseen_moa: 1 drug cluster (Lapatinib; 12 conditions) - degenerate,
- unseen_pert_cell: 41 (cell line, drug) pair clusters (4 doses each).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True

SPLITS = ("unseen_drug", "unseen_moa", "unseen_pert_cell")
METRICS = (
    "r2_full",
    "r2_seq",
    "r2_top100",
    "r_res",
    "sign_acc",
    "rmse_seq",
    "overpred_ratio",
)


def cluster_key(split: str, condition_id: str) -> str:
    parts = str(condition_id).split("|")
    if len(parts) < 4:
        return str(condition_id)
    cell, drug = parts[1], parts[2]
    if split == "unseen_pert_cell":
        return f"{cell}|{drug}"
    return drug


def cluster_bootstrap(
    diff: pd.Series,
    clusters: pd.Series,
    *,
    n_boot: int = 2000,
    seed: int = 20261255,
) -> tuple[float, float, int]:
    grouped = pd.DataFrame({"diff": diff.to_numpy(dtype=np.float64), "cluster": clusters.to_numpy()})
    grouped = grouped[np.isfinite(grouped["diff"])]
    if grouped.empty:
        return float("nan"), float("nan"), 0
    stats = grouped.groupby("cluster")["diff"].agg(["mean", "count"])
    means = stats["mean"].to_numpy(dtype=np.float64)
    counts = stats["count"].to_numpy(dtype=np.float64)
    n_clusters = len(means)
    if n_clusters == 1:
        return float(means[0]), float(means[0]), 1
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_clusters, size=(n_boot, n_clusters))
    boot = (means[idx] * counts[idx]).sum(axis=1) / counts[idx].sum(axis=1)
    return float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975)), int(n_clusters)


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--eval-primary", type=Path, required=True)
    parser.add_argument("--baselines-per-condition", type=Path, default=None)
    parser.add_argument("--out-csv", type=Path, required=True)
    parser.add_argument("--out-json", type=Path, required=True)
    parser.add_argument("--n-boot", type=int, default=2000)
    args = parser.parse_args()

    df = pd.read_parquet(args.eval_primary)
    df = df[df["slot_routing"] == "appropriate"].copy()
    df["variant"] = df["decoder"].map(
        lambda x: "official" if x == "official" else x.rpartition("_s")[0]
    )
    a50 = (
        df[df["variant"] == "a50"]
        .groupby(["split", "condition_id"], as_index=False)[list(METRICS)]
        .mean()
    )
    official = df[df["variant"] == "official"][
        ["split", "condition_id", *METRICS]
    ].drop_duplicates(["split", "condition_id"])

    comparisons = {
        "official_minus_a50": (official, a50),
    }
    if args.baselines_per_condition is not None and args.baselines_per_condition.exists():
        bdf = pd.read_parquet(args.baselines_per_condition)
        xb = bdf[bdf["baseline"] == "x_base_only"][
            ["split", "condition_id", *METRICS]
        ].drop_duplicates(["split", "condition_id"])
        comparisons["a50_minus_x_base"] = (a50, xb)
        comparisons["official_minus_x_base"] = (official, xb)

    rows = []
    for comp, (a_df, b_df) in comparisons.items():
        for split in SPLITS:
            a = a_df[a_df["split"] == split].set_index("condition_id")
            b = b_df[b_df["split"] == split].set_index("condition_id")
            idx = a.index.intersection(b.index)
            clusters = pd.Series(
                [cluster_key(split, cid) for cid in idx],
                index=idx,
            )
            for metric in METRICS:
                if metric not in a.columns or metric not in b.columns or len(idx) == 0:
                    continue
                d = a.loc[idx, metric].astype(float) - b.loc[idx, metric].astype(float)
                finite_mask = np.isfinite(d.to_numpy(dtype=np.float64))
                if not finite_mask.any():
                    continue
                d = d[finite_mask]
                clusters_f = clusters[finite_mask]
                lo, hi, n_clusters = cluster_bootstrap(
                    d, clusters_f, n_boot=args.n_boot
                )
                rows.append(
                    {
                        "comparison": comp,
                        "split": split,
                        "metric": metric,
                        "mean_diff": float(d.mean()),
                        "cluster_bootstrap_ci95_low": lo,
                        "cluster_bootstrap_ci95_high": hi,
                        "n_conditions": int(len(d)),
                        "n_clusters": int(n_clusters),
                        "cluster_unit": (
                            "(cell line,drug) pair"
                            if split == "unseen_pert_cell"
                            else "drug"
                        ),
                        "n_boot": int(args.n_boot),
                    }
                )
    out_df = pd.DataFrame(rows)
    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(args.out_csv, index=False)
    args.out_json.write_text(
        json.dumps(out_df.to_dict(orient="records"), indent=2) + "\n"
    )
    print(json.dumps({"rows": int(len(out_df))}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
