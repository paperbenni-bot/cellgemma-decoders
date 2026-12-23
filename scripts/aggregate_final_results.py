#!/usr/bin/env python3
"""Aggregate final oracle evaluation metrics into report-ready CSV/JSON tables.

Reads /work/.../decoder_outputs/final_eval/per_condition_metrics.parquet and
produces:
- oracle_metrics_primary.csv / .json (appropriate split slot routing, seed-averaged)
- paired_diff_official_minus_custom.csv / .json
- ablation_a50_vs_a1.csv / .json
- slot_diagnostics.csv / .json
- training_runs.csv / .json + decoder_artifacts_manifest.json
- loss curve + oracle comparison figures (optional if matplotlib available)
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True

APPROPRIATE_SLOT = {"both_genes_seen": 6, "one_gene_seen": 2, "both_genes_unseen": 2}
PRIMARY_METRICS = [
    "r_full",
    "r2_full",
    "r_seq",
    "r2_seq",
    "r_res",
    "r2_res",
    "r_delta_full",
    "r2_delta_full",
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


def parse_decoder_name(name: str) -> tuple[str, int | None]:
    if name == "official":
        return "official", None
    tag, _, seed = name.rpartition("_s")
    return tag, int(seed)


def summarize_seed_group(sub: pd.DataFrame, metric: str, n_boot: int = 5000, seed: int = 20261223) -> dict:
    """Seed-averaged per-condition metric summary."""
    # average over seeds per condition
    per_cond = sub.groupby("condition_id")[metric].mean()
    vals = per_cond.to_numpy(dtype=np.float64)
    vals_f = vals[np.isfinite(vals)]
    if vals_f.size == 0:
        return {}
    lo, hi = bootstrap_ci(vals_f, n_boot=n_boot, seed=seed)
    seed_means = sub.groupby("seed")[metric].mean().dropna()
    return {
        "mean": float(vals_f.mean()),
        "sem": float(vals_f.std(ddof=1) / np.sqrt(len(vals_f))) if vals_f.size > 1 else 0.0,
        "ci95_low": lo,
        "ci95_high": hi,
        "n_conditions": int(vals_f.size),
        "n_seeds": int(sub["seed"].nunique()),
        "seed_mean_sd": float(seed_means.std(ddof=1)) if len(seed_means) > 1 else 0.0,
        "seed_means": [float(x) for x in seed_means.tolist()],
    }


def paired_seed_averaged(df_a: pd.DataFrame, df_b: pd.DataFrame, metric: str, n_boot: int = 5000, seed: int = 20261223) -> dict:
    """Paired condition-level a - b on seed-averaged per-condition metrics."""
    a = df_a.groupby("condition_id")[metric].mean()
    b = df_b.groupby("condition_id")[metric].mean()
    idx = a.index.intersection(b.index)
    if len(idx) == 0:
        return {}
    diff = (a.loc[idx] - b.loc[idx]).to_numpy(dtype=np.float64)
    ok = np.isfinite(diff)
    d = diff[ok]
    if d.size == 0:
        return {}
    lo, hi = bootstrap_ci(d, n_boot=n_boot, seed=seed + 23)
    return {
        "mean_diff": float(d.mean()),
        "sem_diff": float(d.std(ddof=1) / np.sqrt(d.size)) if d.size > 1 else 0.0,
        "ci95_low": lo,
        "ci95_high": hi,
        "n_conditions": int(d.size),
        "n_a_gt_b": int(np.sum(d > 0)),
        "n_b_gt_a": int(np.sum(d < 0)),
    }


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--eval-dir", type=Path, required=True)
    parser.add_argument("--decoder-root", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--n-boot", type=int, default=5000)
    args = parser.parse_args()
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(args.eval_dir / "per_condition_metrics.parquet")
    df["variant"] = df["decoder"].map(lambda x: parse_decoder_name(x)[0])
    df["seed"] = df["decoder"].map(lambda x: parse_decoder_name(x)[1])
    df["seed_num"] = df["seed"].fillna(-1).astype(int)

    # Primary table: appropriate slot per split
    primary = df[df.apply(lambda r: int(r["slot"]) == APPROPRIATE_SLOT[str(r["split"])], axis=1)].copy()
    rows = []
    for (variant, split), sub in primary.groupby(["variant", "split"], sort=True):
        for metric in PRIMARY_METRICS:
            if metric not in sub:
                continue
            s = summarize_seed_group(sub, metric, n_boot=args.n_boot)
            if s:
                rows.append({"variant": variant, "split": split, "metric": metric, **s})
    summary_df = pd.DataFrame(rows)
    summary_df.to_csv(out / "oracle_metrics_primary.csv", index=False)
    (out / "oracle_metrics_primary.json").write_text(
        json.dumps(summary_df.to_dict(orient="records"), indent=2) + "\n"
    )

    # Official vs custom paired differences (seed-averaged per condition)
    official = primary[primary["variant"] == "official"]
    paired_rows = []
    for variant in sorted(set(primary["variant"]) - {"official"}):
        sub = primary[primary["variant"] == variant]
        for split in ("both_genes_seen", "one_gene_seen", "both_genes_unseen"):
            off_sp = official[official["split"] == split]
            sub_sp = sub[sub["split"] == split]
            if off_sp.empty or sub_sp.empty:
                continue
            for metric in PRIMARY_METRICS:
                p = paired_seed_averaged(off_sp, sub_sp, metric, n_boot=args.n_boot)
                if p:
                    # per-seed paired diffs for transparency
                    per_seed = {}
                    for seed_val in sorted(sub_sp["seed_num"].unique()):
                        if seed_val < 0:
                            continue
                        pseed = paired_seed_averaged(
                            off_sp,
                            sub_sp[sub_sp["seed_num"] == seed_val],
                            metric,
                            n_boot=args.n_boot,
                        )
                        if pseed:
                            per_seed[str(seed_val)] = pseed["mean_diff"]
                    paired_rows.append(
                        {
                            "custom_variant": variant,
                            "split": split,
                            "metric": metric,
                            **p,
                            "per_seed_mean_diff": json.dumps(per_seed),
                        }
                    )
    paired_df = pd.DataFrame(paired_rows)
    paired_df.to_csv(out / "paired_diff_official_minus_custom.csv", index=False)
    (out / "paired_diff_official_minus_custom.json").write_text(
        json.dumps(paired_df.to_dict(orient="records"), indent=2) + "\n"
    )

    # a50 vs a1 ablation paired difference (seed-averaged per condition)
    ablation_rows = []
    if {"a50", "a1"}.issubset(set(primary["variant"])):
        a50 = primary[primary["variant"] == "a50"]
        a1 = primary[primary["variant"] == "a1"]
        for split in ("both_genes_seen", "one_gene_seen", "both_genes_unseen", "ALL"):
            if split == "ALL":
                a50_s = a50
                a1_s = a1
                # pair by (split, condition_id)
                a50s = a50_s.groupby(["split", "condition_id"])[PRIMARY_METRICS].mean()
                a1s = a1_s.groupby(["split", "condition_id"])[PRIMARY_METRICS].mean()
            else:
                a50s = a50[a50.split == split].groupby("condition_id")[PRIMARY_METRICS].mean()
                a1s = a1[a1.split == split].groupby("condition_id")[PRIMARY_METRICS].mean()
            for metric in PRIMARY_METRICS:
                idx = a50s.index.intersection(a1s.index)
                d = (a50s.loc[idx, metric] - a1s.loc[idx, metric]).to_numpy(dtype=np.float64)
                d = d[np.isfinite(d)]
                if d.size == 0:
                    continue
                lo, hi = bootstrap_ci(d, n_boot=args.n_boot, seed=9876)
                ablation_rows.append(
                    {
                        "comparison": "a50_minus_a1",
                        "split": split,
                        "metric": metric,
                        "mean_diff": float(d.mean()),
                        "sem_diff": float(d.std(ddof=1) / np.sqrt(d.size)) if d.size > 1 else 0.0,
                        "ci95_low": lo,
                        "ci95_high": hi,
                        "n_conditions": int(d.size),
                        "n_a50_gt_a1": int(np.sum(d > 0)),
                        "n_a1_gt_a50": int(np.sum(d < 0)),
                    }
                )
    # condition-mean 150ep diagnostic vs a50 and official
    abl_df = pd.DataFrame(ablation_rows)
    abl_df.to_csv(out / "ablation_a50_vs_a1.csv", index=False)
    (out / "ablation_a50_vs_a1.json").write_text(json.dumps(abl_df.to_dict(orient="records"), indent=2) + "\n")

    # Slot diagnostics (all split x slot summaries for official + a50 seed-average)
    diag_rows = []
    for (variant, split, slot), sub in df.groupby(["variant", "split", "slot"], sort=True):
        if variant not in ("official", "a50", "a1", "cm1", "cm150"):
            continue
        for metric in PRIMARY_METRICS:
            if metric not in sub:
                continue
            s = summarize_seed_group(sub, metric, n_boot=args.n_boot)
            if s:
                diag_rows.append({"variant": variant, "split": split, "slot": int(slot), "metric": metric, **s})
    diag_df = pd.DataFrame(diag_rows)
    diag_df.to_csv(out / "slot_diagnostics.csv", index=False)
    (out / "slot_diagnostics.json").write_text(json.dumps(diag_df.to_dict(orient="records"), indent=2) + "\n")

    # Training runs + artifact manifest
    run_rows = []
    artifact_manifest = {}
    for meta_path in sorted(args.decoder_root.rglob("decoder_metadata.json")):
        meta = json.loads(meta_path.read_text())
        dec_dir = meta_path.parent
        run_path = dec_dir / "run_summary.json"
        run = json.loads(run_path.read_text()) if run_path.exists() else {}
        hp = meta.get("hyperparameters", {})
        files = {}
        for f in dec_dir.iterdir():
            if f.is_file():
                h = hashlib.sha256(f.read_bytes()).hexdigest()
                files[f.name] = {"bytes": f.stat().st_size, "sha256": h}
        artifact_manifest[str(dec_dir)] = {"variant": meta.get("variant"), "seed": meta.get("seed"), "files": files}
        run_rows.append(
            {
                "variant": meta.get("variant"),
                "seed": meta.get("seed"),
                "decoder_dir": str(dec_dir),
                "alpha": hp.get("alpha"),
                "epochs": hp.get("epochs"),
                "batch_size": hp.get("batch_size"),
                "lr": hp.get("lr"),
                "gene_level_instances": hp.get("gene_level_instances"),
                "steps": hp.get("steps"),
                "final_loss": meta.get("loss_final_epoch"),
                "wall_seconds_total": meta.get("wall_seconds_total"),
                "wall_seconds_train": meta.get("wall_seconds_train"),
                "params_trainable": meta.get("params_trainable"),
                "state_dict_numel": meta.get("state_dict_numel"),
                "data_mode": (meta.get("data_metadata") or {}).get("mode"),
                "data_zero_policy": (meta.get("data_metadata") or {}).get("zero_policy"),
                "data_sample_cap": (meta.get("data_metadata") or {}).get("sample_cap"),
                "data_slot_row_fractions": json.dumps((meta.get("data_metadata") or {}).get("slot_row_fractions")),
            }
        )
    runs_df = pd.DataFrame(run_rows).sort_values(["variant", "seed"])
    runs_df.to_csv(out / "training_runs.csv", index=False)
    (out / "training_runs.json").write_text(json.dumps(runs_df.to_dict(orient="records"), indent=2) + "\n")
    (out / "decoder_artifacts_manifest.json").write_text(json.dumps(artifact_manifest, indent=2) + "\n")

    # Complete ablation summaries (machine-readable)
    complete_ablation = {
        "comparison": "alpha50_minus_alpha1_symmetric_mse",
        "datasets": {
            "a50": "per_pb_cap150_ot_zeroup (alpha=50)",
            "a1": "per_pb_cap150_ot_zeroup (alpha=1)",
        },
        "training_runs": runs_df[runs_df["variant"].isin(["asym_a50_per_pb_cap150_ot_zeroup", "asym_a1_per_pb_cap150_ot_zeroup"])].to_dict(orient="records"),
        "paired_differences": abl_df.to_dict(orient="records"),
        "summary_metrics": summary_df[summary_df["variant"].isin(["official", "a50", "a1"])].to_dict(orient="records"),
    }
    (out / "ablation_a50_vs_a1_complete.json").write_text(json.dumps(complete_ablation, indent=2) + "\n")

    # condition-mean vs per-PB ablation summary
    cm_metrics = {}
    for variant in ("official", "a50", "cm1", "cm150", "drop"):
        sub = summary_df[summary_df["variant"] == variant]
        if sub.empty:
            continue
        cm_metrics[variant] = {
            split: {
                metric: {
                    k: float(row[k])
                    for k in ("mean", "sem", "ci95_low", "ci95_high")
                }
                for metric in ("r_full", "r2_full", "r_seq", "r2_seq", "r_res", "r_delta_full", "sign_acc", "overpred_ratio")
                if not (row := sub[(sub["split"] == split) & (sub["metric"] == metric)]).empty
            }
            for split in ("both_genes_seen", "one_gene_seen", "both_genes_unseen")
        }
    cm_vs_pb = {"variants": cm_metrics}
    for other in ("cm1", "cm150", "drop"):
        if other in set(primary["variant"]):
            rows_cmp = []
            for split in ("both_genes_seen", "one_gene_seen", "both_genes_unseen"):
                for metric in ("r2_seq", "r2_full", "r_res", "r_delta_full", "sign_acc", "overpred_ratio"):
                    p_cm = paired_seed_averaged(
                        primary[(primary["variant"] == "a50") & (primary["split"] == split)],
                        primary[(primary["variant"] == other) & (primary["split"] == split)],
                        metric,
                        n_boot=args.n_boot,
                    )
                    if p_cm:
                        rows_cmp.append({"comparison": f"a50_minus_{other}", "split": split, "metric": metric, **p_cm})
            cm_vs_pb[f"a50_minus_{other}"] = rows_cmp
    (out / "condition_mean_vs_per_pb.json").write_text(json.dumps(cm_vs_pb, indent=2) + "\n")

    # quick console summary
    print("primary summary rows:", len(summary_df))
    cols = ["r_full", "r2_full", "r_seq", "r2_seq", "r_res", "r_delta_full", "sign_acc", "overpred_ratio"]
    piv = summary_df[summary_df.metric.isin(cols)].pivot_table(
        index=["variant", "split"], columns="metric", values="mean"
    )
    print(piv.round(4).to_string())
    return 0


if __name__ == "__main__":
    import argparse

    sys.exit(main())
