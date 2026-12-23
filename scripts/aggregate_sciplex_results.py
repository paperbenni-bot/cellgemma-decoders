#!/usr/bin/env python3
"""Aggregate SciPlex decoder-only oracle evaluation into report-ready tables."""

from __future__ import annotations

import hashlib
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
    tag, sep, seed = name.rpartition("_s")
    if not sep:
        return name, None
    try:
        return tag, int(seed)
    except ValueError:
        return name, None


def summarize_seed_group(sub: pd.DataFrame, metric: str, n_boot: int = 5000, seed: int = 20261223) -> dict:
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
    a = df_a.groupby("condition_id")[metric].mean()
    b = df_b.groupby("condition_id")[metric].mean()
    idx = a.index.intersection(b.index)
    if len(idx) == 0:
        return {}
    diff = (a.loc[idx] - b.loc[idx]).to_numpy(dtype=np.float64)
    d = diff[np.isfinite(diff)]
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


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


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

    full_path = args.eval_dir / "per_condition_metrics.parquet"
    df = pd.read_parquet(full_path)
    if "slot_routing" not in df.columns:
        df["slot_routing"] = "appropriate"
    df["variant"] = df["decoder"].map(lambda x: parse_decoder_name(x)[0])
    df["seed"] = df["decoder"].map(lambda x: parse_decoder_name(x)[1])
    df["seed_num"] = df["seed"].fillna(-1).astype(int)

    primary = df[df["slot_routing"] == "appropriate"].copy()

    # ---- Seed-averaged per-condition primary table ----
    rows = []
    for (variant, split), sub in primary.groupby(["variant", "split"], sort=True):
        for metric in PRIMARY_METRICS:
            if metric not in sub:
                continue
            s = summarize_seed_group(sub, metric, n_boot=args.n_boot)
            if s:
                rows.append({"variant": variant, "split": split, "metric": metric, **s})
    summary_df = pd.DataFrame(rows)
    baseline_metrics_path = args.eval_dir / "baselines_metrics.csv"
    if baseline_metrics_path.exists():
        baseline_df = pd.read_csv(baseline_metrics_path)
        for col in summary_df.columns:
            if col not in baseline_df.columns:
                baseline_df[col] = None
        baseline_df = baseline_df[summary_df.columns]
        summary_df = pd.concat([summary_df, baseline_df], ignore_index=True)
    summary_df.to_csv(out / "oracle_metrics_primary.csv", index=False)
    (out / "oracle_metrics_primary.json").write_text(
        json.dumps(summary_df.to_dict(orient="records"), indent=2) + "\n"
    )

    # ---- Paired official - custom differences ----
    official = primary[primary["variant"] == "official"]
    paired_rows = []
    for variant in sorted(set(primary["variant"]) - {"official"}):
        sub = primary[primary["variant"] == variant]
        for split in SCIPLEX_SPLITS:
            off_sp = official[official["split"] == split]
            sub_sp = sub[sub["split"] == split]
            if off_sp.empty or sub_sp.empty:
                continue
            for metric in PRIMARY_METRICS:
                p = paired_seed_averaged(off_sp, sub_sp, metric, n_boot=args.n_boot)
                if p:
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

    # ---- a50 vs a1 ablation ----
    ablation_rows = []
    if {"a50", "a1"}.issubset(set(primary["variant"])):
        a50 = primary[primary["variant"] == "a50"]
        a1 = primary[primary["variant"] == "a1"]
        for split in (*SCIPLEX_SPLITS, "ALL"):
            if split == "ALL":
                a50s = a50.groupby(["split", "condition_id"])[PRIMARY_METRICS].mean()
                a1s = a1.groupby(["split", "condition_id"])[PRIMARY_METRICS].mean()
            else:
                a50s = a50[a50.split == split].groupby("condition_id")[PRIMARY_METRICS].mean()
                a1s = a1[a1.split == split].groupby("condition_id")[PRIMARY_METRICS].mean()
            for metric in PRIMARY_METRICS:
                if metric not in a50s or metric not in a1s:
                    continue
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
    abl_df = pd.DataFrame(ablation_rows)
    abl_df.to_csv(out / "ablation_a50_vs_a1.csv", index=False)
    (out / "ablation_a50_vs_a1.json").write_text(json.dumps(abl_df.to_dict(orient="records"), indent=2) + "\n")

    # ---- zero-drop vs zero-up alpha=50 ablation ----
    zd_rows = []
    if {"drop", "a50"}.issubset(set(primary["variant"])):
        drop_df = primary[primary["variant"] == "drop"]
        up_df = primary[primary["variant"] == "a50"]
        for split in (*SCIPLEX_SPLITS, "ALL"):
            if split == "ALL":
                ds = drop_df.groupby(["split", "condition_id"])[PRIMARY_METRICS].mean()
                us = up_df.groupby(["split", "condition_id"])[PRIMARY_METRICS].mean()
            else:
                ds = drop_df[drop_df.split == split].groupby("condition_id")[PRIMARY_METRICS].mean()
                us = up_df[up_df.split == split].groupby("condition_id")[PRIMARY_METRICS].mean()
            for metric in PRIMARY_METRICS:
                if metric not in ds or metric not in us:
                    continue
                idx = ds.index.intersection(us.index)
                d = (ds.loc[idx, metric] - us.loc[idx, metric]).to_numpy(dtype=np.float64)
                d = d[np.isfinite(d)]
                if d.size == 0:
                    continue
                lo, hi = bootstrap_ci(d, n_boot=args.n_boot, seed=9876)
                zd_rows.append(
                    {
                        "comparison": "zerodrop_minus_zeroup_a50",
                        "split": split,
                        "metric": metric,
                        "mean_diff": float(d.mean()),
                        "sem_diff": float(d.std(ddof=1) / np.sqrt(d.size)) if d.size > 1 else 0.0,
                        "ci95_low": lo,
                        "ci95_high": hi,
                        "n_conditions": int(d.size),
                        "n_drop_gt_up": int(np.sum(d > 0)),
                        "n_up_gt_drop": int(np.sum(d < 0)),
                    }
                )
    zd_df = pd.DataFrame(zd_rows)
    zd_df.to_csv(out / "ablation_zerodrop_vs_zeroup.csv", index=False)
    (out / "ablation_zerodrop_vs_zeroup.json").write_text(
        json.dumps(zd_df.to_dict(orient="records"), indent=2) + "\n"
    )

    # ---- slot diagnostics ----
    diag_rows_out = []
    if "slot_routing" in df.columns:
        diag = df[df["slot_routing"] == "diagnostic"].copy()
        for (variant, split, slot), sub in diag.groupby(["variant", "split", "slot"], sort=True):
            for metric in PRIMARY_METRICS:
                if metric not in sub:
                    continue
                s = summarize_seed_group(sub, metric, n_boot=args.n_boot)
                if s:
                    diag_rows_out.append(
                        {"variant": variant, "split": split, "slot": int(slot), "metric": metric, **s}
                    )
    diag_df = pd.DataFrame(diag_rows_out)
    diag_df.to_csv(out / "slot_diagnostics.csv", index=False)
    (out / "slot_diagnostics.json").write_text(json.dumps(diag_df.to_dict(orient="records"), indent=2) + "\n")

    # ---- training runs + artifacts manifest + loss curves ----
    run_rows = []
    manifest = {}
    loss_frames = []
    for meta_path in sorted(Path(args.decoder_root).rglob("decoder_metadata.json")):
        meta = json.loads(meta_path.read_text())
        run_dir = meta_path.parent
        lc_path = run_dir / "loss_curve.csv"
        loss = pd.read_csv(lc_path) if lc_path.exists() else pd.DataFrame()
        final_loss = meta.get("loss_final_epoch")
        if final_loss is None and not loss.empty:
            final_loss = float(loss["loss"].iloc[-1])
        run_rows.append(
            {
                "variant": meta.get("variant"),
                "seed": meta.get("seed"),
                "alpha": (meta.get("hyperparameters") or {}).get("alpha"),
                "epochs": (meta.get("hyperparameters") or {}).get("epochs"),
                "batch_size": (meta.get("hyperparameters") or {}).get("batch_size"),
                "lr": (meta.get("hyperparameters") or {}).get("lr"),
                "rows": (meta.get("hyperparameters") or {}).get("gene_level_instances"),
                "steps": (meta.get("hyperparameters") or {}).get("steps"),
                "final_loss": final_loss,
                "wall_seconds_total": meta.get("wall_seconds_total"),
                "wall_seconds_train": meta.get("wall_seconds_train"),
                "device": meta.get("device"),
                "params_trainable": meta.get("params_trainable"),
                "state_dict_numel": meta.get("state_dict_numel"),
                "data_dir": meta.get("data_dir"),
                "run_dir": str(run_dir),
            }
        )
        if not loss.empty:
            loss = loss.copy()
            loss["variant"] = meta.get("variant")
            loss["seed"] = meta.get("seed")
            loss_frames.append(loss)
        files = {}
        for fname in (
            "config.json",
            "model.safetensors",
            "mean_delta_global.json",
            "decoder_metadata.json",
            "loss_curve.csv",
            "run_summary.json",
        ):
            p = run_dir / fname
            if p.exists():
                files[fname] = {"bytes": int(p.stat().st_size), "sha256": sha256(p)}
        manifest[f"{meta.get('variant')}_s{meta.get('seed')}"] = {
            "run_dir": str(run_dir),
            "files": files,
        }
    runs_df = pd.DataFrame(run_rows)
    runs_df.to_csv(out / "training_runs.csv", index=False)
    (out / "training_runs.json").write_text(json.dumps(runs_df.to_dict(orient="records"), indent=2) + "\n")
    (out / "decoder_artifacts_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    if loss_frames:
        pd.concat(loss_frames, ignore_index=True).to_csv(out / "loss_curves_all_runs.csv", index=False)

    print(
        json.dumps(
            {
                "eval_rows": int(len(df)),
                "primary_rows": int(len(primary)),
                "variants": sorted(primary["variant"].unique().tolist()),
                "summary_rows": int(len(summary_df)),
                "paired_rows": int(len(paired_df)),
                "ablation_rows": int(len(abl_df)),
                "zerodrop_ablation_rows": int(len(zd_df)),
                "slot_diag_rows": int(len(diag_df)),
                "training_runs": int(len(runs_df)),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
