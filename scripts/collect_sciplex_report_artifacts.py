#!/usr/bin/env python3
"""Collect lightweight SciPlex artifacts and figures into the git repo reports/ tree."""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True


def copy_if_exists(src: Path, dst: Path) -> bool:
    if not src.exists():
        print(f"[skip] missing {src}")
        return False
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    return True


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, required=True)
    args = parser.parse_args()
    repo = args.repo
    work = args.work_dir
    res = repo / "reports" / "results"
    res.mkdir(parents=True, exist_ok=True)
    fig_dir = repo / "reports" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    audit = work / "outputs" / "audit"
    final_eval = work / "outputs" / "final_eval"
    mean_shift = work / "outputs" / "mean_shift"

    mapping = [
        (audit / "leakage_audit.json", res / "sciplex_leakage_audit.json"),
        (audit / "environment_versions.json", res / "sciplex_environment_versions.json"),
        (audit / "prepared_sciplex_decoder_metadata.json", res / "prepared_sciplex_decoder_metadata.json"),
        (audit / "prepared_sciplex_bundles_metadata.json", res / "prepared_sciplex_bundles_metadata.json"),
        (audit / "official_sciplex_decoder_audit.json", res / "official_sciplex_decoder_audit.json"),
        (work / "prepared" / "sciplex_decoder" / "de_summary.json", res / "sciplex_de_summary.json"),
        (work / "outputs" / "alignment_sciplex.json", res / "alignment_sciplex.json"),
        (work / "outputs" / "verification_sciplex.json", res / "sciplex_verification.json"),
        (work / "outputs" / "baseline_parity_sciplex.json", res / "sciplex_baseline_parity.json"),
        (work / "outputs" / "sanity_gate_sciplex.json", res / "sanity_gate_sciplex.json"),
        (mean_shift / "leaderboard.json", res / "sciplex_mean_shift_leaderboard.json"),
        (mean_shift / "leaderboard.md", res / "sciplex_mean_shift_leaderboard.md"),
        (final_eval / "oracle_metrics_primary.csv", res / "sciplex_oracle_metrics_primary.csv"),
        (final_eval / "oracle_metrics_primary.json", res / "sciplex_oracle_metrics_primary.json"),
        (
            final_eval / "paired_diff_official_minus_custom.csv",
            res / "sciplex_paired_diff_official_minus_custom.csv",
        ),
        (
            final_eval / "paired_diff_official_minus_custom.json",
            res / "sciplex_paired_diff_official_minus_custom.json",
        ),
        (final_eval / "ablation_a50_vs_a1.csv", res / "sciplex_ablation_a50_vs_a1.csv"),
        (final_eval / "ablation_a50_vs_a1.json", res / "sciplex_ablation_a50_vs_a1.json"),
        (
            final_eval / "ablation_zerodrop_vs_zeroup.csv",
            res / "sciplex_ablation_zerodrop_vs_zeroup.csv",
        ),
        (
            final_eval / "ablation_zerodrop_vs_zeroup.json",
            res / "sciplex_ablation_zerodrop_vs_zeroup.json",
        ),
        (final_eval / "baselines_metrics.csv", res / "sciplex_baselines_metrics.csv"),
        (final_eval / "baselines_metrics.json", res / "sciplex_baselines_metrics.json"),
        (
            final_eval / "cluster_bootstrap_sensitivity.csv",
            res / "sciplex_cluster_bootstrap_sensitivity.csv",
        ),
        (
            final_eval / "cluster_bootstrap_sensitivity.json",
            res / "sciplex_cluster_bootstrap_sensitivity.json",
        ),
        (
            final_eval / "baseline_paired_diff_vs_xbase.csv",
            res / "sciplex_baseline_paired_diff_vs_xbase.csv",
        ),
        (
            final_eval / "baseline_paired_diff_vs_xbase.json",
            res / "sciplex_baseline_paired_diff_vs_xbase.json",
        ),
        (final_eval / "slot_diagnostics.csv", res / "sciplex_slot_diagnostics.csv"),
        (final_eval / "slot_diagnostics.json", res / "sciplex_slot_diagnostics.json"),
        (final_eval / "training_runs.csv", res / "sciplex_training_runs.csv"),
        (final_eval / "training_runs.json", res / "sciplex_training_runs.json"),
        (final_eval / "decoder_artifacts_manifest.json", res / "sciplex_decoder_artifacts_manifest.json"),
        (final_eval / "loss_curves_all_runs.csv", res / "sciplex_loss_curves_all_runs.csv"),
        (work / "outputs" / "report_summary.json", res / "sciplex_report_summary.json"),
    ]
    for src, dst in mapping:
        copy_if_exists(src, dst)

    for p in sorted(audit.glob("dataset_metadata_*.json")):
        copy_if_exists(p, res / p.name)

    # Seed-averaged per-condition primary table
    full_path = final_eval / "per_condition_metrics_primary.parquet"
    if full_path.exists():
        pc = pd.read_parquet(full_path)
        if "variant" not in pc.columns:
            pc["variant"] = pc["decoder"].map(
                lambda x: "official" if x == "official" else x.rpartition("_s")[0]
            )
        keep = pc[pc["variant"].isin(["official", "a50", "a1", "cm1", "cm150", "drop", "up"])].copy()
        if not keep.empty:
            agg = keep.groupby(["variant", "split", "slot", "condition_id"], as_index=False).mean(
                numeric_only=True
            )
            agg.to_csv(res / "sciplex_per_condition_primary_seed_averaged.csv", index=False)

    # Figures
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        lc_path = final_eval / "loss_curves_all_runs.csv"
        if lc_path.exists():
            loss = pd.read_csv(lc_path)
            variants = sorted(loss["variant"].dropna().unique().tolist())
            n = len(variants)
            if n:
                fig, axes = plt.subplots(1, n, figsize=(5 * n, 4), squeeze=False)
                for ax, variant in zip(axes[0], variants, strict=True):
                    sub = loss[loss["variant"] == variant]
                    for seed, g in sub.groupby("seed"):
                        ax.plot(g["step"], g["loss"], label=f"seed {seed}", alpha=0.8, linewidth=1)
                    ax.set_title(str(variant))
                    ax.set_xlabel("step")
                    ax.set_ylabel("weighted asymmetric MSE")
                    ax.legend(fontsize=7)
                    ax.grid(alpha=0.3)
                fig.tight_layout()
                fig.savefig(fig_dir / "loss_curves_sciplex.png", dpi=150)
                plt.close(fig)

        summ_path = final_eval / "oracle_metrics_primary.csv"
        if summ_path.exists():
            s = pd.read_csv(summ_path)
            variants = [
                v
                for v in ["official", "a50", "a1", "cm1", "cm150", "drop"]
                if v in set(s["variant"])
            ]
            splits = ["unseen_drug", "unseen_moa", "unseen_pert_cell"]
            metrics = [("r2_seq", "R2 seq-gene"), ("r_res", "residual r"), ("sign_acc", "sign accuracy")]
            fig, axes = plt.subplots(1, 3, figsize=(16, 4))
            for ax, (metric, label) in zip(axes, metrics, strict=True):
                width = 0.8 / max(len(variants), 1)
                for j, v in enumerate(variants):
                    vals = []
                    for sp in splits:
                        row = s[(s.variant == v) & (s.split == sp) & (s.metric == metric)]
                        vals.append(float(row["mean"].iloc[0]) if len(row) else np.nan)
                    ax.bar(np.arange(len(splits)) + j * width, vals, width=width, label=v)
                ax.set_xticks(np.arange(len(splits)) + width * (len(variants) - 1) / 2)
                ax.set_xticklabels(splits, rotation=15)
                ax.set_title(label)
                ax.legend(fontsize=7)
                ax.grid(alpha=0.3, axis="y")
            fig.tight_layout()
            fig.savefig(fig_dir / "oracle_comparison_sciplex.png", dpi=150)
            plt.close(fig)
    except Exception as exc:  # pragma: no cover
        print(f"[warn] figure generation skipped: {exc}")

    print("collected SciPlex report artifacts under", res)
    return 0


if __name__ == "__main__":
    sys.exit(main())
