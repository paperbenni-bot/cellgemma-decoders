#!/usr/bin/env python3
"""Collect lightweight metadata/results into the git repo reports/ tree."""

from __future__ import annotations

import json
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

    out_audit = work / "decoder_outputs" / "audit"
    final_eval = work / "decoder_outputs" / "final_eval"
    copies = [
        (work / "decoder_outputs" / "prepared_norman_metadata.json", res / "prepared_norman_metadata.json"),
        (work / "decoder_outputs" / "alignment_norman.json", res / "alignment_norman.json"),
        (work / "decoder_outputs" / "mean_shift" / "leaderboard.json", res / "mean_shift_leaderboard.json"),
        (work / "decoder_outputs" / "mean_shift" / "leaderboard.md", res / "mean_shift_leaderboard.md"),
        (work / "decoder_outputs" / "sanity_gate_norman.json", res / "sanity_gate_norman.json"),
        (out_audit / "leakage_audit.json", res / "leakage_audit.json"),
        (out_audit / "environment_versions.json", res / "environment_versions.json"),
        (out_audit / "official_norman_decoder_audit.json", res / "official_norman_decoder_audit.json"),
        (final_eval / "oracle_metrics_primary.csv", res / "oracle_metrics_primary.csv"),
        (final_eval / "oracle_metrics_primary.json", res / "oracle_metrics_primary.json"),
        (final_eval / "paired_diff_official_minus_custom.csv", res / "paired_diff_official_minus_custom.csv"),
        (final_eval / "paired_diff_official_minus_custom.json", res / "paired_diff_official_minus_custom.json"),
        (final_eval / "ablation_a50_vs_a1.csv", res / "ablation_a50_vs_a1.csv"),
        (final_eval / "ablation_a50_vs_a1.json", res / "ablation_a50_vs_a1.json"),
        (final_eval / "slot_diagnostics.csv", res / "slot_diagnostics.csv"),
        (final_eval / "slot_diagnostics.json", res / "slot_diagnostics.json"),
        (final_eval / "training_runs.csv", res / "training_runs.csv"),
        (final_eval / "training_runs.json", res / "training_runs.json"),
        (final_eval / "decoder_artifacts_manifest.json", res / "decoder_artifacts_manifest.json"),
        (final_eval / "ablation_a50_vs_a1_complete.json", res / "ablation_a50_vs_a1_complete.json"),
        (final_eval / "condition_mean_vs_per_pb.json", res / "condition_mean_vs_per_pb.json"),
    ]
    for src, dst in copies:
        copy_if_exists(src, dst)

    # Trim dataset metadata (drop verbose per-condition-slot row list)
    for label, rel in (
        ("per_pb_cap150_ot_zeroup", "per_pb_cap150_ot_zeroup"),
        ("per_pb_cap150_ot_zerodrop", "per_pb_cap150_ot_zerodrop"),
        ("condition_mean", "condition_mean"),
    ):
        p = work / "decoder" / "norman_train_data" / rel / "dataset_metadata.json"
        if p.exists():
            m = json.loads(p.read_text())
            m.pop("rows_per_condition_slot", None)
            (res / f"dataset_metadata_{label}.json").write_text(json.dumps(m, indent=2) + "\n")

    # Combined loss curves from all decoder artifacts
    loss_frames = []
    for meta_path in sorted((work / "decoder" / "norman_custom").rglob("decoder_metadata.json")):
        meta = json.loads(meta_path.read_text())
        lc = meta_path.parent / "loss_curve.csv"
        if lc.exists():
            d = pd.read_csv(lc)
            d["variant"] = meta.get("variant")
            d["seed"] = meta.get("seed")
            loss_frames.append(d)
    if loss_frames:
        loss_df = pd.concat(loss_frames, ignore_index=True)
        loss_df.to_csv(res / "loss_curves_all_runs.csv", index=False)

    # Seed-averaged per-condition primary table (official + a50) for lightweight reporting
    pc_path = final_eval / "per_condition_metrics.parquet"
    if pc_path.exists():
        pc = pd.read_parquet(pc_path)
        approp = {"both_genes_seen": 6, "one_gene_seen": 2, "both_genes_unseen": 2}
        mask = pc.apply(lambda r: int(r["slot"]) == approp[str(r["split"])], axis=1)
        prim = pc[mask].copy()
        prim["variant"] = prim["decoder"].map(
            lambda x: "official" if x == "official" else x.rpartition("_s")[0]
        )
        keep = prim[prim["variant"].isin(["official", "a50", "cm150"])]
        if not keep.empty:
            agg = keep.groupby(["variant", "split", "condition_id"], as_index=False).mean(numeric_only=True)
            agg.to_csv(res / "per_condition_primary_seed_averaged.csv", index=False)

    # Figures (best effort)
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        if loss_frames:
            fig, axes = plt.subplots(1, 3, figsize=(15, 4), sharey=False)
            panels = [
                ("asym_a50_per_pb_cap150_ot_zeroup", "Primary per-PB (alpha=50)"),
                ("asym_a1_per_pb_cap150_ot_zeroup", "Ablation per-PB (alpha=1)"),
                ("condmean_a50_condition_mean", "Ablation condition-mean (1 epoch)"),
            ]
            for ax, (variant, title) in zip(axes, panels, strict=True):
                sub = loss_df[loss_df["variant"] == variant]
                for seed, g in sub.groupby("seed"):
                    ax.plot(g["step"], g["loss"], label=f"seed {seed}", alpha=0.8, linewidth=1)
                ax.set_title(title)
                ax.set_xlabel("step")
                ax.set_ylabel("asymmetric/weighted MSE")
                ax.legend(fontsize=7)
                ax.grid(alpha=0.3)
            fig.tight_layout()
            fig.savefig(fig_dir / "loss_curves_norman.png", dpi=150)
            plt.close(fig)

        summ_path = final_eval / "oracle_metrics_primary.csv"
        if summ_path.exists():
            s = pd.read_csv(summ_path)
            variants = [v for v in ["official", "a50", "a1", "cm1", "cm150", "drop"] if v in set(s.variant)]
            splits = ["both_genes_seen", "one_gene_seen", "both_genes_unseen"]
            metrics = [("r2_seq", "R2 seq-gene"), ("r_res", "residual r"), ("sign_acc", "sign accuracy")]
            fig, axes = plt.subplots(1, 3, figsize=(15, 4))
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
            fig.savefig(fig_dir / "oracle_comparison_norman.png", dpi=150)
            plt.close(fig)
    except Exception as exc:  # pragma: no cover
        print(f"[warn] figure generation skipped: {exc}")

    print("collected report artifacts under", res)
    return 0


if __name__ == "__main__":
    sys.exit(main())
