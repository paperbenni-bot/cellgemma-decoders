#!/usr/bin/env python3
"""Print compact SciPlex result summaries for report writing (reads reports/results)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

sys.dont_write_bytecode = True


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", type=Path, required=True)
    parser.add_argument("--out-json", type=Path, default=None)
    args = parser.parse_args()
    res = args.results_dir
    out: dict = {}

    sanity_p = res / "sanity_gate_sciplex.json"
    if sanity_p.exists():
        san = json.loads(sanity_p.read_text())
        out["sanity"] = {
            "target": san["fig_a4_target_sciplex"],
            "shifted_by_split": {
                sp: {
                    k: san["official_shifted_appropriate_by_split"][sp].get(k)
                    for k in ("n", "r_full", "r2_full", "r_seq", "r2_seq", "r_top100", "r2_top100", "r_res", "sign_acc")
                }
                for sp in san["official_shifted_appropriate_by_split"]
            },
            "shifted_overall": {
                k: san["official_shifted_appropriate_overall"].get(k)
                for k in ("n", "r_full", "r2_full", "r_seq", "r2_seq", "r_top100", "r2_top100", "r_res", "sign_acc")
            },
            "unshifted_overall": {
                k: san["official_unshifted_appropriate_overall"].get(k)
                for k in ("n", "r_full", "r2_full", "r_seq", "r2_seq", "r_top100", "r2_top100", "r_res", "sign_acc")
            },
            "convention_sensitivity": {
                variant: {
                    k: vals.get(k)
                    for k in ("r_res", "r_delta_full", "sign_acc", "r2_seq", "rmse_seq")
                }
                for variant, vals in san["convention_sensitivity_overall"].items()
            },
        }

    parity_p = res / "sciplex_baseline_parity.json"
    if parity_p.exists():
        out["baseline_parity"] = json.loads(parity_p.read_text())

    align_p = res / "alignment_sciplex.json"
    if align_p.exists():
        out["alignment"] = json.loads(align_p.read_text())

    metrics_p = res / "sciplex_oracle_metrics_primary.csv"
    if metrics_p.exists():
        df = pd.read_csv(metrics_p)
        wanted = [
            "r_full",
            "r2_full",
            "r_seq",
            "r2_seq",
            "r_top100",
            "r2_top100",
            "r_res",
            "r_delta_full",
            "sign_acc",
            "wrong_sign_frac",
            "overpred_ratio",
            "rmse_seq",
            "mae_seq",
            "bias_seq",
            "rank_corr_res",
        ]
        out["primary"] = {}
        for (variant, split), sub in df.groupby(["variant", "split"]):
            out["primary"].setdefault(str(variant), {})[str(split)] = {
                str(r["metric"]): {
                    "mean": float(r["mean"]),
                    "sem": float(r["sem"]),
                    "ci95": [float(r["ci95_low"]), float(r["ci95_high"])],
                    "n": int(r["n_conditions"]),
                }
                for r in sub.to_dict("records")
                if str(r["metric"]) in wanted
            }

    paired_p = res / "sciplex_paired_diff_official_minus_custom.csv"
    if paired_p.exists():
        df = pd.read_csv(paired_p)
        wanted = ["r2_seq", "r_res", "r_delta_full", "sign_acc", "overpred_ratio", "rmse_seq", "r2_full", "r_top100", "r2_top100"]
        out["paired_official_minus_custom"] = {
            f"{r['custom_variant']}|{r['split']}|{r['metric']}": {
                "mean_diff": float(r["mean_diff"]),
                "sem": float(r["sem_diff"]),
                "ci95": [float(r["ci95_low"]), float(r["ci95_high"])],
                "n_a_gt_b": int(r["n_a_gt_b"]),
                "n_b_gt_a": int(r["n_b_gt_a"]),
                "n": int(r["n_conditions"]),
            }
            for r in df.to_dict("records")
            if str(r["metric"]) in wanted
        }

    abl_p = res / "sciplex_ablation_a50_vs_a1.csv"
    if abl_p.exists():
        df = pd.read_csv(abl_p)
        out["ablation_a50_minus_a1"] = {
            f"{r['split']}|{r['metric']}": {
                "mean_diff": float(r["mean_diff"]),
                "sem": float(r["sem_diff"]),
                "ci95": [float(r["ci95_low"]), float(r["ci95_high"])],
                "n_a50_gt_a1": int(r["n_a50_gt_a1"]),
                "n_a1_gt_a50": int(r["n_a1_gt_a50"]),
                "n": int(r["n_conditions"]),
            }
            for r in df.to_dict("records")
            if str(r["metric"])
            in ("r2_seq", "r_res", "r_delta_full", "sign_acc", "overpred_ratio", "rmse_seq", "r2_full", "r_top100", "r2_top100")
        }

    runs_p = res / "sciplex_training_runs.csv"
    if runs_p.exists():
        runs = pd.read_csv(runs_p)
        summary = {}
        for variant, sub in runs.groupby("variant"):
            summary[str(variant)] = {
                "seeds": sorted(int(x) for x in sub["seed"].tolist()),
                "n_seeds": int(len(sub)),
                "rows": int(sub["rows"].iloc[0]),
                "steps": int(sub["steps"].iloc[0]),
                "alpha": float(sub["alpha"].iloc[0]),
                "epochs": int(sub["epochs"].iloc[0]),
                "final_loss_mean": float(sub["final_loss"].mean()),
                "final_loss_sd": float(sub["final_loss"].std(ddof=1)) if len(sub) > 1 else 0.0,
                "wall_seconds_mean": float(sub["wall_seconds_train"].mean()),
                "device": str(sub["device"].iloc[0]),
            }
        out["training_runs"] = summary

    if args.out_json:
        args.out_json.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
