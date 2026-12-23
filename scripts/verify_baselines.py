#!/usr/bin/env python3
"""Validate prepared Norman EvalBundle metadata, priors, and baseline/scorer parity."""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from cellgemma_stack.bundle import load_bundle, sha256_file
from cellgemma_stack.metrics import (
    bundle_baseline_rows,
    summarize_baselines,
)
from cellgemma_stack.parity import DEFAULT_REPRO_DIR, import_reproduction


def _corr_direct(a: np.ndarray, b: np.ndarray) -> float:
    """Independent Pearson correlation using scipy-free centered formula."""
    x = np.asarray(a, dtype=np.float64) - float(np.mean(a))
    y = np.asarray(b, dtype=np.float64) - float(np.mean(b))
    return float(np.sum(x * y) / math.sqrt(float(np.sum(x * x) * np.sum(y * y))))


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bundle-dir", type=Path, required=True)
    p.add_argument("--ready-file", type=Path, default=None)
    p.add_argument(
        "--prepared-metadata",
        type=Path,
        default=Path(
            "/home/bioarmbox/stuff/cellgemma-decoders-work/decoder_outputs/prepared_norman_metadata.json"
        ),
    )
    p.add_argument(
        "--mean-shift-pred-dir",
        type=Path,
        default=Path(
            "/home/bioarmbox/stuff/cellgemma-decoders-work/decoder_outputs/mean_shift/norman/both_genes_unseen"
        ),
    )
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args(argv)
    t0 = time.time()
    bundle = load_bundle(args.bundle_dir)
    manifest = bundle.manifest()
    evidence: dict[str, Any] = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "bundle_manifest": manifest,
        "checks": {},
    }

    # READY + split manifest checks
    ready_path = args.ready_file or (args.bundle_dir.parent / "READY")
    if ready_path.exists():
        ready = json.loads(ready_path.read_text(encoding="utf-8"))
        evidence["ready"] = ready
        evidence["checks"]["ready_status"] = ready.get("status") == "READY"
        evidence["checks"]["ready_split_manifest_sha_matches"] = ready.get(
            "split_manifest_sha256"
        ) == (
            sha256_file(DEFAULT_REPRO_DIR / "splits" / "cellgemma_splits.json")
            if (DEFAULT_REPRO_DIR / "splits" / "cellgemma_splits.json").exists()
            else None
        )

    if args.prepared_metadata.exists():
        meta = json.loads(args.prepared_metadata.read_text(encoding="utf-8"))
        evidence["prepared_metadata_summary"] = {
            "prepare_all_command": meta.get("prepare_all_command"),
            "prepare_wall_seconds": meta.get("prepare_wall_seconds"),
            "download_wall_seconds": meta.get("download_wall_seconds"),
            "split_manifest_sha256": meta.get("split_manifest_sha256"),
            "reproduction_git_commit": meta.get("reproduction_git_commit"),
            "verify_inversion": meta.get("verify_inversion"),
            "mean_shift_baseline_both_genes_unseen": next(
                (
                    row
                    for row in meta.get("mean_shift_baseline", [])
                    if row.get("split") == "both_genes_unseen"
                ),
                None,
            ),
        }
        # Raw input hashes verify against prepared metadata (read-only)
        raw_dir = Path(meta["raw_dir"])
        raw_check: dict[str, Any] = {}
        for name, info in meta.get("raw_files", {}).items():
            rp = raw_dir / name
            raw_check[name] = {
                "exists": rp.exists(),
                "expected_sha256": info.get("sha256"),
                "actual_sha256": sha256_file(rp) if rp.exists() else None,
            }
            raw_check[name]["match"] = (
                raw_check[name]["expected_sha256"] == raw_check[name]["actual_sha256"]
            )
        evidence["raw_file_hash_check"] = raw_check

    # Bundle structural checks
    checks = evidence["checks"]
    checks["dataset_split"] = (bundle.dataset, bundle.split) == (
        "norman",
        "both_genes_unseen",
    )
    checks["n_conditions_10"] = bundle.n_conditions == 10
    checks["n_genes_18149"] = bundle.n_genes == 18149
    checks["m_samples_16"] = bundle.m_samples == 16
    checks["metadata_prior_mode_cell"] = bundle.metadata.get("prior_mode") == "cell"
    checks["metadata_task_slot_2"] = bundle.metadata.get("task_slot") == 2
    checks["metadata_confidence_tier"] = (
        bundle.metadata.get("confidence_tier") == "eqm6_locked"
    )
    checks["all_rows_prior_mode_cell"] = bool(
        (bundle.conditions["prior_mode"].astype(str) == "cell").all()
    )
    checks["all_finite"] = bool(
        np.isfinite(bundle.true_treated_mean).all()
        and np.isfinite(bundle.true_ctrl_mean).all()
        and np.isfinite(bundle.prior_delta).all()
        and np.isfinite(bundle.sampled_ctrls).all()
        and np.isfinite(bundle.sampled_baselines).all()
    )
    # Cell prior is identical across conditions
    pd = bundle.prior_delta.astype(np.float64)
    checks["prior_delta_identical_across_conditions"] = bool(
        np.allclose(pd, pd[0][None, :], atol=1e-7)
    )
    # Baselines exactly max(0, ctrl + prior)
    reconst = np.maximum(0.0, bundle.sampled_ctrls + bundle.prior_delta[:, None, :])
    checks["baselines_eq_max0_ctrl_plus_prior_max_abs_diff"] = float(
        np.max(np.abs(reconst - bundle.sampled_baselines))
    )
    checks["sampled_ctrls_draws_distinct"] = bool(
        all(
            np.std(bundle.sampled_ctrls[i], axis=0).max() > 0
            for i in range(bundle.n_conditions)
        )
    )
    checks["true_means_nonnegative"] = bool(
        (bundle.true_treated_mean >= 0).all() and (bundle.true_ctrl_mean >= 0).all()
    )
    # Split manifest membership: all condition pert_ids must be in manifest both_genes_unseen list
    man = json.loads(
        (DEFAULT_REPRO_DIR / "splits" / "cellgemma_splits.json").read_text(
            encoding="utf-8"
        )
    )
    norman_manifest = man.get("genetic", {}).get("norman_2019", {})
    evidence["manifest_norman_keys"] = sorted(norman_manifest.keys())
    evidence["manifest_norman_confidence_tier"] = norman_manifest.get("confidence_tier")
    evidence["manifest_norman_json_preview"] = json.dumps(norman_manifest)[:500]
    cond_ids = bundle.conditions["condition_id"].astype(str).tolist()
    pert_ids = bundle.conditions["pert_id"].astype(str).tolist()
    evidence["condition_ids"] = cond_ids
    # Check condition ids all in manifest heldout split if manifest exposes lists
    eval_lists: dict[str, list[str]] = {}
    for k, v in norman_manifest.items():
        if isinstance(v, list) and v and all(isinstance(x, str) for x in v):
            eval_lists[k] = v
    for k, vals in eval_lists.items():
        if set(pert_ids).issubset(set(vals)) or set(cond_ids).issubset(set(vals)):
            checks[f"conditions_in_manifest_{k}"] = True
    if eval_lists:
        evidence["manifest_string_list_keys"] = {
            k: len(v) for k, v in eval_lists.items()
        }

    # Bundle baseline computations (our package)
    baseline_rows = bundle_baseline_rows(bundle, m_use=16)
    baseline_summary = summarize_baselines(baseline_rows, n_boot=10000, seed=20261223)
    evidence["our_baselines"] = baseline_summary

    # Independent direct-method prior correlation (no shared pearson_delta code)
    direct_prior_pop, direct_prior_pair, direct_prior_delta = [], [], []
    for i in range(bundle.n_conditions):
        mu_t = bundle.true_treated_mean[i].astype(np.float64)
        mu_c = bundle.true_ctrl_mean[i].astype(np.float64)
        td = mu_t - mu_c
        ctrls = bundle.sampled_ctrls[i, :16].astype(np.float64)
        bases = bundle.sampled_baselines[i, :16].astype(np.float64)
        direct_prior_pop.append(_corr_direct(bases.mean(axis=0) - mu_c, td))
        direct_prior_pair.append(_corr_direct((bases - ctrls).mean(axis=0), td))
        direct_prior_delta.append(_corr_direct(bundle.prior_delta[i], td))
    evidence["independent_direct_baselines"] = {
        "prior_pop": float(np.mean(direct_prior_pop)),
        "prior_paired": float(np.mean(direct_prior_pair)),
        "prior_delta": float(np.mean(direct_prior_delta)),
    }

    # Reproduction package parity
    _specs, _ref_prompts, _ref_runner = import_reproduction(DEFAULT_REPRO_DIR)
    from cellgemma_benchmark import bundle as ref_bundle_mod
    from cellgemma_benchmark import metrics as ref_metrics
    from recipes import score_predictions as ref_scorer

    ref_bundle = ref_bundle_mod.load_eval_bundle(args.bundle_dir, m_samples=16)
    ref_ref = ref_scorer._compute_bundle_reference(
        ref_bundle, list(range(ref_bundle.n_conditions))
    )
    evidence["reproduction_bundle_reference"] = ref_ref
    evidence["parity_diffs"] = {
        "prior_pop_ours_vs_ref": abs(
            baseline_summary["prior_pop_m16"]["mean"] - ref_ref["bundle_prior_pop"]
        ),
        "prior_paired_ours_vs_ref": abs(
            baseline_summary["prior_paired_m16"]["mean"]
            - ref_ref["bundle_prior_paired"]
        ),
        "prior_delta_ours_vs_ref": abs(
            baseline_summary["prior_delta"]["mean"] - ref_ref["bundle_ms_raw"]
        ),
        "prior_pop_direct_vs_ours": abs(
            float(np.mean(direct_prior_pop)) - baseline_summary["prior_pop_m16"]["mean"]
        ),
        "prior_paired_direct_vs_ours": abs(
            float(np.mean(direct_prior_pair))
            - baseline_summary["prior_paired_m16"]["mean"]
        ),
    }
    # Reference evaluate_condition_predictions parity on baseline itself (M=16 arrays)
    ref_eval_rows = []
    for i in range(ref_bundle.n_conditions):
        preds = ref_bundle.sampled_baselines[i, :16]
        ctrls = ref_bundle.sampled_ctrls[i, :16]
        bases = ref_bundle.sampled_baselines[i, :16]
        ev = ref_metrics.evaluate_condition_predictions(
            preds,
            ctrls,
            bases,
            ref_bundle.true_treated_mean[i],
            ref_bundle.true_ctrl_mean[i],
            prior_delta_raw=ref_bundle.prior_delta[i],
        )
        ref_eval_rows.append(ev)
    ref_baseline_summary = ref_metrics.summarize_setting(ref_eval_rows)
    evidence["reproduction_reference_eval_summary"] = {
        k: ref_baseline_summary[k]
        for k in (
            "cg_pop",
            "cg_paired",
            "prior_pop",
            "prior_paired",
            "ms_raw",
            "ms_paired",
        )
        if k in ref_baseline_summary
    }
    evidence["parity_diffs"]["ref_eval_prior_pop_vs_ours"] = abs(
        ref_baseline_summary["prior_pop"] - baseline_summary["prior_pop_m16"]["mean"]
    )
    evidence["parity_diffs"]["ref_eval_prior_paired_vs_ours"] = abs(
        ref_baseline_summary["prior_paired"]
        - baseline_summary["prior_paired_m16"]["mean"]
    )

    # Score the other agent's frozen MeanShift predictions via reproduction scorer (read-only)
    if (args.mean_shift_pred_dir / "predictions.npz").exists():
        ms_row = ref_scorer.score_setting(args.bundle_dir, args.mean_shift_pred_dir)
        evidence["reproduction_mean_shift_score_row"] = {
            k: ms_row.get(k)
            for k in (
                "n",
                "bundle_prior_pop",
                "bundle_prior_paired",
                "bundle_ms_raw",
                "cg_pop",
                "cg_pop_sem",
                "cg_paired",
                "cg_paired_sem",
                "ms_raw",
                "ms_paired",
                "ub_sh",
                "ub_hvf",
                "ub_hvf_ic",
                "r2_20_cod_direct",
                "r2_20_pearson",
                "paper_cg",
                "paper_ms",
                "paper_ub",
                "is_partial",
            )
        }
        evidence["parity_diffs"]["mean_shift_bundle_prior_pop_vs_ours"] = abs(
            ms_row["bundle_prior_pop"] - baseline_summary["prior_pop_m16"]["mean"]
        )
        evidence["parity_diffs"]["mean_shift_bundle_prior_paired_vs_ours"] = abs(
            ms_row["bundle_prior_paired"] - baseline_summary["prior_paired_m16"]["mean"]
        )
        evidence["parity_diffs"]["mean_shift_bundle_ms_raw_vs_ours"] = abs(
            ms_row["bundle_ms_raw"] - baseline_summary["prior_delta"]["mean"]
        )
        evidence["parity_diffs"]["mean_shift_ub_sh_vs_ours"] = abs(
            ms_row["ub_sh"] - baseline_summary["bundle_ub_sh"]["mean"]
        )
        evidence["parity_diffs"]["mean_shift_ub_hvf_vs_ours"] = abs(
            ms_row["ub_hvf"] - baseline_summary["bundle_ub_hvf"]["mean"]
        )
        evidence["reproduction_results_md_expected"] = {
            "cg_pop": 0.435,
            "prior_pop": 0.336,
            "cg_dedup_pop": 0.447,
            "cg_paired": 0.565,
            "prior_paired": 0.639,
            "prior_delta": 0.639,
            "paper_ms": 0.492,
            "paper_cg": 0.550,
            "paper_cg_sem": 0.025,
            "paper_ub": 0.937,
            "eos_rate": 0.869,
            "wrong_sign_frac": 0.418,
        }
        evidence["our_baselines_vs_reproduction_results_md"] = {
            "prior_pop_diff": abs(baseline_summary["prior_pop_m16"]["mean"] - 0.336),
            "prior_paired_diff": abs(
                baseline_summary["prior_paired_m16"]["mean"] - 0.639
            ),
            "prior_delta_diff": abs(baseline_summary["prior_delta"]["mean"] - 0.639),
            "paper_ms_ref": 0.492,
            "paper_ub_ref": 0.937,
            "computed_ms_raw": baseline_summary["ms_raw"]["mean"],
            "computed_ms_paired_all_ctrl_pbs": baseline_summary[
                "ms_paired_bundle_all_ctrl_pbs"
            ]["mean"],
            "computed_ub_sh": baseline_summary["bundle_ub_sh"]["mean"],
            "computed_ub_hvf": baseline_summary["bundle_ub_hvf"]["mean"],
        }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(evidence, indent=2) + "\n", encoding="utf-8")
    print(
        "prior_pop={:.6f} prior_pair={:.6f} prior_delta={:.6f} ms_paired_bundle={:.6f} "
        "ub_sh={:.6f} ub_hvf={:.6f}".format(
            baseline_summary["prior_pop_m16"]["mean"],
            baseline_summary["prior_paired_m16"]["mean"],
            baseline_summary["prior_delta"]["mean"],
            baseline_summary["ms_paired_bundle_all_ctrl_pbs"]["mean"],
            baseline_summary["bundle_ub_sh"]["mean"],
            baseline_summary["bundle_ub_hvf"]["mean"],
        ),
        flush=True,
    )
    print(
        "parity_diffs max={:.3e}".format(max(evidence["parity_diffs"].values())),
        flush=True,
    )
    print(f"wrote {args.out} in {time.time() - t0:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
