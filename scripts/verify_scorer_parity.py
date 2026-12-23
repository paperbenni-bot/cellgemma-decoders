#!/usr/bin/env python3
"""Verify decoder reconstruction, scorer, baselines and M-curve parity against reproduction."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from cellgemma_stack.bundle import load_bundle, resolve_condition_prior
from cellgemma_stack.decoder import load_official_decoder, reconstruct_expression
from cellgemma_stack.metrics import bootstrap_mean_ci, pearson_delta
from cellgemma_stack.parity import DEFAULT_REPRO_DIR, import_reproduction
from cellgemma_stack.prompting import PRIOR_SPECS
from cellgemma_stack.scoring import load_generation_records

COMPARE_KEYS = (
    "n",
    "cg_pop",
    "cg_paired",
    "prior_pop",
    "prior_paired",
    "cg_minus_prior_pop",
    "cg_minus_prior_paired",
    "ms_raw",
    "ms_paired",
    "ub_sh",
    "ub_hvf",
    "ub_hvf_ic",
    "r2_20_cod_direct",
    "r2_20_pearson",
    "r2_100_cod_direct",
    "r2_100_pearson",
    "dir_match_100",
    "eos_rate",
    "wrong_sign_frac",
    "duplicate_frac",
    "mean_tokens",
    "bundle_prior_pop",
    "bundle_prior_paired",
    "bundle_ms_raw",
)


def _load_npz(path: Path) -> tuple[list[str], np.ndarray]:
    with np.load(path) as d:
        return d["condition_ids"].astype(str).tolist(), d["pred_exprs"].astype(
            np.float32
        )


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bundle-dir", type=Path, required=True)
    p.add_argument(
        "--scoring-dir",
        type=Path,
        required=True,
        help="Output dir from cellgemma_stack.scoring",
    )
    p.add_argument("--generations", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--model-dir", type=str, default="/home/bioarmbox/models/cellgemma/weights"
    )
    p.add_argument("--decoder-name", type=str, default="norman")
    p.add_argument("--n-boot", type=int, default=10000)
    p.add_argument("--bootstrap-seed", type=int, default=20261223)
    p.add_argument("--max-reconstruction-parity-records", type=int, default=0)
    args = p.parse_args(argv)
    t0 = time.time()
    import_reproduction(DEFAULT_REPRO_DIR)
    from cellgemma_benchmark import bundle as ref_bundle_mod
    from cellgemma_benchmark import decoder as ref_decoder_mod
    from cellgemma_benchmark import metrics as ref_metrics
    from recipes import score_predictions as ref_scorer

    bundle = load_bundle(args.bundle_dir)
    summary = json.loads(
        (args.scoring_dir / "summary.json").read_text(encoding="utf-8")
    )
    evidence: dict[str, Any] = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "bundle_manifest": bundle.manifest(),
        "generations": summary.get("generations"),
        "checks": {},
        "scorer_parity": {},
        "decoder_reconstruction_parity": {},
        "m_curve_parity": {},
    }

    # 1. Decoder reconstruction parity against reproduction over frozen generations
    ref_dec, ref_genes, _ = ref_decoder_mod.load_decoder(
        args.model_dir, args.decoder_name
    )
    our_dec = load_official_decoder(
        args.model_dir, args.decoder_name, expected_genes=bundle.genes
    )
    assert ref_genes == bundle.genes and our_dec.genes == bundle.genes
    g2i = {g: i for i, g in enumerate(bundle.genes)}
    records = load_generation_records(args.generations)
    keys_sorted = sorted(records.keys())
    if args.max_reconstruction_parity_records > 0:
        keys_sorted = keys_sorted[: args.max_reconstruction_parity_records]
    cond_ids = bundle.conditions["condition_id"].astype(str).tolist()
    cid_to_idx = {cid: i for i, cid in enumerate(cond_ids)}
    max_diff_pred = 0.0
    max_diff_delta = 0.0
    field_mismatches = 0
    n_compared = 0
    for cid, draw in keys_sorted:
        rec = records[(cid, draw)]
        i = cid_to_idx[cid]
        mode, bases, _ = resolve_condition_prior(bundle, i, bundle.m_samples)
        slot = int(PRIOR_SPECS[mode].task_slot)
        text = str(rec.get("text", rec.get("raw_text", "")))
        ctrl = bundle.sampled_ctrls[i, draw]
        base = bases[draw]
        for rmode in ("official", "dedup"):
            r_ours = reconstruct_expression(
                text, g2i, ctrl, base, our_dec.decoder, slot, mode=rmode
            )
            r_ref = ref_decoder_mod.reconstruct_expression(
                text, g2i, ctrl, base, ref_dec, slot, mode=rmode
            )
            max_diff_pred = max(
                max_diff_pred, float(np.max(np.abs(r_ours.pred_expr - r_ref.pred_expr)))
            )
            max_diff_delta = max(
                max_diff_delta,
                float(np.max(np.abs(r_ours.pred_delta - r_ref.pred_delta))),
            )
            for field in (
                "n_up",
                "n_dn",
                "n_raw_up",
                "n_raw_dn",
                "duplicate_frac",
                "wrong_sign_frac",
            ):
                if getattr(r_ours, field) != getattr(r_ref, field):
                    field_mismatches += 1
            n_compared += 1
    evidence["decoder_reconstruction_parity"] = {
        "n_generations": len(keys_sorted),
        "n_decodes_compared_official_and_dedup": n_compared,
        "max_abs_diff_pred_expr": max_diff_pred,
        "max_abs_diff_pred_delta": max_diff_delta,
        "field_mismatches": field_mismatches,
        "all_equal": max_diff_pred == 0.0
        and max_diff_delta == 0.0
        and field_mismatches == 0,
    }
    print(
        f"[decoder parity] records={len(keys_sorted)} decodes={n_compared} "
        f"max_diff_pred={max_diff_pred:.3e} field_mismatches={field_mismatches}",
        flush=True,
    )

    # 2. Reproduction scorer parity on every saved predictions directory
    ref_bundle = ref_bundle_mod.load_eval_bundle(args.bundle_dir, m_samples=None)
    preds_root = args.scoring_dir / "predictions"
    ref_bundle_ref = ref_scorer._compute_bundle_reference(
        ref_bundle, list(range(ref_bundle.n_conditions))
    )
    for decoder_label in ("official", "custom"):
        if decoder_label not in summary:
            continue
        for mode, mode_summary in summary[decoder_label].items():
            pred_dir = preds_root / decoder_label / mode / bundle.dataset / bundle.split
            if not (pred_dir / "predictions.npz").exists():
                continue
            if not isinstance(mode_summary, dict):
                continue
            allow_partial = bool(
                summary.get("config", {}).get("allow_incomplete", False)
            )
            ref_row = ref_scorer.score_setting(
                args.bundle_dir, pred_dir, allow_partial=allow_partial
            )
            diffs: dict[str, float] = {}
            compared: list[str] = []
            for key in COMPARE_KEYS:
                if (
                    key in mode_summary
                    and key in ref_row
                    and mode_summary[key] is not None
                ):
                    try:
                        diffs[key] = abs(float(mode_summary[key]) - float(ref_row[key]))
                        compared.append(key)
                    except (TypeError, ValueError):
                        pass
            # bundle ref constants should be identical across decoders/modes for full runs
            n_preds = len(_load_npz(pred_dir / "predictions.npz")[0])
            if n_preds == ref_bundle.n_conditions:
                for key in ("bundle_prior_pop", "bundle_prior_paired", "bundle_ms_raw"):
                    if key in ref_row and key in ref_bundle_ref:
                        diffs[f"ref_{key}"] = abs(
                            float(ref_row[key]) - float(ref_bundle_ref[key])
                        )
            evidence["scorer_parity"][f"{decoder_label}/{mode}"] = {
                "n_conditions": n_preds,
                "n_compared_keys": len(compared),
                "max_abs_diff": max(diffs.values()) if diffs else 0.0,
                "diffs": diffs,
                "our_summary": {
                    k: mode_summary.get(k) for k in COMPARE_KEYS if k in mode_summary
                },
                "reproduction_scorer": {
                    k: ref_row.get(k) for k in COMPARE_KEYS if k in ref_row
                },
                "all_equal_1e-9": all(v <= 1e-9 for v in diffs.values()),
            }
            print(
                f"[scorer parity] {decoder_label}/{mode}: "
                f"max_diff={max(diffs.values()) if diffs else 0.0:.3e}",
                flush=True,
            )

    # 3. M-curve parity recomputed from saved predictions with reproduction metrics
    for decoder_label in ("official", "custom"):
        if decoder_label not in summary:
            continue
        for mode, mode_summary in summary[decoder_label].items():
            pred_dir = preds_root / decoder_label / mode / bundle.dataset / bundle.split
            if not (pred_dir / "predictions.npz").exists() or not isinstance(
                mode_summary, dict
            ):
                continue
            cids, pred_exprs = _load_npz(pred_dir / "predictions.npz")
            ref_curve_vals: dict[int, list[float]] = {}
            ref_curve_pop_vals: dict[int, list[float]] = {}
            for row_i, cid in enumerate(cids):
                b_idx = cid_to_idx[cid]
                m_use = min(pred_exprs.shape[1], ref_bundle.sampled_ctrls.shape[1])
                ctrls_i = ref_bundle.sampled_ctrls[b_idx, :m_use]
                bases_i = ref_bundle.sampled_baselines[b_idx, :m_use]
                ev = ref_metrics.evaluate_condition_predictions(
                    pred_exprs[row_i, :m_use],
                    ctrls_i,
                    bases_i,
                    ref_bundle.true_treated_mean[b_idx],
                    ref_bundle.true_ctrl_mean[b_idx],
                    prior_delta_raw=ref_bundle.prior_delta[b_idx],
                    top20_deg_idx=ref_bundle.top20_deg_idx[b_idx],
                    top100_deg_idx=(
                        ref_bundle.top100_deg_idx[b_idx]
                        if ref_bundle.top100_deg_idx is not None
                        else None
                    ),
                )
                mu_c = ref_bundle.true_ctrl_mean[b_idx].astype(np.float64)
                td = ref_bundle.true_treated_mean[b_idx].astype(np.float64) - mu_c
                for m in ev["m_curve"]:
                    ref_curve_vals.setdefault(int(m), []).append(
                        float(ev["m_curve"][m])
                    )
                for m in (1, 2, 4, 8, 16):
                    if m <= m_use:
                        ref_curve_pop_vals.setdefault(m, []).append(
                            pearson_delta(
                                pred_exprs[row_i, :m].astype(np.float64).mean(axis=0)
                                - mu_c,
                                td,
                            )
                        )
            curve_compare: dict[str, Any] = {}
            for curve_key, ref_vals in (
                ("m_curve", ref_curve_vals),
                ("m_curve_pop", ref_curve_pop_vals),
            ):
                our_curve = mode_summary.get(curve_key, {})
                per_m: dict[str, Any] = {}
                for m, vals in sorted(ref_vals.items()):
                    ref_mean = float(np.mean(vals))
                    our_m = our_curve.get(str(m))
                    our_mean = float(our_m["mean"]) if isinstance(our_m, dict) else None
                    sem = (
                        float(np.std(vals, ddof=1) / np.sqrt(len(vals)))
                        if len(vals) > 1
                        else 0.0
                    )
                    boot = bootstrap_mean_ci(
                        vals, n_boot=args.n_boot, seed=args.bootstrap_seed
                    )
                    per_m[str(m)] = {
                        "ref_mean": ref_mean,
                        "our_mean": our_mean,
                        "abs_diff": abs(ref_mean - our_mean)
                        if our_mean is not None
                        else float("nan"),
                        "ref_sem": sem,
                        "our_boot_ci": boot,
                    }
                curve_compare[curve_key] = per_m
            max_diff = max(
                (
                    v["abs_diff"]
                    for c in curve_compare.values()
                    for v in c.values()
                    if v["abs_diff"] == v["abs_diff"]
                ),
                default=0.0,
            )
            evidence["m_curve_parity"][f"{decoder_label}/{mode}"] = {
                "per_m": curve_compare,
                "max_abs_diff": max_diff,
                "all_equal_1e-9": max_diff <= 1e-9,
            }
            print(
                f"[m-curve parity] {decoder_label}/{mode}: max_diff={max_diff:.3e}",
                flush=True,
            )

    # 4. Overall checks
    evidence["checks"] = {
        "decoder_reconstruction_all_equal": evidence["decoder_reconstruction_parity"][
            "all_equal"
        ],
        "scorer_all_equal_1e-9": all(
            v["all_equal_1e-9"] for v in evidence["scorer_parity"].values()
        ),
        "m_curve_all_equal_1e-9": all(
            v["all_equal_1e-9"] for v in evidence["m_curve_parity"].values()
        ),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(evidence, indent=2) + "\n", encoding="utf-8")
    print(
        f"checks={evidence['checks']} elapsed={time.time() - t0:.1f}s wrote {args.out}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
