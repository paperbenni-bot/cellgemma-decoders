"""Decode frozen CellGemma generations with official/custom decoders and score them."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import numpy as np

from cellgemma_stack.bundle import (
    EvalBundle,
    load_bundle,
    resolve_condition_prior,
    sha256_file,
)
from cellgemma_stack.cache import atomic_write_json
from cellgemma_stack.decoder import (
    DecoderBundle,
    ReconstructMode,
    load_decoder_dir,
    load_official_decoder,
    reconstruct_expression,
)
from cellgemma_stack.metrics import (
    bootstrap_mean_ci,
    bundle_baseline_rows,
    evaluate_condition_predictions,
    paired_bootstrap_ci,
    pearson_delta,
    summarize_baselines,
    summarize_setting,
)
from cellgemma_stack.prompting import PRIOR_SPECS

DEFAULT_MODEL_DIR = "/home/bioarmbox/models/cellgemma/weights"
DEFAULT_CUSTOM_DECODER_DIR = (
    "/home/bioarmbox/stuff/cellgemma-decoders-work/decoder/norman_custom"
)


@dataclass
class DecoderEval:
    decoder_label: str
    mode: str
    summary: dict[str, Any]
    condition_rows: list[dict[str, Any]]
    predictions: np.ndarray | None
    condition_ids: list[str]
    m_samples: int


def load_generation_records(path: Path) -> dict[tuple[str, int], dict[str, Any]]:
    """Load generation JSONL read-only, tolerating only a partial final line."""
    raw = path.read_bytes()
    lines = raw.split(b"\n")
    records: dict[tuple[str, int], dict[str, Any]] = {}
    for idx, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            rec = json.loads(line.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            if idx == len(lines) - 1:
                break
            raise ValueError(
                f"Corrupt JSONL at line {idx + 1} of {path}: {exc}"
            ) from exc
        key = (str(rec["condition_id"]), int(rec["draw_index"]))
        if key in records:
            raise ValueError(f"Duplicate generation record {key} in {path}")
        records[key] = rec
    return records


def _is_finite_number(v: Any) -> bool:
    try:
        return bool(np.isfinite(float(v)))
    except (TypeError, ValueError):
        return False


def evaluate_decoder(
    bundle: EvalBundle,
    records: dict[tuple[str, int], dict[str, Any]],
    decoder_bundle: DecoderBundle,
    *,
    mode: str,
    decoder_label: str,
    m_use: int | None = None,
    allow_incomplete: bool = False,
    n_boot: int = 10000,
    bootstrap_seed: int = 20261223,
) -> DecoderEval:
    m_cap = bundle.m_samples if m_use is None else min(int(m_use), bundle.m_samples)
    mode_lit = cast(ReconstructMode, mode)
    if [g.upper() for g in bundle.genes] != decoder_bundle.genes:
        raise ValueError("Decoder gene vocabulary/order mismatch with bundle")
    gene_to_idx = {g: i for i, g in enumerate(bundle.genes)}

    cond_ids_all = bundle.conditions["condition_id"].astype(str).tolist()
    present_conditions = [
        i
        for i, cid in enumerate(cond_ids_all)
        if any((cid, m) in records for m in range(m_cap))
    ]
    if not present_conditions:
        raise ValueError("No generation records match bundle conditions")
    missing_conditions = [
        cond_ids_all[i]
        for i in range(bundle.n_conditions)
        if i not in present_conditions
    ]
    if missing_conditions and not allow_incomplete:
        raise KeyError(f"Missing all draws for conditions: {missing_conditions}")
    is_partial = len(present_conditions) != bundle.n_conditions

    cond_rows: list[dict[str, Any]] = []
    pred_stack: list[np.ndarray] = []
    draws_counts: list[int] = []
    rectangular = True
    for i in present_conditions:
        cid = cond_ids_all[i]
        eff_mode, bases, pdelta = resolve_condition_prior(bundle, i, m_cap)
        slot = PRIOR_SPECS[eff_mode].task_slot
        draws = [m for m in range(m_cap) if (cid, m) in records]
        if draws != list(range(m_cap)):
            rectangular = False
            is_partial = True
            if not allow_incomplete:
                raise KeyError(
                    f"Condition {cid} has draws {draws}, expected 0..{m_cap - 1}"
                )
        preds = np.empty((len(draws), bundle.n_genes), dtype=np.float32)
        ctrls = bundle.sampled_ctrls[i, draws].astype(np.float32)
        base_arr = bases[draws].astype(np.float32)
        eos_hits: list[float] = []
        wrong_signs: list[float] = []
        dup_fracs: list[float] = []
        tok_lens: list[int] = []
        n_ups: list[int] = []
        n_dns: list[int] = []
        n_raw_tokens: list[int] = []
        finish_counts: Counter[str] = Counter()
        stop_type_counts: Counter[str] = Counter()
        for local_m, m in enumerate(draws):
            rec = records[(cid, m)]
            text = str(rec.get("text", rec.get("raw_text", "")))
            rec_res = reconstruct_expression(
                text,
                gene_to_idx,
                ctrls[local_m],
                base_arr[local_m],
                decoder_bundle.decoder,
                slot,
                mode=mode_lit,
                sciplex_shift=False,
            )
            preds[local_m] = rec_res.pred_expr
            eos_hits.append(1.0 if rec.get("stopped_by_eos", False) else 0.0)
            wrong_signs.append(rec_res.wrong_sign_frac)
            dup_fracs.append(rec_res.duplicate_frac)
            tok_lens.append(int(rec.get("n_tokens", 0)))
            n_ups.append(rec_res.n_up)
            n_dns.append(rec_res.n_dn)
            n_raw_tokens.append(rec_res.n_raw_up + rec_res.n_raw_dn)
            finish_counts[str(rec.get("finish_reason", "unknown"))] += 1
            stop_type_counts[str(rec.get("stop_type", "none"))] += 1

        ev = evaluate_condition_predictions(
            preds,
            ctrls,
            base_arr,
            bundle.true_treated_mean[i],
            bundle.true_ctrl_mean[i],
            prior_delta_raw=pdelta,
            top20_deg_idx=bundle.top20_deg_idx[i],
            top100_deg_idx=bundle.top100_deg_idx[i]
            if bundle.top100_deg_idx is not None
            else None,
        )
        # Preserve eval-computed MS variants before copying bundle-level stats.
        # ``ms_paired`` stays the reproduction score_predictions definition
        # (max(0, mu_c + prior_delta) - mu_c); the bundle row's all-control-PB
        # value is reported separately as ``ms_paired_bundle``.
        ev["ms_paired_mu_clamp"] = float(ev.get("ms_paired", float("nan")))
        ev["ms_raw_eval"] = float(ev.get("ms_raw", float("nan")))
        true_delta = bundle.true_treated_mean[i].astype(
            np.float64
        ) - bundle.true_ctrl_mean[i].astype(np.float64)
        ev["prior_delta"] = pearson_delta(pdelta.astype(np.float64), true_delta)
        ev["condition_id"] = cid
        ev["condition_index"] = int(i)
        ev["effective_prior_mode"] = eff_mode
        ev["task_slot"] = int(slot)
        ev["n_draws"] = len(draws)
        ev["eos_rate"] = float(np.mean(eos_hits)) if eos_hits else 0.0
        ev["wrong_sign_frac"] = float(np.mean(wrong_signs)) if wrong_signs else 0.0
        ev["duplicate_frac"] = float(np.mean(dup_fracs)) if dup_fracs else 0.0
        ev["mean_tokens"] = float(np.mean(tok_lens)) if tok_lens else 0.0
        ev["max_tokens"] = float(np.max(tok_lens)) if tok_lens else 0.0
        ev["n_tokens"] = float(np.sum(tok_lens)) if tok_lens else 0.0
        ev["mean_n_up"] = float(np.mean(n_ups)) if n_ups else 0.0
        ev["mean_n_dn"] = float(np.mean(n_dns)) if n_dns else 0.0
        ev["mean_n_raw_signed_tokens"] = (
            float(np.mean(n_raw_tokens)) if n_raw_tokens else 0.0
        )
        ev["finish_reason_counts"] = dict(finish_counts)
        ev["stop_type_counts"] = dict(stop_type_counts)
        b_row = bundle.conditions.iloc[i]
        for col in ("ub_hvf", "ub_hvf_ic", "ub_sh"):
            if col in b_row and _is_finite_number(b_row[col]):
                ev[col] = float(b_row[col])
        if "ms_raw" in b_row and _is_finite_number(b_row["ms_raw"]):
            ev["ms_raw_bundle"] = float(b_row["ms_raw"])
        if "ms_paired" in b_row and _is_finite_number(b_row["ms_paired"]):
            ev["ms_paired_bundle"] = float(b_row["ms_paired"])
        cond_rows.append(ev)
        draws_counts.append(len(draws))
        if rectangular:
            pred_stack.append(preds)

    summary = summarize_setting(cond_rows)
    summary.update(
        {
            "decoder_label": decoder_label,
            "mode": mode,
            "decoder_dir": decoder_bundle.decoder_dir,
            "dataset": bundle.dataset,
            "split": bundle.split,
            "n_conditions": len(cond_rows),
            "n_bundle_conditions": bundle.n_conditions,
            "m_samples_requested": m_cap,
            "m_samples_min_condition": min(draws_counts) if draws_counts else 0,
            "m_samples_max_condition": max(draws_counts) if draws_counts else 0,
            "is_partial": bool(is_partial),
            "overall_max_tokens": max(
                (int(r["max_tokens"]) for r in cond_rows), default=0
            ),
            "total_tokens": int(sum(int(r["n_tokens"]) for r in cond_rows)),
            "finish_reason_counts_total": dict(
                sum((Counter(r["finish_reason_counts"]) for r in cond_rows), Counter())
            ),
            "stop_type_counts_total": dict(
                sum((Counter(r["stop_type_counts"]) for r in cond_rows), Counter())
            ),
        }
    )
    ci_keys = [
        "cg_pop",
        "cg_paired",
        "prior_pop",
        "prior_paired",
        "prior_delta",
        "ms_raw",
        "ms_paired",
        "ms_paired_mu_clamp",
        "ms_raw_bundle",
        "ms_paired_bundle",
        "r2_20_cod_direct",
        "r2_20_pearson",
        "r2_100_cod_direct",
        "r2_100_pearson",
        "dir_match_100",
        "wrong_sign_frac",
        "duplicate_frac",
        "eos_rate",
        "mean_tokens",
        "max_tokens",
    ]
    ci: dict[str, Any] = {}
    for key in ci_keys:
        vals = [
            float(r[key]) for r in cond_rows if key in r and _is_finite_number(r[key])
        ]
        if vals:
            ci[key] = bootstrap_mean_ci(vals, n_boot=n_boot, seed=bootstrap_seed)
    m_curves: dict[str, Any] = {}
    for m_key, out_key in (("m_curve", "m_curve"), ("m_curve_pop", "m_curve_pop")):
        ms = sorted({int(m) for r in cond_rows for m in (r.get(m_key) or {})})
        if ms:
            m_curves[out_key] = {}
            for m in ms:
                vals = [
                    float(r[m_key][m])
                    for r in cond_rows
                    if m in (r.get(m_key) or {}) and _is_finite_number(r[m_key][m])
                ]
                if vals:
                    m_curves[out_key][str(m)] = bootstrap_mean_ci(
                        vals, n_boot=n_boot, seed=bootstrap_seed
                    )
    summary["bootstrap_ci"] = ci
    summary["m_curve_ci"] = m_curves

    predictions: np.ndarray | None = None
    if rectangular and pred_stack:
        predictions = np.stack(pred_stack, axis=0)
    return DecoderEval(
        decoder_label=decoder_label,
        mode=mode,
        summary=summary,
        condition_rows=cond_rows,
        predictions=predictions,
        condition_ids=[cond_ids_all[i] for i in present_conditions],
        m_samples=m_cap,
    )


def compare_decoder_evals(
    official: DecoderEval,
    custom: DecoderEval,
    *,
    n_boot: int = 10000,
    bootstrap_seed: int = 20261223,
) -> dict[str, Any]:
    if official.mode != custom.mode:
        raise ValueError("compare_decoder_evals requires matching modes")
    off_map = {r["condition_id"]: r for r in official.condition_rows}
    cus_map = {r["condition_id"]: r for r in custom.condition_rows}
    common = [cid for cid in off_map if cid in cus_map]
    out: dict[str, Any] = {
        "mode": official.mode,
        "n_paired_conditions": len(common),
        "metrics": {},
    }
    for key in (
        "cg_pop",
        "cg_paired",
        "r2_20_cod_direct",
        "r2_20_pearson",
        "r2_100_cod_direct",
        "r2_100_pearson",
        "dir_match_100",
        "wrong_sign_frac",
        "prior_pop",
        "prior_paired",
    ):
        a = [
            float(off_map[c][key])
            for c in common
            if key in off_map[c] and key in cus_map[c]
        ]
        b = [
            float(cus_map[c][key])
            for c in common
            if key in off_map[c] and key in cus_map[c]
        ]
        if len(a) < len(common):
            continue
        paired = paired_bootstrap_ci(a, b, n_boot=n_boot, seed=bootstrap_seed)
        paired["official_mean"] = float(np.mean(a)) if a else float("nan")
        paired["custom_mean"] = float(np.mean(b)) if b else float("nan")
        paired["per_condition"] = [
            {
                "condition_id": c,
                "official": float(off_map[c][key]),
                "custom": float(cus_map[c][key]),
                "diff_official_minus_custom": float(off_map[c][key])
                - float(cus_map[c][key]),
            }
            for c in common
        ]
        out["metrics"][key] = paired
    return out


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bundle-dir", type=Path, required=True)
    p.add_argument("--generations", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--model-dir", type=str, default=DEFAULT_MODEL_DIR)
    p.add_argument("--decoder-name", type=str, default="norman")
    p.add_argument(
        "--custom-decoder-dir",
        type=Path,
        default=Path(DEFAULT_CUSTOM_DECODER_DIR),
        help="Custom decoder directory; auto-used if it exists, unless --no-custom.",
    )
    p.add_argument("--no-custom", action="store_true")
    p.add_argument(
        "--decoder-dir",
        type=Path,
        default=None,
        help="Explicit custom decoder directory.",
    )
    p.add_argument(
        "--modes",
        nargs="+",
        default=["official", "dedup"],
        choices=["official", "dedup", "signclamp", "halfrank"],
    )
    p.add_argument("--m-samples", type=int, default=None)
    p.add_argument(
        "--conditions",
        nargs="*",
        default=None,
        help="Condition indices or IDs for partial scoring.",
    )
    p.add_argument("--allow-incomplete", action="store_true")
    p.add_argument("--n-boot", type=int, default=10000)
    p.add_argument("--bootstrap-seed", type=int, default=20261223)
    p.add_argument("--save-predictions", action="store_true", default=True)
    p.add_argument(
        "--no-save-predictions", dest="save_predictions", action="store_false"
    )
    return p


def _write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fieldnames})


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    bundle = load_bundle(args.bundle_dir)
    records = load_generation_records(args.generations)
    if args.conditions:
        all_cids = bundle.conditions["condition_id"].astype(str).tolist()
        perts = (
            bundle.conditions.get("pert_id", bundle.conditions["condition_id"])
            .astype(str)
            .tolist()
        )
        keep: set[str] = set()
        for raw in args.conditions:
            token = str(raw).strip()
            if token.isdigit() and 0 <= int(token) < bundle.n_conditions:
                keep.add(all_cids[int(token)])
            else:
                matches = {
                    cid for cid, pert in zip(all_cids, perts) if token in (cid, pert)
                }
                if not matches:
                    raise ValueError(f"Condition {token!r} not found in bundle")
                keep.update(matches)
        records = {k: v for k, v in records.items() if k[0] in keep}
    out_dir = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    bundle_manifest = bundle.manifest()
    gen_manifest = {
        "path": str(args.generations),
        "sha256": sha256_file(args.generations),
        "n_records": len(records),
    }
    m_use = (
        bundle.m_samples
        if args.m_samples is None
        else min(args.m_samples, bundle.m_samples)
    )
    selected_conditions = sorted(
        i
        for i, cid in enumerate(bundle.conditions["condition_id"].astype(str))
        if any((cid, m) in records for m in range(m_use))
    )
    results: dict[str, Any] = {
        "generated_at": __import__("datetime")
        .datetime.now(__import__("datetime").timezone.utc)
        .isoformat(timespec="seconds"),
        "bundle_manifest": bundle_manifest,
        "generations": gen_manifest,
        "config": {
            "m_samples": m_use,
            "allow_incomplete": bool(args.allow_incomplete),
            "modes": list(args.modes),
            "n_boot": args.n_boot,
            "bootstrap_seed": args.bootstrap_seed,
        },
        "baselines": {},
        "official": {},
        "custom": {},
        "comparisons": {},
    }

    # Baselines (Prior m16 Pop/Pair, Prior Delta, MS, UB)
    if len(selected_conditions) == bundle.n_conditions:
        baseline_rows = bundle_baseline_rows(bundle, m_use=m_use)
        baselines = summarize_baselines(
            baseline_rows, n_boot=args.n_boot, seed=args.bootstrap_seed
        )
        baselines["m_curve"] = {}
        for m in (1, 2, 4, 8, 16):
            vals = [
                float(r["prior_m_curve"][str(m)])
                for r in baseline_rows
                if str(m) in r.get("prior_m_curve", {})
            ]
            if vals and len(vals) == len(baseline_rows):
                baselines["m_curve"][str(m)] = bootstrap_mean_ci(
                    vals, n_boot=args.n_boot, seed=args.bootstrap_seed
                )
        results["baselines"] = baselines
        atomic_write_json(out_dir / "baselines.json", baselines)
        _write_csv(
            out_dir / "baselines_per_condition.csv",
            baseline_rows,
            [
                "condition_id",
                "prior_pop",
                "prior_paired",
                "prior_delta",
                "ms_raw",
                "ms_paired_mu",
                "bundle_ms_raw",
                "bundle_ms_paired",
                "bundle_ub_sh",
                "bundle_ub_hvf",
                "bundle_ub_hvf_ic",
                "bundle_n_pb_pert",
                "bundle_n_pb_ctrl",
            ],
        )
    else:
        results["baselines"] = {
            "is_partial": True,
            "n_conditions": len(selected_conditions),
            "note": "Skipping full-setting baseline summary on partial condition subset",
        }

    official_decoder = load_official_decoder(
        args.model_dir, args.decoder_name, expected_genes=bundle.genes
    )
    custom_dir: Path | None = None
    if not args.no_custom:
        if args.decoder_dir is not None:
            custom_dir = args.decoder_dir
        elif args.custom_decoder_dir.exists():
            custom_dir = args.custom_decoder_dir
    custom_decoder: DecoderBundle | None = None
    if custom_dir is not None:
        try:
            custom_decoder = load_decoder_dir(custom_dir, expected_genes=bundle.genes)
            print(f"[scoring] custom decoder loaded: {custom_dir}", flush=True)
        except Exception as exc:  # noqa: BLE001 - best-effort optional custom decoder load
            results["custom_decoder_error"] = {
                "path": str(custom_dir),
                "error": str(exc),
            }
            print(f"[scoring] custom decoder unavailable/unloadable: {exc}", flush=True)

    all_eval_rows: list[dict[str, Any]] = []
    decoder_sets: list[tuple[str, DecoderBundle]] = [("official", official_decoder)]
    if custom_decoder is not None:
        decoder_sets.append(("custom", custom_decoder))

    for decoder_label, dec_bundle in decoder_sets:
        target = results["custom"] if decoder_label == "custom" else results["official"]
        for mode in args.modes:
            print(
                f"[scoring] decoder={decoder_label} mode={mode} conditions={len(selected_conditions)} "
                f"m_cap={m_use}",
                flush=True,
            )
            ev = evaluate_decoder(
                bundle,
                records,
                dec_bundle,
                mode=mode,
                decoder_label=decoder_label,
                m_use=m_use,
                allow_incomplete=args.allow_incomplete,
                n_boot=args.n_boot,
                bootstrap_seed=args.bootstrap_seed,
            )
            target[mode] = ev.summary
            for row in ev.condition_rows:
                all_eval_rows.append(
                    {
                        "decoder": decoder_label,
                        "mode": mode,
                        "condition_id": row["condition_id"],
                        "condition_index": row["condition_index"],
                        "effective_prior_mode": row["effective_prior_mode"],
                        "task_slot": row["task_slot"],
                        "n_draws": row["n_draws"],
                        **{
                            k: row.get(k)
                            for k in (
                                "cg_pop",
                                "cg_paired",
                                "prior_pop",
                                "prior_paired",
                                "prior_delta",
                                "ms_raw",
                                "ms_paired",
                                "ms_paired_mu_clamp",
                                "ms_raw_bundle",
                                "ms_paired_bundle",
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
                                "max_tokens",
                                "n_tokens",
                                "mean_n_up",
                                "mean_n_dn",
                                "mean_n_raw_signed_tokens",
                            )
                        },
                    }
                )
            if args.save_predictions and ev.predictions is not None:
                pred_dir = (
                    out_dir
                    / "predictions"
                    / decoder_label
                    / mode
                    / bundle.dataset
                    / bundle.split
                )
                pred_dir.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(
                    pred_dir / "predictions.npz",
                    condition_ids=np.asarray(ev.condition_ids, dtype=str),
                    pred_exprs=ev.predictions.astype(np.float32),
                )
                atomic_write_json(
                    pred_dir / "pred_meta.json",
                    {
                        "decoder": decoder_label,
                        "decoder_dir": dec_bundle.decoder_dir,
                        "mode": mode,
                        "n_conditions": len(ev.condition_ids),
                        "m_samples": ev.m_samples,
                        "generations": gen_manifest,
                    },
                )
            print(
                f"[scoring] {decoder_label}/{mode}: PopΔ={ev.summary.get('cg_pop', float('nan')):.4f} "
                f"PairΔ={ev.summary.get('cg_paired', float('nan')):.4f} "
                f"WS={ev.summary.get('wrong_sign_frac', float('nan')):.4f} "
                f"EOS={ev.summary.get('eos_rate', float('nan')):.4f} "
                f"tokens_mean={ev.summary.get('mean_tokens', float('nan')):.1f}",
                flush=True,
            )
            if decoder_label == "custom":
                # store custom summary in results["custom"][mode]
                pass

    # Official/custom comparisons for each common mode
    if custom_decoder is not None:
        for mode in args.modes:
            # Re-evaluate from stored per-condition rows to avoid storing eval objects; cheap decode?
            # We saved condition rows in all_eval_rows; compute paired comparisons from them.
            pass
        # Build comparisons using per-condition rows
        for mode in args.modes:
            off_rows = {
                r["condition_id"]: r
                for r in all_eval_rows
                if r["decoder"] == "official" and r["mode"] == mode
            }
            cus_rows = {
                r["condition_id"]: r
                for r in all_eval_rows
                if r["decoder"] == "custom" and r["mode"] == mode
            }
            common = [c for c in off_rows if c in cus_rows]
            comp: dict[str, Any] = {
                "mode": mode,
                "n_paired_conditions": len(common),
                "metrics": {},
            }
            for key in (
                "cg_pop",
                "cg_paired",
                "r2_20_cod_direct",
                "r2_20_pearson",
                "r2_100_cod_direct",
                "r2_100_pearson",
                "dir_match_100",
                "wrong_sign_frac",
                "prior_pop",
                "prior_paired",
            ):
                a = [
                    float(off_rows[c][key])
                    for c in common
                    if _is_finite_number(off_rows[c].get(key))
                ]
                b = [
                    float(cus_rows[c][key])
                    for c in common
                    if _is_finite_number(cus_rows[c].get(key))
                ]
                if len(a) != len(common) or len(b) != len(common):
                    continue
                paired = paired_bootstrap_ci(
                    a, b, n_boot=args.n_boot, seed=args.bootstrap_seed
                )
                paired["official_mean"] = float(np.mean(a))
                paired["custom_mean"] = float(np.mean(b))
                paired["per_condition"] = [
                    {
                        "condition_id": c,
                        "official": float(off_rows[c][key]),
                        "custom": float(cus_rows[c][key]),
                        "diff_official_minus_custom": float(off_rows[c][key])
                        - float(cus_rows[c][key]),
                    }
                    for c in common
                ]
                comp["metrics"][key] = paired
            results["comparisons"][mode] = comp

    # M-curve CSV for all decoders/modes
    m_rows: list[dict[str, Any]] = []
    for decoder_label in ("official", "custom"):
        d = results.get(decoder_label) or {}
        for mode, summ in d.items():
            if not isinstance(summ, dict):
                continue
            for curve_key in ("m_curve", "m_curve_pop"):
                curve_ci = summ.get("m_curve_ci", {}).get(curve_key, {})
                for m_str, stats in curve_ci.items():
                    m_rows.append(
                        {
                            "decoder": decoder_label,
                            "mode": mode,
                            "curve": curve_key,
                            "m": int(m_str),
                            "mean": stats.get("mean"),
                            "sem": stats.get("sem"),
                            "ci_low": stats.get("ci_low"),
                            "ci_high": stats.get("ci_high"),
                            "n": stats.get("n"),
                        }
                    )
    if m_rows:
        _write_csv(
            out_dir / "m_curve.csv",
            m_rows,
            ["decoder", "mode", "curve", "m", "mean", "sem", "ci_low", "ci_high", "n"],
        )

    per_condition_fields = [
        "decoder",
        "mode",
        "condition_id",
        "condition_index",
        "effective_prior_mode",
        "task_slot",
        "n_draws",
        "cg_pop",
        "cg_paired",
        "prior_pop",
        "prior_paired",
        "prior_delta",
        "ms_raw",
        "ms_paired",
        "ms_paired_mu_clamp",
        "ms_raw_bundle",
        "ms_paired_bundle",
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
        "max_tokens",
        "n_tokens",
        "mean_n_up",
        "mean_n_dn",
        "mean_n_raw_signed_tokens",
    ]
    if all_eval_rows:
        _write_csv(out_dir / "per_condition.csv", all_eval_rows, per_condition_fields)
    atomic_write_json(out_dir / "summary.json", results)
    print(f"[scoring] wrote {out_dir / 'summary.json'}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
