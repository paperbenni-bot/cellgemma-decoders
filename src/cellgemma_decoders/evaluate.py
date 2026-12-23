"""Decoder-only oracle reconstruction evaluation (official vs custom).

Evaluates a decoder on held-out ground-truth residual response sequences:
- For each held-out condition and conditioning task slot, construct the oracle
  sequence from condition-mean ground truth (bundle ``true_treated_mean`` /
  ``true_ctrl_mean`` / train-only ``prior_delta``, Table M.4 DEG mask from
  tie-corrected Wilcoxon |z| >= 4.2).
- Run the decoder MLP over sequence genes (Eq. M.8 features + x_base) and
  reconstruct ``pred_expr = x_base + δ̂`` (δ̂=0 off-sequence).
- Compute per-condition full-vocabulary and sequence-gene metrics:
  Pearson r, R² (COD and r²), MAE, RMSE, mean bias, residual correlation,
  sign accuracy, overprediction ratio, Spearman rank correlation.
- Aggregate mean ± SEM, bootstrap 95% CIs, and paired official-custom
  differences with bootstrap CIs.
"""

from __future__ import annotations

import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from cellgemma_decoders.protocol import (
    ExpressionDecoder,
    build_sequence_features,
    load_decoder,
    load_official_decoder,
    predict_deltas,
)

# ---------------------------------------------------------------------------
# Metric primitives
# ---------------------------------------------------------------------------


def _pearson(a: np.ndarray, b: np.ndarray) -> float:
    x = np.asarray(a, dtype=np.float64).ravel()
    y = np.asarray(b, dtype=np.float64).ravel()
    if x.size < 2:
        return float("nan")
    xm = x - x.mean()
    ym = y - y.mean()
    den = float(np.sqrt(np.dot(xm, xm) * np.dot(ym, ym)))
    if not np.isfinite(den) or den < 1e-12:
        return float("nan")
    return float(np.dot(xm, ym) / den)


def _cod(true: np.ndarray, pred: np.ndarray) -> float:
    t = np.asarray(true, dtype=np.float64).ravel()
    p = np.asarray(pred, dtype=np.float64).ravel()
    sst = float(np.sum((t - t.mean()) ** 2))
    if sst < 1e-12:
        return float("nan")
    return float(1.0 - float(np.sum((t - p) ** 2)) / sst)


def _safe_spearman(a: np.ndarray, b: np.ndarray) -> float:
    x = np.asarray(a, dtype=np.float64).ravel()
    y = np.asarray(b, dtype=np.float64).ravel()
    if x.size < 3 or np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return float("nan")
    val = spearmanr(x, y).statistic
    return float(val) if np.isfinite(val) else float("nan")


def compute_condition_metrics(
    *,
    true_expr: np.ndarray,
    pred_expr: np.ndarray,
    ctrl_expr: np.ndarray,
    x_base: np.ndarray,
    delta_target: np.ndarray,
    delta_pred: np.ndarray,
    gene_indices: np.ndarray,
    include_full_rank_corr: bool = True,
) -> dict[str, float]:
    """Compute per-condition full-vocab and sequence-gene oracle metrics."""
    t = np.asarray(true_expr, dtype=np.float64)
    p = np.asarray(pred_expr, dtype=np.float64)
    c = np.asarray(ctrl_expr, dtype=np.float64)
    xb = np.asarray(x_base, dtype=np.float64)
    true_delta = t - c
    pred_delta = p - c
    idx = np.asarray(gene_indices, dtype=np.int64)

    out: dict[str, float] = {}
    # ---- Full vocabulary expression ----
    out["r_full"] = _pearson(t, p)
    out["r2_full"] = _cod(t, p)
    out["r2_pearson_full"] = out["r_full"] ** 2 if np.isfinite(out["r_full"]) else float("nan")
    err = p - t
    out["rmse_full"] = float(np.sqrt(np.mean(err**2)))
    out["mae_full"] = float(np.mean(np.abs(err)))
    out["bias_full"] = float(np.mean(err))
    # ---- Full vocabulary delta / LFC ----
    out["r_delta_full"] = _pearson(true_delta, pred_delta)
    out["r2_delta_full"] = _cod(true_delta, pred_delta)
    out["rmse_delta_full"] = float(np.sqrt(np.mean((pred_delta - true_delta) ** 2)))
    out["mae_delta_full"] = float(np.mean(np.abs(pred_delta - true_delta)))
    out["overpred_ratio_full"] = float(
        np.mean(np.abs(pred_delta)) / max(np.mean(np.abs(true_delta)), 1e-12)
    )
    out["rank_corr_delta_full"] = (
        _safe_spearman(true_delta, pred_delta) if include_full_rank_corr else float("nan")
    )
    out["r_base_full"] = _pearson(t, xb)
    out["r2_base_full"] = _cod(t, xb)

    # ---- Sequence genes ----
    if len(idx) > 0:
        ts, ps, cs_, xbs = t[idx], p[idx], c[idx], xb[idx]
        dt = np.asarray(delta_target, dtype=np.float64)
        dp = np.asarray(delta_pred, dtype=np.float64)
        out["n_seq_genes"] = float(len(idx))
        out["r_seq"] = _pearson(ts, ps)
        out["r2_seq"] = _cod(ts, ps)
        out["r2_pearson_seq"] = out["r_seq"] ** 2 if np.isfinite(out["r_seq"]) else float("nan")
        errs = ps - ts
        out["rmse_seq"] = float(np.sqrt(np.mean(errs**2)))
        out["mae_seq"] = float(np.mean(np.abs(errs)))
        out["bias_seq"] = float(np.mean(errs))
        # residual target δ = y_true - x_base vs predicted residual δ̂
        out["r_res"] = _pearson(dt, dp)
        out["r2_res"] = _cod(dt, dp)
        out["rmse_res"] = float(np.sqrt(np.mean((dp - dt) ** 2)))
        out["mae_res"] = float(np.mean(np.abs(dp - dt)))
        out["bias_res"] = float(np.mean(dp - dt))
        nz = dt != 0.0
        out["sign_acc"] = float(np.mean(np.sign(dp[nz]) == np.sign(dt[nz]))) if np.any(nz) else float("nan")
        out["wrong_sign_frac"] = 1.0 - out["sign_acc"] if np.isfinite(out["sign_acc"]) else float("nan")
        out["overpred_ratio"] = float(np.mean(np.abs(dp)) / max(np.mean(np.abs(dt)), 1e-12))
        out["frac_overpred"] = float(np.mean(np.abs(dp) > np.abs(dt)))
        out["rank_corr_res"] = _safe_spearman(dt, dp)
        out["r_base_seq"] = _pearson(ts, xbs)
        out["r2_base_seq"] = _cod(ts, xbs)
        # expression delta on sequence genes
        true_delta_seq = ts - cs_
        pred_delta_seq = ps - cs_
        out["r_delta_seq"] = _pearson(true_delta_seq, pred_delta_seq)
        out["r2_delta_seq"] = _cod(true_delta_seq, pred_delta_seq)
    else:
        for key in (
            "r_seq",
            "r2_seq",
            "r2_pearson_seq",
            "rmse_seq",
            "mae_seq",
            "bias_seq",
            "r_res",
            "r2_res",
            "rmse_res",
            "mae_res",
            "bias_res",
            "sign_acc",
            "wrong_sign_frac",
            "overpred_ratio",
            "frac_overpred",
            "rank_corr_res",
            "r_base_seq",
            "r2_base_seq",
            "r_delta_seq",
            "r2_delta_seq",
        ):
            out[key] = float("nan")
        out["n_seq_genes"] = 0.0
    out["duplicate_frac"] = 0.0
    out["n_duplicate_genes"] = 0.0
    return out


# ---------------------------------------------------------------------------
# Oracle sequence construction
# ---------------------------------------------------------------------------


def load_priors(work_dir: Path) -> dict[str, Any]:
    work = Path(work_dir)
    genes = json.loads((work / "genes.json").read_text())
    tr = pd.read_parquet(work / "train_conditions.parquet")
    de = np.load(work / "de_train.npz", allow_pickle=True)
    pri = np.load(work / "priors.npz")
    pnames = json.loads((work / "prior_names.json").read_text())
    ev_df = pd.read_parquet(work / "eval_conditions.parquet")
    de_eval = np.load(work / "de_eval.npz", allow_pickle=True)
    eval_mask = {}
    for i, p in enumerate(de_eval["pert_id"]):
        eval_mask[str(p)] = de_eval["abs_z"][i] >= 4.2
    return {
        "genes": genes,
        "train_df": tr,
        "deg_train": de["abs_z"] >= 4.2,
        "priors": pri,
        "prior_names": pnames,
        "eval_df": ev_df,
        "eval_deg_mask": eval_mask,
        "single_idx": {str(g): i for i, g in enumerate(pnames["single_genes"])},
    }


def prior_for_slot(
    canon: str,
    slot: int,
    *,
    bundle_prior_delta: np.ndarray,
    priors: dict[str, Any],
) -> np.ndarray | None:
    """Return the train-only baseline prior vector for a held-out condition/slot, or None if undefined."""
    n_genes = len(priors["genes"])
    if slot == 0:
        return np.zeros(n_genes, dtype=np.float32)
    if slot == 1:
        # Perturbation-specific prior requires the perturbation to be observed in
        # training; no Norman held-out condition satisfies this (single context).
        return None
    if slot == 2:
        return priors["priors"]["delta_cell"].astype(np.float32)
    if slot == 7:
        return priors["priors"]["delta_global"].astype(np.float32)
    if slot == 6:
        if "+" not in canon:
            return None
        parts = canon.split("+")
        if len(parts) != 2:
            return None
        if all(p in priors["single_idx"] for p in parts):
            pri = priors["priors"]["delta_pert_singles"]
            i1, i2 = priors["single_idx"][parts[0]], priors["single_idx"][parts[1]]
            return (pri.astype(np.float64)[i1] + pri.astype(np.float64)[i2]).astype(np.float32)
        return None
    raise ValueError(f"Unsupported slot {slot}")


def build_eval_oracle_sequences(
    prepared_dir: Path,
    work_dir: Path,
    *,
    splits: tuple[str, ...] = ("both_genes_seen", "one_gene_seen", "both_genes_unseen"),
    slot_routing: str = "appropriate",
    force_slot: int | None = None,
    zero_policy: str = "drop",
) -> dict[tuple[str, int], list[dict[str, Any]]]:
    """Construct oracle sequences keyed by (split, slot) -> list of condition records."""
    import sys

    repro = "/home/bioarmbox/stuff/cellgemma-reproduction"
    sys.dont_write_bytecode = True
    if repro not in sys.path:
        sys.path.insert(0, repro)
    from cellgemma_benchmark.bundle import load_eval_bundle

    info = load_priors(work_dir)
    genes = info["genes"]
    results: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
    for split in splits:
        bundle = load_eval_bundle(Path(prepared_dir) / "norman" / split)
        slots: list[int]
        if force_slot is not None:
            slots = [int(force_slot)]
        elif slot_routing == "appropriate":
            slots = [int(bundle.metadata["task_slot"])]
        else:
            slots = [0, 2, 6, 7]
        for slot in slots:
            for i, cid in enumerate(bundle.conditions["condition_id"].astype(str)):
                canon = cid.split("|")[-1]
                prior = prior_for_slot(
                    canon,
                    slot,
                    bundle_prior_delta=bundle.prior_delta[i],
                    priors=info,
                )
                if prior is None:
                    continue
                # Use bundle.prior_delta when it is the split-appropriate prior to
                # guarantee exact prepared-bundle parity.
                if force_slot is None and slot_routing == "appropriate":
                    prior = bundle.prior_delta[i].astype(np.float32)
                elif split == "both_genes_seen" and slot == 6:
                    prior = bundle.prior_delta[i].astype(np.float32)
                mu_t = bundle.true_treated_mean[i].astype(np.float64)
                mu_c = bundle.true_ctrl_mean[i].astype(np.float64)
                x_base = np.maximum(0.0, mu_c + prior.astype(np.float64)).astype(np.float32)
                delta = (mu_t - x_base.astype(np.float64)).astype(np.float32)
                mask = info["eval_deg_mask"][canon]
                sf = build_sequence_features(
                    delta,
                    x_base,
                    genes,
                    task_slot=slot,
                    responsive_mask=mask,
                    zero_policy=zero_policy,
                )
                assert len(set(sf.gene_indices.tolist())) == len(sf.gene_indices), "duplicate oracle genes"
                results[(split, slot)].append(
                    {
                        "condition_id": cid,
                        "pert_id": canon,
                        "split": split,
                        "slot": slot,
                        "true_expr": mu_t.astype(np.float64),
                        "ctrl_expr": mu_c.astype(np.float64),
                        "x_base": x_base,
                        "delta_target": delta,
                        "seq": sf,
                    }
                )
    return dict(results)


def evaluate_decoder_on_sequences(
    decoder: ExpressionDecoder,
    decoder_name: str,
    records: list[dict[str, Any]],
    *,
    device: str = "cpu",
) -> pd.DataFrame:
    """Run decoder on oracle sequences and return per-condition metric rows."""
    rows: list[dict[str, Any]] = []
    for rec in records:
        sf = rec["seq"]
        if len(sf.gene_indices) > 0:
            d_hat = predict_deltas(decoder, sf.feature_matrix, sf.x_base, device=device)
        else:
            d_hat = np.zeros(0, dtype=np.float32)
        pred_res = np.zeros_like(rec["x_base"], dtype=np.float32)
        if len(sf.gene_indices) > 0:
            pred_res[sf.gene_indices] = d_hat
        pred_expr = rec["x_base"].astype(np.float32) + pred_res
        metrics = compute_condition_metrics(
            true_expr=rec["true_expr"],
            pred_expr=pred_expr,
            ctrl_expr=rec["ctrl_expr"],
            x_base=rec["x_base"],
            delta_target=sf.delta_target,
            delta_pred=d_hat,
            gene_indices=sf.gene_indices,
        )
        row = {
            "decoder": decoder_name,
            "split": rec["split"],
            "slot": int(rec["slot"]),
            "condition_id": rec["condition_id"],
            "pert_id": rec["pert_id"],
            **metrics,
        }
        rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Aggregation + bootstrap CIs
# ---------------------------------------------------------------------------


def bootstrap_ci(
    values: np.ndarray,
    *,
    n_boot: int = 5000,
    seed: int = 20261223,
    alpha: float = 0.05,
) -> tuple[float, float]:
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return float("nan"), float("nan")
    if arr.size == 1:
        return float(arr[0]), float(arr[0])
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
    means = arr[idx].mean(axis=1)
    lo = float(np.quantile(means, alpha / 2))
    hi = float(np.quantile(means, 1 - alpha / 2))
    return lo, hi


METRIC_KEYS = [
    "r_full",
    "r2_full",
    "r2_pearson_full",
    "rmse_full",
    "mae_full",
    "bias_full",
    "r_delta_full",
    "r2_delta_full",
    "overpred_ratio_full",
    "rank_corr_delta_full",
    "r_base_full",
    "r2_base_full",
    "r_seq",
    "r2_seq",
    "r2_pearson_seq",
    "rmse_seq",
    "mae_seq",
    "bias_seq",
    "r_res",
    "r2_res",
    "rmse_res",
    "mae_res",
    "bias_res",
    "sign_acc",
    "wrong_sign_frac",
    "overpred_ratio",
    "frac_overpred",
    "rank_corr_res",
    "r_base_seq",
    "r2_base_seq",
    "r_delta_seq",
    "r2_delta_seq",
    "n_seq_genes",
    "duplicate_frac",
    "r_top100",
    "r2_top100",
    "r2_pearson_top100",
    "r_base_top100",
]


def summarize_metrics(df: pd.DataFrame, group_cols=("decoder", "split", "slot")) -> dict[str, Any]:
    out: dict[str, Any] = {}
    grouped = df.groupby(list(group_cols), sort=True)
    for keys, sub in grouped:
        if not isinstance(keys, tuple):
            keys = (keys,)
        key_str = "|".join(str(k) for k in keys)
        summary: dict[str, Any] = {"n": int(len(sub))}
        for metric in METRIC_KEYS:
            if metric not in sub:
                continue
            vals = sub[metric].to_numpy(dtype=np.float64)
            vals_f = vals[np.isfinite(vals)]
            if vals_f.size == 0:
                continue
            mean = float(vals_f.mean())
            sem = float(vals_f.std(ddof=1) / np.sqrt(len(vals_f))) if vals_f.size > 1 else 0.0
            lo, hi = bootstrap_ci(vals_f)
            summary[metric] = {
                "mean": mean,
                "sem": sem,
                "ci95_low": lo,
                "ci95_high": hi,
                "n_finite": int(vals_f.size),
            }
        out[key_str] = summary
    return out


def paired_comparison(
    df: pd.DataFrame,
    *,
    decoder_a: str,
    decoder_b: str,
    group_cols=("split", "slot"),
    metrics: list[str] | None = None,
    n_boot: int = 5000,
    seed: int = 20261223,
) -> dict[str, Any]:
    """Paired a - b per-condition differences with bootstrap 95% CI."""
    metrics = metrics or METRIC_KEYS
    df_a = df[df["decoder"] == decoder_a].set_index(
        ["split", "slot", "condition_id"]
    ).sort_index()
    df_b = df[df["decoder"] == decoder_b].set_index(
        ["split", "slot", "condition_id"]
    ).sort_index()
    common = df_a.index.intersection(df_b.index)
    out: dict[str, Any] = {}
    groups: dict[tuple[Any, ...], list[Any]] = defaultdict(list)
    for idx in common:
        groups[tuple(idx[i] for i in range(len(group_cols)))].append(idx)
    for gkey, idxs in sorted(groups.items(), key=lambda kv: tuple(str(x) for x in kv[0])):
        a = df_a.loc[idxs]
        b = df_b.loc[idxs]
        res: dict[str, Any] = {"n": len(idxs)}
        for metric in metrics:
            if metric not in a or metric not in b:
                continue
            va = a[metric].to_numpy(dtype=np.float64)
            vb = b[metric].to_numpy(dtype=np.float64)
            diff = va - vb
            ok = np.isfinite(diff)
            d = diff[ok]
            if d.size == 0:
                continue
            lo, hi = bootstrap_ci(d, n_boot=n_boot, seed=seed + 17)
            res[metric] = {
                "mean_diff": float(d.mean()),
                "sem_diff": float(d.std(ddof=1) / np.sqrt(d.size)) if d.size > 1 else 0.0,
                "ci95_low": lo,
                "ci95_high": hi,
                "n_finite": int(d.size),
                "n_a_gt_b": int(np.sum(d > 0)),
                "n_b_gt_a": int(np.sum(d < 0)),
            }
        key_str = "|".join(str(x) for x in gkey)
        out[key_str] = res
    return out


def evaluate_suite(
    *,
    prepared_dir: Path,
    work_dir: Path,
    decoders: dict[str, Path | str],
    official_model_dir: str | Path = "/home/bioarmbox/models/cellgemma/weights",
    official_name: str = "official",
    out_dir: Path | None = None,
    device: str = "cpu",
    n_boot: int = 5000,
    force_slot: int | None = None,
    zero_policy: str = "drop",
) -> dict[str, Any]:
    """Evaluate multiple decoder directories on all 3 Norman splits + slot diagnostics."""
    t0 = time.time()
    loaded: dict[str, ExpressionDecoder] = {}
    for name, path in decoders.items():
        if name == official_name and str(path) == "official":
            dec, genes, _md = load_official_decoder(official_model_dir, "norman")
        else:
            dec, genes, _md = load_decoder(Path(path))
        loaded[name] = dec.to(device)
        loaded[name].eval()

    seq_groups = build_eval_oracle_sequences(
        prepared_dir,
        work_dir,
        slot_routing="appropriate",
        force_slot=force_slot,
        zero_policy=zero_policy,
    )
    # Slot diagnostics (in addition to appropriate routing) when not forcing a slot.
    if force_slot is None:
        diag_groups = build_eval_oracle_sequences(
            prepared_dir,
            work_dir,
            slot_routing="diagnostic",
            zero_policy=zero_policy,
        )
        combined = dict(seq_groups)
        for key, recs in diag_groups.items():
            if key not in combined:
                combined[key] = recs
    else:
        combined = seq_groups

    frames = []
    for (_split, _slot), records in sorted(combined.items()):
        for name, dec in loaded.items():
            df = evaluate_decoder_on_sequences(dec, name, records, device=device)
            frames.append(df)
    all_df = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    summaries = summarize_metrics(all_df)
    paired = {}
    if official_name in loaded:
        for other in loaded:
            if other == official_name:
                continue
            paired[other] = paired_comparison(
                all_df, decoder_a=official_name, decoder_b=other, n_boot=n_boot
            )
    result = {
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "decoders": {k: str(v) for k, v in decoders.items()},
        "official_model_dir": str(official_model_dir),
        "prepared_dir": str(prepared_dir),
        "work_dir": str(work_dir),
        "zero_policy": zero_policy,
        "force_slot": force_slot,
        "summaries": summaries,
        "paired_differences_official_minus_custom": paired,
        "wall_seconds": time.time() - t0,
    }
    if out_dir is not None:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        all_df.to_parquet(out / "per_condition_metrics.parquet", index=False)
        all_df.to_csv(out / "per_condition_metrics.csv", index=False)
        (out / "evaluation_summary.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared-dir", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument(
        "--decoder",
        action="append",
        default=[],
        help="name=path pairs; use name=official for the released norman decoder",
    )
    parser.add_argument("--model-dir", type=str, default="/home/bioarmbox/models/cellgemma/weights")
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--force-slot", type=int, default=None)
    parser.add_argument("--zero-policy", type=str, default="drop")
    parser.add_argument("--n-boot", type=int, default=5000)
    args = parser.parse_args(argv)
    decoders: dict[str, str] = {"official": "official"}
    for item in args.decoder:
        name, _, path = item.partition("=")
        decoders[name] = path
    result = evaluate_suite(
        prepared_dir=args.prepared_dir,
        work_dir=args.work_dir,
        decoders=decoders,
        official_model_dir=args.model_dir,
        out_dir=args.out_dir,
        device=args.device,
        force_slot=args.force_slot,
        zero_policy=args.zero_policy,
        n_boot=args.n_boot,
    )
    print(json.dumps({"n_conditions": len(result["summaries"]), "wall_seconds": result["wall_seconds"]}, indent=2))
    return 0


if __name__ == "__main__":
    import sys

    sys.exit(main())
