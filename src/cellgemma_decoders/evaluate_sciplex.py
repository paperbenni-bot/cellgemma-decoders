"""Decoder-only oracle reconstruction evaluation for SciPlex 3.

Compares the released official ``sciplex`` ExpressionDecoder with custom
decoders on identical held-out ground-truth condition-level sequences, with the
documented official +1 gene-index alignment isolated to the official decoder.

Protocols
---------
- ``clean``: clean gene coordinates (used by custom decoders; bundle genes are
  stored clean/unshifted).
- ``shifted``: released official decoder convention (``shift_sciplex_input_vector``):
  model token slot ``j`` corresponds to clean gene ``j+1`` (clean gene 0 is
  omitted; no wraparound). Built by shifting clean delta/x_base/mask left by one,
  running the decoder on those features, and mapping predicted residuals back to
  clean gene indices ``j+1``. This matches reproduction ``run_cellgemma.py`` /
  ``reconstruct_expression(..., sciplex_shift=True)``.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from cellgemma_decoders.evaluate import (
    METRIC_KEYS,
    bootstrap_ci,
    compute_condition_metrics,
    paired_comparison,
    summarize_metrics,
)
from cellgemma_decoders.protocol import (
    ExpressionDecoder,
    build_sequence_features,
    load_decoder,
    load_official_decoder,
    predict_deltas,
)

SCIPLEX_SPLITS = ("unseen_drug", "unseen_moa", "unseen_pert_cell")
DEG_THRESHOLD = 3.7
ACTIVE_SLOTS = (0, 1, 2, 7)
SCIPLEX_METRIC_KEYS = [
    *METRIC_KEYS,
    "r_top100",
    "r2_top100",
    "r2_pearson_top100",
    "r_base_top100",
]
# Re-export helper names for scripts.
__all__ = [
    "SCIPLEX_SPLITS",
    "ACTIVE_SLOTS",
    "SCIPLEX_METRIC_KEYS",
    "build_sciplex_oracle_sequences",
    "evaluate_decoder_on_records_sciplex",
    "evaluate_sciplex_suite",
    "summarize_metrics",
    "paired_comparison",
    "bootstrap_ci",
]


def _pearson_local(a: np.ndarray, b: np.ndarray) -> float:
    from cellgemma_decoders.evaluate import _pearson

    return _pearson(a, b)


def _cod_local(a: np.ndarray, b: np.ndarray) -> float:
    from cellgemma_decoders.evaluate import _cod

    return _cod(a, b)


def _add_top100_metrics(
    out: dict[str, float],
    true_expr: np.ndarray,
    pred_expr: np.ndarray,
    ctrl_expr: np.ndarray,
    x_base: np.ndarray,
    *,
    top_idx: np.ndarray | None = None,
) -> None:
    if top_idx is None:
        true_delta = np.asarray(true_expr, dtype=np.float64) - np.asarray(ctrl_expr, dtype=np.float64)
        top = np.argsort(-np.abs(true_delta), kind="stable")[: min(100, len(true_delta))]
    else:
        top = top_idx
    out["r_top100"] = _pearson_local(true_expr[top], pred_expr[top])
    out["r2_top100"] = _cod_local(true_expr[top], pred_expr[top])
    out["r2_pearson_top100"] = out["r_top100"] ** 2 if np.isfinite(out["r_top100"]) else float("nan")
    out["r_base_top100"] = _pearson_local(true_expr[top], x_base[top])


def _load_de_eval_masks(work_dir: Path) -> dict[str, np.ndarray]:
    work = Path(work_dir)
    de_path = work / "de_eval.npz"
    if not de_path.exists():
        raise FileNotFoundError(f"Missing {de_path}; run de_sciplex first")
    with np.load(de_path, allow_pickle=True) as de:
        cids = [str(x) for x in de["condition_id"]]
        masks = de["abs_z"] >= DEG_THRESHOLD
    return {cid: masks[i] for i, cid in enumerate(cids)}


def _load_train_priors(work_dir: Path) -> dict[str, Any]:
    work = Path(work_dir)
    pnames = json.loads((work / "prior_names.json").read_text())
    pri = np.load(work / "priors.npz")
    return {
        "cell_keys": [str(k) for k in pnames["cell_keys"]],
        "pert_keys": [str(k) for k in pnames["pert_keys"]],
        "delta_cell": {str(k): pri["delta_cell"][i].astype(np.float32) for i, k in enumerate(pnames["cell_keys"])},
        "delta_pert": {str(k): pri["delta_pert"][i].astype(np.float32) for i, k in enumerate(pnames["pert_keys"])},
        "delta_global": pri["delta_global"].astype(np.float32),
    }


def _prior_for_diag(
    row: pd.Series,
    slot: int,
    priors: dict[str, Any],
    n_genes: int,
) -> np.ndarray | None:
    if slot == 0:
        return np.zeros(n_genes, dtype=np.float32)
    if slot == 1:
        pk = str(row.get("prior_pert_key", ""))
        v = priors["delta_pert"].get(pk)
        return None if v is None else v.astype(np.float32, copy=False)
    if slot == 2:
        cl = str(row.get("cell_line", row.get("context_id", ""))).strip().upper()
        v = priors["delta_cell"].get(cl)
        return None if v is None else v.astype(np.float32, copy=False)
    if slot == 7:
        return priors["delta_global"].astype(np.float32, copy=False)
    if slot == 6:
        return None
    raise ValueError(f"Unsupported SciPlex slot {slot}")


def _build_one_sequence(
    *,
    delta_clean: np.ndarray,
    x_base_clean: np.ndarray,
    mask_clean: np.ndarray,
    genes: list[str],
    slot: int,
    protocol: str,
    zero_policy: str,
) -> tuple[Any, np.ndarray, np.ndarray | None]:
    """Return (features_object, clean_gene_indices, x_base_clean_full)."""
    n_genes = len(genes)
    if protocol == "clean":
        sf = build_sequence_features(
            delta_clean,
            x_base_clean,
            genes,
            task_slot=slot,
            responsive_mask=mask_clean,
            zero_policy=zero_policy,
        )
        return sf, sf.gene_indices.astype(np.int64), None
    if protocol == "shifted":
        # Model token slot j -> clean gene j+1 (shift left by one, zero at G-1, no wrap).
        delta_shift = np.zeros(n_genes, dtype=np.float64)
        x_shift = np.zeros(n_genes, dtype=np.float32)
        mask_shift = np.zeros(n_genes, dtype=bool)
        if n_genes > 1:
            delta_shift[:-1] = delta_clean[1:]
            x_shift[:-1] = x_base_clean[1:]
            mask_shift[:-1] = mask_clean[1:]
        sf = build_sequence_features(
            delta_shift,
            x_shift,
            genes,
            task_slot=slot,
            responsive_mask=mask_shift,
            zero_policy=zero_policy,
        )
        clean_idx = sf.gene_indices.astype(np.int64) + 1
        if np.any(clean_idx >= n_genes) or np.any(clean_idx <= 0):
            raise RuntimeError("Shifted sequence mapped out of clean gene bounds")
        return sf, clean_idx, None
    raise ValueError(f"Unknown protocol {protocol!r}")


def build_sciplex_oracle_sequences(
    prepared_dir: Path,
    work_dir: Path,
    *,
    splits: tuple[str, ...] = SCIPLEX_SPLITS,
    protocol: str = "clean",
    slot_routing: str = "appropriate",
    force_slot: int | None = None,
    zero_policy: str = "drop",
) -> list[dict[str, Any]]:
    """Construct held-out ground-truth condition-level oracle sequences."""
    import sys

    repro = "/home/bioarmbox/stuff/cellgemma-reproduction"
    sys.dont_write_bytecode = True
    if repro not in sys.path:
        sys.path.insert(0, repro)
    from cellgemma_benchmark.bundle import load_eval_bundle
    from cellgemma_benchmark.specs import PRIOR_SPECS

    masks = _load_de_eval_masks(work_dir)
    priors = _load_train_priors(work_dir)
    records: list[dict[str, Any]] = []
    for split in splits:
        bundle = load_eval_bundle(Path(prepared_dir) / "sciplex3" / split)
        genes = list(bundle.genes)
        n_genes = len(genes)
        for i in range(bundle.n_conditions):
            row = bundle.conditions.iloc[i]
            cid = str(row["condition_id"])
            mask = masks.get(cid)
            if mask is None:
                raise RuntimeError(f"Missing DE mask for eval condition {cid}")
            if mask.shape != (n_genes,):
                raise RuntimeError(f"DE mask shape {mask.shape} != ({n_genes},) for {cid}")
            prior_mode = str(row.get("prior_mode", bundle.metadata.get("prior_mode", "")))
            base_slot = int(PRIOR_SPECS[prior_mode].task_slot)
            mu_t = bundle.true_treated_mean[i].astype(np.float64)
            mu_c = bundle.true_ctrl_mean[i].astype(np.float64)

            if force_slot is not None or slot_routing == "diagnostic":
                slots = [int(force_slot)] if force_slot is not None else list(ACTIVE_SLOTS)
            else:
                slots = [base_slot]

            for slot in slots:
                if slot not in ACTIVE_SLOTS:
                    continue
                if slot_routing == "appropriate" and force_slot is None:
                    prior = bundle.prior_delta[i].astype(np.float32)
                    if slot != base_slot:
                        raise RuntimeError(
                            f"appropriate routing slot mismatch for {cid}: {slot} vs {base_slot}"
                        )
                    pm_used = prior_mode
                else:
                    prior = _prior_for_diag(row, slot, priors, n_genes)
                    if prior is None:
                        continue
                    if slot == base_slot:
                        # Verify train-only table matches bundle prior for the routed slot.
                        if not np.allclose(prior, bundle.prior_delta[i], atol=1e-6, rtol=0):
                            raise RuntimeError(f"Prior mismatch vs bundle for {cid} slot {slot}")
                    pm_used = str(PRIOR_SPECS.get({0: "zero", 1: "pert", 2: "cell", 7: "global"}[slot]).mode)
                x_base = np.maximum(0.0, mu_c + prior.astype(np.float64)).astype(np.float32)
                delta = (mu_t - x_base.astype(np.float64)).astype(np.float64)
                sf, clean_idx, _ = _build_one_sequence(
                    delta_clean=delta,
                    x_base_clean=x_base,
                    mask_clean=mask,
                    genes=genes,
                    slot=int(slot),
                    protocol=protocol,
                    zero_policy=zero_policy,
                )
                if len(set(clean_idx.tolist())) != len(clean_idx):
                    raise RuntimeError(f"Duplicate oracle sequence genes for {cid}")
                true_delta_full = mu_t - mu_c
                top100_idx = np.argsort(-np.abs(true_delta_full), kind="stable")[:100]
                records.append(
                    {
                        "split": split,
                        "slot": int(slot),
                        "condition_id": cid,
                        "pert_id": str(row.get("pert_id", cid.split("|")[-1])),
                        "prior_mode": pm_used,
                        "protocol": protocol,
                        "true_expr": mu_t,
                        "ctrl_expr": mu_c,
                        "x_base": x_base,
                        "seq": sf,
                        "seq_gene_indices": clean_idx,
                        "top100_idx": top100_idx,
                    }
                )
    return records


def evaluate_decoder_on_records_sciplex(
    decoder: ExpressionDecoder,
    decoder_name: str,
    records: list[dict[str, Any]],
    *,
    device: str = "cpu",
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    if not records:
        return pd.DataFrame(rows)
    # Concatenate all feature rows and run the tiny MLP in one batched call.
    lengths = [len(rec["seq"].gene_indices) for rec in records]
    total = int(sum(lengths))
    if total > 0:
        feats = np.concatenate([rec["seq"].feature_matrix for rec in records if len(rec["seq"].gene_indices) > 0], axis=0)
        xbs = np.concatenate([rec["seq"].x_base for rec in records if len(rec["seq"].gene_indices) > 0], axis=0)
        d_hat_all = predict_deltas(decoder, feats, xbs, device=device)
        del feats, xbs
    else:
        d_hat_all = np.zeros(0, dtype=np.float32)
    cursor = 0
    for rec, k in zip(records, lengths, strict=True):
        sf = rec["seq"]
        d_hat = d_hat_all[cursor : cursor + k]
        cursor += k
        pred_res = np.zeros_like(rec["x_base"], dtype=np.float32)
        idx = rec["seq_gene_indices"]
        if len(idx) > 0:
            pred_res[idx] = d_hat
        pred_expr = rec["x_base"].astype(np.float32) + pred_res
        metrics = compute_condition_metrics(
            true_expr=rec["true_expr"],
            pred_expr=pred_expr,
            ctrl_expr=rec["ctrl_expr"],
            x_base=rec["x_base"],
            delta_target=sf.delta_target,
            delta_pred=d_hat,
            gene_indices=idx,
            include_full_rank_corr=False,
        )
        _add_top100_metrics(
            metrics,
            rec["true_expr"],
            pred_expr,
            rec["ctrl_expr"],
            rec["x_base"],
            top_idx=rec.get("top100_idx"),
        )
        row = {
            "decoder": decoder_name,
            "split": rec["split"],
            "slot": int(rec["slot"]),
            "condition_id": rec["condition_id"],
            "pert_id": rec["pert_id"],
            "prior_mode": rec["prior_mode"],
            "protocol": rec["protocol"],
            **metrics,
        }
        rows.append(row)
    return pd.DataFrame(rows)


def evaluate_sciplex_suite(
    *,
    prepared_dir: Path,
    work_dir: Path,
    decoders: dict[str, Path | str],
    official_model_dir: str | Path = "/home/bioarmbox/models/cellgemma/weights",
    official_name: str = "official",
    out_dir: Path | None = None,
    device: str = "cpu",
    n_boot: int = 5000,
    zero_policy: str = "drop",
    include_slot_diagnostics: bool = False,
) -> dict[str, Any]:
    """Evaluate official (shifted protocol) and custom (clean protocol) decoders."""
    t0 = time.time()
    loaded: dict[str, tuple[ExpressionDecoder, str]] = {}
    for name, path in decoders.items():
        if name == official_name and str(path) == "official":
            dec, genes, _md = load_official_decoder(official_model_dir, "sciplex")
            protocol = "shifted"
        else:
            dec, genes, _md = load_decoder(Path(path))
            protocol = "clean"
        if len(genes) != 18947:
            raise RuntimeError(f"{name}: expected 18947 SciPlex decoder genes, got {len(genes)}")
        loaded[name] = (dec.to(device).eval(), protocol)

    clean_records = build_sciplex_oracle_sequences(
        prepared_dir, work_dir, protocol="clean", slot_routing="appropriate", zero_policy=zero_policy
    )
    shifted_records = build_sciplex_oracle_sequences(
        prepared_dir, work_dir, protocol="shifted", slot_routing="appropriate", zero_policy=zero_policy
    )
    records_by_protocol = {"clean": clean_records, "shifted": shifted_records}

    frames: list[pd.DataFrame] = []
    for name, (dec, protocol) in loaded.items():
        df = evaluate_decoder_on_records_sciplex(
            dec, name, records_by_protocol[protocol], device=device
        )
        frames.append(df)

    if include_slot_diagnostics:
        diag_clean = build_sciplex_oracle_sequences(
            prepared_dir,
            work_dir,
            protocol="clean",
            slot_routing="diagnostic",
            zero_policy=zero_policy,
        )
        diag_shifted = build_sciplex_oracle_sequences(
            prepared_dir,
            work_dir,
            protocol="shifted",
            slot_routing="diagnostic",
            zero_policy=zero_policy,
        )
        for name, (dec, protocol) in loaded.items():
            # Only appropriate-routed slot rows are primary; diagnostics are tagged
            # via slot_routing field and excluded by aggregation unless requested.
            recs = diag_shifted if protocol == "shifted" else diag_clean
            df = evaluate_decoder_on_records_sciplex(dec, name, recs, device=device)
            df["slot_routing"] = "diagnostic"
            frames.append(df)
    else:
        diag_clean = diag_shifted = None

    # Mark primary appropriate-routed rows (those not from diagnostic set).
    for df in frames:
        if "slot_routing" not in df.columns:
            df["slot_routing"] = "appropriate"

    all_df = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    # Primary summaries use appropriate routing only; slot diagnostics handled separately.
    primary_df = all_df[all_df["slot_routing"] == "appropriate"].copy()
    summaries = summarize_metrics(primary_df)
    paired: dict[str, Any] = {}
    if official_name in loaded:
        for other in loaded:
            if other == official_name:
                continue
            paired[other] = paired_comparison(
                primary_df,
                decoder_a=official_name,
                decoder_b=other,
                metrics=SCIPLEX_METRIC_KEYS,
                n_boot=n_boot,
            )
    diag_summaries = {}
    if include_slot_diagnostics and not all_df.empty:
        diag_df = all_df[all_df["slot_routing"] == "diagnostic"].copy()
        diag_summaries = summarize_metrics(diag_df)

    result = {
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "dataset": "sciplex3",
        "protocols": {
            "official": "shifted (+1 gene-index alignment, clean gene 0 omitted)",
            "custom": "clean sequence coordinates",
        },
        "decoders": {k: {"path": str(v), "protocol": loaded[k][1]} for k, v in decoders.items()},
        "official_model_dir": str(official_model_dir),
        "prepared_dir": str(prepared_dir),
        "work_dir": str(work_dir),
        "zero_policy": zero_policy,
        "summaries": summaries,
        "slot_diagnostic_summaries": diag_summaries,
        "paired_differences_official_minus_custom": paired,
        "wall_seconds": time.time() - t0,
    }
    if out_dir is not None:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        all_df.to_parquet(out / "per_condition_metrics.parquet", index=False)
        primary_df.to_parquet(out / "per_condition_metrics_primary.parquet", index=False)
        all_df.to_csv(out / "per_condition_metrics.csv", index=False)
        (out / "evaluation_summary.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result
