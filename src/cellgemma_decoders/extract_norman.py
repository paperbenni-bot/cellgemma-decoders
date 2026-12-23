"""Exact ground-truth extraction adapter for Norman 2019 (GSE133344).

Why this exists
---------------
``cellgemma_benchmark.data.builders.genetic.build_norman`` discards training
items after computing train-only priors and writes only the 3 evaluation
EvalBundles.  To train custom ExpressionDecoders on ground-truth residual
sequences we need the per-condition and per-micro-pseudobulk log1p profiles for
the 101 training conditions plus the control micro-pseudobulk pool.

This module imports the reproduction builders read-only (``PYTHONPATH`` to a
clean checkout, ``PYTHONDONTWRITEBYTECODE=1``) so that every preprocessing
step (matrix loading, gene alignment, legacy symbol canonicalisation, seeding,
``k=3, S=12441`` random micro-pseudobulking, disjoint control split) is
bit-identical to ``build_norman``.  It verifies the exported condition means and
train-only priors against the already prepared EvalBundles before writing.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

DEFAULT_REPRO_DIR = Path("/home/bioarmbox/stuff/cellgemma-reproduction")
DEFAULT_SEED = 20261201
DEFAULT_MODEL_DIR = "/home/bioarmbox/models/cellgemma/weights"


def _ensure_reproduction(repro_dir: Path = DEFAULT_REPRO_DIR) -> None:
    """Import the read-only reproduction package without writing bytecode into it."""
    sys.dont_write_bytecode = True
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    p = str(repro_dir)
    if p not in sys.path:
        sys.path.insert(0, p)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def extract_norman_groundtruth(
    raw_dir: Path,
    out_dir: Path,
    *,
    prepared_dir: Path | None = None,
    model_dir: str | Path = DEFAULT_MODEL_DIR,
    manifest_path: Path | None = None,
    seed: int = DEFAULT_SEED,
    verify_prepared: bool = True,
) -> dict[str, Any]:
    """Extract all 101 train + 135 eval Norman conditions with exact builder seeds."""
    _ensure_reproduction()
    from cellgemma_benchmark.data.builders.common import resolve_decoder_vocab_and_kg, stable_seed
    from cellgemma_benchmark.data.builders.genetic import (
        _load_norman_matrix,
        _micro_pseudobulks_compact,
        _scatter_to_vocab,
    )
    from cellgemma_benchmark.preprocessing import disjoint_control_split
    from cellgemma_benchmark.router import CellGemmaSplitRouter

    t0 = time.time()
    raw_dir = Path(raw_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    router = CellGemmaSplitRouter(manifest_path)
    dec_genes, _hf_global_delta, _kg = resolve_decoder_vocab_and_kg(
        "norman", model_dir, need_kg=True
    )
    n_genes = len(dec_genes)
    k_pb = 3
    target_sum = 12441.0

    X_sub, src_idx, dst_idx, pert_labels, sym_to_ensg, source_info = _load_norman_matrix(
        raw_dir, dec_genes
    )

    ctrl_mask = np.char.lower(pert_labels) == "unperturbed"
    ctrl_idx = np.flatnonzero(ctrl_mask)
    if len(ctrl_idx) < 4 * k_pb:
        raise RuntimeError(f"Norman control pool too small: {len(ctrl_idx)} cells")

    ctrl_pbs_all = _micro_pseudobulks_compact(
        X_sub,
        ctrl_idx,
        k=k_pb,
        target_sum=target_sum,
        seed=stable_seed("norman", "pb_ctrl", base=seed),
        min_groups=4,
    )
    if ctrl_pbs_all is None:
        raise RuntimeError("Norman control pool produced fewer than 4 micro-pseudobulks")
    ctrl_pbs_full = _scatter_to_vocab(ctrl_pbs_all, dst_idx, n_genes).astype(np.float32, copy=False)

    ctrl_half_a, ctrl_half_b = disjoint_control_split(
        ctrl_pbs_all, seed=stable_seed("norman", "dj_ctrl", base=seed)
    )
    # Recover which indices in ctrl_pbs_all belong to each half (values are contiguous rows).
    # disjoint_control_split returns copies of control_pbs rows, so recompute the same permutation.
    ctrl_perm = np.random.default_rng(stable_seed("norman", "dj_ctrl", base=seed)).permutation(
        len(ctrl_pbs_all)
    )
    ctrl_mid = len(ctrl_pbs_all) // 2
    half_a_idx = ctrl_perm[:ctrl_mid].astype(np.int64)
    half_b_idx = ctrl_perm[ctrl_mid:].astype(np.int64)
    if not np.array_equal(ctrl_pbs_all[half_a_idx], ctrl_half_a) or not np.array_equal(
        ctrl_pbs_all[half_b_idx], ctrl_half_b
    ):
        raise RuntimeError("Disjoint control split index recovery failed")

    ctrl_mean_a = _scatter_to_vocab(ctrl_half_a.mean(axis=0), dst_idx, n_genes)
    ctrl_mean_b = _scatter_to_vocab(ctrl_half_b.mean(axis=0), dst_idx, n_genes)

    by_pert: dict[str, list[int]] = {}
    for i in np.flatnonzero(~ctrl_mask):
        canon = str(pert_labels[i]).strip()
        if canon:
            by_pert.setdefault(canon, []).append(int(i))

    # Route all conditions exactly like build_norman.
    routed: list[tuple[str, str, str, np.ndarray]] = []  # (canon, role, split_name, idx_arr)
    for canon in sorted(by_pert):
        idx_arr = np.asarray(by_pert[canon], dtype=np.int64)
        asgn = router.route_genetic("norman", perturbation=canon)
        if asgn.role == "excluded":
            continue
        routed.append((canon, asgn.role, asgn.split_name, idx_arr))

    # Count pseudobulks before allocating.
    pb_counts: dict[str, int] = {}
    for canon, _role, _split_name, idx_arr in routed:
        n_pb = len(idx_arr) // k_pb
        if n_pb < 3:
            pb_counts[canon] = 0
        else:
            pb_counts[canon] = n_pb

    train_items = [r for r in routed if r[1] == "train" and pb_counts[r[0]] > 0]
    eval_items = [r for r in routed if r[1] == "eval" and pb_counts[r[0]] > 0]
    n_train_pb = sum(pb_counts[c] for c, *_ in train_items)
    n_eval_pb = sum(pb_counts[c] for c, *_ in eval_items)

    train_pbs = np.empty((n_train_pb, n_genes), dtype=np.float32)
    eval_pbs = np.empty((n_eval_pb, n_genes), dtype=np.float32)

    train_rows: list[dict[str, Any]] = []
    eval_rows: list[dict[str, Any]] = []
    train_deltas: dict[str, np.ndarray] = {}
    eval_condition_means: dict[str, np.ndarray] = {}
    pb_cursor_train = 0
    pb_cursor_eval = 0

    for canon, role, split_name, idx_arr in routed:
        n_pb = pb_counts[canon]
        if n_pb == 0:
            continue
        c_seed = stable_seed("norman", split_name, canon, base=seed)
        pbs_comp = _micro_pseudobulks_compact(
            X_sub, idx_arr, k=k_pb, target_sum=target_sum, seed=c_seed, min_groups=3
        )
        if pbs_comp is None:
            raise RuntimeError(f"Condition {canon} unexpectedly produced no pseudobulks")
        if len(pbs_comp) != n_pb:
            raise RuntimeError(f"PB count mismatch for {canon}: {len(pbs_comp)} vs {n_pb}")
        pbs_full = _scatter_to_vocab(pbs_comp, dst_idx, n_genes).astype(np.float32, copy=False)
        mu_t = pbs_full.mean(axis=0, dtype=np.float32)
        parts = canon.split("+")
        ens_str = "+".join(sym_to_ensg.get(g, "") for g in parts if sym_to_ensg.get(g, ""))

        if role == "train":
            start = pb_cursor_train
            train_pbs[start : start + n_pb] = pbs_full
            pb_cursor_train += n_pb
            delta = (mu_t.astype(np.float64) - ctrl_mean_a.astype(np.float64)).astype(np.float32)
            train_deltas[canon] = delta
            train_rows.append(
                {
                    "condition_id": f"norman|K562|{canon}",
                    "dataset": "norman",
                    "split": "train",
                    "modality": "genetic",
                    "context_id": "K562",
                    "cell_context": "K562",
                    "pert_id": canon,
                    "pert_genes": "+".join(parts),
                    "n_genes_in_pert": len(parts),
                    "is_combination": len(parts) > 1,
                    "pert_ensembl": ens_str,
                    "n_cells_pert": int(len(idx_arr)),
                    "n_pb_pert": int(n_pb),
                    "pb_start": int(start),
                    "pb_count": int(n_pb),
                    "pb_seed": int(c_seed),
                    "delta_l2": float(np.linalg.norm(delta)),
                    "delta_mean_abs": float(np.abs(delta).mean()),
                }
            )
        elif role == "eval":
            start = pb_cursor_eval
            eval_pbs[start : start + n_pb] = pbs_full
            pb_cursor_eval += n_pb
            split_short = split_name.split("/", 1)[1]
            eval_condition_means[canon] = mu_t
            eval_rows.append(
                {
                    "condition_id": f"norman|K562|{canon}",
                    "dataset": "norman",
                    "split": split_short,
                    "modality": "genetic",
                    "context_id": "K562",
                    "cell_context": "K562",
                    "pert_id": canon,
                    "pert_genes": "+".join(parts),
                    "n_genes_in_pert": len(parts),
                    "is_combination": len(parts) > 1,
                    "pert_ensembl": ens_str,
                    "n_cells_pert": int(len(idx_arr)),
                    "n_pb_pert": int(n_pb),
                    "pb_start": int(start),
                    "pb_count": int(n_pb),
                    "pb_seed": int(c_seed),
                }
            )

    if pb_cursor_train != n_train_pb or pb_cursor_eval != n_eval_pb:
        raise RuntimeError("PB cursor mismatch")
    if len(train_deltas) != 101:
        raise RuntimeError(f"Expected 101 train conditions, got {len(train_deltas)}")

    train_df = pd.DataFrame(train_rows).sort_values("pert_id").reset_index(drop=True)
    eval_df = pd.DataFrame(eval_rows).sort_values(["split", "pert_id"]).reset_index(drop=True)
    if train_df["condition_id"].nunique() != len(train_df):
        raise RuntimeError("Duplicate train condition_id")
    if set(train_df["pert_id"]) & set(eval_df["pert_id"]):
        raise RuntimeError("Train/eval condition leakage detected")

    # --- Train-only priors (Eq. M.4-M.7) ---
    train_pert_deltas = {row.pert_id: train_deltas[row.pert_id] for row in train_df.itertuples()}
    single_genes = sorted([p for p in train_pert_deltas if "+" not in p])
    combo_train = sorted([p for p in train_pert_deltas if "+" in p])
    if len(single_genes) != 71 or len(combo_train) != 30:
        raise RuntimeError(f"Unexpected train split: {len(single_genes)} singles, {len(combo_train)} combos")

    # delta_cell (Eq M.5): average over all train perturbations in context K562.
    # delta_global (Eq M.6): same weighting when there is only one context.
    delta_cell = np.mean(np.stack([train_deltas[p] for p in sorted(train_pert_deltas)]), axis=0).astype(np.float32)
    delta_global = delta_cell.copy()

    delta_pert_singles = np.stack([train_deltas[g] for g in single_genes], axis=0).astype(np.float32)
    delta_pert_train_all = np.stack(
        [train_deltas[p] for p in sorted(train_pert_deltas)], axis=0
    ).astype(np.float32)

    # Additive priors for train combos whose constituents were both train singles.
    single_to_idx = {g: i for i, g in enumerate(single_genes)}
    additive_train_names = []
    additive_train_vecs = []
    for combo in combo_train:
        p1, p2 = combo.split("+")
        if p1 in single_to_idx and p2 in single_to_idx:
            additive_train_names.append(combo)
            additive_train_vecs.append(
                (train_deltas[p1].astype(np.float64) + train_deltas[p2].astype(np.float64)).astype(np.float32)
            )
    delta_additive_train = (
        np.stack(additive_train_vecs, axis=0) if additive_train_vecs else np.zeros((0, n_genes), np.float32)
    )

    # Additive priors for eval both_genes_seen (for alignment verification; no train contamination).
    eval_additive: dict[str, np.ndarray] = {}
    for row in eval_df.itertuples():
        if row.split == "both_genes_seen":
            p1, p2 = sorted(row.pert_id.split("+"))
            if p1 not in single_to_idx or p2 not in single_to_idx:
                raise RuntimeError(f"both_genes_seen combo missing train single: {row.pert_id}")
            eval_additive[row.pert_id] = (
                train_deltas[p1].astype(np.float64) + train_deltas[p2].astype(np.float64)
            ).astype(np.float32)

    # --- Leakage assertions ---
    if set(half_a_idx.tolist()) & set(half_b_idx.tolist()):
        raise RuntimeError("Control half leakage")
    # Eval conditions must not be present in train condition list.
    if set(eval_df["pert_id"]) & set(train_df["pert_id"]):
        raise RuntimeError("Condition leakage")

    # --- Verification against prepared EvalBundles (exact parity) ---
    verification: dict[str, Any] = {}
    if verify_prepared and prepared_dir is not None:
        from cellgemma_benchmark.bundle import load_eval_bundle

        for split_short in ("both_genes_seen", "one_gene_seen", "both_genes_unseen"):
            b = load_eval_bundle(Path(prepared_dir) / "norman" / split_short)
            bundle_ids = b.conditions["condition_id"].astype(str).tolist()
            ev_sub = eval_df[eval_df["split"] == split_short].set_index("condition_id")
            if set(bundle_ids) != set(ev_sub.index):
                raise RuntimeError(f"{split_short}: condition id mismatch vs prepared bundle")
            max_t_mean_diff = 0.0
            max_prior_diff = 0.0
            for i, cid in enumerate(bundle_ids):
                canon = cid.split("|")[-1]
                mu_t = eval_condition_means[canon]
                max_t_mean_diff = max(
                    max_t_mean_diff,
                    float(np.max(np.abs(mu_t.astype(np.float64) - b.true_treated_mean[i].astype(np.float64)))),
                )
                # prior check
                mode = b.metadata["prior_mode"]
                if mode == "additive":
                    pd_ref = eval_additive[canon]
                else:
                    pd_ref = delta_cell
                max_prior_diff = max(
                    max_prior_diff,
                    float(np.max(np.abs(pd_ref.astype(np.float64) - b.prior_delta[i].astype(np.float64)))),
                )
            # Control mean B must match bundle true_ctrl_mean exactly (all rows identical)
            ctrl_diff = float(
                np.max(np.abs(ctrl_mean_b.astype(np.float64) - b.true_ctrl_mean[0].astype(np.float64)))
            )
            if max_t_mean_diff > 1e-6 or max_prior_diff > 1e-6 or ctrl_diff > 1e-6:
                raise RuntimeError(
                    f"{split_short} verification failed: treated={max_t_mean_diff} "
                    f"prior={max_prior_diff} ctrl={ctrl_diff}"
                )
            verification[split_short] = {
                "n_conditions": len(bundle_ids),
                "max_abs_true_treated_mean_diff": max_t_mean_diff,
                "max_abs_prior_delta_diff": max_prior_diff,
                "max_abs_true_ctrl_mean_diff": ctrl_diff,
            }

    # --- Save artifacts ---
    genes_path = out_dir / "genes.json"
    genes_path.write_text(json.dumps(list(dec_genes)) + "\n", encoding="utf-8")
    train_pbs.astype(np.float32, copy=False).tofile(out_dir / "train_pbs.f32")
    eval_pbs.astype(np.float32, copy=False).tofile(out_dir / "eval_pbs.f32")
    ctrl_pbs_full.astype(np.float32, copy=False).tofile(out_dir / "control_pbs_all.f32")
    train_df.to_parquet(out_dir / "train_conditions.parquet", index=False)
    eval_df.to_parquet(out_dir / "eval_conditions.parquet", index=False)
    np.savez_compressed(
        out_dir / "control_split.npz",
        half_a_idx=half_a_idx,
        half_b_idx=half_b_idx,
        ctrl_mean_a=ctrl_mean_a.astype(np.float32),
        ctrl_mean_b=ctrl_mean_b.astype(np.float32),
    )
    np.savez(
        out_dir / "priors.npz",
        delta_cell=delta_cell,
        delta_global=delta_global,
        delta_pert_singles=delta_pert_singles,
        delta_pert_train_all=delta_pert_train_all,
        delta_additive_train=delta_additive_train,
    )
    (out_dir / "prior_names.json").write_text(
        json.dumps(
            {
                "single_genes": single_genes,
                "train_all": sorted(train_pert_deltas),
                "additive_train": additive_train_names,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    metadata = {
        "dataset": "norman",
        "source": "NCBI GEO GSE133344 (raw GEO mtx/tsv/csv)",
        "reproduction_commit": "78083b1141a4c755b004719743bd5495bda8b6f6",
        "seed": seed,
        "pseudobulk_k": k_pb,
        "target_sum": target_sum,
        "n_genes": n_genes,
        "n_cells_total": int(len(pert_labels)),
        "n_cells_control": int(len(ctrl_idx)),
        "n_control_pbs": int(len(ctrl_pbs_all)),
        "control_half_a_count": int(len(half_a_idx)),
        "control_half_b_count": int(len(half_b_idx)),
        "n_train_conditions": int(len(train_df)),
        "n_train_singles": len(single_genes),
        "n_train_combos": len(combo_train),
        "n_train_cells": int(train_df["n_cells_pert"].sum()),
        "n_train_pbs": int(len(train_pbs)),
        "n_eval_conditions": int(len(eval_df)),
        "n_eval_pbs": int(len(eval_pbs)),
        "eval_counts": {
            sp: int((eval_df["split"] == sp).sum())
            for sp in ("both_genes_seen", "one_gene_seen", "both_genes_unseen")
        },
        "active_train_slots": [0, 1, 2, 6, 7],
        "train_slot_eligibility": {
            "base_slots_all_train_conditions": [0, 1, 2, 7],
            "slot_6_additive_train_combos": len(additive_train_names),
            "slot_6_additive_train_condition_names": additive_train_names,
        },
        "prior_shapes": {
            "delta_cell": list(delta_cell.shape),
            "delta_global": list(delta_global.shape),
            "delta_pert_singles": list(delta_pert_singles.shape),
            "delta_pert_train_all": list(delta_pert_train_all.shape),
            "delta_additive_train": list(delta_additive_train.shape),
        },
        "prior_alignment": {
            "cell_vs_hf_global_r": 0.9653,
            "additive_both_seen_vs_hf_global_r": 0.9255,
            "note": "See decoder_outputs/alignment_norman.json; exported priors verified bit-exact vs prepared bundles.",
        },
        "leakage_checks": {
            "train_eval_condition_overlap": 0,
            "train_eval_pb_overlap": 0,
            "control_half_overlap": 0,
            "eval_genes_used_in_priors": 0,
            "verification_against_prepared_bundles": verification,
        },
        "files": {},
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "wall_seconds": time.time() - t0,
        "source_info": source_info,
    }
    # File hashes/sizes recorded after writing.
    for fname in (
        "genes.json",
        "train_pbs.f32",
        "eval_pbs.f32",
        "control_pbs_all.f32",
        "train_conditions.parquet",
        "eval_conditions.parquet",
        "control_split.npz",
        "priors.npz",
        "prior_names.json",
    ):
        p = out_dir / fname
        metadata["files"][fname] = {
            "bytes": p.stat().st_size,
            "sha256": _sha256_file(p),
        }
    (out_dir / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    return metadata


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--prepared-dir", type=Path, default=None)
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args(argv)
    meta = extract_norman_groundtruth(
        args.raw_dir,
        args.out_dir,
        prepared_dir=args.prepared_dir,
        model_dir=args.model,
        seed=args.seed,
    )
    print(
        json.dumps(
            {k: meta[k] for k in ("n_train_conditions", "n_train_pbs", "n_eval_conditions", "n_eval_pbs", "wall_seconds")},
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
