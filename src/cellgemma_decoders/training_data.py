"""Build gene-level decoder training slabs from extracted Norman ground truth.

Primary mode (``per_pb``): ground-truth residual sequences for paired perturbed
and control micro-pseudobulks (OT pairing per report §M.2.2), condition-level
Table M.4 responsive DEG mask (Wilcoxon |z| >= 4.2), per-sample sign/rank from
the paired residual δ = y_pert,pb - max(0, x_ctrl,pb + Δ̄), for the natural
training regime mixture:
- slots 0, 1, 2, 7 for every training condition
- slot 6 (additive prior) for training combos whose constituents are both train singles

To match the released official ``norman`` decoder BN statistics (9459 batches x
4096 gene-level instances => ~38.7M rows; ~23-24% each base slot, ~6.8% slot 6),
each (condition, slot) contributes ``sample_cap`` (default 150) deterministically
sampled paired micro-pseudobulks (without replacement when available, with
replacement when fewer), which balances condition contributions and reproduces
the official task-slot mixture.

Ablation mode (``condition_mean``): one sequence per condition-slot built from
condition-mean treated and control-A profiles (no PB pairing/replication).
"""

from __future__ import annotations

import json
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from cellgemma_decoders.pairing import _stable_seed_u32, pair_condition_pbs
from cellgemma_decoders.protocol import build_sequence_features


@dataclass(frozen=True)
class DatasetConfig:
    mode: str = "per_pb"  # "per_pb" | "condition_mean"
    sample_cap: int = 150
    fill_to_cap: bool = True
    pairing_method: str = "ot"
    pairing_cache: str | None = None
    zero_policy: str = "up"
    include_slot6: bool = True
    active_slots: tuple[int, ...] = (0, 1, 2, 6, 7)


def _load_core(work_dir: Path) -> dict[str, Any]:
    work = Path(work_dir)
    genes = json.loads((work / "genes.json").read_text())
    tr = pd.read_parquet(work / "train_conditions.parquet")
    de = np.load(work / "de_train.npz", allow_pickle=True)
    if [str(x) for x in de["pert_id"]] != [str(x) for x in tr["pert_id"]]:
        raise RuntimeError("de_train pert_id order does not match train_conditions order")
    pri = np.load(work / "priors.npz")
    pnames = json.loads((work / "prior_names.json").read_text())
    cs = np.load(work / "control_split.npz")
    return {
        "work_dir": work,
        "genes": genes,
        "train_df": tr,
        "deg_mask": de["abs_z"] >= 4.2,
        "deg_z": de["abs_z"],
        "deg_delta": de["delta"],
        "priors": pri,
        "prior_names": pnames,
        "control_split": cs,
    }


def _condition_slots(
    canon: str,
    single_idx: dict[str, int],
    delta_pert: np.ndarray,
    delta_cell: np.ndarray,
    delta_global: np.ndarray,
    delta_single: np.ndarray,
    *,
    include_slot6: bool = True,
    active_slots: Sequence[int] = (0, 1, 2, 6, 7),
) -> list[tuple[int, np.ndarray]]:
    parts = canon.split("+")
    slots: list[tuple[int, np.ndarray]] = []
    n_genes = len(delta_cell)
    zero = np.zeros(n_genes, dtype=np.float32)
    if 0 in active_slots:
        slots.append((0, zero))
    if 1 in active_slots:
        slots.append((1, delta_pert.astype(np.float32, copy=False)))
    if 2 in active_slots:
        slots.append((2, delta_cell.astype(np.float32, copy=False)))
    if 6 in active_slots and include_slot6 and "+" in canon and all(p in single_idx for p in parts):
        if len(parts) == 2:
            vec = (delta_single[single_idx[parts[0]]].astype(np.float64) + delta_single[single_idx[parts[1]]].astype(np.float64)).astype(np.float32)
            slots.append((6, vec))
    if 7 in active_slots:
        slots.append((7, delta_global.astype(np.float32, copy=False)))
    return slots


def build_pairings_cache(
    work_dir: Path,
    cache_path: Path,
    *,
    sample_cap: int = 150,
    fill_to_cap: bool = True,
    method: str = "ot",
) -> Path:
    """Compute and cache deterministic per-condition treated/control PB indices."""
    work = Path(work_dir)
    core = _load_core(work)
    tr = core["train_df"]
    n_genes = len(core["genes"])
    n_pb_total = int(tr["n_pb_pert"].sum())
    pbs = np.memmap(work / "train_pbs.f32", dtype=np.float32, mode="r", shape=(n_pb_total, n_genes))
    n_ctrl = (work / "control_pbs_all.f32").stat().st_size // (4 * n_genes)
    ctrl = np.memmap(work / "control_pbs_all.f32", dtype=np.float32, mode="r", shape=(n_ctrl, n_genes))
    ha = core["control_split"]["half_a_idx"]
    pool = np.asarray(ctrl[ha], dtype=np.float32)
    out: dict[str, np.ndarray] = {}
    t0 = time.time()
    for i, row in enumerate(tr.itertuples()):
        canon = str(row.pert_id)
        n = int(row.n_pb_pert)
        start = int(row.pb_start)
        Y = np.asarray(pbs[start : start + n], dtype=np.float32)
        seed = _stable_seed_u32("norman", "train_pairing_v1", canon)
        p = pair_condition_pbs(
            Y,
            pool,
            seed=seed,
            sample_cap=sample_cap,
            fill_to_cap=fill_to_cap,
            method=method,
        )
        out[canon + "__t"] = p.treated_idx.astype(np.int32)
        out[canon + "__c"] = p.control_idx.astype(np.int32)
        if i % 20 == 0:
            print(f"[pairing] {i}/{len(tr)} {canon} n_pb={n} ({time.time() - t0:.1f}s)", flush=True)
    cache_path = Path(cache_path)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache_path, **out)
    print(f"[pairing] wrote {cache_path} ({time.time() - t0:.1f}s)", flush=True)
    return cache_path


def _rows_from_residual_batch(
    delta_batch: np.ndarray,
    xbase_batch: np.ndarray,
    *,
    slot: int,
    zero_policy: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Vectorized feature/target rows for a (n_samples, n_deg) residual block.

    Returns (features (R,12), x_base (R,), target (R,), n_samples_contributing).
    Row order follows descending |δ| within each sample (exact token order not
    needed by the MLP training objective).
    """
    nb, nd = delta_batch.shape
    if nd == 0:
        return (
            np.zeros((0, 12), dtype=np.float32),
            np.zeros((0,), dtype=np.float32),
            np.zeros((0,), dtype=np.float32),
            0,
        )
    if zero_policy == "drop":
        pos = delta_batch > 0.0
        neg = delta_batch < 0.0
    elif zero_policy == "up":
        pos = delta_batch >= 0.0
        neg = delta_batch < 0.0
    elif zero_policy == "down":
        pos = delta_batch > 0.0
        neg = delta_batch <= 0.0
    else:
        raise ValueError(f"Unknown zero_policy: {zero_policy!r}")
    include = pos | neg
    absd = np.abs(delta_batch)
    order = np.argsort(-absd, axis=1, kind="stable")
    d_sorted = np.take_along_axis(delta_batch, order, axis=1)
    xb_sorted = np.take_along_axis(xbase_batch, order, axis=1)
    pos_sorted = np.take_along_axis(pos, order, axis=1)
    inc_sorted = np.take_along_axis(include, order, axis=1)
    n_up = pos.sum(axis=1).astype(np.float32)
    n_down = neg.sum(axis=1).astype(np.float32)
    # ranks within each sign list (0-based)
    rank_pos = np.cumsum(pos_sorted, axis=1, dtype=np.int32) - 1
    rank_neg = np.cumsum(~pos_sorted & inc_sorted, axis=1, dtype=np.int32) - 1
    # For "up" policy, zeros are pos; ~pos_sorted & inc_sorted catches negatives exactly.
    ranks = np.where(pos_sorted, rank_pos, rank_neg).astype(np.float32)
    # Build flat rows only for included entries.
    sample_idx, pos_in_order = np.nonzero(inc_sorted)
    rows = len(sample_idx)
    feats = np.zeros((rows, 12), dtype=np.float32)
    feats[:, 0] = pos_sorted[sample_idx, pos_in_order].astype(np.float32)
    feats[:, 1] = ranks[sample_idx, pos_in_order]
    feats[:, 2] = n_up[sample_idx]
    feats[:, 3] = n_down[sample_idx]
    feats[:, 4 + int(slot)] = 1.0
    xb_out = xb_sorted[sample_idx, pos_in_order].astype(np.float32)
    tgt_out = d_sorted[sample_idx, pos_in_order].astype(np.float32)
    n_contrib = int((n_up + n_down > 0).sum())
    return feats, xb_out, tgt_out, n_contrib


def build_training_dataset(
    work_dir: Path,
    out_dir: Path,
    *,
    config: DatasetConfig = DatasetConfig(),
    seed: int = 20261201,
) -> dict[str, Any]:
    """Build and save a slab dataset (features, x_base, target, slot, metadata)."""
    work = Path(work_dir)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    core = _load_core(work)
    genes = core["genes"]
    tr = core["train_df"]
    pri = core["priors"]
    pnames = core["prior_names"]
    cs = core["control_split"]
    delta_cell = pri["delta_cell"].astype(np.float32)
    delta_global = pri["delta_global"].astype(np.float32)
    delta_single = pri["delta_pert_singles"]
    single_idx = {str(g): i for i, g in enumerate(pnames["single_genes"])}
    delta_pert_rows = pri["delta_pert_train_all"]
    all_names = sorted(tr["pert_id"].astype(str).tolist())
    pri_idx = {p: i for i, p in enumerate(all_names)}
    n_genes = len(genes)
    n_pb_total = int(tr["n_pb_pert"].sum())
    deg_mask_all = core["deg_mask"]

    feat_chunks: list[np.ndarray] = []
    xb_chunks: list[np.ndarray] = []
    tgt_chunks: list[np.ndarray] = []
    slot_chunks: list[np.ndarray] = []
    slot_rows: dict[int, int] = {int(s): 0 for s in config.active_slots}
    slot_sequences: dict[int, int] = {int(s): 0 for s in config.active_slots}
    cond_slot_rows: list[dict[str, Any]] = []
    t0 = time.time()

    if config.mode == "per_pb":
        pbs = np.memmap(work / "train_pbs.f32", dtype=np.float32, mode="r", shape=(n_pb_total, n_genes))
        n_ctrl = (work / "control_pbs_all.f32").stat().st_size // (4 * n_genes)
        ctrl = np.memmap(work / "control_pbs_all.f32", dtype=np.float32, mode="r", shape=(n_ctrl, n_genes))
        ha = cs["half_a_idx"]
        cache_path = Path(config.pairing_cache) if config.pairing_cache else (
            work / f"train_pairing_{config.pairing_method}_cap{config.sample_cap}.npz"
        )
        if not cache_path.exists():
            build_pairings_cache(
                work,
                cache_path,
                sample_cap=config.sample_cap,
                fill_to_cap=config.fill_to_cap,
                method=config.pairing_method,
            )
        pair = np.load(cache_path)
        for ci, row in enumerate(tr.itertuples()):
            canon = str(row.pert_id)
            n = int(row.n_pb_pert)
            start = int(row.pb_start)
            mask = deg_mask_all[ci]
            idx = np.flatnonzero(mask)
            if len(idx) == 0:
                continue
            t_idx = pair[canon + "__t"]
            c_idx = pair[canon + "__c"]
            Y = np.asarray(pbs[start : start + n][t_idx][:, idx], dtype=np.float32)
            X = np.asarray(ctrl[ha][c_idx][:, idx], dtype=np.float32)
            delta_pert = delta_pert_rows[pri_idx[canon]].astype(np.float32)
            slots = _condition_slots(
                canon,
                single_idx,
                delta_pert,
                delta_cell,
                delta_global,
                delta_single,
                include_slot6=config.include_slot6,
                active_slots=config.active_slots,
            )
            for slot, prior_full in slots:
                prior_sel = prior_full[idx]
                x_base_sel = np.maximum(0.0, X + prior_sel[None, :]).astype(np.float32)
                delta_sel = (Y - x_base_sel).astype(np.float32)
                feats, xb, tgt, n_contrib = _rows_from_residual_batch(
                    delta_sel, x_base_sel, slot=slot, zero_policy=config.zero_policy
                )
                if len(feats) == 0:
                    cond_slot_rows.append(
                        {"pert_id": canon, "slot": int(slot), "n_rows": 0, "n_sequences": 0}
                    )
                    continue
                feat_chunks.append(feats)
                xb_chunks.append(xb)
                tgt_chunks.append(tgt)
                slot_chunks.append(np.full(len(feats), slot, dtype=np.uint8))
                slot_rows[slot] = slot_rows.get(slot, 0) + len(feats)
                slot_sequences[slot] = slot_sequences.get(slot, 0) + n_contrib
                cond_slot_rows.append(
                    {
                        "pert_id": canon,
                        "slot": int(slot),
                        "n_rows": int(len(feats)),
                        "n_sequences": int(n_contrib),
                    }
                )
            if ci % 20 == 0:
                print(
                    f"[dataset:{config.mode}] condition {ci}/{len(tr)} {canon} "
                    f"rows_so_far={sum(slot_rows.values()) / 1e6:.2f}M ({time.time() - t0:.1f}s)",
                    flush=True,
                )
    elif config.mode == "condition_mean":
        # Exact float64 condition-mean residual construction; slot 1 collapses to
        # an identically zero residual for single-context Norman by Eq. M.4.
        pbs = np.memmap(work / "train_pbs.f32", dtype=np.float32, mode="r", shape=(n_pb_total, n_genes))
        n_ctrl = (work / "control_pbs_all.f32").stat().st_size // (4 * n_genes)
        ctrl = np.memmap(work / "control_pbs_all.f32", dtype=np.float32, mode="r", shape=(n_ctrl, n_genes))
        ha = cs["half_a_idx"]
        ctrl_mean_a = np.asarray(ctrl[ha], dtype=np.float64).mean(axis=0)
        cond_means: dict[str, np.ndarray] = {}
        for row in tr.itertuples():
            canon = str(row.pert_id)
            start = int(row.pb_start)
            n = int(row.n_pb_pert)
            cond_means[canon] = np.asarray(pbs[start : start + n], dtype=np.float64).mean(axis=0)
        deltas64 = {p: cond_means[p] - ctrl_mean_a for p in cond_means}
        cell64 = np.mean(np.stack([deltas64[p] for p in sorted(deltas64)], axis=0), axis=0)
        single64 = {p: deltas64[p] for p in deltas64 if "+" not in p}
        for ci, row in enumerate(tr.itertuples()):
            canon = str(row.pert_id)
            mask = deg_mask_all[ci]
            ybar = cond_means[canon]
            slot_vecs: list[tuple[int, np.ndarray]] = []
            if 0 in config.active_slots:
                slot_vecs.append((0, np.zeros(n_genes, dtype=np.float64)))
            if 1 in config.active_slots:
                slot_vecs.append((1, deltas64[canon]))
            if 2 in config.active_slots:
                slot_vecs.append((2, cell64))
            if 6 in config.active_slots and config.include_slot6 and "+" in canon:
                p1, p2 = canon.split("+")
                if p1 in single64 and p2 in single64:
                    slot_vecs.append((6, single64[p1] + single64[p2]))
            if 7 in config.active_slots:
                slot_vecs.append((7, cell64))
            for slot, prior in slot_vecs:
                x_base = np.maximum(0.0, ctrl_mean_a + prior)
                # For slot 1 (single-context Δ̄_pert) x_base == max(0, ybar) == ybar,
                # so residual is identically zero and no gene enters the sequence.
                delta = ybar - x_base
                if slot == 1:
                    delta = np.zeros_like(ybar)
                sf = build_sequence_features(
                    delta.astype(np.float32),
                    x_base.astype(np.float32),
                    genes,
                    task_slot=slot,
                    responsive_mask=mask,
                    zero_policy=config.zero_policy,
                )
                if len(sf.gene_indices) == 0:
                    cond_slot_rows.append(
                        {"pert_id": canon, "slot": int(slot), "n_rows": 0, "n_sequences": 0}
                    )
                    continue
                # Note: build_sequence_features returns target/x_base in token order.
                feat_chunks.append(sf.feature_matrix)
                xb_chunks.append(sf.x_base)
                tgt_chunks.append(sf.delta_target)
                slot_chunks.append(np.full(len(sf.gene_indices), slot, dtype=np.uint8))
                slot_rows[slot] = slot_rows.get(slot, 0) + len(sf.gene_indices)
                slot_sequences[slot] = slot_sequences.get(slot, 0) + 1
                cond_slot_rows.append(
                    {
                        "pert_id": canon,
                        "slot": int(slot),
                        "n_rows": int(len(sf.gene_indices)),
                        "n_sequences": 1,
                    }
                )
    else:
        raise ValueError(f"Unknown dataset mode: {config.mode!r}")

    if feat_chunks:
        features = np.concatenate(feat_chunks, axis=0).astype(np.float32)
        x_base_arr = np.concatenate(xb_chunks, axis=0).astype(np.float32)
        target_arr = np.concatenate(tgt_chunks, axis=0).astype(np.float32)
        slot_arr = np.concatenate(slot_chunks, axis=0).astype(np.uint8)
    else:
        features = np.zeros((0, 12), dtype=np.float32)
        x_base_arr = np.zeros((0,), dtype=np.float32)
        target_arr = np.zeros((0,), dtype=np.float32)
        slot_arr = np.zeros((0,), dtype=np.uint8)

    n_rows = len(features)
    np.save(out / "features.npy", features)
    np.save(out / "x_base.npy", x_base_arr)
    np.save(out / "target.npy", target_arr)
    np.save(out / "slot.npy", slot_arr)
    pd.DataFrame(cond_slot_rows).to_parquet(out / "condition_slot_rows.parquet", index=False)

    meta = {
        "dataset": "norman",
        "mode": config.mode,
        "sample_cap": int(config.sample_cap),
        "fill_to_cap": bool(config.fill_to_cap),
        "pairing_method": config.pairing_method,
        "pairing_cache": str(config.pairing_cache) if config.pairing_cache else "",
        "zero_policy": config.zero_policy,
        "include_slot6": bool(config.include_slot6),
        "active_slots": list(config.active_slots),
        "seed": int(seed),
        "n_rows": int(n_rows),
        "n_features": 12,
        "slot_rows": {str(k): int(v) for k, v in sorted(slot_rows.items())},
        "slot_row_fractions": {
            str(k): float(v / n_rows) if n_rows else 0.0 for k, v in sorted(slot_rows.items())
        },
        "slot_sequences": {str(k): int(v) for k, v in sorted(slot_sequences.items())},
        "feature_means": [float(v) for v in features.mean(axis=0, dtype=np.float64)] if n_rows else [],
        "feature_vars": [float(v) for v in features.var(axis=0, dtype=np.float64)] if n_rows else [],
        "x_base_mean": float(x_base_arr.mean(dtype=np.float64)) if n_rows else 0.0,
        "x_base_var": float(x_base_arr.var(dtype=np.float64)) if n_rows else 0.0,
        "target_mean": float(target_arr.mean(dtype=np.float64)) if n_rows else 0.0,
        "target_abs_mean": float(np.abs(target_arr).mean(dtype=np.float64)) if n_rows else 0.0,
        "wall_seconds": time.time() - t0,
        "rows_per_condition_slot": cond_slot_rows,
    }
    (out / "dataset_metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return meta


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--mode", choices=("per_pb", "condition_mean"), default="per_pb")
    parser.add_argument("--sample-cap", type=int, default=150)
    parser.add_argument("--pairing-method", choices=("ot", "random"), default="ot")
    parser.add_argument("--pairing-cache", type=Path, default=None)
    parser.add_argument("--zero-policy", choices=("drop", "up", "down"), default="up")
    parser.add_argument("--no-slot6", action="store_true")
    parser.add_argument("--seed", type=int, default=20261201)
    args = parser.parse_args(argv)
    cfg = DatasetConfig(
        mode=args.mode,
        sample_cap=args.sample_cap,
        pairing_method=args.pairing_method,
        pairing_cache=str(args.pairing_cache) if args.pairing_cache else None,
        zero_policy=args.zero_policy,
        include_slot6=not args.no_slot6,
    )
    meta = build_training_dataset(args.work_dir, args.out_dir, config=cfg, seed=args.seed)
    print(json.dumps({k: meta[k] for k in ("mode", "n_rows", "slot_row_fractions", "wall_seconds")}, indent=2))
    return 0


if __name__ == "__main__":
    import sys

    sys.exit(main())
