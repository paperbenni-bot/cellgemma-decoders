"""Gene-level decoder training slabs for SciPlex 3 from extracted ground truth.

Primary mode (``per_pb``): ground-truth residual sequences for paired perturbed
and control micro-pseudobulks (OT pairing per report §M.2.2), with the
condition-level Table M.4 responsive DEG mask (Wilcoxon |z| >= 3.7) and the four
active official ``sciplex`` task slots (0, 1, 2, 7; no slot 6). Per
(condition, slot) the decoder sees ``sample_cap`` deterministically sampled
paired micro-pseudobulks (without replacement when enough PBs exist; with
replacement otherwise), matching the released decoder's balanced four-slot
mixture (~25% each) and row budget (BN ``num_batches_tracked=6828`` x batch 4096
~= 28.0M rows).

Ablation mode (``condition_mean``): one sequence per condition-slot built from
condition-mean treated and control-half-A profiles.

Priors are strictly train-only Eq. M.4-M.7 tables from ``priors.npz``:
- slot 0: zeros
- slot 1: ``delta_pert[prior_pert_key]``
- slot 2: ``delta_cell[cell_line]``
- slot 7: ``delta_global``
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from cellgemma_decoders.pairing import (
    _stable_seed_u32,
    log_sinkhorn_pair_gram,
    sample_indices,
)
from cellgemma_decoders.protocol import build_sequence_features
from cellgemma_decoders.training_data import _rows_from_residual_batch

DEG_THRESHOLD = 3.7


@dataclass(frozen=True)
class SciplexDatasetConfig:
    mode: str = "per_pb"  # "per_pb" | "condition_mean"
    sample_cap: int | None = 3
    sample_caps: dict[int, int] | None = None
    fill_to_cap: bool = True
    pairing_method: str = "ot"  # "ot" | "random"
    pairing_cache: str | None = None
    zero_policy: str = "drop"  # "drop" | "up" | "down"
    active_slots: tuple[int, ...] = (0, 1, 2, 7)
    deg_threshold: float = DEG_THRESHOLD


def _load_core(work_dir: Path) -> dict[str, Any]:
    work = Path(work_dir)
    genes = json.loads((work / "genes.json").read_text())
    tr = pd.read_parquet(work / "train_conditions.parquet")
    de = np.load(work / "de_train.npz", allow_pickle=True)
    de_ids = [str(x) for x in de["condition_id"]]
    tr_ids = tr["condition_id"].astype(str).tolist()
    if de_ids != tr_ids:
        raise RuntimeError("de_train condition_id order does not match train_conditions")
    pri = np.load(work / "priors.npz")
    pnames = json.loads((work / "prior_names.json").read_text())
    cs = np.load(work / "control_split.npz")
    return {
        "work_dir": work,
        "genes": genes,
        "train_df": tr,
        "deg_abs_z": de["abs_z"],
        "deg_mask": de["abs_z"] >= DEG_THRESHOLD,
        "deg_delta": de["delta"],
        "priors": pri,
        "prior_names": pnames,
        "control_split": cs,
    }


def _condition_slots_sciplex(
    cl: str,
    pert_key: str,
    *,
    delta_cell: np.ndarray,
    delta_global: np.ndarray,
    delta_pert: np.ndarray,
    cell_index: dict[str, int],
    pert_index: dict[str, int],
    active_slots: tuple[int, ...] = (0, 1, 2, 7),
) -> list[tuple[int, np.ndarray]]:
    n_genes = len(delta_global)
    zero = np.zeros(n_genes, dtype=np.float32)
    slots: list[tuple[int, np.ndarray]] = []
    for slot in active_slots:
        if slot == 0:
            slots.append((0, zero))
        elif slot == 1:
            if pert_key not in pert_index:
                raise RuntimeError(f"Missing perturbation prior key {pert_key!r}")
            slots.append((1, delta_pert[pert_index[pert_key]].astype(np.float32, copy=False)))
        elif slot == 2:
            clu = str(cl).strip().upper()
            if clu not in cell_index:
                raise RuntimeError(f"Missing cell-line prior {clu!r}")
            slots.append((2, delta_cell[cell_index[clu]].astype(np.float32, copy=False)))
        elif slot == 7:
            slots.append((7, delta_global.astype(np.float32, copy=False)))
        elif slot == 6:
            continue
        else:
            raise ValueError(f"Unsupported slot {slot} for sciplex3")
    return slots


def build_pairings_cache(
    work_dir: Path,
    cache_path: Path,
    *,
    sample_cap: int | None = 3,
    fill_to_cap: bool = True,
    method: str = "ot",
) -> Path:
    """Cache deterministic per-condition OT-paired treated/control PB indices."""
    work = Path(work_dir)
    core = _load_core(work)
    tr = core["train_df"]
    genes = core["genes"]
    n_genes = len(genes)
    cs = core["control_split"]
    n_pb_total = int(tr["pb_count"].sum())
    n_ctrl = (work / "control_pbs_all.f32").stat().st_size // (4 * n_genes)
    pbs = np.memmap(work / "train_pbs.f32", dtype=np.float32, mode="r", shape=(n_pb_total, n_genes))
    ctrl = np.memmap(work / "control_pbs_all.f32", dtype=np.float32, mode="r", shape=(n_ctrl, n_genes))
    out: dict[str, np.ndarray] = {}
    t0 = time.time()
    for i, row in enumerate(tr.itertuples()):
        cid = str(row.condition_id)
        cl = str(row.cell_line)
        n = int(row.pb_count)
        start = int(row.pb_start)
        n_pairs = n if sample_cap is None else int(sample_cap)
        if n_pairs <= 0:
            raise ValueError("sample_cap must be positive")
        if sample_cap is not None and n < n_pairs and not fill_to_cap:
            n_pairs = n
        half_key = f"half_a_idx_{cl}"
        if half_key not in cs:
            raise RuntimeError(f"Missing {half_key} in control_split.npz")
        ctrl_half_global = cs[half_key]
        n_pool = len(ctrl_half_global)
        seed = _stable_seed_u32("sciplex3", "train_pairing_v1", cid)
        t_local = sample_indices(
            n,
            n_pairs,
            _stable_seed_u32("sciplex3", "treated_sample", seed, n, n_pairs),
            replace_if_small=True,
        )
        c_local = sample_indices(
            n_pool,
            n_pairs,
            _stable_seed_u32("sciplex3", "control_sample", seed, n_pool, n_pairs),
            replace_if_small=True,
        )
        y = np.asarray(pbs[start + t_local], dtype=np.float32)
        x = np.asarray(ctrl[ctrl_half_global[c_local]], dtype=np.float32)
        if method == "ot" and n_pairs > 1:
            row_order, c_assign = log_sinkhorn_pair_gram(
                y,
                x,
                n_pcs=50,
                eps_frac=0.05,
                max_iter=200,
                random_state=_stable_seed_u32("sciplex3", "ot_pca", seed, n, n_pairs),
            )
            t_sorted = t_local[row_order]
            c_sorted_local = c_local[c_assign]
            c_sorted = ctrl_half_global[c_sorted_local]
        elif method in ("random", "ot"):
            t_sorted = t_local
            c_sorted = ctrl_half_global[c_local]
        else:
            raise ValueError(f"Unknown pairing method: {method!r}")
        out[cid + "__t"] = t_sorted.astype(np.int32)
        out[cid + "__c"] = c_sorted.astype(np.int32)
        if (i + 1) % 200 == 0:
            print(
                f"[sciplex3 pairing] {i + 1}/{len(tr)} {cid} n_pb={n} cap={n_pairs} "
                f"({time.time() - t0:.1f}s)",
                flush=True,
            )
    cache_path = Path(cache_path)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache_path, **out)
    print(f"[sciplex3 pairing] wrote {cache_path} ({time.time() - t0:.1f}s)", flush=True)
    return cache_path


def _sequence_row_counts(
    delta_batch: np.ndarray,
    *,
    zero_policy: str,
) -> int:
    if zero_policy == "drop":
        return int(np.sum((delta_batch > 0.0) | (delta_batch < 0.0)))
    if zero_policy in ("up", "down"):
        return int(delta_batch.size)
    raise ValueError(f"Unknown zero_policy {zero_policy!r}")


def build_training_dataset(
    work_dir: Path,
    out_dir: Path,
    *,
    config: SciplexDatasetConfig = SciplexDatasetConfig(),
    seed: int = 20261201,
) -> dict[str, Any]:
    """Build and save a SciPlex training slab (features, x_base, target, slot, metadata)."""
    work = Path(work_dir)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    core = _load_core(work)
    genes = core["genes"]
    tr = core["train_df"]
    deg_mask_all = core["deg_mask"]
    pri = core["priors"]
    pnames = core["prior_names"]
    cs = core["control_split"]
    n_genes = len(genes)
    n_pb_total = int(tr["pb_count"].sum())

    cell_keys = list(pnames["cell_keys"])
    pert_keys = list(pnames["pert_keys"])
    delta_cell = pri["delta_cell"].astype(np.float32)
    delta_global = pri["delta_global"].astype(np.float32)
    delta_pert = pri["delta_pert"].astype(np.float32)
    cell_index = {str(k): i for i, k in enumerate(cell_keys)}
    pert_index = {str(k): i for i, k in enumerate(pert_keys)}

    feat_chunks: list[np.ndarray] = []
    xb_chunks: list[np.ndarray] = []
    tgt_chunks: list[np.ndarray] = []
    slot_chunks: list[np.ndarray] = []
    slot_rows: dict[int, int] = {int(s): 0 for s in config.active_slots}
    slot_sequences: dict[int, int] = {int(s): 0 for s in config.active_slots}
    cond_slot_rows: list[dict[str, Any]] = []
    t0 = time.time()

    pairing = None
    if config.mode == "per_pb":
        cap_by_slot = {
            int(s): int(config.sample_caps.get(int(s), config.sample_cap))
            for s in config.active_slots
            if (config.sample_caps is not None and int(s) in config.sample_caps)
            or config.sample_cap is not None
        }
        max_cap = max(cap_by_slot.values()) if cap_by_slot else None
        cache_path = Path(config.pairing_cache) if config.pairing_cache else (
            work / f"train_pairing_{config.pairing_method}_cap{max_cap}.npz"
        )
        if not cache_path.exists():
            build_pairings_cache(
                work,
                cache_path,
                sample_cap=max_cap,
                fill_to_cap=config.fill_to_cap,
                method=config.pairing_method,
            )
        pairing = np.load(cache_path)
        pbs = np.memmap(work / "train_pbs.f32", dtype=np.float32, mode="r", shape=(n_pb_total, n_genes))
        n_ctrl = (work / "control_pbs_all.f32").stat().st_size // (4 * n_genes)
        ctrl = np.memmap(work / "control_pbs_all.f32", dtype=np.float32, mode="r", shape=(n_ctrl, n_genes))

        for ci, row in enumerate(tr.itertuples()):
            cid = str(row.condition_id)
            cl = str(row.cell_line)
            pk = str(row.prior_pert_key)
            start = int(row.pb_start)
            mask = deg_mask_all[ci]
            idx = np.flatnonzero(mask)
            if len(idx) == 0:
                for slot in config.active_slots:
                    cond_slot_rows.append(
                        {
                            "condition_id": cid,
                            "cell_line": cl,
                            "slot": int(slot),
                            "n_rows": 0,
                            "n_sequences": 0,
                            "n_deg_mask": 0,
                        }
                    )
                continue
            t_idx_full = pairing[cid + "__t"].astype(np.int64)
            c_idx_full = pairing[cid + "__c"].astype(np.int64)
            if max_cap is not None and len(t_idx_full) < max_cap:
                raise RuntimeError(
                    f"Pairing cache has {len(t_idx_full)} pairs for {cid}, expected {max_cap}"
                )
            Y_all = np.asarray(pbs[start + t_idx_full][:, idx], dtype=np.float32)
            X_all = np.asarray(ctrl[c_idx_full][:, idx], dtype=np.float32)
            slots = _condition_slots_sciplex(
                cl,
                pk,
                delta_cell=delta_cell,
                delta_global=delta_global,
                delta_pert=delta_pert,
                cell_index=cell_index,
                pert_index=pert_index,
                active_slots=config.active_slots,
            )
            for slot, prior_full in slots:
                cap_s = cap_by_slot.get(int(slot))
                Y_s = Y_all if cap_s is None else Y_all[:cap_s]
                X_s = X_all if cap_s is None else X_all[:cap_s]
                prior_sel = prior_full[idx]
                x_base_sel = np.maximum(0.0, X_s + prior_sel[None, :]).astype(np.float32)
                delta_sel = (Y_s - x_base_sel).astype(np.float32)
                feats, xb, tgt, n_contrib = _rows_from_residual_batch(
                    delta_sel, x_base_sel, slot=slot, zero_policy=config.zero_policy
                )
                if len(feats) == 0:
                    cond_slot_rows.append(
                        {
                            "condition_id": cid,
                            "cell_line": cl,
                            "slot": int(slot),
                            "n_rows": 0,
                            "n_sequences": 0,
                            "n_deg_mask": int(len(idx)),
                        }
                    )
                    continue
                feat_chunks.append(feats)
                xb_chunks.append(xb)
                tgt_chunks.append(tgt)
                slot_chunks.append(np.full(len(feats), slot, dtype=np.uint8))
                slot_rows[slot] = slot_rows.get(slot, 0) + len(feats)
                slot_sequences[slot] = slot_sequences.get(slot, 0) + int(n_contrib)
                cond_slot_rows.append(
                    {
                        "condition_id": cid,
                        "cell_line": cl,
                        "slot": int(slot),
                        "n_rows": int(len(feats)),
                        "n_sequences": int(n_contrib),
                        "n_deg_mask": int(len(idx)),
                    }
                )
            if (ci + 1) % 100 == 0:
                print(
                    f"[sciplex3 dataset:{config.mode}] condition {ci + 1}/{len(tr)} {cid} "
                    f"rows={sum(slot_rows.values()) / 1e6:.2f}M ({time.time() - t0:.1f}s)",
                    flush=True,
                )
    elif config.mode == "condition_mean":
        pbs = np.memmap(work / "train_pbs.f32", dtype=np.float32, mode="r", shape=(n_pb_total, n_genes))
        n_ctrl = (work / "control_pbs_all.f32").stat().st_size // (4 * n_genes)
        ctrl = np.memmap(work / "control_pbs_all.f32", dtype=np.float32, mode="r", shape=(n_ctrl, n_genes))
        ctrl_mean_a_f64_by_cl: dict[str, np.ndarray] = {}
        for cl in sorted(set(tr["cell_line"].astype(str))):
            ctrl_idx = cs[f"half_a_idx_{cl}"]
            ctrl_mean_a_f64_by_cl[cl] = np.asarray(ctrl[ctrl_idx], dtype=np.float64).mean(axis=0)
        for ci, row in enumerate(tr.itertuples()):
            cid = str(row.condition_id)
            cl = str(row.cell_line)
            pk = str(row.prior_pert_key)
            start = int(row.pb_start)
            n = int(row.pb_count)
            mask = deg_mask_all[ci]
            idx = np.flatnonzero(mask)
            if len(idx) == 0:
                for slot in config.active_slots:
                    cond_slot_rows.append(
                        {
                            "condition_id": cid,
                            "cell_line": cl,
                            "slot": int(slot),
                            "n_rows": 0,
                            "n_sequences": 0,
                            "n_deg_mask": 0,
                        }
                    )
                continue
            ybar = np.asarray(pbs[start : start + n], dtype=np.float64).mean(axis=0)
            ctrl_mean = ctrl_mean_a_f64_by_cl[cl]
            slots = _condition_slots_sciplex(
                cl,
                pk,
                delta_cell=delta_cell,
                delta_global=delta_global,
                delta_pert=delta_pert,
                cell_index=cell_index,
                pert_index=pert_index,
                active_slots=config.active_slots,
            )
            for slot, prior_full in slots:
                x_base = np.maximum(0.0, ctrl_mean + prior_full.astype(np.float64)).astype(np.float32)
                delta = (ybar - x_base.astype(np.float64)).astype(np.float32)
                # Keep literal train-only prior behavior for all slots. Every train
                # prior_pert_key covers 4-12 conditions, so slot-1 residuals are
                # generally nonzero (only 17/260,983 slot-1 rows are exact zeros).
                sf = build_sequence_features(
                    delta,
                    x_base,
                    genes,
                    task_slot=slot,
                    responsive_mask=mask,
                    zero_policy=config.zero_policy,
                )
                if len(sf.gene_indices) == 0:
                    cond_slot_rows.append(
                        {
                            "condition_id": cid,
                            "cell_line": cl,
                            "slot": int(slot),
                            "n_rows": 0,
                            "n_sequences": 0,
                            "n_deg_mask": int(len(idx)),
                        }
                    )
                    continue
                feat_chunks.append(sf.feature_matrix.astype(np.float32, copy=False))
                xb_chunks.append(sf.x_base.astype(np.float32, copy=False))
                tgt_chunks.append(sf.delta_target.astype(np.float32, copy=False))
                slot_chunks.append(np.full(len(sf.gene_indices), slot, dtype=np.uint8))
                slot_rows[slot] = slot_rows.get(slot, 0) + len(sf.gene_indices)
                slot_sequences[slot] = slot_sequences.get(slot, 0) + 1
                cond_slot_rows.append(
                    {
                        "condition_id": cid,
                        "cell_line": cl,
                        "slot": int(slot),
                        "n_rows": int(len(sf.gene_indices)),
                        "n_sequences": 1,
                        "n_deg_mask": int(len(idx)),
                    }
                )
            if (ci + 1) % 200 == 0:
                print(
                    f"[sciplex3 dataset:condition_mean] condition {ci + 1}/{len(tr)} {cid} "
                    f"rows={sum(slot_rows.values()) / 1e6:.2f}M ({time.time() - t0:.1f}s)",
                    flush=True,
                )
    else:
        raise ValueError(f"Unknown dataset mode: {config.mode!r}")

    if feat_chunks:
        features = np.concatenate(feat_chunks, axis=0).astype(np.float32, copy=False)
        x_base_arr = np.concatenate(xb_chunks, axis=0).astype(np.float32, copy=False)
        target_arr = np.concatenate(tgt_chunks, axis=0).astype(np.float32, copy=False)
        slot_arr = np.concatenate(slot_chunks, axis=0).astype(np.uint8, copy=False)
    else:
        features = np.zeros((0, 12), dtype=np.float32)
        x_base_arr = np.zeros((0,), dtype=np.float32)
        target_arr = np.zeros((0,), dtype=np.float32)
        slot_arr = np.zeros((0,), dtype=np.uint8)
    del feat_chunks, xb_chunks, tgt_chunks, slot_chunks

    n_rows = int(len(features))
    np.save(out / "features.npy", features)
    np.save(out / "x_base.npy", x_base_arr)
    np.save(out / "target.npy", target_arr)
    np.save(out / "slot.npy", slot_arr)
    pd.DataFrame(cond_slot_rows).to_parquet(out / "condition_slot_rows.parquet", index=False)

    nonzero_slots = {
        str(k): int(v) for k, v in sorted(slot_rows.items()) if v > 0
    }
    meta = {
        "dataset": "sciplex3",
        "mode": config.mode,
        "sample_cap": int(config.sample_cap) if config.sample_cap is not None else None,
        "sample_caps": (
            {str(k): int(v) for k, v in sorted(config.sample_caps.items())}
            if config.sample_caps is not None
            else None
        ),
        "fill_to_cap": bool(config.fill_to_cap),
        "pairing_method": config.pairing_method,
        "pairing_cache": str(config.pairing_cache) if config.pairing_cache else "",
        "zero_policy": config.zero_policy,
        "active_slots": [int(s) for s in config.active_slots],
        "deg_threshold": float(config.deg_threshold),
        "seed": int(seed),
        "n_rows": n_rows,
        "n_features": 12,
        "slot_rows": nonzero_slots,
        "slot_row_fractions": {
            str(k): float(v / n_rows) if n_rows else 0.0 for k, v in nonzero_slots.items()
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
    parser.add_argument("--sample-cap", type=int, default=27)
    parser.add_argument(
        "--sample-caps",
        type=str,
        default="",
        help="Optional per-slot caps, e.g. '0:26,1:26,2:27,7:27' (overrides --sample-cap per slot).",
    )
    parser.add_argument("--pairing-method", choices=("ot", "random"), default="ot")
    parser.add_argument("--pairing-cache", type=Path, default=None)
    parser.add_argument("--zero-policy", choices=("drop", "up", "down"), default="drop")
    parser.add_argument("--seed", type=int, default=20261201)
    args = parser.parse_args(argv)
    sample_caps = None
    if args.sample_caps.strip():
        sample_caps = {}
        for part in args.sample_caps.split(","):
            k, _, v = part.partition(":")
            sample_caps[int(k)] = int(v)
    cfg = SciplexDatasetConfig(
        mode=args.mode,
        sample_cap=args.sample_cap,
        sample_caps=sample_caps,
        pairing_method=args.pairing_method,
        pairing_cache=str(args.pairing_cache) if args.pairing_cache else None,
        zero_policy=args.zero_policy,
    )
    meta = build_training_dataset(args.work_dir, args.out_dir, config=cfg, seed=args.seed)
    print(
        json.dumps(
            {
                k: meta[k]
                for k in ("mode", "n_rows", "slot_row_fractions", "x_base_mean", "target_abs_mean", "wall_seconds")
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    import sys

    sys.exit(main())
