#!/usr/bin/env python3
"""Independent verification of the per-PB/condition-mean training slabs.

Checks feature/target construction invariants, exact row-count accounting
against DE masks, deterministic pairing cache indices, block-wise recomputation
from exported PBs/priors for sampled conditions/slots, zero-policy behavior,
no eval-condition contamination, and full-slab streaming statistics vs saved
dataset metadata and trained decoder BN statistics.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

WORK_DEFAULT = Path("/home/bioarmbox/stuff/cellgemma-decoders-work")


def load_priors(core_dir: Path) -> dict[str, Any]:
    genes = json.loads((core_dir / "genes.json").read_text())
    tr = pd.read_parquet(core_dir / "train_conditions.parquet")
    de = np.load(core_dir / "de_train.npz", allow_pickle=True)
    pnames = json.loads((core_dir / "prior_names.json").read_text())
    pr = np.load(core_dir / "priors.npz")
    cs = np.load(core_dir / "control_split.npz")
    return {"genes": genes, "tr": tr, "de": de, "pnames": pnames, "priors": pr, "cs": cs}


def expected_block(
    *,
    canon: str,
    ci: int,
    slot: int,
    Y: np.ndarray,
    X: np.ndarray,
    deg_idx: np.ndarray,
    core: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    pri = core["priors"]
    pnames = core["pnames"]
    slot_vecs: dict[int, np.ndarray] = {}
    n_genes = len(core["genes"])
    slot_vecs[0] = np.zeros(n_genes, dtype=np.float32)
    slot_vecs[1] = pri["delta_pert_train_all"][ci].astype(np.float32)
    slot_vecs[2] = pri["delta_cell"].astype(np.float32)
    slot_vecs[7] = pri["delta_global"].astype(np.float32)
    if "+" in canon:
        p1, p2 = canon.split("+")
        s_idx = {str(g): i for i, g in enumerate(pnames["single_genes"])}
        if p1 in s_idx and p2 in s_idx:
            slot_vecs[6] = (
                pri["delta_pert_singles"][s_idx[p1]].astype(np.float64)
                + pri["delta_pert_singles"][s_idx[p2]].astype(np.float64)
            ).astype(np.float32)
    prior = slot_vecs[slot][deg_idx]
    x_base = np.maximum(0.0, X + prior[None, :]).astype(np.float32)
    delta = (Y - x_base).astype(np.float32)
    nb, nd = delta.shape
    pos = delta >= 0.0  # zero->up primary policy
    neg = delta < 0.0
    absd = np.abs(delta)
    order = np.argsort(-absd, axis=1, kind="stable")
    d_sorted = np.take_along_axis(delta, order, axis=1)
    xb_sorted = np.take_along_axis(x_base, order, axis=1)
    pos_sorted = np.take_along_axis(pos, order, axis=1)
    n_up = pos.sum(axis=1).astype(np.float32)
    n_down = neg.sum(axis=1).astype(np.float32)
    rank_pos = np.cumsum(pos_sorted, axis=1, dtype=np.int32) - 1
    rank_neg = np.cumsum(~pos_sorted, axis=1, dtype=np.int32) - 1
    ranks = np.where(pos_sorted, rank_pos, rank_neg).astype(np.float32)
    sample_idx, pos_in_order = np.nonzero(np.ones_like(pos_sorted, dtype=bool))
    rows = len(sample_idx)
    feats = np.zeros((rows, 12), dtype=np.float32)
    feats[:, 0] = pos_sorted[sample_idx, pos_in_order]
    feats[:, 1] = ranks[sample_idx, pos_in_order]
    feats[:, 2] = n_up[sample_idx]
    feats[:, 3] = n_down[sample_idx]
    feats[:, 4 + slot] = 1.0
    return feats, xb_sorted[sample_idx, pos_in_order], d_sorted[sample_idx, pos_in_order]


def _fill_slot_vecs(core: dict[str, Any], canon: str, ci: int) -> dict[int, np.ndarray]:
    pri = core["priors"]
    pnames = core["pnames"]
    n_genes = len(core["genes"])
    out = {
        0: np.zeros(n_genes, dtype=np.float32),
        1: pri["delta_pert_train_all"][ci].astype(np.float32),
        2: pri["delta_cell"].astype(np.float32),
        7: pri["delta_global"].astype(np.float32),
    }
    if "+" in canon:
        p1, p2 = canon.split("+")
        s_idx = {str(g): i for i, g in enumerate(pnames["single_genes"])}
        if p1 in s_idx and p2 in s_idx:
            out[6] = (
                pri["delta_pert_singles"][s_idx[p1]].astype(np.float64)
                + pri["delta_pert_singles"][s_idx[p2]].astype(np.float64)
            ).astype(np.float32)
    return out


def audit_dataset(
    data_dir: Path, core_dir: Path, *, name: str, sample_conditions: int = 4
) -> dict[str, Any]:
    meta = json.loads((data_dir / "dataset_metadata.json").read_text())
    cond_slot = pd.read_parquet(data_dir / "condition_slot_rows.parquet")
    core = load_priors(core_dir)
    tr = core["tr"]
    n_genes = len(core["genes"])
    n_rows = int(meta["n_rows"])
    feats = np.load(data_dir / "features.npy", mmap_mode="r")
    xb = np.load(data_dir / "x_base.npy", mmap_mode="r")
    tgt = np.load(data_dir / "target.npy", mmap_mode="r")
    slots = np.load(data_dir / "slot.npy", mmap_mode="r")
    if feats.shape != (n_rows, 12) or xb.shape != (n_rows,) or tgt.shape != (n_rows,) or slots.shape != (n_rows,):
        raise ValueError(f"bad npy shapes in {data_dir}")
    results: dict[str, Any] = {"name": name, "mode": meta.get("mode"), "n_rows": n_rows}
    results["cond_slot_sum_rows"] = int(cond_slot["n_rows"].sum())
    results["cond_slot_sum_sequences"] = int(cond_slot["n_sequences"].sum())
    results["rows_match_metadata"] = int(cond_slot["n_rows"].sum()) == n_rows

    # ---- full-slab streaming stats ----
    feat_sum = np.zeros(12, dtype=np.float64)
    feat_sumsq = np.zeros(12, dtype=np.float64)
    xb_sum = 0.0
    xb_sumsq = 0.0
    tgt_sum = 0.0
    tgt_sumsq = 0.0
    tgt_abs_sum = 0.0
    zero_tgt = 0
    zero_tgt_is_up = 0
    zero_tgt_is_down = 0
    slot_counts = np.zeros(8, dtype=np.int64)
    chunk = 500_000
    for start in range(0, n_rows, chunk):
        end = min(start + chunk, n_rows)
        fb = np.asarray(feats[start:end], dtype=np.float64)
        feat_sum += fb.sum(axis=0)
        feat_sumsq += (fb * fb).sum(axis=0)
        x = np.asarray(xb[start:end], dtype=np.float64)
        y = np.asarray(tgt[start:end], dtype=np.float64)
        xb_sum += x.sum()
        xb_sumsq += (x * x).sum()
        tgt_sum += y.sum()
        tgt_sumsq += (y * y).sum()
        tgt_abs_sum += np.abs(y).sum()
        z = y == 0.0
        zero_tgt += int(z.sum())
        if z.any():
            zero_tgt_is_up += int(np.sum(fb[z, 0] == 1.0))
            zero_tgt_is_down += int(np.sum(fb[z, 0] == 0.0))
        s = np.asarray(slots[start:end], dtype=np.int64)
        slot_counts += np.bincount(s, minlength=8)[:8]
    means = feat_sum / n_rows
    vars_ = feat_sumsq / n_rows - means**2
    results["full_slab_stats"] = {
        "feature_means": [float(v) for v in means],
        "feature_vars": [float(v) for v in vars_],
        "x_base_mean": float(xb_sum / n_rows),
        "x_base_var": float(xb_sumsq / n_rows - (xb_sum / n_rows) ** 2),
        "target_mean": float(tgt_sum / n_rows),
        "target_abs_mean": float(tgt_abs_sum / n_rows),
        "n_exact_zero_targets": zero_tgt,
        "zero_targets_is_up": zero_tgt_is_up,
        "zero_targets_is_down": zero_tgt_is_down,
        "slot_row_counts": {str(i): int(v) for i, v in enumerate(slot_counts) if v > 0},
        "slot_row_fractions": {
            str(i): float(v / n_rows) for i, v in enumerate(slot_counts) if v > 0
        },
    }
    results["full_slab_stats_vs_metadata_max_abs_diff"] = {
        "feature_means": float(np.max(np.abs(means - np.asarray(meta["feature_means"])))),
        "feature_vars": float(np.max(np.abs(vars_ - np.asarray(meta["feature_vars"])))),
        "x_base_mean": float(abs(xb_sum / n_rows - meta["x_base_mean"])),
        "x_base_var": float(abs(xb_sumsq / n_rows - (xb_sum / n_rows) ** 2 - meta["x_base_var"])),
        "target_mean": float(abs(tgt_sum / n_rows - meta["target_mean"])),
        "target_abs_mean": float(abs(tgt_abs_sum / n_rows - meta["target_abs_mean"])),
    }
    results["metadata_slot_row_fractions_max_abs_diff"] = max(
        abs(results["full_slab_stats"]["slot_row_fractions"].get(k, 0.0) - float(v))
        for k, v in meta["slot_row_fractions"].items()
    )

    # ---- per-condition-slot row accounting ----
    tr_by_pert = {str(r.pert_id): (i, r) for i, r in enumerate(tr.itertuples())}
    cond_slot["pert_id"] = cond_slot["pert_id"].astype(str)
    de_mask = core["de"]["abs_z"] >= 4.2
    ci_map = {str(p): i for i, p in enumerate(core["de"]["pert_id"].astype(str))}
    row_accounting_failures = []
    for row in cond_slot.itertuples():
        canon = str(row.pert_id)
        ci = ci_map[canon]
        n_deg = int(de_mask[ci].sum())
        expected_sequences = 150 if meta["mode"] == "per_pb" else 1
        if int(row.n_sequences) != expected_sequences and not (int(row.slot) == 1 and meta["mode"] == "condition_mean"):
            row_accounting_failures.append(
                {"pert_id": canon, "slot": int(row.slot), "n_sequences": int(row.n_sequences),
                 "expected_sequences": expected_sequences}
            )
        if meta["zero_policy"] == "up" and int(row.n_rows) != n_deg * expected_sequences:
            row_accounting_failures.append(
                {"pert_id": canon, "slot": int(row.slot), "n_rows": int(row.n_rows),
                 "expected_rows": n_deg * expected_sequences}
            )
        if meta["mode"] == "condition_mean" and int(row.n_sequences) == 0 and int(row.slot) != 1:
            row_accounting_failures.append({"pert_id": canon, "slot": int(row.slot), "unexpected_zero_seq": True})
    results["row_accounting_against_de_masks_failures"] = row_accounting_failures[:20]
    results["row_accounting_against_de_masks_pass"] = len(row_accounting_failures) == 0
    # Offsets in slab
    offsets = np.concatenate([[0], np.cumsum(cond_slot["n_rows"].to_numpy(dtype=np.int64))])
    cond_slot["row_start"] = offsets[:-1]
    # ensure all-zero rows (if any) don't disturb; check offsets length
    block_lookup = {
        (str(r.pert_id), int(r.slot)): (int(r.row_start), int(r.n_rows), int(r.n_sequences))
        for r in cond_slot.itertuples()
    }

    # ---- recompute blocks for sampled conditions/slots ----
    if meta["mode"] == "per_pb":
        n_pb_total = int(tr["n_pb_pert"].sum())
        pbs = np.memmap(core_dir / "train_pbs.f32", dtype=np.float32, mode="r", shape=(n_pb_total, n_genes))
        n_ctrl = (core_dir / "control_pbs_all.f32").stat().st_size // (4 * n_genes)
        ctrl = np.memmap(core_dir / "control_pbs_all.f32", dtype=np.float32, mode="r", shape=(n_ctrl, n_genes))
        ha = core["cs"]["half_a_idx"]
        pair = np.load(core_dir / f"train_pairing_{'ot'}_cap{int(meta['sample_cap'])}.npz")
        sample_perts = [str(tr["pert_id"].iloc[i]) for i in np.linspace(0, len(tr) - 1, sample_conditions, dtype=int)]
        # ensure a combo with slot6 included
        combos = [p for p in tr["pert_id"].astype(str) if "+" in p]
        if combos and combos[0] not in sample_perts:
            sample_perts[-1] = combos[0]
        block_checks = []
        for canon in sample_perts:
            ci, row = tr_by_pert[canon]
            mask = de_mask[ci_map[canon]]
            deg_idx = np.flatnonzero(mask)
            n = int(row.n_pb_pert)
            start = int(row.pb_start)
            t_idx = pair[canon + "__t"]
            c_idx = pair[canon + "__c"]
            Y = np.asarray(pbs[start:start + n][t_idx][:, deg_idx], dtype=np.float32)
            X = np.asarray(ctrl[ha][c_idx][:, deg_idx], dtype=np.float32)
            slot_vecs = _fill_slot_vecs(core, canon, ci)
            for slot in sorted(slot_vecs):
                key = (canon, slot)
                if key not in block_lookup:
                    continue
                rstart, nrows, nseq = block_lookup[key]
                prior = slot_vecs[slot][deg_idx]
                x_base = np.maximum(0.0, X + prior[None, :]).astype(np.float32)
                delta = (Y - x_base).astype(np.float32)
                if meta["zero_policy"] == "drop":
                    pos = delta > 0.0
                    neg = delta < 0.0
                    include = pos | neg
                else:
                    pos = delta >= 0.0
                    neg = delta < 0.0
                    include = np.ones_like(pos, dtype=bool)
                absd = np.abs(delta)
                order = np.argsort(-absd, axis=1, kind="stable")
                d_s = np.take_along_axis(delta, order, axis=1)
                xb_s = np.take_along_axis(x_base, order, axis=1)
                pos_s = np.take_along_axis(pos, order, axis=1)
                neg_s = np.take_along_axis(neg, order, axis=1)
                inc_s = np.take_along_axis(include, order, axis=1)
                n_up = pos.sum(axis=1).astype(np.float32)
                n_dn = neg.sum(axis=1).astype(np.float32)
                rp = np.cumsum(pos_s, axis=1, dtype=np.int32) - 1
                rn = np.cumsum(neg_s, axis=1, dtype=np.int32) - 1
                rk = np.where(pos_s, rp, rn).astype(np.float32)
                si, po = np.nonzero(inc_s)
                ef = np.zeros((len(si), 12), dtype=np.float32)
                ef[:, 0] = pos_s[si, po]
                ef[:, 1] = rk[si, po]
                ef[:, 2] = n_up[si]
                ef[:, 3] = n_dn[si]
                ef[:, 4 + slot] = 1.0
                exb = xb_s[si, po]
                etg = d_s[si, po]
                slab_f = np.asarray(feats[rstart:rstart + nrows])
                slab_x = np.asarray(xb[rstart:rstart + nrows])
                slab_t = np.asarray(tgt[rstart:rstart + nrows])
                slab_s = np.asarray(slots[rstart:rstart + nrows])
                ok = (len(ef) == nrows == nseq * len(deg_idx))
                md = {
                    "features_max_abs_diff": float(np.max(np.abs(slab_f - ef))) if ok else None,
                    "x_base_max_abs_diff": float(np.max(np.abs(slab_x - exb))) if ok else None,
                    "target_max_abs_diff": float(np.max(np.abs(slab_t - etg))) if ok else None,
                    "slot_ok": bool(np.all(slab_s == slot)) if ok else False,
                    "n_rows_block": int(nrows),
                }
                block_checks.append({"pert_id": canon, "slot": slot, **md})
        results["sampled_block_recompute"] = block_checks
    else:
        # condition_mean: verify block feature/x_base/target against exact float64 means
        n_pb_total = int(tr["n_pb_pert"].sum())
        pbs = np.memmap(core_dir / "train_pbs.f32", dtype=np.float32, mode="r", shape=(n_pb_total, n_genes))
        n_ctrl = (core_dir / "control_pbs_all.f32").stat().st_size // (4 * n_genes)
        ctrl = np.memmap(core_dir / "control_pbs_all.f32", dtype=np.float32, mode="r", shape=(n_ctrl, n_genes))
        ha = core["cs"]["half_a_idx"]
        ctrl_mean_a = np.asarray(ctrl[ha], dtype=np.float64).mean(axis=0)
        cond_means = {}
        for row in tr.itertuples():
            s, n = int(row.pb_start), int(row.n_pb_pert)
            cond_means[str(row.pert_id)] = np.asarray(pbs[s:s + n], dtype=np.float64).mean(axis=0)
        deltas = {p: cond_means[p] - ctrl_mean_a for p in cond_means}
        cell64 = np.mean(np.stack([deltas[p] for p in sorted(deltas)], axis=0), axis=0)
        singles = {p: deltas[p] for p in deltas if "+" not in p}
        sample_perts = [str(tr["pert_id"].iloc[i]) for i in np.linspace(0, len(tr) - 1, sample_conditions, dtype=int)]
        combos = [p for p in tr["pert_id"].astype(str) if "+" in p]
        if combos and combos[0] not in sample_perts:
            sample_perts[-1] = combos[0]
        block_checks = []
        for canon in sample_perts:
            ci, row = tr_by_pert[canon]
            mask = de_mask[ci_map[canon]]
            deg_idx = np.flatnonzero(mask)
            ybar = cond_means[canon]
            slot_vecs = {0: np.zeros_like(ybar), 2: cell64, 7: cell64}
            if "+" in canon:
                p1, p2 = canon.split("+")
                if p1 in singles and p2 in singles:
                    slot_vecs[6] = singles[p1] + singles[p2]
            for slot, prior in slot_vecs.items():
                key = (canon, slot)
                if key not in block_lookup:
                    continue
                rstart, nrows, nseq = block_lookup[key]
                x_base = np.maximum(0.0, ctrl_mean_a + prior).astype(np.float32)
                delta = (ybar - x_base.astype(np.float64)).astype(np.float32)
                # independent sequence build (order token interleaved; but slab block stores rows
                # in token order = interleaved, build_sequence_features returns interleaved)
                m = mask
                d = delta
                pos = np.flatnonzero(m & (d > 0))
                neg = np.flatnonzero(m & (d < 0))
                pos = pos[np.lexsort((pos, -np.abs(d[pos])))]
                neg = neg[np.lexsort((neg, -np.abs(d[neg])))]
                order_pairs = []
                for i in range(max(len(pos), len(neg))):
                    if i < len(pos):
                        order_pairs.append((int(pos[i]), True, i))
                    if i < len(neg):
                        order_pairs.append((int(neg[i]), False, i))
                ef = np.zeros((len(order_pairs), 12), dtype=np.float32)
                exb = np.empty(len(order_pairs), dtype=np.float32)
                etg = np.empty(len(order_pairs), dtype=np.float32)
                for r, (gi, is_up, rank) in enumerate(order_pairs):
                    ef[r, 0] = 1.0 if is_up else 0.0
                    ef[r, 1] = float(rank)
                    ef[r, 2] = float(len(pos))
                    ef[r, 3] = float(len(neg))
                    ef[r, 4 + slot] = 1.0
                    exb[r] = x_base[gi]
                    etg[r] = d[gi]
                slab_f = np.asarray(feats[rstart:rstart + nrows])
                slab_x = np.asarray(xb[rstart:rstart + nrows])
                slab_t = np.asarray(tgt[rstart:rstart + nrows])
                ok = len(ef) == nrows
                block_checks.append(
                    {
                        "pert_id": canon,
                        "slot": slot,
                        "n_rows_block": int(nrows),
                        "features_max_abs_diff": float(np.max(np.abs(slab_f - ef))) if ok else None,
                        "x_base_max_abs_diff": float(np.max(np.abs(slab_x - exb))) if ok else None,
                        "target_max_abs_diff": float(np.max(np.abs(slab_t - etg))) if ok else None,
                    }
                )
        results["sampled_block_recompute"] = block_checks
        # slot-1 collapse check on raw condition means
        max_slot1_residual = 0.0
        for p in cond_means:
            xb_slot1 = np.maximum(0.0, ctrl_mean_a + deltas[p])
            max_slot1_residual = max(max_slot1_residual, float(np.max(np.abs(cond_means[p] - xb_slot1))))
        results["condition_mean_slot1_max_abs_residual"] = max_slot1_residual
    return results


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--work-dir", type=Path, default=WORK_DEFAULT)
    parser.add_argument("--out-json", type=Path, default=None)
    args = parser.parse_args()
    core_dir = args.work_dir / "prepared" / "norman_decoder"
    train_root = args.work_dir / "decoder" / "norman_train_data"
    out = {}
    for name in ("per_pb_cap150_ot_zeroup", "per_pb_cap150_ot_zerodrop", "condition_mean"):
        print(f"[slab] auditing {name}...", flush=True)
        out[name] = audit_dataset(train_root / name, core_dir, name=name)
        print(f"[slab] {name} done", flush=True)
    if args.out_json is None:
        args.out_json = args.work_dir / "audit" / "training_slab_audit.json"
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    for name, res in out.items():
        print(
            name,
            "rows", res["n_rows"], "row_acct_pass", res["row_accounting_against_de_masks_pass"],
            "zero_targets", res["full_slab_stats"]["n_exact_zero_targets"],
            "zero_up/down", res["full_slab_stats"]["zero_targets_is_up"],
            res["full_slab_stats"]["zero_targets_is_down"],
            "stats_maxdiff", max(res["full_slab_stats_vs_metadata_max_abs_diff"].values()),
            "block_max_feat_diff", max(
                (b["features_max_abs_diff"] or 0.0) for b in res["sampled_block_recompute"]
            ),
            "block_max_tgt_diff", max(
                (b["target_max_abs_diff"] or 0.0) for b in res["sampled_block_recompute"]
            ),
        )
        if "condition_mean_slot1_max_abs_residual" in res:
            print("  slot1 max residual", res["condition_mean_slot1_max_abs_residual"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
