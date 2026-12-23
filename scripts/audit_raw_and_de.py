#!/usr/bin/env python3
"""Raw-data, extraction-parity, prior/bundle, and DE spot-check audit.

- Hashes raw GEO files against recorded metadata.
- Checks raw barcode/label/cell counts and reproduces build_norman's
  micro-pseudobulk grouping for controls + sampled conditions from raw counts.
- Verifies exported .f32 PB arrays reproduce prepared EvalBundle means/priors
  to the claimed precision.
- Independently recomputes Wilcoxon |z| with scipy rankdata (no reproduction
  helper) for sampled train/eval conditions and compares saved DE masks.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

sys.dont_write_bytecode = True
REPRO = "/home/bioarmbox/stuff/cellgemma-reproduction"
if REPRO not in sys.path:
    sys.path.insert(0, REPRO)

WORK_DEFAULT = Path("/home/bioarmbox/stuff/cellgemma-decoders-work")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def scipy_wilcoxon_abs_z(treated: np.ndarray, control: np.ndarray, block: int = 2048) -> np.ndarray:
    """Independent tie-corrected two-sided Mann-Whitney |z| using scipy rankdata."""
    t = np.asarray(treated, dtype=np.float64)
    c = np.asarray(control, dtype=np.float64)
    n1, n2, g = len(t), len(c), t.shape[1]
    n = n1 + n2
    z = np.zeros(g, dtype=np.float64)
    comb = np.vstack([t, c])
    for s in range(0, g, block):
        e = min(s + block, g)
        blk = comb[:, s:e]
        active = blk.max(axis=0) > blk.min(axis=0)
        if not np.any(active):
            continue
        b = blk[:, active]
        r = rankdata(b, axis=0, method="average")
        u1 = r[:n1].sum(axis=0) - 0.5 * n1 * (n1 + 1.0)
        centered = r - 0.5 * (n + 1.0)
        ssq = (centered * centered).sum(axis=0)
        var_u = (n1 * n2 / (n * (n - 1.0))) * ssq
        out = np.zeros(int(active.sum()), dtype=np.float64)
        ok = var_u > 1e-12
        out[ok] = np.abs(u1[ok] - 0.5 * n1 * n2) / np.sqrt(var_u[ok])
        zz = np.zeros(e - s, dtype=np.float64)
        zz[active] = out
        z[s:e] = zz
    return z


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--work-dir", type=Path, default=WORK_DEFAULT)
    parser.add_argument("--out-json", type=Path, default=None)
    args = parser.parse_args()
    work = args.work_dir
    core_dir = work / "prepared" / "norman_decoder"
    raw_dir = work / "raw" / "norman_2019"
    t0 = time.time()
    out: dict = {}

    # ---- hashes/counts raw files ----
    # raw files metadata in environment_versions.json or prepared_norman_metadata
    env = json.loads(Path("/home/bioarmbox/stuff/cellgemma-decoders-audit/reports/results/environment_versions.json").read_text())
    raw_expected = env["raw_norman_files"]
    raw_info = {}
    for fname, rec in raw_expected.items():
        p = raw_dir / fname
        actual_sha = sha256_file(p)
        raw_info[fname] = {
            "bytes": p.stat().st_size,
            "bytes_match": p.stat().st_size == rec["bytes"],
            "sha256": actual_sha,
            "sha256_match": actual_sha == rec["sha256"],
        }
    out["raw_files"] = raw_info

    # small metadata files: genes, barcodes, identities
    with gzip.open(raw_dir / "GSE133344_filtered_genes.tsv.gz", "rt") as fh:
        gene_lines = [line.rstrip("\n") for line in fh if line.strip()]
    with gzip.open(raw_dir / "GSE133344_filtered_barcodes.tsv.gz", "rt") as fh:
        barcodes = [line.strip() for line in fh if line.strip()]
    with gzip.open(raw_dir / "GSE133344_filtered_cell_identities.csv.gz", "rt") as fh:
        reader = csv.DictReader(fh)
        cols = reader.fieldnames
        rows = list(reader)
    out["raw_small_files"] = {
        "n_genes_lines": len(gene_lines),
        "first_gene_fields": gene_lines[0].split("\t"),
        "n_barcodes": len(barcodes),
        "identity_columns": cols,
        "n_identity_rows": len(rows),
    }

    # ---- load raw matrix via reproduction loader (reference for parsing) ----
    from cellgemma_benchmark.data.builders.common import resolve_decoder_vocab_and_kg, stable_seed
    from cellgemma_benchmark.data.builders.genetic import (
        _load_norman_matrix,
        _micro_pseudobulks_compact,
        _scatter_to_vocab,
    )
    from cellgemma_benchmark.preprocessing import disjoint_control_split
    from cellgemma_benchmark.router import CellGemmaSplitRouter

    genes = json.loads((core_dir / "genes.json").read_text())
    n_genes = len(genes)
    dec_genes, _hf, _kg = resolve_decoder_vocab_and_kg("norman", "/home/bioarmbox/models/cellgemma/weights", need_kg=False)
    out["genes_equal_official_vocab"] = dec_genes == genes
    t_load = time.time()
    X_sub, src_idx, dst_idx, pert_labels, sym_to_ensg, source_info = _load_norman_matrix(raw_dir, dec_genes)
    out["raw_load_seconds"] = time.time() - t_load
    out["raw_loaded"] = {
        "n_cells": int(X_sub.shape[0]),
        "n_src_genes": int(X_sub.shape[1]),
        "n_vocab_genes": int(n_genes),
        "n_dst_idx": int(len(dst_idx)),
        "source_info": source_info,
    }
    ctrl_mask = np.char.lower(pert_labels) == "unperturbed"
    ctrl_idx = np.flatnonzero(ctrl_mask)
    out["raw_label_counts"] = {
        "n_labeled_cells": int(len(pert_labels)),
        "n_control_cells": int(len(ctrl_idx)),
        "n_noncontrol_cells": int((~ctrl_mask).sum()),
        "n_unique_noncontrol_labels": int(len(set(pert_labels[~ctrl_mask].astype(str)))),
    }

    # per-condition raw cell counts vs exported parquet
    tr_df = pd.read_parquet(core_dir / "train_conditions.parquet")
    ev_df = pd.read_parquet(core_dir / "eval_conditions.parquet")
    raw_counts: dict[str, int] = {}
    for lab in pert_labels[~ctrl_mask]:
        raw_counts[str(lab)] = raw_counts.get(str(lab), 0) + 1
    cell_count_mismatch = []
    for df, name in ((tr_df, "train"), (ev_df, "eval")):
        for row in df.itertuples():
            if raw_counts.get(str(row.pert_id)) != int(row.n_cells_pert):
                cell_count_mismatch.append(
                    {"name": name, "pert_id": str(row.pert_id), "parquet": int(row.n_cells_pert),
                     "raw": raw_counts.get(str(row.pert_id))}
                )
    out["condition_cell_counts"] = {
        "train_cells_sum_parquet": int(tr_df["n_cells_pert"].sum()),
        "eval_cells_sum_parquet": int(ev_df["n_cells_pert"].sum()),
        "total_noncontrol_sum": int(tr_df["n_cells_pert"].sum() + ev_df["n_cells_pert"].sum()),
        "mismatches": cell_count_mismatch,
    }
    out["pb_count_equals_floor_cells_div_k"] = bool(
        np.all((tr_df["n_cells_pert"].to_numpy() // 3) == tr_df["n_pb_pert"].to_numpy())
        and np.all((ev_df["n_cells_pert"].to_numpy() // 3) == ev_df["n_pb_pert"].to_numpy())
    )

    # ---- controls from raw: compare saved control_pbs_all.f32 bitwise ----
    t_pb = time.time()
    ctrl_pbs_comp = _micro_pseudobulks_compact(
        X_sub, ctrl_idx, k=3, target_sum=12441.0,
        seed=stable_seed("norman", "pb_ctrl", base=20261201), min_groups=4,
    )
    ctrl_full = _scatter_to_vocab(ctrl_pbs_comp, dst_idx, n_genes).astype(np.float32, copy=False)
    saved_ctrl = np.fromfile(core_dir / "control_pbs_all.f32", dtype=np.float32).reshape(-1, n_genes)
    out["control_pbs_raw_check"] = {
        "shape": list(ctrl_full.shape),
        "saved_shape": list(saved_ctrl.shape),
        "bitwise_equal": bool(np.array_equal(ctrl_full, saved_ctrl)),
        "max_abs_diff": float(np.max(np.abs(ctrl_full - saved_ctrl))),
        "seconds": time.time() - t_pb,
    }
    # independent manual pseudobulk recompute for first control PB from raw compact matrix
    n_tot = len(ctrl_idx)
    n_groups = n_tot // 3
    rng = np.random.default_rng(stable_seed("norman", "pb_ctrl", base=20261201))
    chosen = ctrl_idx[rng.permutation(n_tot)[: n_groups * 3]]
    manual_rows = []
    for g in (0, n_groups - 1):
        sub = np.asarray(X_sub[chosen[g * 3:(g + 1) * 3]].toarray(), dtype=np.float32)
        blk = sub.sum(axis=0, dtype=np.float32)
        s = float(blk.sum())
        if s > 0:
            blk *= np.float32(12441.0 / s)
        np.log1p(blk, out=blk)
        manual_rows.append(float(np.max(np.abs(blk - ctrl_pbs_comp[g]))))
    out["control_pbs_manual_loop_max_abs_diff"] = float(max(manual_rows))

    # disjoint half split exact from rng permutation
    half_a, half_b = disjoint_control_split(
        ctrl_pbs_comp, seed=stable_seed("norman", "dj_ctrl", base=20261201)
    )
    cs = np.load(core_dir / "control_split.npz")
    ha, hb = cs["half_a_idx"], cs["half_b_idx"]
    perm = np.random.default_rng(stable_seed("norman", "dj_ctrl", base=20261201)).permutation(len(ctrl_pbs_comp))
    mid = len(ctrl_pbs_comp) // 2
    out["control_split_raw_check"] = {
        "half_a_matches": bool(np.array_equal(ctrl_pbs_comp[perm[:mid]], half_a)),
        "half_b_matches": bool(np.array_equal(ctrl_pbs_comp[perm[mid:]], half_b)),
        "stored_idx_matches_perm": bool(np.array_equal(ha, perm[:mid]) and np.array_equal(hb, perm[mid:])),
        "overlap": int(len(np.intersect1d(ha, hb))),
        "ctrl_mean_a_max_abs_diff_vs_npz": float(
            np.max(np.abs(_scatter_to_vocab(half_a.mean(axis=0), dst_idx, n_genes).astype(np.float32) - cs["ctrl_mean_a"]))
        ),
        "ctrl_mean_b_max_abs_diff_vs_npz": float(
            np.max(np.abs(_scatter_to_vocab(half_b.mean(axis=0), dst_idx, n_genes).astype(np.float32) - cs["ctrl_mean_b"]))
        ),
    }

    # ---- sampled condition PBs from raw vs saved arrays ----
    router = CellGemmaSplitRouter(None)
    train_pbs = np.memmap(core_dir / "train_pbs.f32", dtype=np.float32, mode="r",
                          shape=(int(tr_df["n_pb_pert"].sum()), n_genes))
    eval_pbs = np.memmap(core_dir / "eval_pbs.f32", dtype=np.float32, mode="r",
                         shape=(int(ev_df["n_pb_pert"].sum()), n_genes))
    by_label: dict[str, list[int]] = {}
    for i in np.flatnonzero(~ctrl_mask):
        by_label.setdefault(str(pert_labels[i]), []).append(int(i))
    sample_train = [str(tr_df["pert_id"].iloc[0]), str(tr_df[tr_df["pert_id"].str.contains(r"\+")]["pert_id"].iloc[0]),
                    str(tr_df["pert_id"].iloc[-1])]
    sample_eval = []
    for sp in ("both_genes_seen", "one_gene_seen", "both_genes_unseen"):
        sample_eval.append(str(ev_df[ev_df["split"] == sp]["pert_id"].iloc[0]))
    pb_raw_checks = []
    for canon in sorted(set(sample_train + sample_eval)):
        row = None
        which = None
        m = tr_df[tr_df["pert_id"] == canon]
        if len(m):
            row, which, arr = m.iloc[0], "train", train_pbs
        else:
            row = ev_df[ev_df["pert_id"] == canon].iloc[0]
            which, arr = "eval", eval_pbs
        idx_arr = np.asarray(by_label[canon], dtype=np.int64)
        asgn = router.route_genetic("norman", perturbation=canon)
        c_seed = stable_seed("norman", asgn.split_name, canon, base=20261201)
        pbs_comp = _micro_pseudobulks_compact(
            X_sub, idx_arr, k=3, target_sum=12441.0, seed=c_seed, min_groups=3
        )
        pbs_full = _scatter_to_vocab(pbs_comp, dst_idx, n_genes).astype(np.float32, copy=False)
        saved = np.asarray(arr[int(row.pb_start):int(row.pb_start) + int(row.pb_count)])
        pb_raw_checks.append(
            {
                "pert_id": canon,
                "which": which,
                "n_pbs": int(len(pbs_full)),
                "bitwise_equal_saved": bool(np.array_equal(pbs_full, saved)),
                "max_abs_diff": float(np.max(np.abs(pbs_full - saved))),
                "route_role": asgn.role,
                "route_split_name": asgn.split_name,
            }
        )
    out["condition_pbs_raw_check"] = pb_raw_checks

    # ---- exact extraction priors/eval means vs prepared bundles ----
    pri = np.load(core_dir / "priors.npz")
    ev_means = {}
    for row in ev_df.itertuples():
        s, n = int(row.pb_start), int(row.pb_count)
        ev_means[str(row.pert_id)] = np.asarray(eval_pbs[s:s + n], dtype=np.float32).mean(axis=0)
    tr_means = {}
    for row in tr_df.itertuples():
        s, n = int(row.pb_start), int(row.pb_count)
        tr_means[str(row.pert_id)] = np.asarray(train_pbs[s:s + n], dtype=np.float32).mean(axis=0)
    ctrl_mean_b = cs["ctrl_mean_b"]
    bundle_exact = {}
    for split in ("both_genes_seen", "one_gene_seen", "both_genes_unseen"):
        bdir = work / "prepared" / "norman" / split
        arr = np.load(bdir / "arrays.npz")
        meta = json.loads((bdir / "metadata.json").read_text())
        conds = pd.read_parquet(bdir / "conditions.parquet")
        max_t = 0.0
        max_p = 0.0
        max_c = 0.0
        for i, cid in enumerate(conds["condition_id"].astype(str)):
            canon = cid.split("|")[-1]
            max_t = max(max_t, float(np.max(np.abs(ev_means[canon] - arr["true_treated_mean"][i]))))
            max_c = max(max_c, float(np.max(np.abs(ctrl_mean_b - arr["true_ctrl_mean"][i]))))
            if meta["prior_mode"] == "additive":
                p1, p2 = sorted(canon.split("+"))
                d1 = (tr_means[p1].astype(np.float64) - cs["ctrl_mean_a"].astype(np.float64)).astype(np.float32)
                d2 = (tr_means[p2].astype(np.float64) - cs["ctrl_mean_a"].astype(np.float64)).astype(np.float32)
                p_vec = d1 + d2
            else:
                p_vec = pri["delta_cell"]
            max_p = max(max_p, float(np.max(np.abs(p_vec.astype(np.float32) - arr["prior_delta"][i]))))
        bundle_exact[split] = {
            "max_abs_true_treated_mean_diff": max_t,
            "max_abs_true_ctrl_mean_diff": max_c,
            "max_abs_prior_delta_diff": max_p,
        }
    out["extraction_vs_bundle_exact"] = bundle_exact

    # recompute priors from exported PBs as extraction did (float32 chains)
    tr_deltas32 = {
        p: (tr_means[p].astype(np.float64) - cs["ctrl_mean_a"].astype(np.float64)).astype(np.float32)
        for p in tr_means
    }
    delta_cell_rec = np.mean(np.stack([tr_deltas32[p] for p in sorted(tr_deltas32)]), axis=0).astype(np.float32)
    out["prior_recompute_from_export"] = {
        "delta_cell_max_abs_diff": float(np.max(np.abs(delta_cell_rec - pri["delta_cell"]))),
        "delta_cell_equals_hlobal": bool(np.array_equal(pri["delta_cell"], pri["delta_global"])),
    }

    # ---- independent DE recomputation (scipy rankdata) for sampled conditions ----
    de_tr = np.load(core_dir / "de_train.npz", allow_pickle=True)
    de_ev = np.load(core_dir / "de_eval.npz", allow_pickle=True)
    tr_i = {str(p): i for i, p in enumerate(de_tr["pert_id"].astype(str))}
    ev_i = {str(p): i for i, p in enumerate(de_ev["pert_id"].astype(str))}
    de_checks = []
    for canon in sorted(set(sample_train + sample_eval)):
        m = tr_df[tr_df["pert_id"] == canon]
        if len(m):
            row, which, arr, ctrl_key, de_arr, de_lookup = m.iloc[0], "train", train_pbs, "half_a_idx", de_tr, tr_i
        else:
            row, which, arr, ctrl_key, de_arr, de_lookup = (
                ev_df[ev_df["pert_id"] == canon].iloc[0], "eval", eval_pbs, "half_b_idx", de_ev, ev_i
            )
        s, n = int(row.pb_start), int(row.pb_count)
        T = np.asarray(arr[s:s + n], dtype=np.float32)
        C = np.asarray(saved_ctrl[cs[ctrl_key]], dtype=np.float32)
        t_de = time.time()
        z = scipy_wilcoxon_abs_z(T, C)
        saved = de_arr["abs_z"][de_lookup[canon]].astype(np.float64)
        diff = np.abs(z - saved)
        de_checks.append(
            {
                "pert_id": canon,
                "which": which,
                "n_treated": int(n),
                "n_control": int(len(C)),
                "max_abs_z_diff": float(diff.max()),
                "mean_abs_z_diff": float(diff.mean()),
                "mask_agree_frac": float(np.mean((z >= 4.2) == (saved >= 4.2))),
                "n_selected_ours": int((z >= 4.2).sum()),
                "n_selected_saved": int((saved >= 4.2).sum()),
                "seconds": time.time() - t_de,
            }
        )
    out["de_scipy_spot_checks"] = de_checks
    out["wall_seconds"] = time.time() - t0
    out_path = args.out_json or (work / "audit" / "raw_de_audit.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: out[k] for k in (
        "raw_files", "raw_small_files", "raw_loaded", "raw_label_counts",
        "condition_cell_counts", "pb_count_equals_floor_cells_div_k",
        "control_pbs_raw_check", "control_pbs_manual_loop_max_abs_diff",
        "control_split_raw_check", "condition_pbs_raw_check",
        "extraction_vs_bundle_exact", "prior_recompute_from_export",
        "de_scipy_spot_checks", "wall_seconds")}, indent=2)[:8000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
