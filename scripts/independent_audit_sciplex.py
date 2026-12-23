#!/usr/bin/env python3
"""Independent adversarial audit of the SciPlex 3 decoder-validation workstream.

This script intentionally does not import ``cellgemma_decoders`` or the
evaluation helpers from the reproduction package.  It loads raw work-dir
artifacts directly, recomputes condition means / train-only priors /
priors-aligned oracle sequences / feature rows / MLP forward passes / metrics,
checks leakage/split/slab/checkpoint integrity, and compares against the
committed report result JSON/CSV files.

Outputs a JSON summary under ``--out-json`` (default in audit_sciplex work
scratch directory).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

WORK_DEFAULT = Path("/home/bioarmbox/stuff/cellgemma-decoders-work/sciplex")
REPRO_DEFAULT = Path("/home/bioarmbox/stuff/cellgemma-reproduction")
MODEL_DEFAULT = Path("/home/bioarmbox/models/cellgemma/weights")
REPORT_RESULTS_DEFAULT = Path(
    "/home/bioarmbox/stuff/cellgemma-decoders-audit-sciplex/reports/results"
)
OUT_DEFAULT = Path(
    "/home/bioarmbox/stuff/cellgemma-decoders-work/audit_sciplex/independent_audit_sciplex.json"
)
SEED = 20261201
SPLITS = ("unseen_drug", "unseen_moa", "unseen_pert_cell")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def stable_seed(*parts: Any, base: int = SEED) -> int:
    payload = "|".join([str(base), *(str(p) for p in parts)]).encode("utf-8")
    return int.from_bytes(hashlib.blake2b(payload, digest_size=4).digest(), "little")


def sample_control_draws(pool: np.ndarray, m_samples: int, seed: int) -> np.ndarray:
    n = len(pool)
    rng = np.random.default_rng(seed)
    idx = rng.choice(n, size=m_samples, replace=(n < m_samples))
    return np.asarray(pool[idx], dtype=np.float32)


# ---------------------------------------------------------------------------
# Decoder loading / forward
# ---------------------------------------------------------------------------


REQUIRED_KEYS = {
    "bn0.weight", "bn0.bias", "bn0.running_mean", "bn0.running_var",
    "bn0.num_batches_tracked",
    "mlp.0.weight", "mlp.0.bias", "mlp.0.running_mean", "mlp.0.running_var",
    "mlp.0.num_batches_tracked",
    "mlp.1.weight", "mlp.1.bias", "mlp.3.weight", "mlp.3.bias",
    "mlp.5.weight", "mlp.5.bias", "mlp.7.weight", "mlp.7.bias",
}


def load_decoder_np(decoder_dir: Path) -> tuple[dict[str, np.ndarray], dict[str, Any], list[str], np.ndarray]:
    from safetensors.numpy import load_file

    d = Path(decoder_dir)
    cfg = json.loads((d / "config.json").read_text(encoding="utf-8"))
    state = {k: v.astype(np.float32) for k, v in load_file(str(d / "model.safetensors")).items()}
    md = json.loads((d / "mean_delta_global.json").read_text(encoding="utf-8"))
    genes = [str(g).upper() for g in md.keys()]
    md_vec = np.asarray([float(v) for v in md.values()], dtype=np.float32)
    return state, cfg, genes, md_vec


def assert_layout(state: dict[str, np.ndarray], label: str) -> dict[str, Any]:
    keys = set(state)
    if keys != REQUIRED_KEYS:
        raise ValueError(f"{label}: state dict keys mismatch: missing={REQUIRED_KEYS - keys} extra={keys - REQUIRED_KEYS}")
    for suffix in ("weight", "bias", "running_mean", "running_var", "num_batches_tracked"):
        if not np.array_equal(state[f"bn0.{suffix}"], state[f"mlp.0.{suffix}"]):
            raise ValueError(f"{label}: bn0/mlp.0 alias mismatch on {suffix}")
    shapes = {
        "bn0.weight": (13,), "bn0.bias": (13,), "bn0.running_mean": (13,), "bn0.running_var": (13,),
        "mlp.1.weight": (32, 13), "mlp.1.bias": (32,),
        "mlp.3.weight": (32, 32), "mlp.3.bias": (32,),
        "mlp.5.weight": (32, 32), "mlp.5.bias": (32,),
        "mlp.7.weight": (1, 32), "mlp.7.bias": (1,),
    }
    for k, shp in shapes.items():
        if tuple(state[k].shape) != shp:
            raise ValueError(f"{label}: bad shape {k}: {state[k].shape} != {shp}")
    # unique trainable = BN affine 2*13 + linear weights/biases (32*13+32) + 2*(32*32+32) + (32+1)
    trainable = 26 + (32 * 13 + 32) + 2 * (32 * 32 + 32) + (32 + 1)
    state_numel = int(sum(v.size for v in state.values()))
    var = state["bn0.running_var"].astype(np.float64)
    active = [i for i in range(8) if var[4 + i] > 1e-6]
    return {
        "keys_sorted": sorted(keys),
        "n_state_dict_keys": len(keys),
        "unique_trainable_params": int(trainable),
        "state_dict_numel_including_alias": state_numel,
        "num_batches_tracked": int(state["bn0.num_batches_tracked"]),
        "active_slots_bn_var_gt_1e-6": active,
        "bn_running_mean_13": [float(x) for x in state["bn0.running_mean"]],
        "bn_running_var_13": [float(x) for x in state["bn0.running_var"]],
    }


def decoder_forward_np(state: dict[str, np.ndarray], features: np.ndarray, x_base: np.ndarray) -> np.ndarray:
    f = np.asarray(features, dtype=np.float64)
    xb = np.asarray(x_base, dtype=np.float64).reshape(-1)
    if f.ndim != 2 or f.shape[1] != 12 or f.shape[0] != xb.shape[0]:
        raise ValueError(f"bad forward input shapes {f.shape} {xb.shape}")
    bn_mean = state["bn0.running_mean"].astype(np.float64)
    bn_var = state["bn0.running_var"].astype(np.float64)
    bn_w = state["bn0.weight"].astype(np.float64)
    bn_b = state["bn0.bias"].astype(np.float64)
    inp = np.concatenate([f, xb[:, None]], axis=1)
    h = (inp - bn_mean) / np.sqrt(bn_var + 1e-5) * bn_w + bn_b
    for wk, bk in (("mlp.1.weight", "mlp.1.bias"), ("mlp.3.weight", "mlp.3.bias"), ("mlp.5.weight", "mlp.5.bias")):
        h = np.maximum(0.0, h @ state[wk].astype(np.float64).T + state[bk].astype(np.float64))
    raw = (h @ state["mlp.7.weight"].astype(np.float64).T + state["mlp.7.bias"].astype(np.float64)).reshape(-1)
    eps = 1e-6
    ctrl_safe = xb - np.where(raw >= 0.0, eps, -eps)
    ratio = np.minimum(raw / ctrl_safe, 88.0)
    neg = ctrl_safe * (np.exp(ratio) - 1.0)
    return (np.where(raw > 0.0, raw, neg) + eps).astype(np.float32)


# ---------------------------------------------------------------------------
# Independent sequence / feature builder and metrics
# ---------------------------------------------------------------------------


def build_sequence(
    delta: np.ndarray,
    x_base: np.ndarray,
    genes: list[str],
    *,
    slot: int,
    mask: np.ndarray,
    zero_policy: str = "drop",
    token_offset: int = 0,
) -> dict[str, Any]:
    d = np.asarray(delta, dtype=np.float64).ravel()
    xb = np.asarray(x_base, dtype=np.float32).ravel()
    m = np.asarray(mask, dtype=bool).ravel()
    if d.shape != xb.shape or d.shape[0] != len(genes):
        raise ValueError("sequence input shape mismatch")
    if zero_policy == "drop":
        pos = np.flatnonzero(m & (d > 0))
        neg = np.flatnonzero(m & (d < 0))
    elif zero_policy == "up":
        pos = np.flatnonzero(m & (d >= 0))
        neg = np.flatnonzero(m & (d < 0))
    elif zero_policy == "down":
        pos = np.flatnonzero(m & (d > 0))
        neg = np.flatnonzero(m & (d <= 0))
    else:
        raise ValueError(zero_policy)
    pos = pos[np.lexsort((pos, -np.abs(d[pos])))]
    neg = neg[np.lexsort((neg, -np.abs(d[neg])))]
    n_up, n_down = len(pos), len(neg)
    order: list[tuple[int, bool, int]] = []
    for i in range(max(n_up, n_down)):
        if i < n_up:
            order.append((int(pos[i]), True, i))
        if i < n_down:
            order.append((int(neg[i]), False, i))
    k = len(order)
    idx = np.empty(k, dtype=np.int64)
    feats = np.zeros((k, 12), dtype=np.float32)
    xb_out = np.empty(k, dtype=np.float32)
    tgt = np.empty(k, dtype=np.float32)
    tokens: list[str] = []
    for row, (gi, is_up, rank) in enumerate(order):
        idx[row] = gi
        feats[row, 0] = 1.0 if is_up else 0.0
        feats[row, 1] = float(rank)
        feats[row, 2] = float(n_up)
        feats[row, 3] = float(n_down)
        feats[row, 4 + int(slot)] = 1.0
        xb_out[row] = float(xb[gi])
        tgt[row] = float(d[gi])
        tokens.append(("+" if is_up else "-") + genes[gi + token_offset].upper())
    # Verify Eq. M.8 interleave + unipolar tail
    signs = [is_up for _, is_up, _ in order]
    for i in range(min(n_up, n_down)):
        assert signs[2 * i] and not signs[2 * i + 1], "interleave violated"
    tail = signs[2 * min(n_up, n_down):]
    if n_up > n_down:
        assert all(tail), "unipolar up tail violated"
    if n_down > n_up:
        assert not any(tail), "unipolar down tail violated"
    assert len(set(idx.tolist())) == k, "duplicate gene in sequence"
    return {
        "gene_indices": idx,
        "features": feats,
        "x_base": xb_out,
        "delta_target": tgt,
        "tokens": tokens,
        "n_up": n_up,
        "n_down": n_down,
        "is_up": feats[:, 0].copy(),
        "rank": feats[:, 1].copy(),
    }


def _pearson(a: np.ndarray, b: np.ndarray) -> float:
    x = np.asarray(a, dtype=np.float64).ravel()
    y = np.asarray(b, dtype=np.float64).ravel()
    xm = x - x.mean()
    ym = y - y.mean()
    den = np.sqrt(np.dot(xm, xm) * np.dot(ym, ym))
    return float(np.dot(xm, ym) / den) if den > 1e-300 else float("nan")


def _cod(t: np.ndarray, p: np.ndarray) -> float:
    t = np.asarray(t, dtype=np.float64).ravel()
    p = np.asarray(p, dtype=np.float64).ravel()
    sst = float(np.sum((t - t.mean()) ** 2))
    return float(1.0 - np.sum((p - t) ** 2) / sst) if sst > 1e-300 else float("nan")


def _spearman(a: np.ndarray, b: np.ndarray) -> float:
    x = np.asarray(a, dtype=np.float64).ravel()
    y = np.asarray(b, dtype=np.float64).ravel()
    if len(x) < 3 or np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return float("nan")
    from scipy.stats import spearmanr

    return float(spearmanr(x, y).statistic)


def condition_metrics(
    *,
    true_expr: np.ndarray,
    pred_expr: np.ndarray,
    ctrl_expr: np.ndarray,
    x_base: np.ndarray,
    delta_target: np.ndarray,
    delta_pred: np.ndarray,
    seq_idx: np.ndarray,
    top100_idx: np.ndarray,
) -> dict[str, float]:
    t = np.asarray(true_expr, dtype=np.float64)
    p = np.asarray(pred_expr, dtype=np.float64)
    c = np.asarray(ctrl_expr, dtype=np.float64)
    xb = np.asarray(x_base, dtype=np.float64)
    td = t - c
    pd_ = p - c
    out: dict[str, float] = {}
    out["r_full"] = _pearson(t, p)
    out["r2_full"] = _cod(t, p)
    out["r2_pearson_full"] = out["r_full"] ** 2 if np.isfinite(out["r_full"]) else float("nan")
    out["r_delta_full"] = _pearson(td, pd_)
    out["r2_delta_full"] = _cod(td, pd_)
    out["rmse_full"] = float(np.sqrt(np.mean((p - t) ** 2)))
    out["mae_full"] = float(np.mean(np.abs(p - t)))
    out["bias_full"] = float(np.mean(p - t))
    out["overpred_ratio_full"] = float(np.mean(np.abs(pd_)) / max(np.mean(np.abs(td)), 1e-300))
    out["r_base_full"] = _pearson(t, xb)
    out["r2_base_full"] = _cod(t, xb)
    top = np.asarray(top100_idx, dtype=np.int64)
    out["r_top100"] = _pearson(t[top], p[top])
    out["r2_top100"] = _cod(t[top], p[top])
    out["r2_pearson_top100"] = out["r_top100"] ** 2 if np.isfinite(out["r_top100"]) else float("nan")
    out["r_base_top100"] = _pearson(t[top], xb[top])
    out["r2_base_top100"] = _cod(t[top], xb[top])
    idx = np.asarray(seq_idx, dtype=np.int64)
    dt = np.asarray(delta_target, dtype=np.float64)
    dp = np.asarray(delta_pred, dtype=np.float64)
    out["n_seq_genes"] = float(len(idx))
    if len(idx) > 0:
        ts, ps = t[idx], p[idx]
        out["r_seq"] = _pearson(ts, ps)
        out["r2_seq"] = _cod(ts, ps)
        out["r2_pearson_seq"] = out["r_seq"] ** 2 if np.isfinite(out["r_seq"]) else float("nan")
        out["rmse_seq"] = float(np.sqrt(np.mean((ps - ts) ** 2)))
        out["mae_seq"] = float(np.mean(np.abs(ps - ts)))
        out["bias_seq"] = float(np.mean(ps - ts))
        out["r_res"] = _pearson(dt, dp)
        out["r2_res"] = _cod(dt, dp)
        out["rmse_res"] = float(np.sqrt(np.mean((dp - dt) ** 2)))
        out["mae_res"] = float(np.mean(np.abs(dp - dt)))
        out["bias_res"] = float(np.mean(dp - dt))
        nz = dt != 0.0
        out["sign_acc"] = float(np.mean(np.sign(dp[nz]) == np.sign(dt[nz]))) if np.any(nz) else float("nan")
        out["wrong_sign_frac"] = 1.0 - out["sign_acc"] if np.isfinite(out["sign_acc"]) else float("nan")
        out["overpred_ratio"] = float(np.mean(np.abs(dp)) / max(np.mean(np.abs(dt)), 1e-300))
        out["frac_overpred"] = float(np.mean(np.abs(dp) > np.abs(dt)))
        out["rank_corr_res"] = _spearman(dt, dp)
        out["r_base_seq"] = _pearson(ts, xb[idx])
        out["r2_base_seq"] = _cod(ts, xb[idx])
    else:
        for key in (
            "r_seq", "r2_seq", "r2_pearson_seq", "rmse_seq", "mae_seq", "bias_seq",
            "r_res", "r2_res", "rmse_res", "mae_res", "bias_res", "sign_acc",
            "wrong_sign_frac", "overpred_ratio", "frac_overpred", "rank_corr_res",
            "r_base_seq", "r2_base_seq",
        ):
            out[key] = float("nan")
    out["duplicate_frac"] = 0.0
    return out


def bootstrap_ci(values: np.ndarray, *, n_boot: int = 5000, seed: int = 20261223) -> tuple[float, float]:
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return float("nan"), float("nan")
    if arr.size == 1:
        return float(arr[0]), float(arr[0])
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
    means = arr[idx].mean(axis=1)
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def paired_stats(a: np.ndarray, b: np.ndarray, *, n_boot: int = 2000, seed: int = 20261246) -> dict[str, Any]:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    ok = np.isfinite(a) & np.isfinite(b)
    d = (a - b)[ok]
    if d.size == 0:
        return {}
    lo, hi = bootstrap_ci(d, n_boot=n_boot, seed=seed)
    return {
        "mean_diff": float(d.mean()),
        "sem_diff": float(d.std(ddof=1) / np.sqrt(d.size)) if d.size > 1 else 0.0,
        "ci95_low": lo,
        "ci95_high": hi,
        "n": int(d.size),
        "n_a_gt_b": int(np.sum(d > 0)),
        "n_b_gt_a": int(np.sum(d < 0)),
    }


# ---------------------------------------------------------------------------
# Data loading and checks
# ---------------------------------------------------------------------------


def load_core(work: Path) -> dict[str, Any]:
    d = work / "prepared" / "sciplex_decoder"
    genes = json.loads((d / "genes.json").read_text())
    n = len(genes)
    tr = pd.read_parquet(d / "train_conditions.parquet")
    ev = pd.read_parquet(d / "eval_conditions.parquet")
    pri = np.load(d / "priors.npz")
    pnames = json.loads((d / "prior_names.json").read_text())
    cs = np.load(d / "control_split.npz")
    with np.load(d / "de_train.npz", allow_pickle=True) as z:
        de_tr = {k: z[k] for k in z.files}
    with np.load(d / "de_eval.npz", allow_pickle=True) as z:
        de_ev = {k: z[k] for k in z.files}
    n_ctrl = (d / "control_pbs_all.f32").stat().st_size // (4 * n)
    ctrl = np.memmap(d / "control_pbs_all.f32", dtype=np.float32, mode="r", shape=(n_ctrl, n))
    return {
        "dir": d,
        "genes": genes,
        "n_genes": n,
        "train_df": tr,
        "eval_df": ev,
        "priors": pri,
        "prior_names": pnames,
        "control_split": cs,
        "de_train": de_tr,
        "de_eval": de_ev,
        "ctrl": ctrl,
        "n_ctrl": n_ctrl,
        "metadata": json.loads((d / "metadata.json").read_text()),
    }


def check_raw_metadata(work: Path, core: dict[str, Any]) -> dict[str, Any]:
    raw = work / "raw" / "sciplex3"
    meta = core["metadata"]
    # Verify file sizes + hashes recorded in extraction metadata (hash only small/medium? include all once)
    file_checks = {}
    for fname, rec in meta.get("raw_files", {}).items():
        p = raw / fname
        actual_bytes = p.stat().st_size if p.exists() else -1
        actual_sha = sha256_file(p) if p.exists() else None
        file_checks[fname] = {
            "exists": p.exists(),
            "bytes_recorded": rec.get("bytes"),
            "bytes_actual": int(actual_bytes),
            "bytes_match": int(actual_bytes) == int(rec.get("bytes", -1)),
            "sha256_recorded": rec.get("sha256"),
            "sha256_actual": actual_sha,
            "sha256_match": actual_sha == rec.get("sha256"),
        }
    pdata = pd.read_csv(raw / "GSM4150378_sciPlex3_pData.txt.gz", sep=" ", quotechar='"', low_memory=False)
    cell_ann = pd.read_csv(
        raw / "GSM4150378_sciPlex3_A549_MCF7_K562_screen_cell.annotations.txt.gz",
        sep="\t", header=None, names=["cell", "sample"],
    )
    valid = pdata[pdata["cell_type"].isin(["A549", "K562", "MCF7"])].copy()
    vehicles = (
        valid["vehicle"].astype(str).str.strip().str.lower().isin({"true", "1", "t", "yes"})
    ).to_numpy()
    doses = pd.to_numeric(valid["dose"], errors="coerce").to_numpy(dtype=np.float64)
    cl_all = valid["cell_type"].astype(str).to_numpy()
    prod_all = valid["product_name"].astype(str).to_numpy()
    # Build raw condition groups (clean whitespace, positive dose, treated)
    groups: dict[tuple[str, str, float], list[int]] = {}
    for i in np.flatnonzero(~vehicles):
        cl = cl_all[i]
        dv = doses[i]
        if not np.isfinite(dv) or dv <= 0.0:
            continue
        pname = str(prod_all[i]).strip()
        if not pname or pname.lower() == "vehicle":
            continue
        groups.setdefault((cl, pname, float(dv)), []).append(int(i))
    groups20 = {k: v for k, v in groups.items() if len(v) >= 20}
    # Build expected condition ids using dose_uM = dose_nM / 1000 for sciplex3
    def _cid(k: tuple[str, str, float]) -> str:
        cl, pname, dose_nm = k
        dose_um_str = f"{dose_nm / 1000.0:g}"
        p = pname
        # extract uses observed product_name clean str; no further canonicalization in condition_id
        return f"sciplex3|{cl}|{p}|{dose_um_str}"

    raw_cid_to_group = {_cid(k): (k, len(v)) for k, v in groups20.items()}
    tr_ids = set(core["train_df"]["condition_id"].astype(str))
    ev_ids = set(core["eval_df"]["condition_id"].astype(str))
    extracted_ids = tr_ids | ev_ids
    raw_ids = set(raw_cid_to_group)
    # some product names have leading/trailing whitespace clean by _clean_str; our strip handles most; report diffs
    missing_from_raw = sorted(extracted_ids - raw_ids)
    excluded_groups = sorted(raw_ids - extracted_ids)
    # Verify extracted n_cells_pert matches raw group cell count
    count_mismatches = 0
    n_checked = 0
    for df in (core["train_df"], core["eval_df"]):
        for row in df.itertuples():
            cid = str(row.condition_id)
            if cid in raw_cid_to_group and n_checked < 2254:
                if int(raw_cid_to_group[cid][1]) != int(row.n_cells_pert):
                    count_mismatches += 1
                n_checked += 1
    # Group cell-index disjointness train/eval (indices in valid-cell coordinate space)
    gid_to_cells = {cid: set(groups20[raw_cid_to_group[cid][0]]) for cid in raw_cid_to_group}
    tr_cells = set().union(*(gid_to_cells[c] for c in tr_ids if c in gid_to_cells)) if tr_ids else set()
    ev_cells = set().union(*(gid_to_cells[c] for c in ev_ids if c in gid_to_cells)) if ev_ids else set()
    vehicle_cell_rows = set(np.flatnonzero(vehicles).tolist())
    return {
        "raw_file_checks": file_checks,
        "pdata_rows": int(len(pdata)),
        "cell_annotation_rows": int(len(cell_ann)),
        "n_valid_cells": int(len(valid)),
        "n_vehicle_cells": int(vehicles.sum()),
        "n_treated_cells": int((~vehicles).sum()),
        "n_groups_positive_dose": int(len(groups)),
        "n_groups_ge20": int(len(groups20)),
        "n_cells_in_groups_ge20": int(sum(len(v) for v in groups20.values())),
        "n_cells_in_groups_lt20": int(sum(len(v) for k, v in groups.items() if len(v) < 20)),
        "n_groups_lt20": int(sum(1 for v in groups.values() if len(v) < 20)),
        "extracted_train_conditions": int(len(tr_ids)),
        "extracted_eval_conditions": int(len(ev_ids)),
        "extracted_ids_missing_from_raw_grouping": missing_from_raw[:20],
        "n_extracted_ids_missing_from_raw_grouping": len(missing_from_raw),
        "n_raw_groups_not_extracted": len(excluded_groups),
        "n_cells_in_excluded_groups": int(sum(raw_cid_to_group[c][1] for c in excluded_groups)),
        "excluded_group_examples": excluded_groups[:15],
        "n_cell_counts_checked": int(n_checked),
        "n_cell_count_mismatches": int(count_mismatches),
        "train_eval_raw_cell_overlap": int(len(tr_cells & ev_cells)),
        "train_eval_raw_cell_counts": [int(len(tr_cells)), int(len(ev_cells))],
        "treated_vehicle_cell_overlap": int(len((tr_cells | ev_cells) & vehicle_cell_rows)),
        "reported_counts": {
            "valid_cells": meta.get("n_cells_total_filtered_cell_lines"),
            "vehicle_cells": meta.get("n_cells_control_vehicle"),
            "train_cells": meta.get("n_train_cells"),
            "eval_cells": meta.get("n_eval_cells"),
            "train_conditions": meta.get("n_train_conditions"),
            "eval_conditions": meta.get("n_eval_conditions"),
        },
    }


def recompute_means_priors_and_bundles(
    work: Path, core: dict[str, Any], *, run_prior_pass: bool = True
) -> dict[str, Any]:
    d = core["dir"]
    genes = core["genes"]
    n = len(genes)
    tr = core["train_df"]
    ev = core["eval_df"]
    cs = core["control_split"]
    pri = core["priors"]
    ctrl = core["ctrl"]
    n_tr_pb = int(tr["pb_count"].sum())
    n_ev_pb = int(ev["pb_count"].sum())
    tr_pb = np.memmap(d / "train_pbs.f32", dtype=np.float32, mode="r", shape=(n_tr_pb, n))
    ev_pb = np.memmap(d / "eval_pbs.f32", dtype=np.float32, mode="r", shape=(n_ev_pb, n))

    # control split stats and stored means
    ha = cs["half_a_idx"]
    hb = cs["half_b_idx"]
    ctrl_info = {
        "n_ctrl": int(core["n_ctrl"]),
        "half_a_size": int(len(ha)),
        "half_b_size": int(len(hb)),
        "overlap": int(len(set(ha.tolist()) & set(hb.tolist()))),
        "partition_exact": bool(np.array_equal(np.sort(np.concatenate([ha, hb])), np.arange(core["n_ctrl"]))),
        "stored_half_a_sum": int(ha.size),
        "by_cell_line": {},
    }
    ctrl_mean_a32: dict[str, np.ndarray] = {}
    ctrl_mean_a64: dict[str, np.ndarray] = {}
    ctrl_mean_b32: dict[str, np.ndarray] = {}
    ctrl_mean_b64: dict[str, np.ndarray] = {}
    for cl in ("A549", "K562", "MCF7"):
        a_idx = cs[f"half_a_idx_{cl}"]
        b_idx = cs[f"half_b_idx_{cl}"]
        ctrl_info["by_cell_line"][cl] = {
            "n_pbs": int(cs[f"n_{cl}"][0]),
            "half_a": int(len(a_idx)),
            "half_b": int(len(b_idx)),
            "overlap_ab": int(len(set(a_idx.tolist()) & set(b_idx.tolist()))),
            "a_subset_global_a": bool(set(a_idx.tolist()).issubset(set(ha.tolist()))),
            "b_subset_global_b": bool(set(b_idx.tolist()).issubset(set(hb.tolist()))),
            "stored_ctrl_mean_a_maxdiff": float(
                np.max(np.abs(np.asarray(ctrl[a_idx], dtype=np.float64).mean(axis=0).astype(np.float32) - cs[f"ctrl_mean_a_{cl}"]))
            ),
            "stored_ctrl_mean_b_maxdiff": float(
                np.max(np.abs(np.asarray(ctrl[b_idx], dtype=np.float64).mean(axis=0).astype(np.float32) - cs[f"ctrl_mean_b_{cl}"]))
            ),
        }
        ctrl_mean_a32[cl] = np.asarray(ctrl[a_idx], dtype=np.float32).mean(axis=0).astype(np.float32)
        ctrl_mean_a64[cl] = np.asarray(ctrl[a_idx], dtype=np.float64).mean(axis=0)
        ctrl_mean_b32[cl] = np.asarray(ctrl[b_idx], dtype=np.float32).mean(axis=0).astype(np.float32)
        ctrl_mean_b64[cl] = np.asarray(ctrl[b_idx], dtype=np.float64).mean(axis=0)

    # Recompute train-only priors from train PBs + half A
    prior_checks: dict[str, Any] = {}
    cell_keys = [str(k) for k in core["prior_names"]["cell_keys"]]
    pert_keys = [str(k) for k in core["prior_names"]["pert_keys"]]
    if run_prior_pass:
        cell_sum = {cl: np.zeros(n, dtype=np.float64) for cl in ("A549", "K562", "MCF7")}
        cell_cnt = {cl: 0 for cl in ("A549", "K562", "MCF7")}
        pert_sum: dict[str, np.ndarray] = {}
        pert_cnt: dict[str, int] = {}
        glob_sum = np.zeros(n, dtype=np.float64)
        glob_cnt = 0
        eps_means = []
        for row in tr.itertuples():
            s, c = int(row.pb_start), int(row.pb_count)
            y_mean = np.asarray(tr_pb[s : s + c], dtype=np.float32).mean(axis=0)
            # float64 mean variant small diff
            delta = y_mean.astype(np.float64) - ctrl_mean_a32[str(row.cell_line)].astype(np.float64)
            glob_sum += delta
            glob_cnt += 1
            cl = str(row.cell_line)
            cell_sum[cl] += delta
            cell_cnt[cl] += 1
            pk = str(row.prior_pert_key)
            if pk in pert_sum:
                pert_sum[pk] += delta
            else:
                pert_sum[pk] = delta.copy()
            pert_cnt[pk] = pert_cnt.get(pk, 0) + 1
            if len(eps_means) < 5:
                eps_means.append(float(np.max(np.abs(y_mean.astype(np.float64) - np.asarray(tr_pb[s : s + c], dtype=np.float64).mean(axis=0)))))
        delta_global_re = (glob_sum / glob_cnt).astype(np.float32)
        delta_cell_re = np.stack([(cell_sum[k] / cell_cnt[k]).astype(np.float32) for k in cell_keys], axis=0)
        delta_pert_re = np.stack([(pert_sum[k].astype(np.float64) / pert_cnt[k]).astype(np.float32) for k in pert_keys], axis=0)
        prior_checks = {
            "shape_delta_cell": list(pri["delta_cell"].shape),
            "shape_delta_pert": list(pri["delta_pert"].shape),
            "shape_delta_global": list(pri["delta_global"].shape),
            "recomputed_max_abs_delta_cell": float(np.max(np.abs(delta_cell_re - pri["delta_cell"]))),
            "recomputed_max_abs_delta_pert": float(np.max(np.abs(delta_pert_re - pri["delta_pert"]))),
            "recomputed_max_abs_delta_global": float(np.max(np.abs(delta_global_re - pri["delta_global"]))),
            "recomputed_float32_mean_vs_float64_mean_example_maxdiff": eps_means,
            "pert_key_condition_count_min": int(min(pert_cnt.values())),
            "pert_key_condition_count_median": float(np.median(list(pert_cnt.values()))),
            "pert_key_condition_count_max": int(max(pert_cnt.values())),
            "pert_keys_single_condition": int(sum(v == 1 for v in pert_cnt.values())),
            "cell_condition_counts": cell_cnt,
            "glob_condition_count": int(glob_cnt),
            "n_prior_pert_keys": int(len(pert_keys)),
            "priors_equal_recomputed_keys": sorted(pert_cnt.keys()) == pert_keys,
            "metadata_prior_shapes": core["metadata"].get("prior_shapes"),
        }
    else:
        prior_checks = {"skipped": True}

    print("  [means/priors] train prior pass done, starting eval means", flush=True)
    # eval means from eval_pbs (float32 mean like builder)
    eval_means = np.empty((len(ev), n), dtype=np.float32)
    for i, row in enumerate(ev.itertuples()):
        s, c = int(row.pb_start), int(row.pb_count)
        eval_means[i] = np.asarray(ev_pb[s : s + c], dtype=np.float32).mean(axis=0).astype(np.float32)
    eval_mean_by_cid = {str(c): eval_means[i] for i, c in enumerate(ev["condition_id"].astype(str))}
    # recompute eval priors using priors.npz and check train only
    delta_cell = pri["delta_cell"].astype(np.float32)
    delta_global = pri["delta_global"].astype(np.float32)
    delta_pert = pri["delta_pert"].astype(np.float32)
    cell_index = {str(k): i for i, k in enumerate(cell_keys)}
    pert_index = {str(k): i for i, k in enumerate(pert_keys)}
    prior_by_cid: dict[str, np.ndarray] = {}
    prior_modes = {}
    for row in ev.itertuples():
        cid = str(row.condition_id)
        pm = str(row.prior_mode)
        prior_modes[cid] = pm
        if pm == "cell":
            vec = delta_cell[cell_index[str(row.cell_line).upper()]]
        elif pm == "pert":
            vec = delta_pert[pert_index[str(row.prior_pert_key)]]
        elif pm == "global":
            vec = delta_global
        else:
            raise RuntimeError(f"Unexpected prior mode {pm}")
        prior_by_cid[cid] = vec
    # verify eval priors vs _select_prior_delta semantics and no eval leakage into prior keys
    prior_checks.update(
        {
            "prior_modes_by_split": {
                sp: {str(k): int(v) for k, v in ev[ev["split_short"] == sp]["prior_mode"].value_counts().to_dict().items()}
                for sp in SPLITS
            },
            "all_eval_cell_lines_in_train_priors": sorted(set(ev["cell_line"].astype(str)) - set(cell_keys)),
            "unseen_pert_cell_prior_keys_missing_from_train_priors": sorted(
                set(ev[ev["split_short"] == "unseen_pert_cell"]["prior_pert_key"].astype(str)) - set(pert_keys)
            ),
            "unseen_drug_prior_pert_keys_in_train": int(
                len(set(ev[ev["split_short"] == "unseen_drug"]["prior_pert_key"].astype(str)) & set(pert_keys))
            ),
            "unseen_moa_prior_pert_keys_in_train": int(
                len(set(ev[ev["split_short"] == "unseen_moa"]["prior_pert_key"].astype(str)) & set(pert_keys))
            ),
        }
    )

    print("  [means/priors] eval means done, starting bundle parity", flush=True)
    # Bundle parity + sampled draws
    bundles: dict[str, Any] = {}
    bundle_compact: dict[str, dict[str, np.ndarray]] = {}
    pools_b = {
        cl: np.asarray(core["ctrl"][core["control_split"][f"half_b_idx_{cl}"]], dtype=np.float32)
        for cl in ("A549", "K562", "MCF7")
    }
    de_id_map = {str(c): j for j, c in enumerate(core["de_eval"]["condition_id"].astype(str))}
    for sp in SPLITS:
        bdir = work / "prepared" / "sciplex3" / sp
        bmeta = json.loads((bdir / "metadata.json").read_text())
        bgenes = json.loads((bdir / "genes.json").read_text())
        with np.load(bdir / "arrays.npz") as zf:
            arr = {k: zf[k] for k in zf.files}
        print(f"  [means/priors] loaded bundle {sp} ({time.time():.1f})", flush=True)
        bconds = pd.read_parquet(bdir / "conditions.parquet")
        ev_sp = ev[ev["split_short"] == sp].reset_index(drop=True)
        cid_sp = ev_sp["condition_id"].astype(str).tolist()
        max_t = max_c = max_p = max_draw = max_base = 0.0
        top20_set_match = top20_order_match = 0
        for i, cid in enumerate(cid_sp):
            row = ev_sp.iloc[i]
            cl = str(row["cell_line"])
            mu_t = eval_mean_by_cid[cid]
            mu_c = ctrl_mean_b32[cl]
            prior = prior_by_cid[cid]
            max_t = max(max_t, float(np.max(np.abs(mu_t.astype(np.float64) - arr["true_treated_mean"][i].astype(np.float64)))))
            max_c = max(max_c, float(np.max(np.abs(mu_c.astype(np.float64) - arr["true_ctrl_mean"][i].astype(np.float64)))))
            max_p = max(max_p, float(np.max(np.abs(prior.astype(np.float64) - arr["prior_delta"][i].astype(np.float64)))))
            seed_c = stable_seed("sciplex3", sp, cid, base=SEED)
            draws = sample_control_draws(pools_b[cl], 16, seed_c)
            bases = np.maximum(0.0, draws.astype(np.float64) + prior.astype(np.float64)[None, :]).astype(np.float32)
            max_draw = max(max_draw, float(np.max(np.abs(draws.astype(np.float64) - arr["sampled_ctrls"][i].astype(np.float64)))))
            max_base = max(max_base, float(np.max(np.abs(bases.astype(np.float64) - arr["sampled_baselines"][i].astype(np.float64)))))
            # top20 from de_eval abs_z/delta
            de_idx = de_id_map[cid]
            z = core["de_eval"]["abs_z"][de_idx]
            d = core["de_eval"]["delta"][de_idx]
            order = np.lexsort((-np.abs(d.astype(np.float64)), -z.astype(np.float64)))[:20]
            ref = arr["top20_deg_idx"][i][:20]
            if set(order.tolist()) == set(ref.tolist()):
                top20_set_match += 1
            if np.array_equal(order, ref):
                top20_order_match += 1
        bundles[sp] = {
            "n_conditions": int(len(cid_sp)),
            "metadata": {
                k: bmeta.get(k) for k in ("dataset", "split", "confidence_tier", "prior_mode", "task_slot", "pseudobulk_k", "target_sum", "m_samples")
            },
            "genes_equal_extracted": bgenes == genes,
            "conditions_ids_match_extracted_order": bconds["condition_id"].astype(str).tolist() == cid_sp,
            "max_abs_true_treated_mean_diff": max_t,
            "max_abs_true_ctrl_mean_diff": max_c,
            "max_abs_prior_delta_diff": max_p,
            "max_abs_sampled_ctrls_diff": max_draw,
            "max_abs_sampled_baselines_diff": max_base,
            "top20_set_match": int(top20_set_match),
            "top20_exact_order_match": int(top20_order_match),
        }
        bundle_compact[sp] = {
            k: np.asarray(arr[k]) for k in ("true_treated_mean", "true_ctrl_mean", "prior_delta", "top20_deg_idx")
        }
        del arr
    print("  [means/priors] bundle parity done", flush=True)
    # leak checks
    tr_ids = set(tr["condition_id"].astype(str))
    ev_ids = set(ev["condition_id"].astype(str))
    leakage = {
        "n_train_conditions": int(len(tr)),
        "n_eval_conditions": int(len(ev)),
        "train_eval_condition_id_overlap": int(len(tr_ids & ev_ids)),
        "train_eval_cell_drug_pair_overlap": int(
            len(set(zip(tr["cell_line"].astype(str), tr["drug_name"].astype(str), strict=True)) & set(zip(ev["cell_line"].astype(str), ev["drug_name"].astype(str), strict=True)))
        ),
        "train_eval_cell_drug_dose_overlap": int(
            len(
                set(zip(tr["cell_line"].astype(str), tr["drug_name"].astype(str), tr["dose_uM"].astype(str), strict=True))
                & set(zip(ev["cell_line"].astype(str), ev["drug_name"].astype(str), ev["dose_uM"].astype(str), strict=True))
            )
        ),
        "train_eval_by_split": {
            sp: {
                "n": int((ev["split_short"] == sp).sum()),
                "condition_overlap": int(len(tr_ids & set(ev[ev["split_short"] == sp]["condition_id"].astype(str)))),
                "cell_drug_overlap": int(
                    len(
                        set(zip(tr["cell_line"].astype(str), tr["drug_name"].astype(str), strict=True))
                        & set(zip(ev[ev["split_short"] == sp]["cell_line"].astype(str), ev[ev["split_short"] == sp]["drug_name"].astype(str), strict=True))
                    )
                ),
            }
            for sp in SPLITS
        },
        "unseen_drug_eval_drug_names_in_train": sorted(
            set(ev[ev["split_short"] == "unseen_drug"]["drug_name"].astype(str)) & set(tr["drug_name"].astype(str))
        ),
        "unseen_moa_eval_moa_in_train": sorted(
            set(ev[ev["split_short"] == "unseen_moa"]["moa_fine"].astype(str)) & set(tr["moa_fine"].astype(str))
        ),
        "unseen_pert_cell_eval_drugs_in_train_count": int(
            len(set(ev[ev["split_short"] == "unseen_pert_cell"]["drug_name"].astype(str)) & set(tr["drug_name"].astype(str)))
        ),
        "n_train_pairs": int(tr[["cell_line", "drug_name"]].drop_duplicates().shape[0]),
        "n_eval_pairs": int(ev[["cell_line", "drug_name"]].drop_duplicates().shape[0]),
        "de_train_eval_ids_overlap": int(
            len(set(core["de_train"]["condition_id"].astype(str)) & set(core["de_eval"]["condition_id"].astype(str)))
        ),
        "de_train_ids_order_match_train": [str(x) for x in core["de_train"]["condition_id"].astype(str)] == tr["condition_id"].astype(str).tolist(),
        "de_eval_ids_order_match_eval": [str(x) for x in core["de_eval"]["condition_id"].astype(str)] == ev["condition_id"].astype(str).tolist(),
    }
    return {
        "leakage": leakage,
        "control_split": ctrl_info,
        "prior_checks": prior_checks,
        "bundles": bundles,
        "eval_means": eval_means,
        "prior_by_cid": prior_by_cid,
        "ctrl_mean_b32": ctrl_mean_b32,
        "ctrl_mean_b64": ctrl_mean_b64,
        "ctrl_mean_a32": ctrl_mean_a32,
        "bundle_compact": bundle_compact,
    }


def check_pairing_cache(work: Path, core: dict[str, Any]) -> dict[str, Any]:
    d = core["dir"]
    tr = core["train_df"]
    cs = core["control_split"]
    p = np.load(d / "train_pairing_ot_cap27.npz")
    t_keys = {k[:-3] for k in p.files if k.endswith("__t")}
    c_keys = {k[:-3] for k in p.files if k.endswith("__c")}
    tr_ids = set(tr["condition_id"].astype(str))
    bad_bounds = bad_half = 0
    lengths = set()
    dup_t_slots = 0
    total_slots = 0
    n_conds_replacement = 0
    n_pairs_total = 0
    max_ctrl_idx = 0
    half_sets = {cl: set(cs[f"half_a_idx_{cl}"].tolist()) for cl in ("A549", "K562", "MCF7")}
    for row in tr.itertuples():
        cid = str(row.condition_id)
        t = p[cid + "__t"].astype(np.int64)
        c = p[cid + "__c"].astype(np.int64)
        lengths.add(len(t))
        if len(t) != 27 or len(c) != 27:
            bad_bounds += 1
        if np.any(t < 0) or np.any(t >= int(row.pb_count)):
            bad_bounds += 1
        if not set(c.tolist()).issubset(half_sets[str(row.cell_line)]):
            bad_half += 1
        if len(np.unique(t)) < len(t):
            n_conds_replacement += 1
        max_ctrl_idx = max(max_ctrl_idx, int(c.max()) if len(c) else -1)
        n_pairs_total += len(t)
        # emulate the per-slot caps 26/26/27/27 and count duplicate treated slots
        cap_seq = [26, 26, 27, 27]
        for cap in cap_seq:
            tt = t[:cap]
            dup_t_slots += int(cap - len(np.unique(tt)))
            total_slots += cap
    return {
        "n_keys_t": len(t_keys),
        "n_keys_c": len(c_keys),
        "all_train_conditions": (t_keys == tr_ids) and (c_keys == tr_ids),
        "lengths": sorted(lengths),
        "bad_bounds_or_length": int(bad_bounds),
        "bad_control_half": int(bad_half),
        "n_conditions_with_treated_replacement": int(n_conds_replacement),
        "fraction_conditions_with_treated_replacement": float(n_conds_replacement / len(tr)),
        "n_pair_slots_total": int(n_pairs_total),
        "max_control_pool_index": int(max_ctrl_idx),
        "n_duplicate_treated_sequence_slots_due_to_caps": int(dup_t_slots),
        "fraction_duplicate_treated_sequence_slots": float(dup_t_slots / total_slots),
        "train_pb_count_stats": {
            "min": int(tr["pb_count"].min()),
            "median": float(tr["pb_count"].median()),
            "mean": float(tr["pb_count"].mean()),
            "max": int(tr["pb_count"].max()),
            "n_lt26": int((tr["pb_count"] < 26).sum()),
            "n_lt27": int((tr["pb_count"] < 27).sum()),
        },
    }


def check_de(core: dict[str, Any], work: Path) -> dict[str, Any]:
    tr_de, ev_de = core["de_train"], core["de_eval"]
    n_genes = core["n_genes"]
    out: dict[str, Any] = {}
    for name, de in (("train", tr_de), ("eval", ev_de)):
        z = np.asarray(de["abs_z"])
        cnt = (z >= 3.7).sum(axis=1)
        out[f"{name}_selected_counts"] = {
            "min": int(cnt.min()), "median": float(np.median(cnt)), "mean": float(cnt.mean()), "max": int(cnt.max()), "total_selected": int(cnt.sum())
        }
        out[f"{name}_n_conditions"] = int(len(cnt))
    out["eval_by_split"] = {}
    ev_df = core["eval_df"]
    for sp in SPLITS:
        sub = ev_df.reset_index(drop=True)
        idx = np.flatnonzero(sub["split_short"].astype(str).to_numpy() == sp)
        cnt = (np.asarray(ev_de["abs_z"])[idx] >= 3.7).sum(axis=1)
        out["eval_by_split"][sp] = {
            "n": int(len(cnt)), "min": int(cnt.min()), "median": float(np.median(cnt)),
            "mean": float(cnt.mean()), "max": int(cnt.max()),
        }
    # gene0 mask selection
    out["gene0_name"] = core["genes"][0]
    out["gene0_selected_train_conditions"] = int((np.asarray(tr_de["abs_z"])[:, 0] >= 3.7).sum())
    out["gene0_selected_eval_conditions"] = int((np.asarray(ev_de["abs_z"])[:, 0] >= 3.7).sum())
    out["gene0_max_abs_z_train"] = float(np.asarray(tr_de["abs_z"])[:, 0].max())
    out["gene0_max_abs_z_eval"] = float(np.asarray(ev_de["abs_z"])[:, 0].max())

    # Independent scipy rankdata Wilcoxon spot checks
    d = core["dir"]
    n_tr_pb = int(core["train_df"]["pb_count"].sum())
    n_ev_pb = int(core["eval_df"]["pb_count"].sum())
    tr_pb = np.memmap(d / "train_pbs.f32", dtype=np.float32, mode="r", shape=(n_tr_pb, n_genes))
    ev_pb = np.memmap(d / "eval_pbs.f32", dtype=np.float32, mode="r", shape=(n_ev_pb, n_genes))
    ctrl = core["ctrl"]
    cs = core["control_split"]

    def independent_abs_z(t: np.ndarray, c: np.ndarray) -> np.ndarray:
        from scipy.stats import rankdata

        comb = np.vstack([t.astype(np.float32), c.astype(np.float32)])
        ranks = rankdata(comb, axis=0)
        n1, n2 = len(t), len(c)
        N = n1 + n2
        R1 = ranks[:n1].sum(axis=0)
        U1 = R1 - n1 * (n1 + 1) / 2.0
        mu = n1 * n2 / 2.0
        mean_rank = (N + 1) / 2.0
        sum_sq = np.sum((ranks - mean_rank) ** 2, axis=0)
        var = (n1 * n2 / (N * (N - 1))) * sum_sq
        z = np.where(var > 1e-12, (U1 - mu) / np.sqrt(np.maximum(var, 1e-12)), 0.0)
        return np.abs(z).astype(np.float32)

    spot = {}
    # choose 2 train + 1 eval per split maybe use conditions with smallest z arrays? Use first of some cell lines.
    tr_de_idx = {str(c): i for i, c in enumerate(tr_de["condition_id"].astype(str))}
    ev_de_idx = {str(c): i for i, c in enumerate(ev_de["condition_id"].astype(str))}
    # train samples: smallest pb condition and a median-ish one
    tr_sorted = core["train_df"].sort_values("pb_count")
    tr_pick = [tr_sorted.iloc[0], tr_sorted.iloc[len(tr_sorted) // 2]]
    for row in tr_pick:
        cid = str(row.condition_id)
        t = np.asarray(tr_pb[int(row.pb_start) : int(row.pb_start) + int(row.pb_count)], dtype=np.float32)
        c = np.asarray(ctrl[cs[f"half_a_idx_{row.cell_line}"]], dtype=np.float32)
        z = independent_abs_z(t, c)
        ref = np.asarray(tr_de["abs_z"][tr_de_idx[cid]])
        spot[f"train:{cid}"] = {
            "n_t": int(len(t)), "n_c": int(len(c)),
            "max_abs_z_diff": float(np.max(np.abs(z - ref))),
            "mask_agreement": float(np.mean((z >= 3.7) == (ref >= 3.7))),
            "n_selected_ours": int((z >= 3.7).sum()), "n_selected_ref": int((ref >= 3.7).sum()),
        }
    # eval one from unseen_moa and one from unseen_drug/pert
    for sp in SPLITS:
        row = core["eval_df"][core["eval_df"]["split_short"] == sp].iloc[0]
        cid = str(row.condition_id)
        t = np.asarray(ev_pb[int(row.pb_start) : int(row.pb_start) + int(row.pb_count)], dtype=np.float32)
        c = np.asarray(ctrl[cs[f"half_b_idx_{row.cell_line}"]], dtype=np.float32)
        z = independent_abs_z(t, c)
        ref = np.asarray(ev_de["abs_z"][ev_de_idx[cid]])
        spot[f"{sp}:{cid}"] = {
            "n_t": int(len(t)), "n_c": int(len(c)),
            "max_abs_z_diff": float(np.max(np.abs(z - ref))),
            "mask_agreement": float(np.mean((z >= 3.7) == (ref >= 3.7))),
            "n_selected_ours": int((z >= 3.7).sum()), "n_selected_ref": int((ref >= 3.7).sum()),
        }
    out["independent_scipy_wilcoxon_spots"] = spot
    return out


def recompute_slab_block(
    work: Path,
    core: dict[str, Any],
    extra: dict[str, Any],
    *,
    condition_id: str,
    block_start: int,
    block_len: int,
    slot: int,
    cap: int,
    mode: str,
    zero_policy: str,
) -> dict[str, Any]:
    """Recompute one slab (condition, slot) block from raw exported arrays and compare."""
    d = core["dir"]
    n = core["n_genes"]
    genes = core["genes"]
    tr_row = core["train_df"].set_index("condition_id").loc[condition_id]
    cl = str(tr_row["cell_line"])
    prior = None
    if slot == 0:
        prior = np.zeros(n, dtype=np.float32)
    elif slot == 1:
        pk = str(tr_row["prior_pert_key"])
        pk_idx = {str(k): i for i, k in enumerate(core["prior_names"]["pert_keys"])}[pk]
        prior = core["priors"]["delta_pert"][pk_idx].astype(np.float32)
    elif slot == 2:
        ck_idx = {str(k): i for i, k in enumerate(core["prior_names"]["cell_keys"])}[cl.upper()]
        prior = core["priors"]["delta_cell"][ck_idx].astype(np.float32)
    elif slot == 7:
        prior = core["priors"]["delta_global"].astype(np.float32)
    else:
        raise ValueError(slot)
    de_idx = {str(c): i for i, c in enumerate(core["de_train"]["condition_id"].astype(str))}[condition_id]
    mask = np.asarray(core["de_train"]["abs_z"][de_idx] >= 3.7)
    idx = np.flatnonzero(mask)
    n_tr_pb = int(core["train_df"]["pb_count"].sum())
    tr_pb = np.memmap(d / "train_pbs.f32", dtype=np.float32, mode="r", shape=(n_tr_pb, n))
    ctrl = core["ctrl"]
    if mode == "per_pb":
        pair = np.load(d / "train_pairing_ot_cap27.npz")
        t_global = pair[condition_id + "__t"].astype(np.int64)[:cap]
        c_global = pair[condition_id + "__c"].astype(np.int64)[:cap]
        s = int(tr_row["pb_start"])
        Y = np.asarray(tr_pb[s + t_global][:, idx], dtype=np.float32)
        X = np.asarray(ctrl[c_global][:, idx], dtype=np.float32)
        prior_sel = prior[idx]
        x_base = np.maximum(0.0, X + prior_sel[None, :]).astype(np.float32)
        delta = (Y - x_base).astype(np.float32)
        nb, nd = delta.shape
        # independent chunk feature construction matching zero policy + sample-major sorting
        if zero_policy == "up":
            pos = delta >= 0.0
            neg = delta < 0.0
        elif zero_policy == "drop":
            pos = delta > 0.0
            neg = delta < 0.0
        else:
            raise ValueError(zero_policy)
        include = pos | neg
        absd = np.abs(delta)
        order = np.argsort(-absd, axis=1, kind="stable")
        d_s = np.take_along_axis(delta, order, axis=1)
        xb_s = np.take_along_axis(x_base, order, axis=1)
        pos_s = np.take_along_axis(pos, order, axis=1)
        inc_s = np.take_along_axis(include, order, axis=1)
        n_up = pos.sum(axis=1).astype(np.float32)
        n_down = neg.sum(axis=1).astype(np.float32)
        rank_pos = np.cumsum(pos_s, axis=1, dtype=np.int32) - 1
        rank_neg = np.cumsum(~pos_s & inc_s, axis=1, dtype=np.int32) - 1
        ranks = np.where(pos_s, rank_pos, rank_neg).astype(np.float32)
        rows_s, cols = np.nonzero(inc_s)
        n_rows = len(rows_s)
        feats = np.zeros((n_rows, 12), dtype=np.float32)
        feats[:, 0] = pos_s[rows_s, cols].astype(np.float32)
        feats[:, 1] = ranks[rows_s, cols]
        feats[:, 2] = n_up[rows_s]
        feats[:, 3] = n_down[rows_s]
        feats[:, 4 + int(slot)] = 1.0
        xb_out = xb_s[rows_s, cols].astype(np.float32)
        tgt_out = d_s[rows_s, cols].astype(np.float32)
        n_seq = int(((n_up + n_down) > 0).sum())
        if n_rows != block_len:
            return {"n_rows_expected": n_rows, "block_len": block_len, "error": "length mismatch"}
        slab_dir = work / "decoder" / "sciplex_train_data" / "per_pb_ot_cap26_27_up"
        feats_saved = np.load(slab_dir / "features.npy", mmap_mode="r")[block_start : block_start + block_len]
        xb_saved = np.load(slab_dir / "x_base.npy", mmap_mode="r")[block_start : block_start + block_len]
        tgt_saved = np.load(slab_dir / "target.npy", mmap_mode="r")[block_start : block_start + block_len]
        slot_saved = np.load(slab_dir / "slot.npy", mmap_mode="r")[block_start : block_start + block_len]
        return {
            "condition_id": condition_id, "slot": slot, "mode": mode, "n_rows": n_rows,
            "n_sequences": n_seq,
            "max_abs_feature_diff": float(np.max(np.abs(feats - feats_saved))) if n_rows else 0.0,
            "max_abs_xbase_diff": float(np.max(np.abs(xb_out - xb_saved))) if n_rows else 0.0,
            "max_abs_target_diff": float(np.max(np.abs(tgt_out - tgt_saved))) if n_rows else 0.0,
            "slot_rows_all_equal": bool(np.all(slot_saved == slot)),
        }
    else:
        # condition-mean recompute
        s = int(tr_row["pb_start"])
        c = int(tr_row["pb_count"])
        ybar = np.asarray(tr_pb[s : s + c], dtype=np.float64).mean(axis=0)
        ctrl_mean = extra["ctrl_mean_a64"][cl]
        x_base = np.maximum(0.0, ctrl_mean + prior.astype(np.float64)).astype(np.float32)
        delta = (ybar - x_base.astype(np.float64)).astype(np.float32)
        sf = build_sequence(
            delta, x_base, genes, slot=slot, mask=mask, zero_policy=zero_policy
        )
        feats = sf["features"]
        xb_out = sf["x_base"]
        tgt_out = sf["delta_target"]
        if len(feats) != block_len:
            return {"n_rows_expected": len(feats), "block_len": block_len, "error": "length mismatch"}
        slab_dir = work / "decoder" / "sciplex_train_data" / "condition_mean_up"
        feats_saved = np.load(slab_dir / "features.npy", mmap_mode="r")[block_start : block_start + block_len]
        xb_saved = np.load(slab_dir / "x_base.npy", mmap_mode="r")[block_start : block_start + block_len]
        tgt_saved = np.load(slab_dir / "target.npy", mmap_mode="r")[block_start : block_start + block_len]
        slot_saved = np.load(slab_dir / "slot.npy", mmap_mode="r")[block_start : block_start + block_len]
        return {
            "condition_id": condition_id, "slot": slot, "mode": mode, "n_rows": len(feats),
            "n_sequences": 1,
            "max_abs_feature_diff": float(np.max(np.abs(feats - feats_saved))) if len(feats) else 0.0,
            "max_abs_xbase_diff": float(np.max(np.abs(xb_out - xb_saved))) if len(feats) else 0.0,
            "max_abs_target_diff": float(np.max(np.abs(tgt_out - tgt_saved))) if len(feats) else 0.0,
            "slot_rows_all_equal": bool(np.all(slot_saved == slot)),
        }


def check_training_slabs(work: Path, core: dict[str, Any], extra: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for mode, subdir, caps in (
        ("per_pb", "per_pb_ot_cap26_27_up", {0: 26, 1: 26, 2: 27, 7: 27}),
        ("condition_mean", "condition_mean_up", {0: 1, 1: 1, 2: 1, 7: 1}),
    ):
        root = work / "decoder" / "sciplex_train_data" / subdir
        meta = json.loads((root / "dataset_metadata.json").read_text())
        feat = np.load(root / "features.npy", mmap_mode="r")
        xb = np.load(root / "x_base.npy", mmap_mode="r")
        tgt = np.load(root / "target.npy", mmap_mode="r")
        sl = np.load(root / "slot.npy", mmap_mode="r")
        n_rows = len(sl)
        slot_counts = {int(s): int((np.asarray(sl) == s).sum()) for s in sorted(set(np.asarray(sl).tolist()))}
        zero_counts: dict[str, int] = {}
        is_up_counts: dict[str, int] = {}
        sign_violations = 0
        onehot_violations = 0
        discrete_violations = 0
        # chunk compute stats and checks
        for st in range(0, n_rows, 2_000_000):
            en = min(st + 2_000_000, n_rows)
            f = np.asarray(feat[st:en])
            xbv = np.asarray(xb[st:en])
            t = np.asarray(tgt[st:en])
            slv = np.asarray(sl[st:en])
            if f.shape[1] != 12 or not np.all(np.isfinite(f)) or not np.all(np.isfinite(xbv)) or not np.all(np.isfinite(t)):
                raise RuntimeError("nonfinite slab values")
            if not np.all((f[:, 0] >= 0) & (f[:, 0] <= 1)):
                discrete_violations += 1
            if not np.all(np.isin(f[:, 0], [0.0, 1.0])):
                discrete_violations += 1
            # task one-hot matches slot column, inactive cols zero
            oh = np.zeros_like(f[:, 4:12])
            oh[np.arange(len(f)), slv.astype(np.int64)] = 1.0
            if not np.array_equal(f[:, 4:12], oh):
                onehot_violations += 1
            # sign checks + ranking bounds
            up = f[:, 0] > 0.5
            if np.any(up & (t < 0)) or np.any((~up) & (t >= 0)):
                sign_violations += 1
            if np.any(f[:, 1] < 0) or np.any(f[:, 1] != np.floor(f[:, 1])):
                discrete_violations += 1
            if np.any(up) and np.any(f[up, 1] >= f[up, 2]):
                discrete_violations += 1
            if np.any(~up) and np.any(f[~up, 1] >= f[~up, 3]):
                discrete_violations += 1
            for s in sorted(set(slv.tolist())):
                m = slv == s
                zero_counts[str(int(s))] = zero_counts.get(str(int(s)), 0) + int((t[m] == 0).sum())
                is_up_counts[str(int(s))] = is_up_counts.get(str(int(s)), 0) + int((f[m, 0] > 0.5).sum())
        # stats means/vars chunked
        sum_f = np.zeros(12, dtype=np.float64)
        sum_f2 = np.zeros(12, dtype=np.float64)
        sum_x = 0.0
        sum_x2 = 0.0
        sum_t = 0.0
        sum_abst = 0.0
        for st in range(0, n_rows, 5_000_000):
            en = min(st + 5_000_000, n_rows)
            f = np.asarray(feat[st:en], dtype=np.float64)
            xbv = np.asarray(xb[st:en], dtype=np.float64)
            t = np.asarray(tgt[st:en], dtype=np.float64)
            sum_f += f.sum(axis=0)
            sum_f2 += (f * f).sum(axis=0)
            sum_x += xbv.sum()
            sum_x2 += (xbv * xbv).sum()
            sum_t += t.sum()
            sum_abst += np.abs(t).sum()
        means = sum_f / n_rows
        vars_ = sum_f2 / n_rows - means * means
        x_mean = sum_x / n_rows
        x_var = sum_x2 / n_rows - x_mean * x_mean
        # condition_slot_rows
        csr = pd.read_parquet(root / "condition_slot_rows.parquet")
        tr_ids = set(core["train_df"]["condition_id"].astype(str))
        ev_ids = set(core["eval_df"]["condition_id"].astype(str))
        # row offsets per condition_slot_rows must sum to slab rows
        total_rows_csr = int(csr["n_rows"].sum()) if "n_rows" in csr.columns else -1
        cond_ids = csr["condition_id"].astype(str)
        # expected n_rows = cap * n_deg_mask for per_pb, = n_deg_mask for condition_mean
        de_map = {str(c): int((np.asarray(core["de_train"]["abs_z"][i]) >= 3.7).sum()) for i, c in enumerate(core["de_train"]["condition_id"].astype(str))}
        expected_rows = 0
        row_mismatch = 0
        for r in csr.itertuples():
            cid = str(r.condition_id)
            s = int(r.slot)
            n_deg = de_map[cid]
            if mode == "per_pb":
                exp = int(caps[s] * n_deg)
            else:
                exp = int(n_deg)
            expected_rows += exp
            if int(r.n_rows) != exp:
                row_mismatch += 1
            if hasattr(r, "n_deg_mask") and int(r.n_deg_mask) != n_deg:
                row_mismatch += 1
        # Block recomputation for small-DEG conditions
        csr = csr.copy()
        csr["row_start"] = csr["n_rows"].cumsum().shift(fill_value=0).astype(int)
        small = csr[csr["n_deg_mask"].between(3, 20)]["condition_id"].astype(str).unique().tolist()[:3]
        if not small:
            small = csr["condition_id"].astype(str).unique().tolist()[:2]
        block_checks = []
        for cid in small:
            for r in csr[csr["condition_id"].astype(str) == cid].sort_values("slot").itertuples():
                if int(r.n_rows) == 0:
                    continue
                s = int(r.slot)
                block_checks.append(
                    recompute_slab_block(
                        work, core, extra,
                        condition_id=cid, block_start=int(r.row_start), block_len=int(r.n_rows),
                        slot=s, cap=int(caps[s]), mode=mode, zero_policy=str(meta["zero_policy"]),
                    )
                )
        out[mode] = {
            "n_rows": int(n_rows),
            "metadata_n_rows": int(meta["n_rows"]),
            "slot_counts": slot_counts,
            "slot_fractions": {k: v / n_rows for k, v in slot_counts.items()},
            "slot_sequences_meta": meta.get("slot_sequences"),
            "feature_means_ours": [float(x) for x in means],
            "feature_means_meta_maxdiff": float(np.max(np.abs(means - np.asarray(meta["feature_means"])))),
            "feature_vars_meta_maxdiff": float(np.max(np.abs(vars_ - np.asarray(meta["feature_vars"])))),
            "x_base_mean_ours": float(x_mean),
            "x_base_mean_meta_diff": float(abs(x_mean - meta["x_base_mean"])),
            "x_base_var_diff": float(abs(x_var - meta["x_base_var"])),
            "target_mean_diff": float(abs(sum_t / n_rows - meta["target_mean"])),
            "target_abs_mean_diff": float(abs(sum_abst / n_rows - meta["target_abs_mean"])),
            "target_zero_total": int(sum(zero_counts.values())),
            "target_zero_fraction": float(sum(zero_counts.values()) / n_rows),
            "target_zero_counts_by_slot": zero_counts,
            "target_zero_fraction_by_slot": {k: v / slot_counts[int(k)] for k, v in zero_counts.items()},
            "is_up_fraction_by_slot": {k: v / slot_counts[int(k)] for k, v in is_up_counts.items()},
            "sign_violation_chunks": int(sign_violations),
            "onehot_violation_chunks": int(onehot_violations),
            "discrete_violation_chunks": int(discrete_violations),
            "condition_slot_rows_sum": total_rows_csr,
            "condition_slot_rows_expected_rows": int(expected_rows),
            "condition_slot_row_mismatch_count": int(row_mismatch),
            "all_conditions_train": bool(set(cond_ids) == tr_ids),
            "n_conditions_in_csr": int(cond_ids.nunique()),
            "n_eval_conditions_in_csr": int(len(set(cond_ids) & ev_ids)),
            "block_recompute_checks": block_checks,
        }
    return out


def check_artifacts(work: Path, core: dict[str, Any], results_dir: Path) -> dict[str, Any]:
    out: dict[str, Any] = {}
    manifest_path = results_dir / "sciplex_decoder_artifacts_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    file_mismatches = []
    n_files = 0
    for key, rec in manifest.items():
        d = Path(rec["run_dir"])
        for fname, fmeta in rec["files"].items():
            n_files += 1
            p = d / fname
            if not p.exists():
                file_mismatches.append({"key": key, "file": fname, "error": "missing"})
                continue
            if p.stat().st_size != int(fmeta["bytes"]) or sha256_file(p) != fmeta["sha256"]:
                file_mismatches.append({"key": key, "file": fname, "error": "hash_or_size"})
    out["manifest"] = {
        "n_runs": len(manifest),
        "n_files": n_files,
        "mismatches": file_mismatches,
        "all_hashes_match": len(file_mismatches) == 0,
    }
    # Inspect all custom checkpoints
    root = work / "decoder" / "sciplex_custom"
    meta_paths = sorted(root.rglob("decoder_metadata.json"))
    runs = []
    param_vecs: dict[str, list[np.ndarray]] = defaultdict(list)
    hashes_by_variant: dict[str, list[str]] = defaultdict(list)
    model_hashes_all = []
    for mp in meta_paths:
        d = mp.parent
        meta = json.loads(mp.read_text())
        state, cfg, genes, md = load_decoder_np(d)
        layout = assert_layout(state, str(d))
        summary = json.loads((d / "run_summary.json").read_text())
        lc = pd.read_csv(d / "loss_curve.csv")
        variant = str(meta.get("variant"))
        seed = int(meta.get("seed"))
        md_diff = float(np.max(np.abs(md.astype(np.float64) - core["priors"]["delta_global"].astype(np.float64))))
        # flattened parameter vector
        pv = np.concatenate([
            state["mlp.1.weight"].ravel(), state["mlp.1.bias"].ravel(),
            state["mlp.3.weight"].ravel(), state["mlp.3.bias"].ravel(),
            state["mlp.5.weight"].ravel(), state["mlp.5.bias"].ravel(),
            state["mlp.7.weight"].ravel(), state["mlp.7.bias"].ravel(),
            state["bn0.weight"].ravel(), state["bn0.bias"].ravel(),
        ])
        param_vecs[variant].append(pv)
        mh = sha256_file(d / "model.safetensors")
        hashes_by_variant[variant].append(mh)
        model_hashes_all.append(mh)
        runs.append({
            "variant": variant, "seed": seed, "dir": str(d), "model_sha256": mh,
            "config": cfg, "genes_equal_extracted": genes == core["genes"],
            "mean_delta_global_maxdiff_vs_train_prior": md_diff,
            "layout": layout,
            "hyperparameters": meta.get("hyperparameters"),
            "loss_final_epoch": meta.get("loss_final_epoch"),
            "loss_curve_last_step": int(lc["step"].iloc[-1]) if len(lc) else None,
            "loss_curve_rows": int(len(lc)),
            "run_summary_final_loss": summary.get("final_loss"),
            "run_summary_matches_meta": abs(float(summary.get("final_loss", np.nan)) - float(meta.get("loss_final_epoch", np.nan))) < 1e-12,
            "device": meta.get("device"),
            "data_mode": (meta.get("data_metadata") or {}).get("mode"),
            "zero_policy": (meta.get("data_metadata") or {}).get("zero_policy"),
            "n_rows_meta": (meta.get("data_metadata") or {}).get("n_rows"),
            "wall_seconds_train": meta.get("wall_seconds_train"),
            "wall_seconds_total": meta.get("wall_seconds_total"),
        })
    out["runs"] = runs
    out["n_runs"] = len(runs)
    out["n_unique_model_hashes"] = len(set(model_hashes_all))
    out["variant_summary"] = {}
    for variant, items in sorted((v, [r for r in runs if r["variant"] == v]) for v in sorted({r["variant"] for r in runs})):
        pvs = param_vecs[variant]
        pdist = []
        for i in range(len(pvs)):
            for j in range(i + 1, len(pvs)):
                pdist.append(float(np.linalg.norm(pvs[i] - pvs[j])))
        out["variant_summary"][variant] = {
            "n_seeds": len(items),
            "seeds": sorted(int(x["seed"]) for x in items),
            "all_model_hashes_unique": len(set(hashes_by_variant[variant])) == len(items),
            "model_hashes": hashes_by_variant[variant],
            "min_pairwise_param_l2": float(min(pdist)) if pdist else None,
            "max_pairwise_param_l2": float(max(pdist)) if pdist else None,
            "n_pairs": len(pdist),
            "final_loss_mean": float(np.mean([x["loss_final_epoch"] for x in items])),
            "final_loss_sd": float(np.std([x["loss_final_epoch"] for x in items], ddof=1)) if len(items) > 1 else 0.0,
            "train_wall_mean": float(np.mean([x["wall_seconds_train"] for x in items])),
            "configs_identical_to_official": all(
                r["config"] == {"input_dim": 12, "hidden_dims": [32, 32, 32]} for r in items
            ),
            "keys_identical_to_official": all(
                set(r["layout"]["keys_sorted"]) == REQUIRED_KEYS for r in items
            ),
            "steps_meta_unique": sorted({int(r["hyperparameters"]["steps"]) for r in items if r.get("hyperparameters")}),
            "batch_size_meta_unique": sorted({int(r["hyperparameters"]["batch_size"]) for r in items if r.get("hyperparameters")}),
            "epochs_meta_unique": sorted({int(r["hyperparameters"]["epochs"]) for r in items if r.get("hyperparameters")}),
            "lr_meta_unique": sorted({float(r["hyperparameters"]["lr"]) for r in items if r.get("hyperparameters")}),
            "alpha_meta_unique": sorted({float(r["hyperparameters"]["alpha"]) for r in items if r.get("hyperparameters")}),
            "n_rows_meta_unique": sorted({int(r["n_rows_meta"]) for r in items}),
            "genes_equal_extracted_all": all(r["genes_equal_extracted"] for r in items),
            "mean_delta_global_maxdiff": max(r["mean_delta_global_maxdiff_vs_train_prior"] for r in items),
        }
    out["custom_model_sha256_all_unique"] = len(set(model_hashes_all)) == len(model_hashes_all)
    return out


def check_official(official_dir: Path, core: dict[str, Any], extra: dict[str, Any], results_dir: Path) -> dict[str, Any]:
    state, cfg, genes, md = load_decoder_np(official_dir)
    layout = assert_layout(state, "official sciplex")
    # check raw key file order
    raw_md = json.loads((official_dir / "mean_delta_global.json").read_text())
    raw_keys = list(raw_md.keys())
    raw_vals = np.asarray([float(v) for v in raw_md.values()], dtype=np.float64)
    out = {
        "config": cfg,
        "n_genes": len(genes),
        "genes_equal_extracted": genes == core["genes"],
        "raw_keys_uppercase_equal_extracted": [str(k).upper() for k in raw_keys] == core["genes"],
        "raw_keys_uppercase_unique": len({str(k).upper() for k in raw_keys}) == len(raw_keys),
        "raw_key_case_examples": {"first5": raw_keys[:5], "last5": raw_keys[-5:]},
        "mean_delta_global_abs_mean": float(np.mean(np.abs(raw_vals))),
        "mean_delta_global_norm2": float(np.linalg.norm(raw_vals)),
        "layout": layout,
        "inferred_rows_batch4096": int(layout["num_batches_tracked"] * 4096),
        "layout_check_ok": True,
    }
    # Alignment against clean train priors and bundle priors shifted/unshifted/right
    def pearson(a, b):
        return _pearson(a, b)

    def shift_left(v):
        arr = np.asarray(v, dtype=np.float64)
        outv = np.zeros_like(arr)
        if arr.size > 1:
            outv[:-1] = arr[1:]
        return outv

    def shift_right(v):
        arr = np.asarray(v, dtype=np.float64)
        outv = np.zeros_like(arr)
        if arr.size > 1:
            outv[1:] = arr[:-1]
        return outv

    alignment = {}
    # train-only global prior vs HF md
    dg = core["priors"]["delta_global"].astype(np.float64)
    alignment["train_delta_global_vs_hf"] = {
        "unshifted_r": pearson(dg, md),
        "shifted_left_r": pearson(shift_left(dg), md),
        "shifted_right_r": pearson(shift_right(dg), md),
        "cosine_shifted_left": float(np.dot(shift_left(dg), md) / (np.linalg.norm(shift_left(dg)) * np.linalg.norm(md))),
        "rel_l2_shifted_left": float(np.linalg.norm(shift_left(dg) - md) / np.linalg.norm(md)),
    }
    for sp in SPLITS:
        arr = extra.get("bundle_data_cache", {}).get(sp)
        if arr is None:
            arr = np.load(extra["bundle_arrays_path"](sp))
        prior_delta = arr["prior_delta"].astype(np.float64).mean(axis=0)
        eval_delta = (arr["true_treated_mean"].astype(np.float64) - arr["true_ctrl_mean"].astype(np.float64)).mean(axis=0)
        alignment[sp] = {
            "prior_unshifted_r": pearson(prior_delta, md),
            "prior_shifted_left_r": pearson(shift_left(prior_delta), md),
            "prior_shifted_right_r": pearson(shift_right(prior_delta), md),
            "prior_shifted_left_cosine": float(np.dot(shift_left(prior_delta), md) / (np.linalg.norm(shift_left(prior_delta)) * np.linalg.norm(md))),
            "prior_shifted_left_rel_l2": float(np.linalg.norm(shift_left(prior_delta) - md) / np.linalg.norm(md)),
            "eval_mean_unshifted_r": pearson(eval_delta, md),
            "eval_mean_shifted_left_r": pearson(shift_left(eval_delta), md),
        }
    out["alignment_independent"] = alignment
    # stored alignment JSON for compare
    ap = results_dir / "alignment_sciplex.json"
    if ap.exists():
        out["alignment_reported"] = json.loads(ap.read_text())
    return out


# ---------------------------------------------------------------------------
# Independent evaluation
# ---------------------------------------------------------------------------


def build_eval_records(
    core: dict[str, Any],
    extra: dict[str, Any],
    *,
    protocol: str,
    slot_override: int | None = None,
    zero_policy: str = "drop",
    use_bundle_predata: bool = True,
) -> list[dict[str, Any]]:
    """Build oracle sequences for all 956 eval conditions.

    If use_bundle_predata is True, uses saved bundle arrays (which are verified
    separately to match recomputed means/priors bit-exactly); otherwise uses
    recomputed eval means/ctrl means/priors.
    """
    ev = core["eval_df"]
    genes = core["genes"]
    n = core["n_genes"]
    records: list[dict[str, Any]] = []
    eval_mean_lookup = {str(c): int(i) for i, c in enumerate(ev["condition_id"].astype(str))}
    bundle_data: dict[str, dict[str, np.ndarray]] = extra.get("bundle_data_cache", {})
    for sp in SPLITS:
        if sp not in bundle_data:
            arr = np.load(extra["bundle_dir"](sp) / "arrays.npz")
            bundle_data[sp] = {k: arr[k] for k in arr.files}
    extra["bundle_data_cache"] = bundle_data
    bundle_pos = extra.get("bundle_pos_cache", {})
    for sp in SPLITS:
        if sp not in bundle_pos:
            cids = core["eval_df"][core["eval_df"]["split_short"] == sp]["condition_id"].astype(str).tolist()
            bundle_pos[sp] = {c: j for j, c in enumerate(cids)}
    extra["bundle_pos_cache"] = bundle_pos
    for i, row in enumerate(ev.itertuples()):
        sp = str(row.split_short)
        cid = str(row.condition_id)
        cl = str(row.cell_line)
        b = bundle_data[sp]
        bi = bundle_pos[sp][cid]
        mu_t = b["true_treated_mean"][bi].astype(np.float64)
        mu_c = b["true_ctrl_mean"][bi].astype(np.float64)
        if use_bundle_predata:
            prior_vec = b["prior_delta"][bi].astype(np.float32)
        else:
            prior_vec = extra["prior_by_cid"][cid].astype(np.float32)
            mu_t = extra["eval_means"][i].astype(np.float64)
            mu_c = extra["ctrl_mean_b32"][cl].astype(np.float64)
        x_base = np.maximum(0.0, mu_c + prior_vec.astype(np.float64)).astype(np.float32)
        delta = (mu_t - x_base.astype(np.float64)).astype(np.float64)
        slot = int(extra["prior_by_slot"](row)) if slot_override is None else int(slot_override)
        # If slot override, recompute prior vector for that slot (only when prior defined)
        if slot_override is not None:
            if slot == 0:
                pv = np.zeros(n, dtype=np.float32)
            elif slot == 2:
                ck = {str(k): j for j, k in enumerate(core["prior_names"]["cell_keys"])}[cl.upper()]
                pv = core["priors"]["delta_cell"][ck].astype(np.float32)
            elif slot == 7:
                pv = core["priors"]["delta_global"].astype(np.float32)
            elif slot == 1:
                pk = str(row.prior_pert_key)
                pidx = {str(k): j for j, k in enumerate(core["prior_names"]["pert_keys"])}
                if pk not in pidx:
                    continue
                pv = core["priors"]["delta_pert"][pidx[pk]].astype(np.float32)
            else:
                raise ValueError(slot)
            x_base = np.maximum(0.0, mu_c + pv.astype(np.float64)).astype(np.float32)
            delta = (mu_t - x_base.astype(np.float64)).astype(np.float64)
        de_i = eval_mean_lookup[cid]
        mask = np.asarray(core["de_eval"]["abs_z"][de_i] >= 3.7)
        if protocol == "clean":
            sf = build_sequence(delta, x_base, genes, slot=slot, mask=mask, zero_policy=zero_policy)
            clean_idx = sf["gene_indices"].astype(np.int64)
        elif protocol == "shifted":
            delta_shift = np.zeros(n, dtype=np.float64)
            x_shift = np.zeros(n, dtype=np.float32)
            mask_shift = np.zeros(n, dtype=bool)
            if n > 1:
                delta_shift[:-1] = delta[1:]
                x_shift[:-1] = x_base[1:]
                mask_shift[:-1] = mask[1:]
            sf = build_sequence(delta_shift, x_shift, genes, slot=slot, mask=mask_shift, zero_policy=zero_policy)
            clean_idx = sf["gene_indices"].astype(np.int64) + 1
            if np.any(clean_idx >= n) or np.any(clean_idx < 0):
                raise RuntimeError("shift map out of bounds")
        else:
            raise ValueError(protocol)
        top100 = np.argsort(-np.abs(mu_t - mu_c), kind="stable")[:100]
        records.append({
            "split": sp,
            "slot": int(slot),
            "condition_id": cid,
            "pert_id": str(row.pert_id),
            "true_expr": mu_t,
            "ctrl_expr": mu_c,
            "x_base": x_base,
            "seq": sf,
            "seq_gene_indices": clean_idx,
            "top100_idx": top100,
        })
    return records


def evaluate_state_on_records(state: dict[str, np.ndarray], records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for rec in records:
        sf = rec["seq"]
        idx = rec["seq_gene_indices"]
        if len(sf["gene_indices"]) > 0:
            d_hat = decoder_forward_np(state, sf["features"], sf["x_base"])
        else:
            d_hat = np.zeros(0, dtype=np.float32)
        xb32 = rec["x_base"].astype(np.float32)
        pred_res = np.zeros_like(xb32)
        if len(idx) > 0:
            pred_res[idx] = d_hat
        pred_expr = xb32 + pred_res
        m = condition_metrics(
            true_expr=rec["true_expr"], pred_expr=pred_expr, ctrl_expr=rec["ctrl_expr"],
            x_base=rec["x_base"], delta_target=sf["delta_target"], delta_pred=d_hat,
            seq_idx=idx, top100_idx=rec["top100_idx"],
        )
        rows.append({
            "split": rec["split"], "condition_id": rec["condition_id"], "slot": int(rec["slot"]),
            **m,
        })
    return rows


def evaluate_baselines(records: list[dict[str, Any]]) -> dict[str, Any]:
    """x_base-only and split-mean/control-only simple baselines."""
    out: dict[str, Any] = {}
    # x_base-only per condition
    xb_rows = []
    for rec in records:
        sf = rec["seq"]
        xb32 = rec["x_base"].astype(np.float32)
        m = condition_metrics(
            true_expr=rec["true_expr"], pred_expr=xb32, ctrl_expr=rec["ctrl_expr"],
            x_base=rec["x_base"], delta_target=np.zeros_like(sf["delta_target"]),
            delta_pred=np.zeros_like(sf["delta_target"]), seq_idx=sf["gene_indices"],
            top100_idx=rec["top100_idx"],
        )
        xb_rows.append({"split": rec["split"], "condition_id": rec["condition_id"], "slot": rec["slot"], **m})
    out["x_base_only"] = summarize_rows(xb_rows)

    # split-mean treated profile baseline and split-mean delta-on-control baseline
    mean_rows = []
    for sp in SPLITS:
        sp_recs = [r for r in records if r["split"] == sp]
        mean_profile = np.mean(np.stack([r["true_expr"] for r in sp_recs], axis=0), axis=0)
        mean_delta = np.mean(np.stack([r["true_expr"] - r["ctrl_expr"] for r in sp_recs], axis=0), axis=0)
        for rec in sp_recs:
            sf = rec["seq"]
            idx = sf["gene_indices"]
            top = rec["top100_idx"]
            # full-vocab prediction of split mean profile
            m = condition_metrics(
                true_expr=rec["true_expr"], pred_expr=mean_profile.astype(np.float32), ctrl_expr=rec["ctrl_expr"],
                x_base=mean_profile.astype(np.float32), delta_target=np.zeros_like(sf["delta_target"]),
                delta_pred=np.zeros_like(sf["delta_target"]), seq_idx=idx, top100_idx=top,
            )
            mean_rows.append({"split": sp, "condition_id": rec["condition_id"], "baseline": "split_mean_profile", **m})
            pred = np.maximum(0.0, rec["ctrl_expr"] + mean_delta).astype(np.float32)
            m2 = condition_metrics(
                true_expr=rec["true_expr"], pred_expr=pred, ctrl_expr=rec["ctrl_expr"],
                x_base=rec["x_base"], delta_target=(rec["true_expr"][idx] - rec["x_base"][idx]).astype(np.float32),
                delta_pred=(pred[idx] - rec["x_base"][idx]).astype(np.float32), seq_idx=idx, top100_idx=top,
            )
            mean_rows.append({"split": sp, "condition_id": rec["condition_id"], "baseline": "split_mean_delta_on_ctrl", **m2})
            # control-only baseline
            m3 = condition_metrics(
                true_expr=rec["true_expr"], pred_expr=rec["ctrl_expr"].astype(np.float32), ctrl_expr=rec["ctrl_expr"],
                x_base=rec["x_base"], delta_target=(rec["true_expr"][idx] - rec["x_base"][idx]).astype(np.float32),
                delta_pred=(rec["ctrl_expr"][idx] - rec["x_base"][idx]).astype(np.float32), seq_idx=idx, top100_idx=top,
            )
            mean_rows.append({"split": sp, "condition_id": rec["condition_id"], "baseline": "ctrl_only", **m3})
    # summarize by baseline/split
    df = pd.DataFrame(mean_rows)
    out["split_mean_and_ctrl_baselines"] = {}
    for (bname, sp), sub in df.groupby(["baseline", "split"]):
        out["split_mean_and_ctrl_baselines"][f"{bname}|{sp}"] = summarize_row_group(sub)
    return out


KEYS_FOR_SUMMARY = [
    "r_full", "r2_full", "r2_pearson_full", "r_delta_full", "r2_delta_full",
    "r_top100", "r2_top100", "r2_pearson_top100", "r_base_full", "r2_base_full",
    "r_base_top100", "r2_base_top100", "r_seq", "r2_seq", "r2_pearson_seq",
    "rmse_seq", "mae_seq", "bias_seq", "r_res", "r2_res", "rmse_res", "mae_res",
    "bias_res", "sign_acc", "wrong_sign_frac", "overpred_ratio", "frac_overpred",
    "rank_corr_res", "r_base_seq", "r2_base_seq", "n_seq_genes",
    "rmse_full", "mae_full", "bias_full", "overpred_ratio_full",
]


def summarize_row_group(sub: pd.DataFrame) -> dict[str, Any]:
    out = {"n": int(len(sub))}
    for m in KEYS_FOR_SUMMARY:
        if m in sub.columns:
            vals = sub[m].to_numpy(dtype=np.float64)
            vals = vals[np.isfinite(vals)]
            if len(vals):
                out[m] = {
                    "mean": float(vals.mean()),
                    "sem": float(vals.std(ddof=1) / np.sqrt(len(vals))) if len(vals) > 1 else 0.0,
                }
    return out


def summarize_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    df = pd.DataFrame(rows)
    out = {}
    for sp, sub in df.groupby("split"):
        out[str(sp)] = summarize_row_group(sub)
    out["ALL"] = summarize_row_group(df)
    return out


def summarize_variant_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    df = pd.DataFrame(rows)
    out = {}
    for sp, sub in df.groupby("split"):
        per = sub.groupby("condition_id")[KEYS_FOR_SUMMARY].mean(numeric_only=True)
        summ = summarize_row_group(per.reset_index())
        # seed SD across seed means if seed column exists
        if "seed" in sub.columns:
            for m in KEYS_FOR_SUMMARY:
                if m in sub.columns and m in summ and isinstance(summ[m], dict):
                    seed_means = sub.groupby("seed")[m].mean(numeric_only=True)
                    summ[m]["seed_mean_sd"] = float(seed_means.std(ddof=1)) if len(seed_means) > 1 else 0.0
                    summ[m]["seed_means"] = [float(x) for x in seed_means.tolist()]
        out[str(sp)] = summ
    return out


def compare_metric_json(
    ours: dict[str, Any],
    reported_path: Path,
    variants: list[str],
) -> dict[str, Any]:
    if not reported_path.exists():
        return {"missing": str(reported_path)}
    df = pd.read_csv(reported_path)
    comp = {}
    max_abs = 0.0
    for variant in variants:
        comp[variant] = {}
        for sp in SPLITS:
            comp[variant][sp] = {}
            for m in KEYS_FOR_SUMMARY:
                row = df[(df["variant"] == variant) & (df["split"] == sp) & (df["metric"] == m)]
                if row.empty or m not in ours.get(variant, {}).get(sp, {}):
                    continue
                if not isinstance(ours[variant][sp][m], dict):
                    continue
                o = float(row.iloc[0]["mean"])
                i = float(ours[variant][sp][m].get("mean", np.nan))
                d = abs(o - i)
                max_abs = max(max_abs, d)
                comp[variant][sp][m] = {"reported": o, "independent": i, "abs_diff": d}
    return {"max_abs_diff": float(max_abs), "details": comp}


def compare_paired_json(
    ours_paired: dict[str, Any], reported_path: Path, variants: list[str]
) -> dict[str, Any]:
    if not reported_path.exists():
        return {"missing": str(reported_path)}
    df = pd.read_csv(reported_path)
    comp = {}
    max_abs = 0.0
    for variant in variants:
        comp[variant] = {}
        for sp in SPLITS:
            comp[variant][sp] = {}
            for m in KEYS_FOR_SUMMARY:
                row = df[(df["custom_variant"] == variant) & (df["split"] == sp) & (df["metric"] == m)]
                if row.empty or m not in ours_paired.get(variant, {}).get(sp, {}):
                    continue
                o = float(row.iloc[0]["mean_diff"])
                i = float(ours_paired[variant][sp][m]["mean_diff"])
                d = abs(o - i)
                max_abs = max(max_abs, d)
                comp[variant][sp][m] = {"reported": o, "independent": i, "abs_diff": d}
    return {"max_abs_diff": float(max_abs), "details": comp}


def recompute_sanity_variants(official_state, shifted_records, clean_records) -> dict[str, Any]:
    # base shifted/unshifted already done in main; here convention sensitivity diagnostics
    out = {}
    for variant in ("rank_1based", "isup_pm1", "rank_half", "slot0", "slot2", "slot7"):
        rows = []
        for rec in shifted_records:
            sf = rec["seq"]
            F = sf["features"].copy()
            if variant == "rank_1based":
                F[:, 1] += 1.0
            elif variant == "isup_pm1":
                F[:, 0] = np.where(F[:, 0] > 0.5, 1.0, -1.0)
            elif variant == "rank_half":
                F[:, 1] *= 0.5
            elif variant.startswith("slot"):
                new_slot = int(variant[4:])
                F[:, 4:12] = 0.0
                F[:, 4 + new_slot] = 1.0
            d_hat = decoder_forward_np(official_state, F, sf["x_base"]) if len(F) else np.zeros(0, np.float32)
            idx = rec["seq_gene_indices"]
            pred_res = np.zeros_like(rec["x_base"], dtype=np.float32)
            if len(idx):
                pred_res[idx] = d_hat
            pred_expr = rec["x_base"].astype(np.float32) + pred_res
            m = condition_metrics(
                true_expr=rec["true_expr"], pred_expr=pred_expr, ctrl_expr=rec["ctrl_expr"],
                x_base=rec["x_base"], delta_target=sf["delta_target"], delta_pred=d_hat,
                seq_idx=idx, top100_idx=rec["top100_idx"],
            )
            rows.append({"split": rec["split"], "condition_id": rec["condition_id"], **m})
        df = pd.DataFrame(rows)
        out[variant] = {
            "r_res": float(df["r_res"].mean()),
            "sign_acc": float(df["sign_acc"].mean()),
            "r2_seq": float(df["r2_seq"].mean()),
            "rmse_seq": float(df["rmse_seq"].mean()),
            "r_delta_full": float(df["r_delta_full"].mean()),
        }
    return out


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--work-dir", type=Path, default=WORK_DEFAULT)
    parser.add_argument("--repro-dir", type=Path, default=REPRO_DEFAULT)
    parser.add_argument("--model-dir", type=Path, default=MODEL_DEFAULT)
    parser.add_argument("--results-dir", type=Path, default=REPORT_RESULTS_DEFAULT)
    parser.add_argument("--out-json", type=Path, default=OUT_DEFAULT)
    parser.add_argument("--skip-prior-pass", action="store_true")
    parser.add_argument("--skip-raw-hash", action="store_true")
    args = parser.parse_args()
    t0 = time.time()
    work = args.work_dir
    results = args.results_dir
    out: dict[str, Any] = {
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "work_dir": str(work),
        "results_dir": str(results),
    }

    # ---- load core ----
    core = load_core(work)
    # helper callbacks for extra
    def bundle_dir(sp: str) -> Path:
        return work / "prepared" / "sciplex3" / sp

    def bundle_arrays_path(sp: str) -> Path:
        return bundle_dir(sp) / "arrays.npz"

    out["artifact_integrity"] = {
        "manifest_sha256": sha256_file(args.repro_dir / "splits" / "cellgemma_splits.json"),
        "work_manifest_sha256": core["metadata"].get("split_manifest_sha256"),
        "split_manifest_match": sha256_file(args.repro_dir / "splits" / "cellgemma_splits.json")
        == core["metadata"].get("split_manifest_sha256"),
    }
    # raw metadata checks (skip raw file hashing optionally)
    raw_check = check_raw_metadata(work, core)
    if args.skip_raw_hash:
        for v in raw_check["raw_file_checks"].values():
            v["sha256_actual"] = None
            v["sha256_match"] = None
    out["raw_metadata_checks"] = raw_check
    print(f"[audit] raw metadata done ({time.time()-t0:.1f}s)", flush=True)

    # recompute means / priors / bundle parity
    rec = recompute_means_priors_and_bundles(work, core, run_prior_pass=not args.skip_prior_pass)
    out["leakage_split_integrity"] = rec["leakage"]
    out["control_split"] = rec["control_split"]
    out["prior_checks"] = rec["prior_checks"]
    out["bundle_parity"] = rec["bundles"]
    print(f"[audit] means/priors/bundles done ({time.time()-t0:.1f}s)", flush=True)

    out["pairing_cache"] = check_pairing_cache(work, core)
    out["de_checks"] = check_de(core, work)
    print(f"[audit] pairing/de done ({time.time()-t0:.1f}s)", flush=True)

    extra = {
        "eval_means": rec["eval_means"],
        "prior_by_cid": rec["prior_by_cid"],
        "ctrl_mean_b32": rec["ctrl_mean_b32"],
        "ctrl_mean_b64": rec["ctrl_mean_b64"],
        "ctrl_mean_a32": rec["ctrl_mean_a32"],
        "ctrl_mean_a64": rec["ctrl_mean_a64"] if "ctrl_mean_a64" in rec else None,
        "bundle_dir": bundle_dir,
        "bundle_arrays_path": bundle_arrays_path,
        "bundle_data_cache": rec["bundle_compact"],
    }
    # need ctrl_mean_a64 in extra; recompute cheaply from core
    extra["ctrl_mean_a64"] = {
        cl: np.asarray(core["ctrl"][core["control_split"][f"half_a_idx_{cl}"]], dtype=np.float64).mean(axis=0)
        for cl in ("A549", "K562", "MCF7")
    }
    # slot router
    from_slot_map = {"cell": 2, "pert": 1, "global": 7}
    extra["prior_by_slot"] = lambda row: from_slot_map[str(row.prior_mode)]

    out["training_slabs"] = check_training_slabs(work, core, extra)
    print(f"[audit] training slabs done ({time.time()-t0:.1f}s)", flush=True)

    # ---- official decoder / shift ----
    official_dir = args.model_dir / "decoders" / "sciplex"
    out["official_decoder"] = check_official(official_dir, core, extra, results)
    official_state, _, _, _ = load_decoder_np(official_dir)
    print(f"[audit] official audit done ({time.time()-t0:.1f}s)", flush=True)

    # ---- rebuild sequences independently ----
    clean_records = build_eval_records(core, extra, protocol="clean", zero_policy="drop", use_bundle_predata=True)
    shifted_records = build_eval_records(core, extra, protocol="shifted", zero_policy="drop", use_bundle_predata=True)
    # also verify recomputed means/priors give same metrics on a small sample? Build use_bundle_predata=False full maybe expensive memory but eval means already; let's use false for clean to check maybe seq same; build recomputed records from recomputed arrays fast (no extra loading)
    clean_recomputed = build_eval_records(core, extra, protocol="clean", zero_policy="drop", use_bundle_predata=False)
    # compare sequences features/targets match bundle-derived
    seq_diff = {"features": 0.0, "x_base": 0.0, "target": 0.0}
    for r1, r2 in zip(clean_records, clean_recomputed, strict=True):
        sf1, sf2 = r1["seq"], r2["seq"]
        if len(sf1["features"]) == len(sf2["features"]):
            seq_diff["features"] = max(seq_diff["features"], float(np.max(np.abs(sf1["features"] - sf2["features"]))) if len(sf1["features"]) else 0.0)
            seq_diff["x_base"] = max(seq_diff["x_base"], float(np.max(np.abs(sf1["x_base"] - sf2["x_base"]))) if len(sf1["x_base"]) else 0.0)
            seq_diff["target"] = max(seq_diff["target"], float(np.max(np.abs(sf1["delta_target"] - sf2["delta_target"]))) if len(sf1["delta_target"]) else 0.0)
        else:
            seq_diff["features"] = float("inf")
    out["bundle_vs_recomputed_sequence_maxdiff"] = seq_diff

    # zero-delta counts in eval DE masks (clean data)
    zeros_eval = {}
    total_mask = zero_mask = 0
    max_seq_len = 0
    for r in clean_recomputed:
        de_i = {str(c): i for i, c in enumerate(core["de_eval"]["condition_id"].astype(str))}[r["condition_id"]]
        z = np.asarray(core["de_eval"]["abs_z"][de_i])
        mask = z >= 3.7
        if r["split"] not in zeros_eval:
            zeros_eval[r["split"]] = {"mask_total": 0, "zero_delta": 0}
        # delta full from true - x_base
        delta_full = r["true_expr"] - r["x_base"].astype(np.float64)
        nz = int((mask & (delta_full == 0)).sum())
        zeros_eval[r["split"]]["mask_total"] += int(mask.sum())
        zeros_eval[r["split"]]["zero_delta"] += nz
        total_mask += int(mask.sum())
        zero_mask += nz
        max_seq_len = max(max_seq_len, len(r["seq"]["gene_indices"]))
    out["eval_de_zero_delta_check"] = {"by_split": zeros_eval, "total_mask_genes": int(total_mask), "total_zero_delta_in_mask": int(zero_mask), "max_seq_len": int(max_seq_len)}

    # ---- evaluate official (shifted + unshifted) ----
    off_shift_rows = evaluate_state_on_records(official_state, shifted_records)
    off_clean_rows = evaluate_state_on_records(official_state, clean_records)
    for r in off_shift_rows:
        r["variant"] = "official"
        r["seed"] = -1
    out["official_shifted"] = summarize_rows(off_shift_rows)
    out["official_unshifted_clean"] = summarize_rows(off_clean_rows)
    # per-condition differences shifted vs unshifted
    df_s = pd.DataFrame(off_shift_rows).set_index(["split", "condition_id"]).sort_index()
    df_u = pd.DataFrame(off_clean_rows).set_index(["split", "condition_id"]).sort_index()
    diff_su = {}
    for m in ("r2_full", "r2_seq", "r_res", "sign_acc", "r_top100", "r2_top100"):
        d = (df_s[m] - df_u.reindex(df_s.index)[m]).abs()
        diff_su[m] = {"max_abs_per_condition": float(d.max()), "mean_abs": float(d.mean())}
    out["shifted_vs_unshifted_condition_metric_diffs"] = diff_su
    # conditions where gene0 in mask
    gene0_conditions = []
    for r in clean_records:
        de_i = {str(c): i for i, c in enumerate(core["de_eval"]["condition_id"].astype(str))}[r["condition_id"]]
        if bool(np.asarray(core["de_eval"]["abs_z"][de_i, 0]) >= 3.7):
            gene0_conditions.append({"split": r["split"], "condition_id": r["condition_id"]})
    out["gene0_de_eval_conditions"] = gene0_conditions
    # convention sensitivity
    out["official_sanity_convention_sensitivity"] = recompute_sanity_variants(official_state, shifted_records, clean_records)

    # compare official sanity gate JSON
    sg_path = results / "sanity_gate_sciplex.json"
    if sg_path.exists():
        sg = json.loads(sg_path.read_text())
        comp = {}
        for sp in SPLITS:
            rep = sg["official_shifted_appropriate_by_split"][sp]
            ours = out["official_shifted"][sp]
            comp[sp] = {}
            for k in ("r_full", "r2_full", "r_seq", "r2_seq", "r_top100", "r2_top100", "r_res", "sign_acc"):
                comp[sp][k] = {"reported": float(rep[k]), "independent": float(ours[k]["mean"]), "abs_diff": abs(float(rep[k]) - float(ours[k]["mean"]))}
        comp["ALL"] = {}
        for k in ("r_full", "r2_full", "r_seq", "r2_seq", "r_top100", "r2_top100", "r_res", "sign_acc"):
            comp["ALL"][k] = {"reported": float(sg["official_shifted_appropriate_overall"][k]), "independent": float(out["official_shifted"]["ALL"][k]["mean"]), "abs_diff": abs(float(sg["official_shifted_appropriate_overall"][k]) - float(out["official_shifted"]["ALL"][k]["mean"]))}
        out["sanity_gate_comparison"] = comp
    print(f"[audit] official eval done ({time.time()-t0:.1f}s)", flush=True)

    # ---- custom variant evaluation ----
    root = work / "decoder" / "sciplex_custom"
    variant_dirs: dict[str, list[tuple[int, Path]]] = defaultdict(list)
    for mp in sorted(root.rglob("decoder_metadata.json")):
        meta = json.loads(mp.read_text())
        v = str(meta.get("variant", ""))
        if v.startswith("asym_a50"):
            key = "a50"
        elif v.startswith("asym_a1"):
            key = "a1"
        elif v.startswith("condmean_a50"):
            key = "cm1"
        else:
            key = v
        variant_dirs[key].append((int(meta.get("seed", 0)), mp.parent))
    all_rows: dict[str, list[dict[str, Any]]] = {"official": [dict(r) for r in off_shift_rows]}
    for vkey, items in sorted(variant_dirs.items()):
        items = sorted(items)
        all_rows[vkey] = []
        for seed, ddir in items:
            state, _, _, _ = load_decoder_np(ddir)
            rows = evaluate_state_on_records(state, clean_records)
            for r in rows:
                r["variant"] = vkey
                r["seed"] = int(seed)
            all_rows[vkey].extend(rows)
    out["independent_variant_summaries"] = {k: summarize_variant_rows(v) for k, v in all_rows.items()}
    print(f"[audit] custom eval done ({time.time()-t0:.1f}s)", flush=True)

    # compare against reported oracle_metrics_primary
    out["comparison_vs_reported_oracle_metrics"] = compare_metric_json(
        out["independent_variant_summaries"], results / "sciplex_oracle_metrics_primary.csv",
        ["official", "a50", "a1", "cm1"],
    )

    # paired diffs seed-averaged
    def paired_for(variant_a: str, variant_b: str, *, seed_avg_b: bool = True, seed_avg_a: bool = True):
        df_a = pd.DataFrame(all_rows[variant_a])
        df_b = pd.DataFrame(all_rows[variant_b])
        if seed_avg_a and "seed" in df_a and df_a["seed"].nunique() > 1:
            df_a = df_a.groupby(["split", "condition_id"])[KEYS_FOR_SUMMARY].mean(numeric_only=True).reset_index()
        if seed_avg_b and "seed" in df_b and df_b["seed"].nunique() > 1:
            df_b = df_b.groupby(["split", "condition_id"])[KEYS_FOR_SUMMARY].mean(numeric_only=True).reset_index()
        out_p = {}
        for sp in SPLITS:
            sa = df_a[df_a["split"] == sp].set_index("condition_id").sort_index()
            sb = df_b[df_b["split"] == sp].set_index("condition_id").sort_index()
            idx = sa.index.intersection(sb.index)
            out_p[sp] = {}
            for m in KEYS_FOR_SUMMARY:
                if m in sa and m in sb:
                    out_p[sp][m] = paired_stats(sa.loc[idx, m].to_numpy(), sb.loc[idx, m].to_numpy(), n_boot=2000)
        return out_p

    paired_dict = {}
    for other in ("a50", "a1", "cm1"):
        if other in all_rows:
            paired_dict[other] = paired_for("official", other)
    out["independent_paired_official_minus_custom"] = paired_dict
    out["comparison_vs_reported_paired_opt_minus_custom"] = compare_paired_json(
        paired_dict, results / "sciplex_paired_diff_official_minus_custom.csv", [k for k in ("a50", "a1", "cm1") if k in paired_dict]
    )

    # ablation a50 - a1
    ablation = {}
    if "a50" in all_rows and "a1" in all_rows:
        pa = paired_for("a50", "a1")
        ablation = pa
        # all splits combined
        df_a = pd.DataFrame(all_rows["a50"]).groupby(["split", "condition_id"])[KEYS_FOR_SUMMARY].mean(numeric_only=True).reset_index()
        df_b = pd.DataFrame(all_rows["a1"]).groupby(["split", "condition_id"])[KEYS_FOR_SUMMARY].mean(numeric_only=True).reset_index()
        key = ["split", "condition_id"]
        joined = df_a.merge(df_b, on=key, suffixes=("_a", "_b"))
        ablation["ALL"] = {}
        for m in KEYS_FOR_SUMMARY:
            if f"{m}_a" in joined and f"{m}_b" in joined:
                ablation["ALL"][m] = paired_stats(joined[f"{m}_a"].to_numpy(), joined[f"{m}_b"].to_numpy(), n_boot=2000)
    out["independent_ablation_a50_minus_a1"] = ablation

    # Baselines
    out["independent_baselines"] = evaluate_baselines(clean_records)
    # paired official/a50 versus x_base baseline and split-mean profile
    base_xb = {}
    for rec in clean_records:
        sf = rec["seq"]
        m = condition_metrics(
            true_expr=rec["true_expr"], pred_expr=rec["x_base"].astype(np.float32), ctrl_expr=rec["ctrl_expr"],
            x_base=rec["x_base"], delta_target=np.zeros_like(sf["delta_target"]),
            delta_pred=np.zeros_like(sf["delta_target"]), seq_idx=sf["gene_indices"],
            top100_idx=rec["top100_idx"],
        )
        base_xb[(rec["split"], rec["condition_id"])] = m
    bdf = pd.DataFrame([
        {"split": sp, "condition_id": cid, **vals} for (sp, cid), vals in base_xb.items()
    ])
    base_paired = {}
    for variant in ("a50", "cm1", "official"):
        if variant not in all_rows:
            continue
        dfv = pd.DataFrame(all_rows[variant])
        if variant != "official":
            dfv = dfv.groupby(["split", "condition_id"])[KEYS_FOR_SUMMARY].mean(numeric_only=True).reset_index()
        base_paired[variant] = {}
        for sp in SPLITS:
            a = dfv[dfv["split"] == sp].set_index("condition_id").sort_index()
            b = bdf[bdf["split"] == sp].set_index("condition_id").sort_index()
            idx = a.index.intersection(b.index)
            base_paired[variant][sp] = {}
            for m in ("r2_full", "r2_seq", "r2_top100", "rmse_seq", "r2_res", "sign_acc"):
                if m in a and m in b:
                    base_paired[variant][sp][m] = paired_stats(a.loc[idx, m].to_numpy(), b.loc[idx, m].to_numpy(), n_boot=2000)
    out["baseline_paired_diffs_variant_minus_xbase"] = base_paired

    # Slot diagnostics independent (official + a50 seed-averaged) with slot-specific priors
    slot_diag = {}
    for sp in SPLITS:
        for slot in (0, 1, 2, 7):
            # rebuild sequences with slot override using core/extras
            records_slot = [r for r in build_eval_records_slot_subset(core, extra, sp, slot)]
            if not records_slot:
                continue
            off_rows = evaluate_state_on_records(official_state, records_slot)
            off_summary = {}
            for m in ("r2_seq", "r_res", "sign_acc", "overpred_ratio"):
                vals = [r[m] for r in off_rows if np.isfinite(r[m])]
                off_summary[m] = float(np.mean(vals)) if vals else float("nan")
            slot_diag[f"official|{sp}|{slot}"] = {"n": len(off_rows), **off_summary}
            if "a50" in variant_dirs:
                seed_rows = []
                for seed, ddir in sorted(variant_dirs["a50"]):
                    st, _, _, _ = load_decoder_np(ddir)
                    srows = evaluate_state_on_records(st, records_slot)
                    for r in srows:
                        seed_rows.append({"condition_id": r["condition_id"], "seed": seed, **{m: r[m] for m in ("r2_seq", "r_res", "sign_acc", "overpred_ratio")}})
                sdf = pd.DataFrame(seed_rows)
                per = sdf.groupby("condition_id")[["r2_seq", "r_res", "sign_acc", "overpred_ratio"]].mean()
                slot_diag[f"a50|{sp}|{slot}"] = {"n": int(len(per)), **{m: float(per[m].mean()) for m in per.columns}}
    out["independent_slot_diagnostics"] = slot_diag

    # ---- artifact checks ----
    out["artifact_checks"] = check_artifacts(work, core, results)
    print(f"[audit] artifact checks done ({time.time()-t0:.1f}s)", flush=True)
    out["wall_seconds"] = time.time() - t0
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")

    # console concise summary
    print(json.dumps({
        "wall_seconds": out["wall_seconds"],
        "raw_metadata_counts_match": {
            "valid": out["raw_metadata_checks"]["n_valid_cells"] == out["raw_metadata_checks"]["reported_counts"]["valid_cells"],
            "vehicle": out["raw_metadata_checks"]["n_vehicle_cells"] == out["raw_metadata_checks"]["reported_counts"]["vehicle_cells"],
        },
        "bundle_maxdiffs": {sp: out["bundle_parity"][sp] for sp in SPLITS},
        "de_spots": {k: v["max_abs_z_diff"] for k, v in out["de_checks"]["independent_scipy_wilcoxon_spots"].items()},
        "slab_block_checks": {m: [x for x in out["training_slabs"][m]["block_recompute_checks"] if "error" in x or x.get("max_abs_feature_diff", 0) > 0 or x.get("max_abs_target_diff", 0) > 0][:5] for m in ("per_pb", "condition_mean")},
        "official_shifted": {sp: {k: round(out["official_shifted"][sp][k]["mean"], 5) for k in ("r_full", "r2_full", "r_seq", "r2_seq", "r_res", "sign_acc")} for sp in SPLITS},
        "official_vs_report_maxdiff": max(v["abs_diff"] for sp in out.get("sanity_gate_comparison", {}).values() for v in sp.values()) if "sanity_gate_comparison" in out else None,
        "metrics_vs_report_maxdiff": out.get("comparison_vs_reported_oracle_metrics", {}).get("max_abs_diff"),
        "paired_vs_report_maxdiff": out.get("comparison_vs_reported_paired_opt_minus_custom", {}).get("max_abs_diff"),
    }, indent=2))
    return 0


def build_eval_records_slot_subset(
    core: dict[str, Any], extra: dict[str, Any], split: str, slot: int
) -> list[dict[str, Any]]:
    ev = core["eval_df"]
    sub = ev[ev["split_short"] == split]
    if sub.empty:
        return []
    # embed subset into a temporary core-like dict for reuse; simplest reimplement loop subset
    genes = core["genes"]
    n = core["n_genes"]
    cache = extra.get("bundle_data_cache", {})
    if split not in cache:
        arr = np.load(extra["bundle_dir"](split) / "arrays.npz")
        cache[split] = {k: arr[k] for k in arr.files}
        extra["bundle_data_cache"] = cache
    b = cache[split]
    de_idx = {str(c): i for i, c in enumerate(core["de_eval"]["condition_id"].astype(str))}
    out = []
    for bi, row in enumerate(sub.itertuples()):
        cid = str(row.condition_id)
        cl = str(row.cell_line)
        mu_t = b["true_treated_mean"][bi].astype(np.float64)
        mu_c = b["true_ctrl_mean"][bi].astype(np.float64)
        if slot == 0:
            pv = np.zeros(n, dtype=np.float32)
        elif slot == 2:
            ck = {str(k): j for j, k in enumerate(core["prior_names"]["cell_keys"])}[cl.upper()]
            pv = core["priors"]["delta_cell"][ck].astype(np.float32)
        elif slot == 7:
            pv = core["priors"]["delta_global"].astype(np.float32)
        elif slot == 1:
            pk = str(row.prior_pert_key)
            pidx = {str(k): j for j, k in enumerate(core["prior_names"]["pert_keys"])}
            if pk not in pidx:
                continue
            pv = core["priors"]["delta_pert"][pidx[pk]].astype(np.float32)
        else:
            continue
        x_base = np.maximum(0.0, mu_c + pv.astype(np.float64)).astype(np.float32)
        delta = (mu_t - x_base.astype(np.float64)).astype(np.float64)
        mask = np.asarray(core["de_eval"]["abs_z"][de_idx[cid]] >= 3.7)
        sf = build_sequence(delta, x_base, genes, slot=slot, mask=mask, zero_policy="drop")
        top100 = np.argsort(-np.abs(mu_t - mu_c), kind="stable")[:100]
        out.append({
            "split": split, "slot": slot, "condition_id": cid, "pert_id": str(row.pert_id),
            "true_expr": mu_t, "ctrl_expr": mu_c, "x_base": x_base, "seq": sf,
            "seq_gene_indices": sf["gene_indices"].astype(np.int64), "top100_idx": top100,
        })
    return out


if __name__ == "__main__":
    raise SystemExit(main())
