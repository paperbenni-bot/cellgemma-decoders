#!/usr/bin/env python3
"""Independent adversarial audit of the Norman ExpressionDecoder training workstream.

This script deliberately does NOT import ``cellgemma_decoders`` or the
reproduction ``cellgemma_benchmark`` package for evaluation/feature/metric
logic (only optional optional-by-path reproduction checks live elsewhere).
It loads raw exported arrays/priors and released/custom safetensors checkpoints
directly, rebuilds condition means / priors / oracle sequences / decoder forward
passes / metrics from scratch, and compares the resulting numbers against the
committed reports/results tables and checkpoints.

Outputs a JSON report to ``--out-json`` (default under work_dir/audit/).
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

WORK_DEFAULT = Path("/home/bioarmbox/stuff/cellgemma-decoders-work")
REPORT_RESULTS_DEFAULT = Path("/home/bioarmbox/stuff/cellgemma-decoders-audit/reports/results")
OFFICIAL_MODEL_DEFAULT = Path("/home/bioarmbox/models/cellgemma/weights")


# ---------------------------------------------------------------------------
# Minimal independent loader / forward pass
# ---------------------------------------------------------------------------


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_decoder_np(decoder_dir: Path) -> tuple[dict[str, np.ndarray], dict[str, Any], list[str], np.ndarray]:
    """Load config, safetensors state (numpy) and mean_delta_global from an HF layout dir."""
    from safetensors.numpy import load_file

    d = Path(decoder_dir)
    cfg = json.loads((d / "config.json").read_text(encoding="utf-8"))
    state = {k: v.astype(np.float32) for k, v in load_file(str(d / "model.safetensors")).items()}
    md = json.loads((d / "mean_delta_global.json").read_text(encoding="utf-8"))
    genes = [str(g).upper() for g in md.keys()]
    md_vec = np.asarray([float(v) for v in md.values()], dtype=np.float32)
    return state, cfg, genes, md_vec


def assert_official_layout(state: dict[str, np.ndarray], label: str) -> dict[str, Any]:
    """Validate state-dict layout/aliases/parameter counts against the released decoder."""
    required = {
        "bn0.weight", "bn0.bias", "bn0.running_mean", "bn0.running_var", "bn0.num_batches_tracked",
        "mlp.0.weight", "mlp.0.bias", "mlp.0.running_mean", "mlp.0.running_var", "mlp.0.num_batches_tracked",
        "mlp.1.weight", "mlp.1.bias", "mlp.3.weight", "mlp.3.bias",
        "mlp.5.weight", "mlp.5.bias", "mlp.7.weight", "mlp.7.bias",
    }
    keys = set(state)
    if keys != required:
        raise ValueError(f"{label}: unexpected state keys: missing={required - keys}, extra={keys - required}")
    for suffix in ("weight", "bias", "running_mean", "running_var", "num_batches_tracked"):
        if not np.array_equal(state[f"bn0.{suffix}"], state[f"mlp.0.{suffix}"]):
            raise ValueError(f"{label}: shared BatchNorm alias mismatch for {suffix}")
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
    # Unique trainable params = BN affine 26 + linears 2593; state-dict elements adds BN alias copy + buffers.
    trainable = 26 + sum(state[k].size for k in ("mlp.1.weight", "mlp.1.bias", "mlp.3.weight", "mlp.3.bias",
                                                 "mlp.5.weight", "mlp.5.bias", "mlp.7.weight", "mlp.7.bias"))
    state_numel = int(sum(v.size for v in state.values()))
    return {
        "keys": sorted(keys),
        "trainable_params": int(trainable),
        "state_dict_numel": state_numel,
        "num_batches_tracked": int(state["bn0.num_batches_tracked"]),
        "bn_running_mean": [float(x) for x in state["bn0.running_mean"]],
        "bn_running_var": [float(x) for x in state["bn0.running_var"]],
    }


def decoder_forward_np(
    state: dict[str, np.ndarray], features: np.ndarray, x_base: np.ndarray
) -> np.ndarray:
    """Independent pure-NumPy replica of released ExpressionDecoder.forward (eval mode)."""
    f = np.asarray(features, dtype=np.float64)
    xb = np.asarray(x_base, dtype=np.float64).reshape(-1)
    if f.ndim != 2 or f.shape[1] != 12 or f.shape[0] != xb.shape[0]:
        raise ValueError(f"bad eval input shapes {f.shape} {xb.shape}")
    # BatchNorm1d eval (default eps=1e-5, affine)
    bn_mean = state["bn0.running_mean"].astype(np.float64)
    bn_var = state["bn0.running_var"].astype(np.float64)
    bn_w = state["bn0.weight"].astype(np.float64)
    bn_b = state["bn0.bias"].astype(np.float64)
    inp = np.concatenate([f, xb[:, None]], axis=1)
    z = (inp - bn_mean) / np.sqrt(bn_var + 1e-5) * bn_w + bn_b
    h = z
    for wkey, bkey in (("mlp.1.weight", "mlp.1.bias"), ("mlp.3.weight", "mlp.3.bias"),
                       ("mlp.5.weight", "mlp.5.bias")):
        h = np.maximum(0.0, h @ state[wkey].astype(np.float64).T + state[bkey].astype(np.float64))
    raw = (h @ state["mlp.7.weight"].astype(np.float64).T + state["mlp.7.bias"].astype(np.float64)).reshape(-1)
    # Bounded exponential Eq. M.9 (release code uses ctrl_safe = x_base - where(raw>=0, eps, -eps))
    eps = 1e-6
    ctrl_safe = xb - np.where(raw >= 0.0, eps, -eps)
    ratio = np.minimum(raw / ctrl_safe, 88.0)
    neg_delta = ctrl_safe * (np.exp(ratio) - 1.0)
    out = np.where(raw > 0.0, raw, neg_delta) + eps
    return out.astype(np.float32)


# ---------------------------------------------------------------------------
# Independent sequence + metric construction
# ---------------------------------------------------------------------------


def build_sequence(
    delta: np.ndarray,
    x_base: np.ndarray,
    genes: list[str],
    *,
    slot: int,
    mask: np.ndarray,
    zero_policy: str = "drop",
) -> dict[str, Any]:
    """Independent Eq. M.8 sequence + 12-dim feature rows (validates interleaving/tail)."""
    d = np.asarray(delta, dtype=np.float64).ravel()
    xb = np.asarray(x_base, dtype=np.float32).ravel()
    m = np.asarray(mask, dtype=bool).ravel()
    if d.shape != xb.shape or d.shape[0] != len(genes):
        raise ValueError("shape mismatch")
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
    # sort each sign by descending |delta|, tie break ascending gene index
    pos = pos[np.lexsort((pos, -np.abs(d[pos])))]
    neg = neg[np.lexsort((neg, -np.abs(d[neg])))]
    n_up, n_down = len(pos), len(neg)
    order: list[tuple[int, bool, int]] = []  # (gene_idx, is_up, rank_within_sign)
    for i in range(max(n_up, n_down)):
        if i < n_up:
            order.append((int(pos[i]), True, i))
        if i < n_down:
            order.append((int(neg[i]), False, i))
    k = len(order)
    idx = np.empty(k, dtype=np.int64)
    feats = np.zeros((k, 12), dtype=np.float32)
    xb_out = np.empty(k, dtype=np.float32)
    target = np.empty(k, dtype=np.float32)
    tokens: list[str] = []
    for row, (gi, is_up, r) in enumerate(order):
        idx[row] = gi
        feats[row, 0] = 1.0 if is_up else 0.0
        feats[row, 1] = float(r)
        feats[row, 2] = float(n_up)
        feats[row, 3] = float(n_down)
        feats[row, 4 + slot] = 1.0
        xb_out[row] = float(xb[gi])
        target[row] = float(d[gi])
        tokens.append(("+" if is_up else "-") + genes[gi].upper())
    # verify alternating interleave until one sign exhausted then unipolar tail
    signs = [is_up for _, is_up, _ in order]
    for i in range(min(n_up, n_down)):
        if signs[2 * i] is not True and n_up > 0:
            pass
    # explicit check: first 2*min alternate +,-; remaining all majority sign
    for i in range(min(n_up, n_down)):
        if not (signs[2 * i] is True and signs[2 * i + 1] is False):
            raise AssertionError(f"interleave violated at {i}: {signs[:2*min(n_up,n_down)+4]}")
    tail = signs[2 * min(n_up, n_down):]
    if n_up > n_down and any(s is not True for s in tail):
        raise AssertionError("unipolar up tail violated")
    if n_down > n_up and any(s is not False for s in tail):
        raise AssertionError("unipolar down tail violated")
    if len(set(idx.tolist())) != k:
        raise AssertionError("duplicate gene in sequence")
    return {
        "gene_indices": idx,
        "is_up": np.asarray([1.0 if s else 0.0 for s in signs], dtype=np.float32),
        "rank": feats[:, 1].copy(),
        "n_up": n_up,
        "n_down": n_down,
        "features": feats,
        "x_base": xb_out,
        "delta_target": target,
        "tokens": tokens,
        "order": order,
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
) -> dict[str, float]:
    t = np.asarray(true_expr, dtype=np.float64)
    p = np.asarray(pred_expr, dtype=np.float64)
    c = np.asarray(ctrl_expr, dtype=np.float64)
    true_delta = t - c
    pred_delta = p - c
    out: dict[str, float] = {}
    out["r_full"] = _pearson(t, p)
    out["r2_full"] = _cod(t, p)
    out["r_delta_full"] = _pearson(true_delta, pred_delta)
    out["r2_delta_full"] = _cod(true_delta, pred_delta)
    out["overpred_ratio_full"] = float(np.mean(np.abs(pred_delta)) / max(np.mean(np.abs(true_delta)), 1e-300))
    out["r_base_full"] = _pearson(t, x_base)
    out["r2_base_full"] = _cod(t, x_base)
    out["rmse_full"] = float(np.sqrt(np.mean((p - t) ** 2)))
    dt = np.asarray(delta_target, dtype=np.float64)
    dp = np.asarray(delta_pred, dtype=np.float64)
    if len(seq_idx) > 0:
        ts, ps = t[seq_idx], p[seq_idx]
        out["n_seq_genes"] = float(len(seq_idx))
        out["r_seq"] = _pearson(ts, ps)
        out["r2_seq"] = _cod(ts, ps)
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
        out["r_base_seq"] = _pearson(ts, x_base[seq_idx])
        out["r2_base_seq"] = _cod(ts, x_base[seq_idx])
    else:
        for key in (
            "r_seq", "r2_seq", "rmse_seq", "mae_seq", "bias_seq", "r_res", "r2_res",
            "rmse_res", "mae_res", "bias_res", "sign_acc", "wrong_sign_frac",
            "overpred_ratio", "frac_overpred", "rank_corr_res", "r_base_seq", "r2_base_seq",
        ):
            out[key] = float("nan")
        out["n_seq_genes"] = 0.0
    return out


def top100_metrics(true_expr: np.ndarray, pred_expr: np.ndarray, ctrl_expr: np.ndarray) -> tuple[float, float]:
    td = np.asarray(true_expr, dtype=np.float64) - np.asarray(ctrl_expr, dtype=np.float64)
    top = np.argsort(-np.abs(td), kind="stable")[:100]
    t = np.asarray(true_expr, dtype=np.float64)[top]
    p = np.asarray(pred_expr, dtype=np.float64)[top]
    return _pearson(t, p), _cod(t, p)


def bootstrap_ci(values: np.ndarray, *, n_boot: int = 2000, seed: int = 20261223) -> tuple[float, float]:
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


def paired_diff(a: np.ndarray, b: np.ndarray, *, seed: int = 20261223, n_boot: int = 2000) -> dict[str, Any]:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    ok = np.isfinite(a) & np.isfinite(b)
    d = (a - b)[ok]
    lo, hi = bootstrap_ci(d, n_boot=n_boot, seed=seed)
    return {
        "mean_diff": float(d.mean()) if d.size else float("nan"),
        "ci95_low": lo,
        "ci95_high": hi,
        "n": int(d.size),
        "n_a_gt_b": int(np.sum(d > 0)),
        "n_b_gt_a": int(np.sum(d < 0)),
    }


# ---------------------------------------------------------------------------
# Data checks + independent evaluation
# ---------------------------------------------------------------------------


def load_exported(work_dir: Path) -> dict[str, Any]:
    dec = work_dir / "prepared" / "norman_decoder"
    genes = json.loads((dec / "genes.json").read_text())
    train_df = pd.read_parquet(dec / "train_conditions.parquet")
    eval_df = pd.read_parquet(dec / "eval_conditions.parquet")
    cs = np.load(dec / "control_split.npz")
    pri = np.load(dec / "priors.npz")
    pnames = json.loads((dec / "prior_names.json").read_text())
    return {
        "genes": genes,
        "train_df": train_df,
        "eval_df": eval_df,
        "control_split": cs,
        "priors": pri,
        "prior_names": pnames,
    }


def recompute_means_and_priors(data: dict[str, Any], work_dir: Path) -> dict[str, Any]:
    """Recompute all condition means and train-only priors directly from exported .f32 PB arrays."""
    dec = work_dir / "prepared" / "norman_decoder"
    genes = data["genes"]
    n_genes = len(genes)
    train_df = data["train_df"]
    eval_df = data["eval_df"]
    n_train_pb = (dec / "train_pbs.f32").stat().st_size // (4 * n_genes)
    n_eval_pb = (dec / "eval_pbs.f32").stat().st_size // (4 * n_genes)
    n_ctrl = (dec / "control_pbs_all.f32").stat().st_size // (4 * n_genes)
    train_pbs = np.memmap(dec / "train_pbs.f32", dtype=np.float32, mode="r", shape=(n_train_pb, n_genes))
    eval_pbs = np.memmap(dec / "eval_pbs.f32", dtype=np.float32, mode="r", shape=(n_eval_pb, n_genes))
    ctrl_pbs = np.memmap(dec / "control_pbs_all.f32", dtype=np.float32, mode="r", shape=(n_ctrl, n_genes))
    ha = data["control_split"]["half_a_idx"]
    hb = data["control_split"]["half_b_idx"]
    ctrl_mean_a64 = np.asarray(ctrl_pbs[ha], dtype=np.float64).mean(axis=0)
    ctrl_mean_b64 = np.asarray(ctrl_pbs[hb], dtype=np.float64).mean(axis=0)
    train_means: dict[str, np.ndarray] = {}
    for row in train_df.itertuples():
        s, n = int(row.pb_start), int(row.pb_count)
        m = np.asarray(train_pbs[s:s + n], dtype=np.float64).mean(axis=0)
        train_means[str(row.pert_id)] = m
    eval_means: dict[str, np.ndarray] = {}
    for row in eval_df.itertuples():
        s, n = int(row.pb_start), int(row.pb_count)
        m = np.asarray(eval_pbs[s:s + n], dtype=np.float64).mean(axis=0)
        eval_means[str(row.pert_id)] = m
    train_deltas = {p: train_means[p] - ctrl_mean_a64 for p in train_means}
    sorted_train = sorted(train_deltas)
    delta_cell64 = np.mean(np.stack([train_deltas[p] for p in sorted_train], axis=0), axis=0)
    single_genes = sorted(p for p in sorted_train if "+" not in p)
    delta_pert_singles = np.stack([train_deltas[p] for p in single_genes], axis=0)
    delta_pert_all = np.stack([train_deltas[p] for p in sorted_train], axis=0)
    additive_names = []
    additive_vecs = []
    for p in sorted_train:
        if "+" in p:
            p1, p2 = p.split("+")
            if p1 in single_genes and p2 in single_genes:
                additive_names.append(p)
                additive_vecs.append(train_deltas[p1] + train_deltas[p2])
    return {
        "ctrl_mean_a64": ctrl_mean_a64,
        "ctrl_mean_b64": ctrl_mean_b64,
        "train_means": train_means,
        "eval_means": eval_means,
        "train_deltas": train_deltas,
        "delta_cell64": delta_cell64,
        "single_genes": single_genes,
        "delta_pert_singles": np.stack(delta_pert_singles, axis=0),
        "delta_pert_all": delta_pert_all,
        "additive_names": additive_names,
        "delta_additive": np.stack(additive_vecs, axis=0),
        "n_train_pb": n_train_pb,
        "n_eval_pb": n_eval_pb,
        "n_ctrl_pb": n_ctrl,
    }


def check_leakage_split(data: dict[str, Any], rec: dict[str, Any], work_dir: Path) -> dict[str, Any]:
    train_df, eval_df = data["train_df"], data["eval_df"]
    tr_ids = set(train_df["pert_id"].astype(str))
    ev_ids = set(eval_df["pert_id"].astype(str))
    train_singles = {p for p in tr_ids if "+" not in p}
    eval_singles = {p for p in ev_ids if "+" not in p}
    eval_combo_genes = set()
    for p in ev_ids:
        eval_combo_genes.update(p.split("+"))
    unseen_single_eval = eval_singles - train_singles
    # manifest check
    manifest_path = Path("/home/bioarmbox/stuff/cellgemma-reproduction/splits/cellgemma_splits.json")
    manifest_sha = sha256_file(manifest_path)
    manifest = json.loads(manifest_path.read_text())
    n_entry = manifest["genetic"]["norman_2019"]
    manifest_counts = n_entry["counts"]
    def _canon_pert(p: str) -> str:
        return "+".join(sorted(str(p).split("+")))

    manifest_splits = {
        sp: sorted(_canon_pert(v) for v in vals) for sp, vals in n_entry["test_splits"].items()
    }
    eval_by_split = {
        sp: sorted(_canon_pert(v) for v in eval_df[eval_df["split"] == sp]["pert_id"].astype(str).tolist())
        for sp in ("both_genes_seen", "one_gene_seen", "both_genes_unseen")
    }
    split_sets_match = {sp: eval_by_split[sp] == manifest_splits.get(sp, []) for sp in eval_by_split}
    split_counts = {sp: int((eval_df["split"] == sp).sum()) for sp in eval_by_split}

    cs = data["control_split"]
    ha, hb = cs["half_a_idx"], cs["half_b_idx"]
    n_ctrl = rec["n_ctrl_pb"]
    all_ctrl_idx = np.concatenate([ha, hb])
    overlap_ctrl = np.intersect1d(ha, hb).tolist()
    pairing_path = work_dir / "prepared" / "norman_decoder" / "train_pairing_ot_cap150.npz"
    pair = np.load(pairing_path)
    pair_keys_t = sorted(k[:-3] for k in pair.files if k.endswith("__t"))
    pair_keys_c = sorted(k[:-3] for k in pair.files if k.endswith("__c"))
    pair_control_pool_positions_valid = bool(
        all(
            all(0 <= int(x) < len(ha) for x in pair[k]) for k in pair.files if k.endswith("__c")
        )
    )
    max_pair_pool_index = int(max(int(np.max(pair[k])) for k in pair.files if k.endswith("__c")))
    pair_lengths = sorted({len(pair[k]) for k in pair.files})
    pair_conditions = set(pair_keys_t) & set(pair_keys_c)
    # all control pool picks are distinct (pool size 1975 > cap 150) and treated indices in range
    pair_control_unique_all = bool(
        all(len(np.unique(pair[k])) == len(pair[k]) for k in pair.files if k.endswith("__c"))
    )
    tr_npb = {str(r.pert_id): int(r.n_pb_pert) for r in train_df.itertuples()}
    treated_in_range = all(
        bool(np.all((pair[c + "__t"] >= 0) & (pair[c + "__t"] < tr_npb[c])))
        for c in sorted(pair_conditions)
    )
    n_conditions_with_replacement = int(sum(1 for c in pair_conditions if tr_npb[c] < 150))
    n_treated_duplicate_rows = int(
        sum(len(pair[c + "__t"]) - len(np.unique(pair[c + "__t"])) for c in pair_conditions)
    )
    # training slab condition list
    cond_slot_rows = pd.read_parquet(
        work_dir / "decoder" / "norman_train_data" / "per_pb_cap150_ot_zeroup" / "condition_slot_rows.parquet"
    )
    slab_conds = set(cond_slot_rows["pert_id"].astype(str))
    slab_slot6_conds = set(cond_slot_rows[cond_slot_rows["slot"] == 6]["pert_id"].astype(str))
    # artial leakage checks
    pnames = data["prior_names"]
    prior_train_all = set(pnames["train_all"])
    prior_singles = set(pnames["single_genes"])
    prior_additive = set(pnames["additive_train"])
    return {
        "n_train_conditions": len(tr_ids),
        "n_eval_conditions": len(ev_ids),
        "train_eval_condition_overlap": sorted(tr_ids & ev_ids),
        "eval_split_counts": split_counts,
        "eval_split_sets_equal_manifest": split_sets_match,
        "manifest_sha256": manifest_sha,
        "manifest_confidence_tier": n_entry.get("confidence_tier"),
        "manifest_counts": manifest_counts,
        "n_train_singles": len(train_singles),
        "n_train_combos": len(tr_ids - train_singles),
        "n_eval_singles": len(eval_singles),
        "unseen_single_genes_eval_minus_train": sorted(unseen_single_eval),
        "n_unseen_single_genes": len(unseen_single_eval),
        "eval_combo_genes_not_in_train_singles": sorted(eval_combo_genes - train_singles),
        "both_genes_unseen_genes_all_outside_train_singles": bool(
            all(g not in train_singles for p in manifest_splits["both_genes_unseen"] for g in p.split("+"))
        ),
        "control_split": {
            "n_ctrl_pbs": n_ctrl,
            "half_a_size": int(len(ha)),
            "half_b_size": int(len(hb)),
            "overlap": overlap_ctrl,
            "union_equals_range": bool(np.array_equal(np.sort(all_ctrl_idx), np.arange(n_ctrl))),
        },
        "pairing_cache": {
            "conditions": len(pair_conditions),
            "all_train_conditions": pair_conditions == tr_ids,
            "lengths": pair_lengths,
            "control_indices_are_positions_into_half_a_pool": pair_control_pool_positions_valid,
            "control_pool_size": int(len(ha)),
            "max_control_pool_index": max_pair_pool_index,
            "control_pool_positions_unique_all": pair_control_unique_all,
            "all_treated_indices_lt_n_pb": treated_in_range,
            "n_conditions_with_replacement_upsampling": n_conditions_with_replacement,
            "n_treated_replacement_duplicate_slots": n_treated_duplicate_rows,
        },
        "training_slab_conditions_equal_train": slab_conds == tr_ids,
        "training_slab_slot6_conditions": sorted(slab_slot6_conds),
        "training_slab_slot6_matches_prior_additive_names": sorted(slab_slot6_conds) == sorted(prior_additive),
        "priors_only_train_conditions": prior_train_all == tr_ids,
        "priors_only_train_singles": prior_singles == train_singles,
        "prior_additive_all_in_train": prior_additive <= tr_ids,
        "eval_condition_in_prior_names": sorted(ev_ids & (prior_train_all | prior_singles | prior_additive)),
    }


def verify_priors_and_bundles(
    data: dict[str, Any], rec: dict[str, Any], work_dir: Path
) -> dict[str, Any]:
    pri = data["priors"]
    pnames = data["prior_names"]
    out: dict[str, Any] = {}
    # prior consistency
    out["n_train_pbs"] = rec["n_train_pb"]
    out["n_eval_pbs"] = rec["n_eval_pb"]
    out["n_ctrl_pbs"] = rec["n_ctrl_pb"]
    out["max_abs_delta_cell_recomputed_vs_npz"] = float(
        np.max(np.abs(rec["delta_cell64"].astype(np.float32) - pri["delta_cell"]))
    )
    out["max_abs_delta_global_recomputed_vs_npz"] = float(
        np.max(np.abs(rec["delta_cell64"].astype(np.float32) - pri["delta_global"]))
    )
    out["delta_cell_equals_delta_global_bitwise"] = bool(np.array_equal(pri["delta_cell"], pri["delta_global"]))
    out["single_genes_match"] = rec["single_genes"] == pnames["single_genes"]
    out["max_abs_single_priors_recomputed_vs_npz"] = float(
        np.max(np.abs(rec["delta_pert_singles"].astype(np.float32) - pri["delta_pert_singles"]))
    )
    out["max_abs_all_priors_recomputed_vs_npz"] = float(
        np.max(np.abs(rec["delta_pert_all"].astype(np.float32) - pri["delta_pert_train_all"]))
    )
    out["additive_names_match"] = rec["additive_names"] == pnames["additive_train"]
    out["max_abs_additive_recomputed_vs_npz"] = float(
        np.max(np.abs(rec["delta_additive"].astype(np.float32) - pri["delta_additive_train"]))
    )
    # prepared bundles vs recomputed means/priors
    bundle_checks = {}
    for split in ("both_genes_seen", "one_gene_seen", "both_genes_unseen"):
        bdir = work_dir / "prepared" / "norman" / split
        arr = np.load(bdir / "arrays.npz")
        meta = json.loads((bdir / "metadata.json").read_text())
        conds = pd.read_parquet(bdir / "conditions.parquet")
        cids = conds["condition_id"].astype(str).tolist()
        tt = arr["true_treated_mean"]
        tc = arr["true_ctrl_mean"]
        pd_prior = arr["prior_delta"]
        max_t = 0.0
        max_c = 0.0
        max_p = 0.0
        for i, cid in enumerate(cids):
            canon = cid.split("|")[-1]
            max_t = max(max_t, float(np.max(np.abs(rec["eval_means"][canon] - tt[i].astype(np.float64)))))
            max_c = max(max_c, float(np.max(np.abs(rec["ctrl_mean_b64"] - tc[i].astype(np.float64)))))
            if meta["prior_mode"] == "additive":
                p1, p2 = sorted(canon.split("+"))
                vec = rec["train_deltas"][p1] + rec["train_deltas"][p2]
            else:
                vec = rec["delta_cell64"]
            max_p = max(max_p, float(np.max(np.abs(vec.astype(np.float32) - pd_prior[i].astype(np.float32)))))
        # compare bundle genes to extracted genes
        bgenes = json.loads((bdir / "genes.json").read_text())
        bundle_checks[split] = {
            "n_conditions": len(cids),
            "metadata_prior_mode": meta.get("prior_mode"),
            "metadata_task_slot": meta.get("task_slot"),
            "metadata_confidence_tier": meta.get("confidence_tier"),
            "max_abs_true_treated_mean_diff_recomputed_vs_bundle": max_t,
            "max_abs_true_ctrl_mean_diff_recomputed_vs_bundle": max_c,
            "max_abs_prior_delta_diff_recomputed_vs_bundle": max_p,
            "bundle_genes_equal_extracted": bgenes == data["genes"],
            "control_mean_b_equal_bundle_ctrl": float(np.max(np.abs(rec["ctrl_mean_b64"] - tc[0].astype(np.float64)))),
        }
    out["bundle_checks"] = bundle_checks
    # DE stats basic checks
    de_eval = np.load(work_dir / "prepared" / "norman_decoder" / "de_eval.npz", allow_pickle=True)
    de_train = np.load(work_dir / "prepared" / "norman_decoder" / "de_train.npz", allow_pickle=True)
    out["de_train_conditions"] = int(len(de_train["pert_id"]))
    out["de_eval_conditions"] = int(len(de_eval["pert_id"]))
    out["de_train_eval_condition_overlap"] = sorted(
        set(de_train["pert_id"].astype(str)) & set(de_eval["pert_id"].astype(str))
    )
    tc = (de_train["abs_z"] >= 4.2).sum(axis=1)
    ec = (de_eval["abs_z"] >= 4.2).sum(axis=1)
    out["de_train_selected_genes"] = {
        "min": int(tc.min()), "median": float(np.median(tc)), "mean": float(tc.mean()), "max": int(tc.max())
    }
    out["de_eval_selected_genes"] = {
        "min": int(ec.min()), "median": float(np.median(ec)), "mean": float(ec.mean()), "max": int(ec.max())
    }
    # split-wise sequence gene counts and zero-delta check from bundle means/priors
    seq_stats = {}
    for split in ("both_genes_seen", "one_gene_seen", "both_genes_unseen"):
        bdir = work_dir / "prepared" / "norman" / split
        arr = np.load(bdir / "arrays.npz")
        conds = pd.read_parquet(bdir / "conditions.parquet")
        meta = json.loads((bdir / "metadata.json").read_text())
        de_idx = {str(p): i for i, p in enumerate(de_eval["pert_id"].astype(str))}
        lengths = []
        n_zero_delta = 0
        n_mask_genes = 0
        for i, row in enumerate(conds.itertuples()):
            canon = str(row.pert_id)
            mu_t = arr["true_treated_mean"][i].astype(np.float64)
            mu_c = arr["true_ctrl_mean"][i].astype(np.float64)
            x_base = np.maximum(0.0, mu_c + arr["prior_delta"][i].astype(np.float64)).astype(np.float32)
            delta = (mu_t - x_base.astype(np.float64)).astype(np.float32)
            mask = de_eval["abs_z"][de_idx[canon]] >= 4.2
            n_mask_genes += int(mask.sum())
            n_zero_delta += int((mask & (delta == 0)).sum())
            lengths.append(int(mask.sum()))
        seq_stats[split] = {
            "mean_seq_genes": float(np.mean(lengths)),
            "min_seq_genes": int(np.min(lengths)),
            "max_seq_genes": int(np.max(lengths)),
            "n_selected_mask_genes_total": n_mask_genes,
            "n_exact_zero_delta_in_selected_mask": n_zero_delta,
        }
    out["eval_sequence_stats"] = seq_stats
    return out


def build_eval_sequences_independent(
    data: dict[str, Any], rec: dict[str, Any], work_dir: Path, *, split: str, slots: list[int] | None = None
) -> list[dict[str, Any]]:
    """Build oracle eval sequences from recomputed PBs/priors + saved DE masks."""
    genes = data["genes"]
    n_genes = len(genes)
    bdir = work_dir / "prepared" / "norman" / split
    meta = json.loads((bdir / "metadata.json").read_text())
    conds = pd.read_parquet(bdir / "conditions.parquet")
    de_eval = np.load(work_dir / "prepared" / "norman_decoder" / "de_eval.npz", allow_pickle=True)
    de_idx = {str(p): i for i, p in enumerate(de_eval["pert_id"].astype(str))}
    if slots is None:
        slots = [int(meta["task_slot"])]
    out = []
    for slot in slots:
        for row in conds.itertuples():
            canon = str(row.pert_id)
            cid = str(row.condition_id)
            mu_t64 = rec["eval_means"][canon]
            mu_c64 = rec["ctrl_mean_b64"]
            if slot == 0:
                prior64 = np.zeros(n_genes, dtype=np.float64)
            elif slot == 1:
                continue  # undefined on held-out Norman conditions (no leakage)
            elif slot in (2, 7):
                prior64 = rec["delta_cell64"]
            elif slot == 6:
                if "+" not in canon:
                    continue
                p1, p2 = canon.split("+")
                if p1 not in rec["train_deltas"] or p2 not in rec["train_deltas"]:
                    continue
                # additive prior uses single-perturbation deltas, all present in train
                if "+" in p1 or "+" in p2:
                    continue
                prior64 = rec["train_deltas"][p1] + rec["train_deltas"][p2]
            else:
                raise ValueError(slot)
            x_base = np.maximum(0.0, mu_c64 + prior64).astype(np.float32)
            delta = (mu_t64 - x_base.astype(np.float64)).astype(np.float32)
            mask = de_eval["abs_z"][de_idx[canon]] >= 4.2
            sf = build_sequence(delta, x_base, genes, slot=slot, mask=mask, zero_policy="drop")
            out.append(
                {
                    "split": split,
                    "slot": int(slot),
                    "pert_id": canon,
                    "condition_id": cid,
                    "true_expr": mu_t64.astype(np.float64),
                    "ctrl_expr": mu_c64.astype(np.float64),
                    "x_base": x_base.astype(np.float64),
                    "delta_target": sf["delta_target"],
                    "seq": sf,
                }
            )
    return out


def evaluate_decoder_independent(
    state: dict[str, np.ndarray],
    records: list[dict[str, Any]],
    *,
    decoder_name: str,
    split: str,
    slot: int,
    with_top100: bool = False,
) -> list[dict[str, Any]]:
    rows = []
    for rec in records:
        sf = rec["seq"]
        idx = sf["gene_indices"]
        if len(idx) > 0:
            d_hat = decoder_forward_np(state, sf["features"], sf["x_base"])
        else:
            d_hat = np.zeros(0, dtype=np.float32)
        xb32 = rec["x_base"].astype(np.float32)
        pred_res = np.zeros_like(xb32)
        if len(idx) > 0:
            pred_res[idx] = d_hat
        pred_expr = xb32 + pred_res  # float32, same as evaluator
        m = condition_metrics(
            true_expr=rec["true_expr"],
            pred_expr=pred_expr,
            ctrl_expr=rec["ctrl_expr"],
            x_base=rec["x_base"],
            delta_target=rec["delta_target"],
            delta_pred=d_hat,
            seq_idx=idx,
        )
        row = {
            "decoder": decoder_name,
            "split": split,
            "slot": int(slot),
            "condition_id": rec["condition_id"],
            "pert_id": rec["pert_id"],
            "n_seq_genes": float(len(idx)),
            **m,
        }
        if with_top100:
            r100, r2100 = top100_metrics(rec["true_expr"], pred_expr, rec["ctrl_expr"])
            row["r_top100"] = r100
            row["r2_top100"] = r2100
        rows.append(row)
    return rows


def load_decoder_variants(work_dir: Path) -> dict[str, list[tuple[str, Path]]]:
    """Map variant -> [(seed-label, decoder_dir)] using training_runs.json/work dirs."""
    variants: dict[str, list[tuple[str, Path]]] = defaultdict(list)
    root = work_dir / "decoder" / "norman_custom"
    key_by_variant = {
        "asym_a50_per_pb_cap150_ot_zeroup": "a50",
        "asym_a1_per_pb_cap150_ot_zeroup": "a1",
        "condmean_a50_condition_mean": "cm1",
        "condmean_a50_condition_mean_150ep_diag": "cm150",
        "zerodrop_a50_per_pb_cap150_ot_zerodrop": "drop",
    }
    for meta_path in sorted(root.rglob("decoder_metadata.json")):
        meta = json.loads(meta_path.read_text())
        variant = str(meta.get("variant", ""))
        seed = meta.get("seed")
        if variant not in key_by_variant:
            raise ValueError(f"unexpected custom variant: {variant!r}")
        key = key_by_variant[variant]
        variants[key].append((f"seed{seed}", meta_path.parent))
    for key in variants:
        variants[key].sort()
    return dict(variants)


def summarize_variants(
    rows: list[dict[str, Any]], metrics: list[str]
) -> dict[str, dict[str, dict[str, Any]]]:
    df = pd.DataFrame(rows)
    out: dict[str, dict[str, dict[str, Any]]] = {}
    for (variant, split), sub in df.groupby(["variant", "split"], sort=True):
        # seed-average per condition
        per = sub.groupby("condition_id")[metrics].mean(numeric_only=True)
        summ = {"n_conditions": int(len(per)), "n_seeds": int(sub["seed"].nunique())}
        for mtr in metrics:
            vals = per[mtr].to_numpy(dtype=np.float64)
            vals = vals[np.isfinite(vals)]
            if vals.size == 0:
                continue
            lo, hi = bootstrap_ci(vals, n_boot=2000)
            seed_means = sub.groupby("seed")[mtr].mean(numeric_only=True).to_numpy(dtype=np.float64)
            summ[mtr] = {
                "mean": float(vals.mean()),
                "sem": float(vals.std(ddof=1) / np.sqrt(len(vals))) if vals.size > 1 else 0.0,
                "ci95_low": lo,
                "ci95_high": hi,
                "seed_mean_sd": float(np.std(seed_means, ddof=1)) if len(seed_means) > 1 else 0.0,
            }
        out.setdefault(variant, {})[split] = summ
    return out


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--work-dir", type=Path, default=WORK_DEFAULT)
    parser.add_argument("--report-results", type=Path, default=REPORT_RESULTS_DEFAULT)
    parser.add_argument("--official-model-dir", type=Path, default=OFFICIAL_MODEL_DEFAULT)
    parser.add_argument("--out-json", type=Path, default=None)
    parser.add_argument("--out-metrics-csv", type=Path, default=None)
    parser.add_argument("--skip-variants", action="store_true")
    args = parser.parse_args()

    t0 = time.time()
    work_dir = args.work_dir
    if args.out_json is None:
        args.out_json = work_dir / "audit" / "independent_eval.json"
    out: dict[str, Any] = {"generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}

    # ---- Load exported data & recompute ----
    data = load_exported(work_dir)
    genes = data["genes"]
    rec = recompute_means_and_priors(data, work_dir)
    out["leakage_split_checks"] = check_leakage_split(data, rec, work_dir)
    out["priors_and_bundle_parity"] = verify_priors_and_bundles(data, rec, work_dir)
    print(f"[audit] data/priors checks done ({time.time()-t0:.1f}s)", flush=True)

    # ---- Decoder artifact checks ----
    official_dir = args.official_model_dir / "decoders" / "norman"
    official_state, official_cfg, official_genes, official_md = load_decoder_np(official_dir)
    out["official_artifact"] = {
        "config": official_cfg,
        "n_genes": len(official_genes),
        "genes_equal_extracted_vocab": official_genes == genes,
        "mean_delta_global_norm2": float(np.linalg.norm(official_md)),
        "mean_delta_global_max_abs": float(np.max(np.abs(official_md))),
        "layout": assert_official_layout(official_state, "official"),
    }
    # official mean_delta_global vs exported train-only delta_global alignment
    dg = data["priors"]["delta_global"].astype(np.float64)
    og = official_md.astype(np.float64)
    out["official_artifact"]["train_only_prior_vs_hf_global"] = {
        "pearson_r": _pearson(dg, og),
        "cosine": float(np.dot(dg, og) / (np.linalg.norm(dg) * np.linalg.norm(og))),
        "rel_l2": float(np.linalg.norm(dg - og) / np.linalg.norm(og)),
    }

    variants = load_decoder_variants(work_dir)
    out["decoder_artifacts"] = {}
    loaded: dict[str, tuple[dict[str, np.ndarray], str, Path]] = {"official": (official_state, "official", official_dir)}
    for vname, items in sorted(variants.items()):
        out["decoder_artifacts"][vname] = {}
        for seed_label, ddir in items:
            st, cfg, gns, mdv = load_decoder_np(ddir)
            layout = assert_official_layout(st, f"{vname}/{seed_label}")
            meta = json.loads((ddir / "decoder_metadata.json").read_text())
            summary = json.loads((ddir / "run_summary.json").read_text())
            # mean_delta_global should equal exported train-only delta_global
            md_diff = float(np.max(np.abs(mdv - data["priors"]["delta_global"])))
            genes_match = gns == genes
            # BN stats vs dataset metadata
            data_dir = Path(meta["data_dir"])
            ds_meta = json.loads((data_dir / "dataset_metadata.json").read_text())
            bn_rm = layout["bn_running_mean"]
            feat_means = ds_meta.get("feature_means", [])
            slot_frac = ds_meta.get("slot_row_fractions", {})
            out["decoder_artifacts"][vname][seed_label] = {
                "dir": str(ddir),
                "config": cfg,
                "model_sha256": sha256_file(ddir / "model.safetensors"),
                "genes_equal_extracted_vocab": genes_match,
                "mean_delta_global_max_abs_diff_vs_train_prior": md_diff,
                "layout": layout,
                "hyperparameters": meta.get("hyperparameters"),
                "variant": meta.get("variant"),
                "seed": meta.get("seed"),
                "loss_final_epoch": meta.get("loss_final_epoch"),
                "run_summary_final_loss": summary.get("final_loss"),
                "steps_meta": meta.get("hyperparameters", {}).get("steps"),
                "data_mode": (meta.get("data_metadata") or {}).get("mode"),
                "zero_policy": (meta.get("data_metadata") or {}).get("zero_policy"),
                "n_rows_data_meta": (meta.get("data_metadata") or {}).get("n_rows"),
                "data_dir": str(data_dir),
                "bn_running_mean_vs_data_features": [
                    float(bn_rm[i] - feat_means[i]) for i in range(min(len(bn_rm), len(feat_means)))
                ] if feat_means else [],
                "bn_slot_fractions": [float(bn_rm[4 + s]) for s in range(8)],
                "data_slot_row_fractions": slot_frac,
                "bn_x_base_mean_vs_data": float(bn_rm[12] - ds_meta.get("x_base_mean", float("nan"))),
                "bn_num_batches_tracked": layout["num_batches_tracked"],
            }
            loaded[f"{vname}/{seed_label}"] = (st, f"{vname}_{seed_label}", ddir)
    # Seed variation: pairwise parameter distances + loss curve final-step consistency
    seed_var = {}
    for vname, items in sorted(variants.items()):
        prm = []
        for seed_label, ddir in items:
            st, _, _, _ = load_decoder_np(ddir)
            vec = np.concatenate([
                st["mlp.1.weight"].ravel(), st["mlp.1.bias"].ravel(),
                st["mlp.3.weight"].ravel(), st["mlp.3.bias"].ravel(),
                st["mlp.5.weight"].ravel(), st["mlp.5.bias"].ravel(),
                st["mlp.7.weight"].ravel(), st["mlp.7.bias"].ravel(),
            ])
            prm.append(vec)
            # loss curve consistency
            lc = pd.read_csv(ddir / "loss_curve.csv")
            meta_l = json.loads((ddir / "decoder_metadata.json").read_text())
            out["decoder_artifacts"][vname][seed_label]["loss_curve_rows"] = int(len(lc))
            out["decoder_artifacts"][vname][seed_label]["loss_curve_last_step"] = int(lc["step"].iloc[-1]) if len(lc) else None
            out["decoder_artifacts"][vname][seed_label]["loss_curve_last_loss"] = float(lc["loss"].iloc[-1]) if len(lc) else None
            out["decoder_artifacts"][vname][seed_label]["run_summary_matches_meta_loss"] = bool(
                abs(float(json.loads((ddir / "run_summary.json").read_text())["final_loss"])
                    - float(meta_l["loss_final_epoch"])) < 1e-12
            )
        if len(prm) > 1:
            pdists = []
            for i in range(len(prm)):
                for j in range(i + 1, len(prm)):
                    pdists.append({
                        "pair": [items[i][0], items[j][0]],
                        "max_abs": float(np.max(np.abs(prm[i] - prm[j]))),
                        "l2": float(np.linalg.norm(prm[i] - prm[j])),
                    })
            seed_var[vname] = {
                "all_hashes_unique": len({sha256_file(d / "model.safetensors") for _, d in items}) == len(items),
                "min_pairwise_l2": float(min(x["l2"] for x in pdists)),
                "max_pairwise_l2": float(max(x["l2"] for x in pdists)),
                "n_pairs": len(pdists),
            }
        else:
            seed_var[vname] = {"all_hashes_unique": True, "n_seeds": len(items)}
    out["seed_variation"] = seed_var
    print(f"[audit] artifact checks done ({time.time()-t0:.1f}s)", flush=True)

    # ---- Official decoder oracle sanity gate (all splits, appropriate slot) ----
    splits = ("both_genes_seen", "one_gene_seen", "both_genes_unseen")
    seqs_by_split: dict[str, list[dict[str, Any]]] = {}
    official_rows = []
    for split in splits:
        seqs = build_eval_sequences_independent(data, rec, work_dir, split=split)
        seqs_by_split[split] = seqs
        slot = int(seqs[0]["slot"])
        rows = evaluate_decoder_independent(
            official_state, seqs, decoder_name="official", split=split, slot=slot, with_top100=True
        )
        official_rows.extend(rows)
        # halfrank diagnostic: rank*0.5 on one_gene_seen slot2
        if split == "one_gene_seen":
            half_rows = []
            for rec_i in seqs:
                sf = rec_i["seq"]
                F = sf["features"].copy()
                F[:, 1] *= 0.5
                d_hat = decoder_forward_np(official_state, F, sf["x_base"])
                idx = sf["gene_indices"]
                pred = rec_i["x_base"].astype(np.float32).copy()
                pred[idx] += d_hat
                r_res = _pearson(sf["delta_target"], d_hat)
                sign_acc = float(np.mean(np.sign(d_hat) == np.sign(sf["delta_target"])))
                half_rows.append((r_res, sign_acc))
            out["halfrank_diagnostic_one_gene_seen"] = {
                "r_res_mean": float(np.mean([x[0] for x in half_rows])),
                "sign_acc_mean": float(np.mean([x[1] for x in half_rows])),
            }
    odf = pd.DataFrame(official_rows)
    official_summary = {}
    for split, sub in odf.groupby("split"):
        official_summary[split] = {
            "n": int(len(sub)),
            "r_full_mean": float(sub.r_full.mean()),
            "r2_full_mean": float(sub.r2_full.mean()),
            "r_seq_mean": float(sub.r_seq.mean()),
            "r2_seq_mean": float(sub.r2_seq.mean()),
            "r_top100_mean": float(sub.r_top100.mean()),
            "r2_top100_mean": float(sub.r2_top100.mean()),
            "r_res_mean": float(sub.r_res.mean()),
            "sign_acc_mean": float(sub.sign_acc.mean()),
            "wrong_sign_frac_mean": float(sub.wrong_sign_frac.mean()),
        }
    official_summary["ALL"] = {
        "n": int(len(odf)),
        "r_full_mean": float(odf.r_full.mean()),
        "r2_full_mean": float(odf.r2_full.mean()),
        "r_seq_mean": float(odf.r_seq.mean()),
        "r2_seq_mean": float(odf.r2_seq.mean()),
        "r_top100_mean": float(odf.r_top100.mean()),
        "r2_top100_mean": float(odf.r2_top100.mean()),
        "r_res_mean": float(odf.r_res.mean()),
        "sign_acc_mean": float(odf.sign_acc.mean()),
        "wrong_sign_frac_mean": float(odf.wrong_sign_frac.mean()),
    }
    out["official_oracle_independent"] = official_summary
    print(f"[audit] official oracle done ({time.time()-t0:.1f}s)", flush=True)

    # compare against saved sanity gate json
    sg_path = args.report_results / "sanity_gate_norman.json"
    if sg_path.exists():
        sg = json.loads(sg_path.read_text())
        out["sanity_gate_comparison"] = {}
        for split in splits:
            s_rep = sg["by_split"][split]
            s_ind = official_summary[split]
            out["sanity_gate_comparison"][split] = {
                k: abs(float(s_rep[k]) - float(s_ind[k]))
                for k in ("r_full_mean", "r2_full_mean", "r_seq_mean", "r2_seq_mean",
                          "r_res_mean", "sign_acc_mean", "wrong_sign_frac_mean",
                          "r_top100_mean", "r2_top100_mean")
            }
        s_rep = sg["overall_appropriate_routing"]
        out["sanity_gate_comparison"]["ALL"] = {
            k: abs(float(s_rep[k]) - float(official_summary["ALL"][k]))
            for k in s_rep
            if k in ("r_full_mean", "r2_full_mean", "r_seq_mean", "r2_seq_mean",
                     "r_res_mean", "sign_acc_mean", "wrong_sign_frac_mean",
                     "r_top100_mean", "r2_top100_mean")
        }

    # ---- All custom variants appropriate routing ----
    all_rows = list(official_rows)
    # tag official seed
    for r in all_rows:
        r["variant"] = "official"
        r["seed"] = -1
    if not args.skip_variants:
        for vname, items in sorted(variants.items()):
            for seed_label, ddir in items:
                st, _, _, _ = load_decoder_np(ddir)
                seed_num = int(seed_label.replace("seed", ""))
                for split in splits:
                    seqs = seqs_by_split[split]
                    slot = int(seqs[0]["slot"])
                    rows = evaluate_decoder_independent(
                        st, seqs, decoder_name=f"{vname}_{seed_label}", split=split, slot=slot
                    )
                    for r in rows:
                        r["variant"] = vname
                        r["seed"] = seed_num
                    all_rows.extend(rows)
        metrics_list = [
            "r_full", "r2_full", "r_seq", "r2_seq", "r_res", "r2_res", "r_delta_full",
            "r2_delta_full", "rmse_full", "rmse_seq", "mae_seq", "bias_seq", "bias_res",
            "rmse_res", "mae_res", "sign_acc", "wrong_sign_frac", "overpred_ratio",
            "overpred_ratio_full", "rank_corr_res", "r_base_full", "r2_base_full", "n_seq_genes",
        ]
        out["independent_summary"] = summarize_variants(all_rows, metrics_list)
        # paired diffs official vs a50 (seed-averaged per condition)
        df = pd.DataFrame(all_rows)
        paired = {}
        for split in splits:
            off_sub = df[(df.variant == "official") & (df.split == split)]
            a50_sub = df[(df.variant == "a50") & (df.split == split)]
            off_c = off_sub.groupby("condition_id")[metrics_list].mean(numeric_only=True)
            a50_c = a50_sub.groupby("condition_id")[metrics_list].mean(numeric_only=True)
            idx = off_c.index.intersection(a50_c.index)
            paired[split] = {
                mtr: paired_diff(off_c.loc[idx, mtr].to_numpy(), a50_c.loc[idx, mtr].to_numpy())
                for mtr in ("r2_seq", "r_res", "r_delta_full", "sign_acc", "overpred_ratio", "rank_corr_res")
            }
        out["independent_official_minus_a50"] = paired
        # a50 vs a1 paired
        ab = {}
        for split in splits:
            a50_c = df[(df.variant == "a50") & (df.split == split)].groupby("condition_id")[metrics_list].mean(numeric_only=True)
            a1_c = df[(df.variant == "a1") & (df.split == split)].groupby("condition_id")[metrics_list].mean(numeric_only=True)
            idx = a50_c.index.intersection(a1_c.index)
            ab[split] = {
                mtr: paired_diff(a50_c.loc[idx, mtr].to_numpy(), a1_c.loc[idx, mtr].to_numpy())
                for mtr in ("r2_seq", "r2_full", "r_res", "r_delta_full", "sign_acc", "overpred_ratio", "rmse_seq")
            }
        out["independent_a50_minus_a1"] = ab
        # compare independent numbers vs committed oracle_metrics_primary.csv for key variants
        csv_path = args.report_results / "oracle_metrics_primary.csv"
        if csv_path.exists():
            rep = pd.read_csv(csv_path)
            comp = {}
            for variant in ("official", "a50", "a1", "cm1", "cm150", "drop"):
                if variant not in out["independent_summary"]:
                    continue
                comp[variant] = {}
                for split in splits:
                    comp[variant][split] = {}
                    for mtr in ("r2_seq", "r_res", "sign_acc", "overpred_ratio", "r_delta_full", "rmse_seq", "r_full", "r2_full"):
                        row = rep[(rep.variant == variant) & (rep.split == split) & (rep.metric == mtr)]
                        if row.empty:
                            continue
                        rep_mean = float(row.iloc[0]["mean"])
                        ind_mean = out["independent_summary"][variant][split][mtr]["mean"]
                        comp[variant][split][mtr] = {
                            "reported": rep_mean, "independent": ind_mean, "abs_diff": abs(rep_mean - ind_mean)
                        }
            out["comparison_vs_reported_oracle_metrics"] = comp
        # save per-condition rows for independent inspection
        if args.out_metrics_csv is not None:
            pd.DataFrame(all_rows).to_csv(args.out_metrics_csv, index=False)

    # ---- Slot diagnostics (official + a50 seed-averaged) ----
    if not args.skip_variants:
        slot_rows = []
        for split in splits:
            for slot in (0, 2, 6, 7):
                # slot6 only defined for conditions with both constituents seen (train)
                seqs = build_eval_sequences_independent(data, rec, work_dir, split=split, slots=[slot])
                if not seqs:
                    continue
                srows = evaluate_decoder_independent(
                    official_state, seqs, decoder_name="official", split=split, slot=slot
                )
                for r in srows:
                    r["variant"] = "official"
                    r["seed"] = -1
                slot_rows.extend(srows)
                for seed_label, ddir in variants.get("a50", []):
                    st, _, _, _ = load_decoder_np(ddir)
                    rows = evaluate_decoder_independent(
                        st, seqs, decoder_name=f"a50_{seed_label}", split=split, slot=slot
                    )
                    for r in rows:
                        r["variant"] = "a50"
                        r["seed"] = int(seed_label.replace("seed", ""))
                    slot_rows.extend(rows)
        sdf = pd.DataFrame(slot_rows)
        slot_out = {}
        for (variant, split, slot), sub in sdf.groupby(["variant", "split", "slot"]):
            per = sub.groupby("condition_id")[["r2_seq", "r_res", "sign_acc", "overpred_ratio"]].mean()
            slot_out[f"{variant}|{split}|{slot}"] = {
                "n": int(len(per)),
                **{m: float(per[m].mean()) for m in ("r2_seq", "r_res", "sign_acc", "overpred_ratio")},
            }
        out["slot_diagnostics_independent"] = slot_out
        # compare against committed slot_diagnostics.csv for official/a50 on key metrics
        slot_csv = args.report_results / "slot_diagnostics.csv"
        if slot_csv.exists():
            rep = pd.read_csv(slot_csv)
            comp_slot = {}
            for key, vals in slot_out.items():
                variant, split, slot_s = key.split("|")
                if variant not in ("official", "a50"):
                    continue
                ref = rep[(rep.variant == variant) & (rep.split == split) & (rep.slot == int(slot_s))]
                if ref.empty:
                    continue
                comp_slot[key] = {}
                for mtr in ("r2_seq", "r_res", "sign_acc", "overpred_ratio"):
                    row = ref[ref.metric == mtr]
                    if row.empty:
                        continue
                    comp_slot[key][mtr] = abs(float(row.iloc[0]["mean"]) - vals[mtr])
            out["slot_diagnostics_comparison_abs_diff"] = comp_slot
        print(f"[audit] slots done ({time.time()-t0:.1f}s)", flush=True)

    out["wall_seconds"] = time.time() - t0
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"[audit] wrote {args.out_json} ({time.time()-t0:.1f}s)")
    # concise console summary
    print(json.dumps({
        "leakage_ok": out["leakage_split_checks"]["train_eval_condition_overlap"] == [],
        "bundle_parity": {
            sp: out["priors_and_bundle_parity"]["bundle_checks"][sp]["max_abs_prior_delta_diff_recomputed_vs_bundle"]
            for sp in splits
        },
        "official_overall": out["official_oracle_independent"]["ALL"],
        "max_abs_diff_vs_sanity_gate": out.get("sanity_gate_comparison", {}).get("ALL"),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
