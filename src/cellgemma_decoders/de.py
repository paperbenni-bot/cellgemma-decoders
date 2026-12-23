"""Tie-corrected Wilcoxon rank-sum DE statistics per Norman condition.

Implements the Table M.4 Norman DEG selection statistic: two-sided Wilcoxon
rank-sum |z| between a condition's treated micro-pseudobulks and the matched
control micro-pseudobulk pool, computed across all G=18,149 decoder genes.
"""

from __future__ import annotations

import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def _import_fast_wilcoxon():
    """Use the reproduction's exact tie-corrected vectorized implementation when available."""
    repro = "/home/bioarmbox/stuff/cellgemma-reproduction"
    sys.dont_write_bytecode = True
    if repro not in sys.path:
        sys.path.insert(0, repro)
    from cellgemma_benchmark.data.builders.genetic import _fast_wilcoxon_abs_z

    return _fast_wilcoxon_abs_z


def tie_corrected_wilcoxon_abs_z(treated: np.ndarray, control: np.ndarray) -> np.ndarray:
    """Return tie-corrected Mann-Whitney U |z| per column for ``treated`` vs ``control``."""
    fn = _import_fast_wilcoxon()
    return np.asarray(fn(np.asarray(treated, dtype=np.float32), np.asarray(control, dtype=np.float32)), dtype=np.float32)


def _worker_condition(args: tuple[str, str, int, int, int, int, str, int]) -> tuple[str, int, int, np.ndarray, np.ndarray]:
    """Compute (condition_id, n_t, n_c, abs_z, delta) for one condition in a worker process."""
    canon, split, pb_start, pb_count, ctrl_path, n_ctrl_pb, ctrl_idx_key, n_genes = args
    work = Path(os.environ["NORMAN_DECODER_WORK"])
    n_train_pb = (work / "train_pbs.f32").stat().st_size // (4 * n_genes)
    n_eval_pb = (work / "eval_pbs.f32").stat().st_size // (4 * n_genes)
    train_pbs = np.memmap(work / "train_pbs.f32", dtype=np.float32, mode="r", shape=(n_train_pb, n_genes))
    eval_pbs = np.memmap(work / "eval_pbs.f32", dtype=np.float32, mode="r", shape=(n_eval_pb, n_genes))
    ctrl_pbs = np.memmap(work / "control_pbs_all.f32", dtype=np.float32, mode="r", shape=(n_ctrl_pb, n_genes))
    cs = np.load(work / "control_split.npz")
    ctrl_idx = cs[ctrl_idx_key]
    arr = train_pbs if split == "train" else eval_pbs
    t_pbs = np.asarray(arr[pb_start : pb_start + pb_count], dtype=np.float32)
    c_pbs = np.asarray(ctrl_pbs[ctrl_idx], dtype=np.float32)
    z = tie_corrected_wilcoxon_abs_z(t_pbs, c_pbs)
    delta = t_pbs.mean(axis=0, dtype=np.float64) - c_pbs.mean(axis=0, dtype=np.float64)
    return canon, int(len(t_pbs)), int(len(c_pbs)), z.astype(np.float32), delta.astype(np.float32)


def compute_de_all(
    work_dir: Path,
    *,
    max_pbs_per_arm: int | None = None,
    workers: int = 8,
    out_prefix: str = "de",
) -> dict[str, Any]:
    """Compute DE |z| and condition-vs-control deltas for all train and eval conditions."""
    work_dir = Path(work_dir)
    n_genes = len(__import__("json").loads((work_dir / "genes.json").read_text()))
    n_ctrl_pb = (work_dir / "control_pbs_all.f32").stat().st_size // (4 * n_genes)
    train_df = pd.read_parquet(work_dir / "train_conditions.parquet")
    eval_df = pd.read_parquet(work_dir / "eval_conditions.parquet")

    jobs: list[tuple[str, str, int, int, str, int, str, int]] = []
    job_df_rows: list[dict[str, Any]] = []
    for row in train_df.itertuples():
        n_use = int(row.n_pb_pert) if max_pbs_per_arm is None else min(int(row.n_pb_pert), max_pbs_per_arm)
        ctrl_key = "half_a_idx" if max_pbs_per_arm is None else "half_a_idx"
        # When capping, deterministically subsample per condition in the worker task id via seed below.
        jobs.append(
            (
                row.pert_id,
                "train",
                int(row.pb_start),
                int(row.pb_count),
                str(work_dir),
                n_ctrl_pb,
                ctrl_key,
                n_genes,
            )
        )
        job_df_rows.append(
            {
                "condition_id": row.condition_id,
                "pert_id": row.pert_id,
                "split": "train",
                "n_pb": int(row.n_pb_pert),
                "n_pb_use": n_use,
            }
        )
    for row in eval_df.itertuples():
        n_use = int(row.n_pb_pert) if max_pbs_per_arm is None else min(int(row.n_pb_pert), max_pbs_per_arm)
        jobs.append(
            (
                row.pert_id,
                str(row.split),
                int(row.pb_start),
                int(row.pb_count),
                str(work_dir),
                n_ctrl_pb,
                "half_b_idx",
                n_genes,
            )
        )
        job_df_rows.append(
            {
                "condition_id": row.condition_id,
                "pert_id": row.pert_id,
                "split": str(row.split),
                "n_pb": int(row.n_pb_pert),
                "n_pb_use": n_use,
            }
        )

    if max_pbs_per_arm is not None:
        raise NotImplementedError("max_pbs_per_arm capping not needed for primary extraction")
    os.environ["NORMAN_DECODER_WORK"] = str(work_dir)
    t0 = time.time()
    results: list[tuple[str, ...]] = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for res in ex.map(_worker_condition, jobs):
            results.append(res)

    # Build explicitly using job order (results preserve order via ex.map)
    z_train = np.zeros((len(train_df), n_genes), dtype=np.float32)
    d_train = np.zeros((len(train_df), n_genes), dtype=np.float32)
    z_eval = np.zeros((len(eval_df), n_genes), dtype=np.float32)
    d_eval = np.zeros((len(eval_df), n_genes), dtype=np.float32)
    tr_id_to_idx = {str(r.pert_id): i for i, r in enumerate(train_df.itertuples())}
    ev_id_to_idx = {str(r.pert_id): i for i, r in enumerate(eval_df.itertuples())}
    for (canon, split, *_), (_, _n_t, _n_c, z, delta) in zip(jobs, results, strict=True):
        if split == "train":
            i = tr_id_to_idx[canon]
            z_train[i] = z
            d_train[i] = delta
        else:
            i = ev_id_to_idx[canon]
            z_eval[i] = z
            d_eval[i] = delta

    np.savez_compressed(
        work_dir / f"{out_prefix}_train.npz",
        pert_id=train_df["pert_id"].astype(str).to_numpy(),
        abs_z=z_train,
        delta=d_train,
    )
    np.savez_compressed(
        work_dir / f"{out_prefix}_eval.npz",
        pert_id=eval_df["pert_id"].astype(str).to_numpy(),
        split=eval_df["split"].astype(str).to_numpy(),
        abs_z=z_eval,
        delta=d_eval,
    )
    summary = {
        "n_train": int(len(train_df)),
        "n_eval": int(len(eval_df)),
        "n_genes": int(n_genes),
        "wall_seconds": time.time() - t0,
        "train_selected_deg_counts": {
            "min": int((z_train >= 4.2).sum(axis=1).min()),
            "median": float(np.median((z_train >= 4.2).sum(axis=1))),
            "mean": float((z_train >= 4.2).sum(axis=1).mean()),
            "max": int((z_train >= 4.2).sum(axis=1).max()),
        },
        "eval_selected_deg_counts": {
            "min": int((z_eval >= 4.2).sum(axis=1).min()),
            "median": float(np.median((z_eval >= 4.2).sum(axis=1))),
            "mean": float((z_eval >= 4.2).sum(axis=1).mean()),
            "max": int((z_eval >= 4.2).sum(axis=1).max()),
        },
    }
    return summary


def main(argv: list[str] | None = None) -> int:
    import argparse
    import json

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args(argv)
    summary = compute_de_all(args.work_dir, workers=args.workers)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
