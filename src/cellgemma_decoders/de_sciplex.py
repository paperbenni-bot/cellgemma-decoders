"""Tie-corrected Wilcoxon DE statistics for SciPlex 3 (Table M.4 threshold |z| >= 3.7).

For each condition, compares its treated micro-pseudobulks against the matched
per-cell-line control micro-pseudobulk half pool (train: half A; eval: half B),
across all 18,947 decoder genes. Uses the same asymptotic tie-corrected
Mann-Whitney U statistic as the reproduction builder.
"""

from __future__ import annotations

import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from cellgemma_decoders.de import tie_corrected_wilcoxon_abs_z

DEG_THRESHOLD = 3.7
SPLITS = ("unseen_drug", "unseen_moa", "unseen_pert_cell")


def _worker_condition(args: tuple[str, str, str, int, int, int, str, str]) -> tuple[str, int, int, np.ndarray, np.ndarray]:
    """Compute (condition_id, n_t, n_c, abs_z, delta) for one SciPlex condition."""
    cid, kind, cl, pb_start, pb_count, n_genes, work_dir, ctrl_key = args
    work = Path(work_dir)
    n_train_pb = (work / "train_pbs.f32").stat().st_size // (4 * n_genes)
    n_eval_pb = (work / "eval_pbs.f32").stat().st_size // (4 * n_genes)
    n_ctrl = (work / "control_pbs_all.f32").stat().st_size // (4 * n_genes)
    arr_path = work / ("train_pbs.f32" if kind == "train" else "eval_pbs.f32")
    n_pb = n_train_pb if kind == "train" else n_eval_pb
    pbs = np.memmap(arr_path, dtype=np.float32, mode="r", shape=(n_pb, n_genes))
    ctrl_pbs = np.memmap(work / "control_pbs_all.f32", dtype=np.float32, mode="r", shape=(n_ctrl, n_genes))
    cs = np.load(work / "control_split.npz")
    ctrl_idx = cs[ctrl_key]
    t_pbs = np.asarray(pbs[pb_start : pb_start + pb_count], dtype=np.float32)
    c_pbs = np.asarray(ctrl_pbs[ctrl_idx], dtype=np.float32)
    z = tie_corrected_wilcoxon_abs_z(t_pbs, c_pbs)
    delta = t_pbs.mean(axis=0, dtype=np.float64) - c_pbs.mean(axis=0, dtype=np.float64)
    return cid, int(len(t_pbs)), int(len(c_pbs)), z.astype(np.float32), delta.astype(np.float32)


def compute_de_all(
    work_dir: Path,
    *,
    workers: int = 4,
    out_prefix: str = "de",
    threshold: float = DEG_THRESHOLD,
) -> dict[str, Any]:
    work = Path(work_dir)
    genes = json.loads((work / "genes.json").read_text())
    n_genes = len(genes)
    train_df = pd.read_parquet(work / "train_conditions.parquet")
    eval_df = pd.read_parquet(work / "eval_conditions.parquet")

    jobs: list[tuple[str, str, str, int, int, int, str, str]] = []
    for row in train_df.itertuples():
        cl = str(row.cell_line)
        jobs.append(
            (
                str(row.condition_id),
                "train",
                cl,
                int(row.pb_start),
                int(row.pb_count),
                n_genes,
                str(work),
                f"half_a_idx_{cl}",
            )
        )
    for row in eval_df.itertuples():
        cl = str(row.cell_line)
        jobs.append(
            (
                str(row.condition_id),
                "eval",
                cl,
                int(row.pb_start),
                int(row.pb_count),
                n_genes,
                str(work),
                f"half_b_idx_{cl}",
            )
        )

    t0 = time.time()
    print(f"[sciplex3 de] computing {len(jobs)} conditions with {workers} workers...", flush=True)
    results: list[tuple[str, int, int, np.ndarray, np.ndarray]] = []
    if workers <= 1:
        for job in jobs:
            results.append(_worker_condition(job))
    else:
        os.environ["SCIPLEX_DECODER_WORK"] = str(work)
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for res in ex.map(_worker_condition, jobs, chunksize=1):
                results.append(res)
                if len(results) % 100 == 0:
                    print(
                        f"[sciplex3 de] {len(results)}/{len(jobs)} ({time.time() - t0:.1f}s)",
                        flush=True,
                    )

    z_train = np.zeros((len(train_df), n_genes), dtype=np.float32)
    d_train = np.zeros((len(train_df), n_genes), dtype=np.float32)
    z_eval = np.zeros((len(eval_df), n_genes), dtype=np.float32)
    d_eval = np.zeros((len(eval_df), n_genes), dtype=np.float32)
    tr_id_to_idx = {str(x): i for i, x in enumerate(train_df["condition_id"].astype(str))}
    ev_id_to_idx = {str(x): i for i, x in enumerate(eval_df["condition_id"].astype(str))}
    for cid, _n_t, _n_c, z, delta in results:
        if cid in tr_id_to_idx:
            i = tr_id_to_idx[cid]
            z_train[i] = z
            d_train[i] = delta
        elif cid in ev_id_to_idx:
            i = ev_id_to_idx[cid]
            z_eval[i] = z
            d_eval[i] = delta
        else:
            raise RuntimeError(f"Unknown condition id {cid}")

    np.savez_compressed(
        work / f"{out_prefix}_train.npz",
        condition_id=train_df["condition_id"].astype(str).to_numpy(),
        pert_id=train_df["pert_id"].astype(str).to_numpy(),
        cell_line=train_df["cell_line"].astype(str).to_numpy(),
        abs_z=z_train,
        delta=d_train,
    )
    np.savez_compressed(
        work / f"{out_prefix}_eval.npz",
        condition_id=eval_df["condition_id"].astype(str).to_numpy(),
        pert_id=eval_df["pert_id"].astype(str).to_numpy(),
        cell_line=eval_df["cell_line"].astype(str).to_numpy(),
        split=eval_df["split_short"].astype(str).to_numpy(),
        abs_z=z_eval,
        delta=d_eval,
    )

    def _counts(z: np.ndarray) -> dict[str, float]:
        c = (z >= threshold).sum(axis=1)
        return {
            "min": int(c.min()) if len(c) else 0,
            "median": float(np.median(c)) if len(c) else 0.0,
            "mean": float(c.mean()) if len(c) else 0.0,
            "max": int(c.max()) if len(c) else 0,
        }

    eval_split_counts = {}
    for sp in sorted(eval_df["split_short"].unique()):
        mask = (eval_df["split_short"] == sp).to_numpy()
        eval_split_counts[str(sp)] = _counts(z_eval[mask])

    summary: dict[str, Any] = {
        "dataset": "sciplex3",
        "deg_stat": "wilcoxon",
        "deg_threshold": float(threshold),
        "n_train": int(len(train_df)),
        "n_eval": int(len(eval_df)),
        "n_genes": int(n_genes),
        "wall_seconds": time.time() - t0,
        "train_selected_deg_counts": _counts(z_train),
        "eval_selected_deg_counts": _counts(z_eval),
        "eval_selected_deg_counts_by_split": eval_split_counts,
        "control_pools": "train=half A per cell line; eval=half B per cell line",
    }
    (work / "de_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--threshold", type=float, default=DEG_THRESHOLD)
    args = parser.parse_args(argv)
    summary = compute_de_all(args.work_dir, workers=args.workers, threshold=args.threshold)
    print(json.dumps({k: v for k, v in summary.items() if k != "wall_seconds"}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
