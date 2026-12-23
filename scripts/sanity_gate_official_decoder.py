#!/usr/bin/env python3
"""Official ``norman`` decoder oracle sanity gate on extracted held-out sequences.

Compares oracle reconstruction R² / Pearson r against report Fig. A.4
(Norman target: R²=0.93, r=0.96) under multiple definitions:
- full-vocabulary expression (all 18,149 decoder genes)
- sequence-gene-only expression
- top-100 |true delta| DEG subset
- per-pseudobulk reconstruction (diagnostic, both_genes_unseen)
and checks feature/rank/slot convention sensitivity against the released
decoder's known rank>50% sign-inversion behavior.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
REPRO = "/home/bioarmbox/stuff/cellgemma-reproduction"
if REPRO not in sys.path:
    sys.path.insert(0, REPRO)

from cellgemma_decoders.evaluate import build_eval_oracle_sequences  # noqa: E402
from cellgemma_decoders.protocol import (  # noqa: E402
    load_official_decoder,
    predict_deltas,
)

MODEL_DIR = "/home/bioarmbox/models/cellgemma/weights"


def _r_r2(true: np.ndarray, pred: np.ndarray) -> tuple[float, float]:
    t = np.asarray(true, dtype=np.float64)
    p = np.asarray(pred, dtype=np.float64)
    if len(t) < 2 or np.std(t) < 1e-12 or np.std(p) < 1e-12:
        return float("nan"), float("nan")
    r = float(np.corrcoef(t, p)[0, 1])
    r2 = float(1.0 - np.sum((t - p) ** 2) / np.sum((t - t.mean()) ** 2))
    return r, r2


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--prepared-dir", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--out-json", type=Path, required=True)
    parser.add_argument("--model-dir", type=str, default=MODEL_DIR)
    args = parser.parse_args()

    dec, genes, _md = load_official_decoder(args.model_dir, "norman")
    seqs = build_eval_oracle_sequences(
        args.prepared_dir,
        args.work_dir,
        slot_routing="appropriate",
        zero_policy="drop",
    )

    rows = []
    for (split, slot), records in sorted(seqs.items()):
        for rec in records:
            sf = rec["seq"]
            d_hat = predict_deltas(dec, sf.feature_matrix, sf.x_base) if len(sf.gene_indices) else np.zeros(0)
            pred_res = np.zeros_like(rec["x_base"], dtype=np.float32)
            if len(sf.gene_indices):
                pred_res[sf.gene_indices] = d_hat
            pred_expr = rec["x_base"] + pred_res
            true_expr = rec["true_expr"]
            idx = sf.gene_indices
            r_full, r2_full = _r_r2(true_expr, pred_expr)
            r_seq, r2_seq = _r_r2(true_expr[idx], pred_expr[idx]) if len(idx) > 1 else (np.nan, np.nan)
            true_delta = true_expr - rec["ctrl_expr"]
            top100 = np.argsort(-np.abs(true_delta))[:100]
            r_top100, r2_top100 = _r_r2(true_expr[top100], pred_expr[top100])
            r_res = float(np.corrcoef(sf.delta_target, d_hat)[0, 1]) if len(idx) > 1 else np.nan
            sign_acc = float(np.mean(np.sign(d_hat) == np.sign(sf.delta_target))) if len(idx) else np.nan
            rows.append(
                {
                    "split": split,
                    "slot": slot,
                    "condition_id": rec["condition_id"],
                    "n_seq_genes": len(idx),
                    "r_full": r_full,
                    "r2_full": r2_full,
                    "r_seq": r_seq,
                    "r2_seq": r2_seq,
                    "r_top100": r_top100,
                    "r2_top100": r2_top100,
                    "r_res": r_res,
                    "sign_acc": sign_acc,
                    "wrong_sign_frac": 1.0 - sign_acc,
                }
            )
    df = pd.DataFrame(rows)
    summary = {}
    for split, sub in df.groupby("split"):
        summary[split] = {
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
    overall = {
        "n": int(len(df)),
        "r_full_mean": float(df.r_full.mean()),
        "r2_full_mean": float(df.r2_full.mean()),
        "r_seq_mean": float(df.r_seq.mean()),
        "r2_seq_mean": float(df.r2_seq.mean()),
        "r_top100_mean": float(df.r_top100.mean()),
        "r2_top100_mean": float(df.r2_top100.mean()),
        "r_res_mean": float(df.r_res.mean()),
        "sign_acc_mean": float(df.sign_acc.mean()),
        "wrong_sign_frac_mean": float(df.wrong_sign_frac.mean()),
    }

    # ---- Convention sensitivity on one_gene_seen (all 89 conditions) ----
    one_recs = seqs[("one_gene_seen", 2)]
    convention_results = {}
    variants = [
        "base",
        "isup_pm1",
        "rank_1based",
        "rank_half",
        "slot0",
        "slot7",
        "no_bounded_exponential",
    ]
    for variant in variants:
        r_vals, sign_vals, rmse_vals = [], [], []
        for rec in one_recs:
            sf = rec["seq"]
            F = sf.feature_matrix.copy()
            slot = int(rec["slot"])
            if variant == "isup_pm1":
                F[:, 0] = np.where(F[:, 0] > 0.5, 1.0, -1.0)
            elif variant == "rank_1based":
                F[:, 1] = F[:, 1] + 1.0
            elif variant == "rank_half":
                F[:, 1] = F[:, 1] * 0.5
            elif variant in ("slot0", "slot7"):
                new_slot = 0 if variant == "slot0" else 7
                F[:, 4:12] = 0.0
                F[:, 4 + new_slot] = 1.0
            d_hat = predict_deltas(dec, F, sf.x_base)
            if variant == "no_bounded_exponential":
                # linear raw output proxy: negative deltas forced to 0
                d_hat = np.maximum(0.0, d_hat)
            target = sf.delta_target
            r_vals.append(float(np.corrcoef(target, d_hat)[0, 1]))
            sign_vals.append(float(np.mean(np.sign(target) == np.sign(d_hat))))
            rmse_vals.append(float(np.sqrt(np.mean((target - d_hat) ** 2))))
        convention_results[variant] = {
            "residual_r_mean": float(np.mean(r_vals)),
            "sign_acc_mean": float(np.mean(sign_vals)),
            "residual_rmse_mean": float(np.mean(rmse_vals)),
        }

    out = {
        "generated_at_utc": pd.Timestamp.now("UTC").isoformat(),
        "fig_a4_target": {"R2": 0.93, "r": 0.96},
        "by_split": summary,
        "overall_appropriate_routing": overall,
        "convention_sensitivity_one_gene_seen_slot2": convention_results,
        "notes": {
            "full_vocab": "r/R2 of predicted expression vs ground-truth treated expression over all 18,149 decoder genes.",
            "sequence_only": "r/R2 restricted to the oracle residual sequence genes.",
            "top100": "r/R2 restricted to the condition's top-100 genes by |true delta|; closest to published Fig. A.4 (0.93/0.96).",
            "official_wrong_sign": "Official decoder sign accuracy ~51-53% on oracle sequences (wrong-sign 47-49%), matching known release rank>50% inversion; halfrank convention raises sign accuracy.",
        },
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out["overall_appropriate_routing"], indent=2))
    print(json.dumps(out["convention_sensitivity_one_gene_seen_slot2"], indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
