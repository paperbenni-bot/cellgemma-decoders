#!/usr/bin/env python3
"""Official ``sciplex`` decoder oracle sanity gate vs report Fig. A.4.

SciPlex target from CellGemma Technical Report Figure A.4: R²=0.84, Pearson r=0.92.
Evaluates the released decoder with the documented coordinated +1 gene-index
shift (official protocol) and without it (diagnostic) on all three held-out
ground-truth splits, split-appropriate task slots (prior_mode per condition),
and compares full-vocabulary / sequence-only / top-100-|Δ| definitions.
Also audits released ``sciplex`` state-dict layout and BN statistics and reports
feature/rank convention sensitivity.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
REPRO = "/home/bioarmbox/stuff/cellgemma-reproduction"
if REPRO not in sys.path:
    sys.path.insert(0, REPRO)

from cellgemma_decoders.evaluate import compute_condition_metrics  # noqa: E402
from cellgemma_decoders.evaluate_sciplex import (  # noqa: E402
    _add_top100_metrics,
    build_sciplex_oracle_sequences,
)
from cellgemma_decoders.protocol import (  # noqa: E402
    load_official_decoder,
    predict_deltas,
)

MODEL_DIR = "/home/bioarmbox/models/cellgemma/weights"
SUMMARY_METRICS = [
    "r_full",
    "r2_full",
    "r2_pearson_full",
    "r_seq",
    "r2_seq",
    "r_top100",
    "r2_top100",
    "r_res",
    "r_delta_full",
    "sign_acc",
    "wrong_sign_frac",
    "overpred_ratio",
    "overpred_ratio_full",
    "rmse_seq",
    "mae_seq",
    "bias_seq",
    "rank_corr_res",
    "rank_corr_delta_full",
]


def audit_official_sciplex_decoder(model_dir: str | Path) -> dict:
    from safetensors.torch import load_file

    d = Path(model_dir) / "decoders" / "sciplex"
    cfg = json.loads((d / "config.json").read_text())
    st = load_file(str(d / "model.safetensors"))
    md = json.loads((d / "mean_delta_global.json").read_text())
    genes = list(md.keys())
    mean = st["bn0.running_mean"].numpy().astype(float)
    var = st["bn0.running_var"].numpy().astype(float)
    active_slots = [i for i in range(8) if var[4 + i] > 1e-6]
    unique_params = int(sum(v.numel() for k, v in st.items() if "running" not in k and "num_batches" not in k))
    # 13-dim BN duplicated under bn0.* and mlp.0.*; unique parameter count subtracts duplicate copy.
    bn_dup = int(st["bn0.weight"].numel() + st["bn0.bias"].numel())
    unique_trainable = unique_params - bn_dup
    nb = int(st["bn0.num_batches_tracked"])
    return {
        "config": cfg,
        "state_dict_keys": sorted(st.keys()),
        "n_state_dict_keys": len(st),
        "state_dict_numel_including_duplicate_bn_alias": int(sum(v.numel() for v in st.values())),
        "unique_trainable_parameters": unique_trainable,
        "mean_delta_global_n_genes": len(genes),
        "first_genes": genes[:5],
        "last_genes": genes[-5:],
        "mean_delta_global_abs_mean": float(np.mean(np.abs(np.array(list(md.values()), dtype=np.float32)))),
        "bn_running_mean_13": [float(x) for x in mean],
        "bn_running_var_13": [float(x) for x in var],
        "bn_num_batches_tracked": nb,
        "active_task_slots_bn_var_gt_1e-6": active_slots,
        "dead_task_slots": [i for i in range(8) if i not in active_slots],
        "feature_means": {
            "is_up": float(mean[0]),
            "rank": float(mean[1]),
            "n_up": float(mean[2]),
            "n_down": float(mean[3]),
            "slots": {str(i): float(mean[4 + i]) for i in range(8)},
            "x_base": float(mean[12]),
        },
        "inferred_rows_batch4096": int(nb * 4096),
        "inferred_sequences_mean_len": float(nb * 4096 / max(mean[2] + mean[3], 1e-12)),
        "bn_duplicate_alias_present": bool("bn0.weight" in st and "mlp.0.weight" in st),
    }


def _eval_variant(
    dec,
    records: list[dict],
    variant: str,
    *,
    device: str = "cpu",
) -> pd.DataFrame:
    rows = []
    for rec in records:
        sf = rec["seq"]
        F = sf.feature_matrix.copy()
        slot = int(rec["slot"])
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
        elif variant not in ("base", "unshifted"):
            raise ValueError(f"Unknown variant {variant}")
        d_hat = predict_deltas(dec, F, sf.x_base, device=device) if len(F) else np.zeros(0, np.float32)
        pred_res = np.zeros_like(rec["x_base"], dtype=np.float32)
        idx = rec["seq_gene_indices"]
        if len(idx):
            pred_res[idx] = d_hat
        pred_expr = rec["x_base"].astype(np.float32) + pred_res
        m = compute_condition_metrics(
            true_expr=rec["true_expr"],
            pred_expr=pred_expr,
            ctrl_expr=rec["ctrl_expr"],
            x_base=rec["x_base"],
            delta_target=sf.delta_target,
            delta_pred=d_hat,
            gene_indices=idx,
        )
        _add_top100_metrics(m, rec["true_expr"], pred_expr, rec["ctrl_expr"], rec["x_base"])
        rows.append({"split": rec["split"], "slot": slot, "condition_id": rec["condition_id"], "variant": variant, **m})
    return pd.DataFrame(rows)


def _summarize_variant(df: pd.DataFrame) -> dict:
    out = {"by_split": {}, "overall": {}}
    for split, sub in df.groupby("split"):
        out["by_split"][str(split)] = {"n": int(len(sub))}
        for k in SUMMARY_METRICS:
            if k in sub:
                vals = sub[k].to_numpy(dtype=np.float64)
                vals = vals[np.isfinite(vals)]
                if vals.size:
                    out["by_split"][str(split)][k] = float(vals.mean())
    out["overall"] = {"n": int(len(df))}
    for k in SUMMARY_METRICS:
        if k in df:
            vals = df[k].to_numpy(dtype=np.float64)
            vals = vals[np.isfinite(vals)]
            if vals.size:
                out["overall"][k] = float(vals.mean())
    return out


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--prepared-dir", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--out-json", type=Path, required=True)
    parser.add_argument("--model-dir", type=str, default=MODEL_DIR)
    parser.add_argument("--device", type=str, default="cpu")
    args = parser.parse_args()

    t0 = time.time()
    dec, genes, _md = load_official_decoder(args.model_dir, "sciplex")
    dec = dec.to(args.device).eval()
    if len(genes) != 18947:
        raise RuntimeError(f"Expected 18947 sciplex genes, got {len(genes)}")

    audit = audit_official_sciplex_decoder(args.model_dir)
    shifted = build_sciplex_oracle_sequences(
        args.prepared_dir, args.work_dir, protocol="shifted", slot_routing="appropriate"
    )
    clean = build_sciplex_oracle_sequences(
        args.prepared_dir, args.work_dir, protocol="clean", slot_routing="appropriate"
    )
    df_shifted = _eval_variant(dec, shifted, "base", device=args.device)
    df_clean = _eval_variant(dec, clean, "unshifted", device=args.device)
    variant_results = {
        "official_shifted_appropriate": _summarize_variant(df_shifted),
        "official_unshifted_appropriate": _summarize_variant(df_clean),
    }
    for variant in ("rank_1based", "isup_pm1", "rank_half", "slot0", "slot2", "slot7"):
        dv = _eval_variant(dec, shifted, variant, device=args.device)
        variant_results[variant] = _summarize_variant(dv)

    # Summary per split of shifted primary for quick report access.
    out = {
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "fig_a4_target_sciplex": {
            "r": 0.92,
            "R2": 0.84,
            "source": "CellGemma Technical Report Figure A.4 (SciPlex panel)",
        },
        "official_decoder_audit": audit,
        "official_shifted_appropriate_by_split": variant_results["official_shifted_appropriate"]["by_split"],
        "official_shifted_appropriate_overall": variant_results["official_shifted_appropriate"]["overall"],
        "official_unshifted_appropriate_by_split": variant_results["official_unshifted_appropriate"]["by_split"],
        "official_unshifted_appropriate_overall": variant_results["official_unshifted_appropriate"]["overall"],
        "convention_sensitivity_overall": {
            k: v["overall"] for k, v in variant_results.items()
        },
        "variant_results": variant_results,
        "notes": {
            "shifted_protocol": "Documented +1 gene-index alignment: model token slot j -> clean gene j+1; clean gene 0 omitted, no wraparound; predictions mapped back to clean indices.",
            "full_vocab": "Pearson r / COD R2 of predicted expression vs ground-truth treated expression over all 18,947 clean decoder genes.",
            "sequence_only": "Restricted to oracle residual sequence genes (Table M.4 Wilcoxon |z| >= 3.7; zero_policy=drop).",
            "top100": "Restricted to condition's top-100 genes by |true delta|; compare against Fig. A.4 target (r=0.92, R2=0.84).",
            "wrong_sign": "Official released decoders exhibit documented rank>50% sign inversion; halfrank raises sign accuracy.",
        },
        "wall_seconds": time.time() - t0,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "shifted_overall": {
                    k: out["official_shifted_appropriate_overall"].get(k)
                    for k in ("r_full", "r2_full", "r_seq", "r2_seq", "r_top100", "r2_top100", "r_res", "sign_acc")
                },
                "unshifted_overall": {
                    k: out["official_unshifted_appropriate_overall"].get(k)
                    for k in ("r_full", "r2_full", "r_seq", "r2_seq", "r_top100", "r2_top100", "r_res", "sign_acc")
                },
                "wall_seconds": out["wall_seconds"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
