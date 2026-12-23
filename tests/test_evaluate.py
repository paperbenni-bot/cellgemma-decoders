"""Evaluation metric and bootstrap/paired-comparison unit tests."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from cellgemma_decoders.evaluate import (
    bootstrap_ci,
    compute_condition_metrics,
    paired_comparison,
    summarize_metrics,
)


def test_compute_condition_metrics_known_values():
    n = 20
    ctrl = np.linspace(0.1, 1.0, n)
    true_delta = np.linspace(-0.2, 0.3, n)
    true_expr = ctrl + true_delta
    x_base = ctrl + 0.05
    seq_idx = np.arange(5, 15)
    target = true_expr[seq_idx] - x_base[seq_idx]
    pred_res = target * 0.8
    pred_expr = x_base.copy()
    pred_expr[seq_idx] += pred_res
    m = compute_condition_metrics(
        true_expr=true_expr,
        pred_expr=pred_expr,
        ctrl_expr=ctrl,
        x_base=x_base,
        delta_target=target,
        delta_pred=pred_res,
        gene_indices=seq_idx,
    )
    assert m["n_seq_genes"] == 10.0
    assert m["duplicate_frac"] == 0.0
    assert pytest.approx(m["overpred_ratio"], rel=1e-6) == 0.8
    assert m["sign_acc"] == 1.0
    assert m["rmse_res"] == pytest.approx(np.sqrt(np.mean((pred_res - target) ** 2)))
    assert np.isfinite(m["r_full"]) and np.isfinite(m["r_delta_full"])
    # perfect prediction check
    m2 = compute_condition_metrics(
        true_expr=true_expr,
        pred_expr=true_expr.copy(),
        ctrl_expr=ctrl,
        x_base=x_base,
        delta_target=target,
        delta_pred=target.copy(),
        gene_indices=seq_idx,
    )
    assert pytest.approx(m2["r_full"]) == 1.0
    assert pytest.approx(m2["r2_full"]) == 1.0
    assert pytest.approx(m2["r2_seq"]) == 1.0
    assert pytest.approx(m2["rmse_full"]) == 0.0


def test_bootstrap_and_paired_comparison():
    vals = np.arange(10, dtype=np.float64)
    lo, hi = bootstrap_ci(vals, n_boot=1000, seed=0)
    assert lo <= vals.mean() <= hi
    df = pd.DataFrame(
        {
            "decoder": ["official"] * 5 + ["custom"] * 5,
            "split": ["s"] * 10,
            "slot": [2] * 10,
            "condition_id": [f"c{i}" for i in range(5)] * 2,
            "r2_seq": [0.1, 0.2, 0.3, 0.4, 0.5, 0.21, 0.2, 0.31, 0.4, 0.6],
            "r_res": [0.5] * 10,
        }
    )
    summ = summarize_metrics(df)
    assert "official|s|2" in summ
    assert summ["official|s|2"]["n"] == 5
    assert summ["official|s|2"]["r2_seq"]["mean"] == pytest.approx(0.3)
    paired = paired_comparison(df, decoder_a="official", decoder_b="custom", metrics=["r2_seq", "r_res"])
    key = "s|2"
    assert key in paired
    assert paired[key]["r2_seq"]["mean_diff"] == pytest.approx(-0.044)
    assert paired[key]["r_res"]["mean_diff"] == pytest.approx(0.0)
    assert paired[key]["n"] == 5
