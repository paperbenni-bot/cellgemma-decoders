from __future__ import annotations

import numpy as np
import pytest
from conftest import BUNDLE_DIR, MODEL_DIR, REPRO_DIR

from cellgemma_stack.decoder import (
    ExpressionDecoder,
    load_official_decoder,
    reconstruct_expression,
)
from cellgemma_stack.metrics import (
    bootstrap_mean_ci,
    evaluate_condition_predictions,
    paired_bootstrap_ci,
    pearson_delta,
    summarize_setting,
)
from cellgemma_stack.parity import import_reproduction


def test_pearson_delta_matches_reproduction_random() -> None:
    import_reproduction(REPRO_DIR)
    from cellgemma_benchmark.metrics import pearson_delta as ref_pearson

    rng = np.random.default_rng(0)
    for _ in range(20):
        a = rng.normal(size=500).astype(np.float32)
        b = rng.normal(size=500).astype(np.float32)
        assert pearson_delta(a, b) == pytest.approx(ref_pearson(a, b), abs=0, rel=0)
    assert pearson_delta(np.ones(10), np.arange(10.0)) == 0.0


def test_bootstrap_helpers() -> None:
    vals = [0.1, 0.2, 0.3, 0.4]
    ci = bootstrap_mean_ci(vals, n_boot=500, seed=1)
    assert ci["n"] == 4
    assert ci["mean"] == pytest.approx(0.25)
    assert ci["ci_low"] <= ci["mean"] <= ci["ci_high"]
    p = paired_bootstrap_ci(vals, [0.0, 0.1, 0.2, 0.3], n_boot=500, seed=1)
    assert p["mean_diff"] == pytest.approx(0.1)
    assert p["n_a_gt_b"] == 4


def test_evaluate_condition_predictions_matches_reproduction() -> None:
    import_reproduction(REPRO_DIR)
    from cellgemma_benchmark.metrics import evaluate_condition_predictions as ref_eval
    from cellgemma_benchmark.metrics import summarize_setting as ref_summarize

    rng = np.random.default_rng(42)
    m, g = 4, 200
    preds = rng.normal(size=(m, g)).astype(np.float32)
    ctrls = rng.normal(size=(m, g)).astype(np.float32)
    bases = np.maximum(0.0, ctrls + 0.1).astype(np.float32)
    mu_t = rng.normal(size=g).astype(np.float32)
    mu_c = rng.normal(size=g).astype(np.float32)
    prior = rng.normal(size=g).astype(np.float32)
    top20 = np.arange(20, dtype=np.int32)
    ours = evaluate_condition_predictions(
        preds,
        ctrls,
        bases,
        mu_t,
        mu_c,
        prior_delta_raw=prior,
        top20_deg_idx=top20,
    )
    ref = ref_eval(
        preds,
        ctrls,
        bases,
        mu_t,
        mu_c,
        prior_delta_raw=prior,
        top20_deg_idx=top20,
    )
    for key in (
        "cg_pop",
        "prior_pop",
        "cg_paired",
        "prior_paired",
        "ms_raw",
        "ms_paired",
        "dir_match_100",
        "r2_20_pearson",
        "r2_20_cod_direct",
        "m_curve",
        "m_curve_pop",
    ):
        if key in ("m_curve",):
            for mm in ours[key]:
                assert ours[key][mm] == pytest.approx(ref[key][mm], abs=0, rel=0)
        elif key == "m_curve_pop":
            continue
        else:
            assert ours[key] == pytest.approx(ref[key], abs=0, rel=1e-15), key
    s_ours = summarize_setting([ours, ours])
    s_ref = ref_summarize([ref, ref])
    for key in (
        "cg_pop",
        "cg_paired",
        "prior_pop",
        "prior_paired",
        "ms_raw",
        "ms_paired",
    ):
        assert s_ours[key] == pytest.approx(s_ref[key], abs=0, rel=1e-15), key


@pytest.mark.skipif(not BUNDLE_DIR.exists(), reason="prepared bundle not present")
def test_decoder_reconstruct_matches_reproduction_on_real_texts() -> None:
    import_reproduction(REPRO_DIR)
    from cellgemma_benchmark.decoder import load_decoder as ref_load_decoder
    from cellgemma_benchmark.decoder import reconstruct_expression as ref_reconstruct

    from cellgemma_stack.bundle import load_bundle

    bundle = load_bundle(BUNDLE_DIR)
    ours = load_official_decoder(MODEL_DIR, "norman", expected_genes=bundle.genes)
    ref_decoder, ref_genes, _ = ref_load_decoder(str(MODEL_DIR), "norman")
    assert ref_genes == ours.genes
    g2i = {g: i for i, g in enumerate(bundle.genes)}
    texts = [
        "+MYC -CDKN1A +TP53 -GAPDH +MYC +ACTB +MYC -MYC +UNKNOWN_GENE -FOO +BAD1",
        "+CBL +PTPN12 -HBZ +HBG2 -S100A11",
        "no signed tokens here",
    ]
    # Also test a real generated text if available
    from conftest import GENERATIONS_DIR

    gen_file = GENERATIONS_DIR / "smoke_cond0_m1_256.jsonl"
    if gen_file.exists():
        import json

        rec = json.loads(gen_file.read_text().splitlines()[0])
        texts.append(rec["text"])
    ctrl = bundle.sampled_ctrls[0, 0]
    base = bundle.sampled_baselines[0, 0]
    for text in texts:
        for mode in ("official", "dedup", "signclamp", "halfrank"):
            r_ours = reconstruct_expression(
                text, g2i, ctrl, base, ours.decoder, 2, mode=mode
            )
            r_ref = ref_reconstruct(text, g2i, ctrl, base, ref_decoder, 2, mode=mode)
            assert np.array_equal(r_ours.pred_expr, r_ref.pred_expr)
            assert np.array_equal(r_ours.pred_delta, r_ref.pred_delta)
            assert r_ours.n_up == r_ref.n_up
            assert r_ours.n_dn == r_ref.n_dn
            assert r_ours.n_raw_up == r_ref.n_raw_up
            assert r_ours.n_raw_dn == r_ref.n_raw_dn
            assert r_ours.duplicate_frac == r_ref.duplicate_frac
            assert r_ours.wrong_sign_frac == r_ref.wrong_sign_frac


def test_expression_decoder_forward_shape() -> None:
    import torch

    d = ExpressionDecoder(12, [32, 32, 32])
    d.eval()
    feats = torch.zeros((5, 12), dtype=torch.float32)
    ctrl = torch.ones(5, dtype=torch.float32)
    out = d(feats, ctrl)
    assert out.shape == (5, 1)
