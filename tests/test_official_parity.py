"""Parity test: our protocol/decoder reconstruction matches reproduction decoder code exactly."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

REPRO = Path("/home/bioarmbox/stuff/cellgemma-reproduction")
MODEL_DIR = Path("/home/bioarmbox/models/cellgemma/weights")


@pytest.mark.skipif(not (REPRO.exists() and MODEL_DIR.exists()), reason="reproduction/model assets not present")
def test_ours_matches_reproduction_reconstruct_on_oracle_sequence():
    sys.dont_write_bytecode = True
    if str(REPRO) not in sys.path:
        sys.path.insert(0, str(REPRO))
    from cellgemma_benchmark.bundle import load_eval_bundle
    from cellgemma_benchmark.decoder import load_decoder as repro_load_decoder
    from cellgemma_benchmark.decoder import reconstruct_expression

    from cellgemma_decoders.protocol import build_sequence_features, load_official_decoder, reconstruct_profile

    bundle_dir = Path("/home/bioarmbox/stuff/cellgemma-decoders-work/prepared/norman/both_genes_unseen")
    work_dir = Path("/home/bioarmbox/stuff/cellgemma-decoders-work/prepared/norman_decoder")
    if not (bundle_dir.exists() and (work_dir / "de_eval.npz").exists()):
        pytest.skip("prepared Norman data not present")
    import json

    genes = json.loads((work_dir / "genes.json").read_text())
    bundle = load_eval_bundle(bundle_dir)
    de = np.load(work_dir / "de_eval.npz", allow_pickle=True)
    canon_to_idx = {str(p): i for i, p in enumerate(de["pert_id"])}
    i = 0
    cid = str(bundle.conditions["condition_id"].iloc[i])
    canon = cid.split("|")[-1]
    mask = de["abs_z"][canon_to_idx[canon]] >= 4.2
    mu_t = bundle.true_treated_mean[i].astype(np.float64)
    mu_c = bundle.true_ctrl_mean[i].astype(np.float64)
    prior = bundle.prior_delta[i].astype(np.float64)
    x_base = np.maximum(0.0, mu_c + prior).astype(np.float32)
    delta = (mu_t - x_base.astype(np.float64)).astype(np.float32)
    slot = int(bundle.metadata["task_slot"])
    sf = build_sequence_features(delta, x_base, genes, task_slot=slot, responsive_mask=mask)

    dec_ours, _, _ = load_official_decoder(MODEL_DIR, "norman")
    pred_expr_ours, pred_res_ours, _ = reconstruct_profile(
        dec_ours, delta, x_base, genes, task_slot=slot, responsive_mask=mask
    )
    dec_repro, repro_genes, _ = repro_load_decoder(MODEL_DIR, "norman")
    # reproduction gene list from mean_delta_global keys matches our extracted vocab
    assert repro_genes == genes
    gene_to_idx = {g: i for i, g in enumerate(repro_genes)}
    text = " ".join(sf.tokens)
    rr = reconstruct_expression(
        text,
        gene_to_idx,
        ctrl_expr=mu_c.astype(np.float32),
        baseline_expr=x_base,
        decoder=dec_repro,
        task_slot=slot,
        mode="official",
    )
    assert np.allclose(pred_expr_ours, rr.pred_expr, atol=1e-5, rtol=1e-5)
    assert np.allclose(pred_res_ours, rr.pred_expr - x_base, atol=1e-5, rtol=1e-5)
    assert rr.duplicate_frac == 0.0
    assert rr.n_up == sf.n_up and rr.n_dn == sf.n_down
