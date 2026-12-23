"""Protocol unit tests: sequences, features, forward pass, bounded exp, loss, artifacts."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from cellgemma_decoders.protocol import (
    ExpressionDecoder,
    asymmetric_mse_loss,
    bounded_exp_delta,
    build_sequence_features,
    interleave_signed_genes,
    load_decoder,
    load_official_decoder,
    ranked_sign_lists,
    reconstruct_profile,
    save_decoder,
)


def _toy_delta():
    genes = [f"G{i}" for i in range(8)]
    # δ: G0=0.5(+), G1=-0.9(-), G2=0.2(+), G3=-0.1(-), G4=0, G5=0.4(+), G6=-0.7(-), G7=0
    delta = np.array([0.5, -0.9, 0.2, -0.1, 0.0, 0.4, -0.7, 0.0], dtype=np.float32)
    x_base = np.arange(8, dtype=np.float32) * 0.1
    mask = np.ones(8, dtype=bool)
    return genes, delta, x_base, mask


def test_ranked_sign_lists_and_interleave():
    _, delta, _, mask = _toy_delta()
    up, dn = ranked_sign_lists(delta, responsive_mask=mask)
    assert up == [0, 5, 2]  # 0.5, 0.4, 0.2
    assert dn == [1, 6, 3]  # -0.9, -0.7, -0.1
    ordered = interleave_signed_genes(up, dn)
    assert ordered == [(0, True), (1, False), (5, True), (6, False), (2, True), (3, False)]

    # unipolar tail
    ordered_tail = interleave_signed_genes([0, 5, 2], [1])
    assert ordered_tail == [(0, True), (1, False), (5, True), (2, True)]


def test_build_sequence_features_conventions():
    genes, delta, x_base, mask = _toy_delta()
    sf = build_sequence_features(delta, x_base, genes, task_slot=6, responsive_mask=mask)
    assert sf.n_up == 3 and sf.n_down == 3
    assert sf.genes == ["G0", "G1", "G5", "G6", "G2", "G3"]
    assert sf.tokens == ["+G0", "-G1", "+G5", "-G6", "+G2", "-G3"]
    F = sf.feature_matrix
    assert F.shape == (6, 12)
    # is_up binary 1/0
    assert F[:, 0].tolist() == [1.0, 0.0, 1.0, 0.0, 1.0, 0.0]
    # 0-based rank within sign list
    assert F[:, 1].tolist() == [0.0, 0.0, 1.0, 1.0, 2.0, 2.0]
    # N_up, N_down repeated on all rows
    assert np.all(F[:, 2] == 3.0) and np.all(F[:, 3] == 3.0)
    # task one-hot slot 6 at feature index 4+6=10
    assert np.all(F[:, 10] == 1.0) and np.all(F[:, 4:12].sum(axis=1) == 1.0)
    assert np.all(F[:, 4:10] == 0.0) and np.all(F[:, 11] == 0.0)
    # targets and x_base align with token order
    assert np.allclose(sf.delta_target, np.array([0.5, -0.9, 0.4, -0.7, 0.2, -0.1], dtype=np.float32))
    assert np.allclose(sf.x_base, x_base[[0, 1, 5, 6, 2, 3]])


def test_zero_policy_variants():
    genes, delta, x_base, mask = _toy_delta()
    sf_drop = build_sequence_features(delta, x_base, genes, task_slot=2, responsive_mask=mask, zero_policy="drop")
    sf_up = build_sequence_features(delta, x_base, genes, task_slot=2, responsive_mask=mask, zero_policy="up")
    sf_down = build_sequence_features(delta, x_base, genes, task_slot=2, responsive_mask=mask, zero_policy="down")
    assert sf_drop.n_up == 3 and sf_drop.n_down == 3
    assert sf_up.n_up == 5 and sf_up.n_down == 3  # zeros G4/G7 moved to up tail
    assert sf_down.n_up == 3 and sf_down.n_down == 5
    assert sf_up.feature_matrix.shape[0] == 8
    # zero genes ranked last in their sign list with target 0
    up_ranks = {g: r for g, r in zip(sf_up.genes, sf_up.rank, strict=True) if g in ("G4", "G7")}
    assert up_ranks == {"G4": 3.0, "G7": 4.0}


def test_decoder_forward_shapes_and_bounded_nonnegativity():
    torch.manual_seed(0)
    dec = ExpressionDecoder()
    dec.eval()
    k = 257
    feats = torch.rand(k, 12)
    x = torch.rand(k) * 2.0
    out = dec(feats, x)
    assert out.shape == (k, 1)
    assert torch.isfinite(out).all()
    pred_expr = x + out.reshape(-1)
    assert (pred_expr >= -1e-5).all()
    assert (pred_expr >= 0).all()  # bounded exponential guarantees non-negative expression
    # explicit edge cases, including x_base = 0 and extreme raw negative values
    raw = torch.tensor([[-1e4], [-10.0], [-1.0], [0.0], [0.5], [1e3]])
    xb = torch.tensor([0.0, 0.0, 0.5, 0.0, 1.0, 2.0])
    delta = bounded_exp_delta(raw, xb)
    assert torch.isfinite(delta).all()
    assert (xb + delta.reshape(-1) >= -1e-6).all()
    # positive branch returns raw + eps
    assert torch.allclose(delta[4], torch.tensor([0.5 + 1e-6]))


def test_asymmetric_loss_weights():
    pred = torch.tensor([2.0, 0.5, -3.0, -0.5])
    target = torch.tensor([1.0, 1.0, -1.0, -1.0])
    # overpredictions at index 0 (2 vs 1) and 2 (-3 vs -1) get weight alpha
    loss_a = asymmetric_mse_loss(pred, target, alpha=50.0)
    expected = (50.0 * 1.0 + 1.0 * 0.25 + 50.0 * 4.0 + 1.0 * 0.25) / 4.0
    assert torch.allclose(loss_a, torch.tensor(expected))
    loss_1 = asymmetric_mse_loss(pred, target, alpha=1.0)
    assert torch.allclose(loss_1, torch.tensor((1.0 + 0.25 + 4.0 + 0.25) / 4.0))


def test_reconstruct_profile_matches_manual():
    genes, delta, x_base, mask = _toy_delta()
    dec = ExpressionDecoder()
    dec.eval()
    pred_expr, pred_res, sf = reconstruct_profile(
        dec, delta, x_base, genes, task_slot=2, responsive_mask=mask
    )
    assert pred_expr.shape == delta.shape
    # non-sequence genes G4, G7 stay at x_base
    assert pred_expr[4] == x_base[4] and pred_expr[7] == x_base[7]
    assert pred_res[4] == 0.0 and pred_res[7] == 0.0
    assert np.allclose(pred_expr, x_base + pred_res)


def test_save_load_artifact_layout_and_official_compat(tmp_path: Path):
    torch.manual_seed(1)
    dec = ExpressionDecoder()
    genes = [f"G{i}" for i in range(5)]
    md = np.arange(5, dtype=np.float32) * 0.01
    save_decoder(dec, tmp_path, genes=genes, mean_delta_global=md, metadata={"seed": 0})
    cfg = json.loads((tmp_path / "config.json").read_text())
    assert cfg["input_dim"] == 12 and cfg["hidden_dims"] == [32, 32, 32]
    assert (tmp_path / "model.safetensors").exists()
    assert (tmp_path / "mean_delta_global.json").exists()
    loaded, lgenes, lmd = load_decoder(tmp_path)
    assert lgenes == genes
    assert np.allclose(lmd, md)
    for k, v in dec.state_dict().items():
        assert torch.allclose(v, loaded.state_dict()[k])

    # Key layout must match the released official norman decoder state dict exactly.
    official_dir = Path("/home/bioarmbox/models/cellgemma/weights/decoders/norman")
    if official_dir.exists():
        from safetensors.torch import load_file

        off_keys = set(load_file(str(official_dir / "model.safetensors")).keys())
        our_keys = set(load_decoder(tmp_path)[0].state_dict().keys())
        assert off_keys == our_keys
        assert "bn0.weight" in our_keys and "mlp.0.weight" in our_keys
        # Official checkpoint loads cleanly into our class.
        off_dec, off_genes, off_md = load_official_decoder("/home/bioarmbox/models/cellgemma/weights", "norman")
        assert len(off_genes) == 18149 and off_md.shape == (18149,)
