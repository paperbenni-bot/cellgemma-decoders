"""SciPlex protocol tests: shift convention, slot priors, official layout, control halves."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from cellgemma_decoders.evaluate_sciplex import _build_one_sequence
from cellgemma_decoders.extract_sciplex import _load_control_halves
from cellgemma_decoders.protocol import ExpressionDecoder, load_official_decoder, save_decoder
from cellgemma_decoders.training_data_sciplex import _condition_slots_sciplex

REPRO = Path("/home/bioarmbox/stuff/cellgemma-reproduction")
MODEL_DIR = Path("/home/bioarmbox/models/cellgemma/weights")


def test_sciplex_shifted_oracle_drops_clean_index_zero_and_maps_back():
    genes = [f"G{i}" for i in range(8)]
    delta = np.array([0.9, -0.8, 0.5, -0.4, 0.3, -0.2, 0.1, -0.05], dtype=np.float32)
    x_base = np.linspace(0.1, 0.8, 8, dtype=np.float32)
    mask = np.ones(8, dtype=bool)
    sf_clean, idx_clean, _ = _build_one_sequence(
        delta_clean=delta, x_base_clean=x_base, mask_clean=mask, genes=genes, slot=2,
        protocol="clean", zero_policy="drop",
    )
    sf_shift, idx_shift, _ = _build_one_sequence(
        delta_clean=delta, x_base_clean=x_base, mask_clean=mask, genes=genes, slot=2,
        protocol="shifted", zero_policy="drop",
    )
    assert 0 not in idx_shift.tolist()
    assert set(idx_shift.tolist()) == set(range(1, 8))
    # Clean sequence includes all genes because all nonzero.
    assert set(idx_clean.tolist()) == set(range(8))
    # Shifted sequence feature rows correspond to shifted clean vectors.
    assert sf_shift.n_up == 3 and sf_shift.n_down == 4
    # Model token j maps to clean index j+1; shifted x_base equals clean x_base at that index.
    for j, clean_i in enumerate(idx_shift):
        assert clean_i >= 1
        assert sf_shift.x_base[j] == pytest.approx(x_base[clean_i])
        assert sf_shift.delta_target[j] == pytest.approx(delta[clean_i])


def test_sciplex_condition_slots_uses_train_only_tables_and_no_slot6():
    delta_cell = np.array([[1.0, 2.0, 3.0]], dtype=np.float32)
    delta_global = np.array([4.0, 5.0, 6.0], dtype=np.float32)
    delta_pert = np.array([[7.0, 8.0, 9.0]], dtype=np.float32)
    slots = _condition_slots_sciplex(
        "K562",
        "drugA",
        delta_cell=delta_cell,
        delta_global=delta_global,
        delta_pert=delta_pert,
        cell_index={"K562": 0},
        pert_index={"drugA": 0},
        active_slots=(0, 1, 2, 7),
    )
    assert [s for s, _ in slots] == [0, 1, 2, 7]
    by_slot = dict(slots)
    assert np.allclose(by_slot[0], 0.0)
    assert np.allclose(by_slot[1], delta_pert[0])
    assert np.allclose(by_slot[2], delta_cell[0])
    assert np.allclose(by_slot[7], delta_global)


@pytest.mark.skipif(not MODEL_DIR.exists(), reason="model snapshot not present")
def test_official_sciplex_layout_matches_hf_and_custom(tmp_path: Path):
    from safetensors.torch import load_file

    dec, genes, md = load_official_decoder(MODEL_DIR, "sciplex")
    assert len(genes) == 18947 and md.shape == (18947,)
    official_dir = MODEL_DIR / "decoders" / "sciplex"
    official_keys = set(load_file(str(official_dir / "model.safetensors")).keys())
    assert official_keys == set(dec.state_dict().keys())
    assert "bn0.weight" in official_keys and "mlp.0.weight" in official_keys
    cfg = json.loads((official_dir / "config.json").read_text())
    assert cfg == {"input_dim": 12, "hidden_dims": [32, 32, 32]}

    torch.manual_seed(0)
    ours = ExpressionDecoder(12, [32, 32, 32]).eval()
    save_decoder(ours, tmp_path, genes=genes, mean_delta_global=md, metadata={"dataset": "sciplex3"})
    saved_keys = set(load_file(str(tmp_path / "model.safetensors")).keys())
    assert saved_keys == official_keys

    st = load_file(str(official_dir / "model.safetensors"))
    var = st["bn0.running_var"].numpy()
    active = [i for i in range(8) if var[4 + i] > 1e-6]
    assert active == [0, 1, 2, 7]
    assert int(st["bn0.num_batches_tracked"]) == 6828


@pytest.mark.skipif(not REPRO.exists(), reason="reproduction repo not present")
def test_load_control_halves_matches_reproduction():
    sys.dont_write_bytecode = True
    if str(REPRO) not in sys.path:
        sys.path.insert(0, str(REPRO))
    from cellgemma_benchmark.preprocessing import disjoint_control_split

    rng = np.random.default_rng(42)
    vals = rng.normal(size=(21, 4)).astype(np.float32)
    a_local, b_local, a, b = _load_control_halves(vals, seed=12345)
    ra, rb = disjoint_control_split(vals, seed=12345)
    np.testing.assert_array_equal(a, ra)
    np.testing.assert_array_equal(b, rb)
    assert len(a_local) + len(b_local) == len(vals)
    assert set(a_local.tolist()).isdisjoint(set(b_local.tolist()))
