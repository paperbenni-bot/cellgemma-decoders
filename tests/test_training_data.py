"""Training slab construction + deterministic trainer unit tests."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from cellgemma_decoders.protocol import build_sequence_features
from cellgemma_decoders.train import train_decoder
from cellgemma_decoders.training_data import _rows_from_residual_batch


def test_rows_from_residual_batch_matches_sequence_features():
    rng = np.random.default_rng(0)
    genes = [f"G{i}" for i in range(40)]
    nb, nd = 5, 12
    delta = rng.normal(size=(nb, nd)).astype(np.float32)
    delta[0, 0] = 0.0
    delta[1, -1] = 0.0
    xbase = rng.random((nb, nd)).astype(np.float32)
    for slot in (0, 2, 6, 7):
        for zp in ("drop", "up", "down"):
            feats, xb, tgt, n_contrib = _rows_from_residual_batch(delta, xbase, slot=slot, zero_policy=zp)
            # compare per-sample solution sets
            total_rows = 0
            for i in range(nb):
                d_full = np.zeros(40, dtype=np.float32)
                xb_full = np.zeros(40, dtype=np.float32)
                d_full[:nd] = delta[i]
                xb_full[:nd] = xbase[i]
                mask = np.zeros(40, dtype=bool)
                mask[:nd] = True
                sf = build_sequence_features(
                    d_full, xb_full, genes, task_slot=slot, responsive_mask=mask, zero_policy=zp
                )
                total_rows += len(sf.gene_indices)
                assert len(sf.gene_indices) > 0 or zp == "drop"
            assert len(feats) == total_rows
            assert feats.shape == (total_rows, 12)
            assert xb.shape == (total_rows,) and tgt.shape == (total_rows,)
            assert n_contrib == sum(1 for i in range(nb) if np.any(delta[i] != 0) or zp != "drop")
            # feature invariants
            assert set(np.unique(feats[:, 4 + slot])) <= {0.0, 1.0}
            assert np.all(feats[:, 4 + slot].sum() == total_rows)
            if total_rows:
                valid_slots = [4, 5, 6, 10, 11]
                for j in range(8):
                    if 4 + j not in valid_slots:
                        assert np.all(feats[:, 4 + j] == 0.0)


def test_train_decoder_deterministic_and_artifacts(tmp_path: Path):
    rng = np.random.default_rng(42)
    n = 3000
    feats = rng.normal(size=(n, 12)).astype(np.float32)
    feats[:, 4:12] = 0.0
    feats[:, 4] = 1.0
    feats[:, 2] = 5.0
    feats[:, 3] = 3.0
    xbase = rng.random(n).astype(np.float32)
    tgt = (rng.normal(scale=0.1, size=n)).astype(np.float32)
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    np.save(data_dir / "features.npy", feats)
    np.save(data_dir / "x_base.npy", xbase)
    np.save(data_dir / "target.npy", tgt)
    np.save(data_dir / "slot.npy", np.zeros(n, dtype=np.uint8))
    work_dir = tmp_path / "work"
    work_dir.mkdir()
    genes = [f"G{i}" for i in range(10)]
    (work_dir / "genes.json").write_text(__import__("json").dumps(genes))
    np.savez(work_dir / "priors.npz", delta_global=np.zeros(10, dtype=np.float32))

    outs = []
    for run in (0, 1):
        out = tmp_path / f"out{run}"
        meta = train_decoder(
            data_dir,
            work_dir,
            out,
            variant="test",
            seed=7,
            alpha=50.0,
            epochs=1,
            batch_size=512,
            lr=1e-3,
            device="cpu",
            deterministic=True,
            log_every=1,
        )
        outs.append((out, meta))
    from safetensors.torch import load_file

    sd0 = load_file(str(outs[0][0] / "model.safetensors"))
    sd1 = load_file(str(outs[1][0] / "model.safetensors"))
    assert sd0.keys() == sd1.keys()
    for k in sd0:
        assert torch.equal(sd0[k], sd1[k]), f"non-deterministic parameter {k}"
    assert outs[0][1]["loss_final_epoch"] == outs[1][1]["loss_final_epoch"]
    meta = outs[0][1]
    assert meta["params_trainable"] == 2619
    assert meta["state_dict_numel"] == 2699
    assert (outs[0][0] / "config.json").exists()
    assert (outs[0][0] / "mean_delta_global.json").exists()
    assert (outs[0][0] / "loss_curve.csv").exists()
    # model loads and evaluates deterministically
    from cellgemma_decoders.protocol import load_decoder

    dec, lgenes, lmd = load_decoder(outs[0][0])
    assert lgenes == genes and lmd.shape == (10,)
