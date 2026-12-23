from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import safetensors.torch

from cellgemma_stack.bundle import load_bundle
from cellgemma_stack.decoder import ExpressionDecoder, load_decoder_dir
from cellgemma_stack.scoring import evaluate_decoder, load_generation_records


def _make_tiny_bundle(d: Path) -> None:
    genes = ["G0", "G1", "G2", "G3", "G4"]
    n, m, g = 2, 3, len(genes)
    rng = np.random.default_rng(7)
    conditions = pd.DataFrame(
        {
            "condition_id": ["cond|A", "cond|B"],
            "pert_id": ["A", "B"],
            "prior_mode": ["cell", "cell"],
            "pert_text": ["Gene activation: A", "Gene activation: B"],
            "ub_sh": [0.5, 0.6],
            "ms_raw": [0.2, 0.3],
            "ms_paired": [0.21, 0.31],
        }
    )
    ctrls = rng.uniform(0.1, 1.0, size=(n, m, g)).astype(np.float32)
    pdelta = rng.normal(scale=0.1, size=(n, g)).astype(np.float32)
    bases = np.maximum(0.0, ctrls + pdelta[:, None, :]).astype(np.float32)
    np.savez_compressed(
        d / "arrays.npz",
        true_treated_mean=rng.uniform(0.1, 1.0, size=(n, g)).astype(np.float32),
        true_ctrl_mean=rng.uniform(0.1, 1.0, size=(n, g)).astype(np.float32),
        prior_delta=pdelta,
        sampled_ctrls=ctrls,
        sampled_baselines=bases,
        top20_deg_idx=np.tile(np.arange(g, dtype=np.int32), (n, 1)),
        top100_deg_idx=np.tile(np.arange(g, dtype=np.int32), (n, 1)),
    )
    conditions.to_parquet(d / "conditions.parquet", index=False)
    (d / "genes.json").write_text(json.dumps(genes))
    (d / "metadata.json").write_text(
        json.dumps(
            {
                "dataset": "norman",
                "split": "tiny",
                "prior_mode": "cell",
                "n_conditions": n,
                "n_genes": g,
                "m_samples": m,
            }
        )
    )


def test_load_decoder_dir_custom_artifact(tmp_path: Path) -> None:
    model = ExpressionDecoder(12, [32, 32, 32])
    model.eval()
    d = tmp_path / "custom"
    d.mkdir()
    safetensors.torch.save_model(model, str(d / "model.safetensors"))
    (d / "config.json").write_text(
        json.dumps({"input_dim": 12, "hidden_dims": [32, 32, 32]})
    )
    (d / "genes.json").write_text(json.dumps(["A", "B", "C"]))
    loaded = load_decoder_dir(d, expected_genes=["A", "B", "C"])
    assert loaded.genes == ["A", "B", "C"]
    assert loaded.decoder.training is False
    with pytest.raises(ValueError):
        load_decoder_dir(d, expected_genes=["B", "A", "C"])


def test_evaluate_decoder_and_m_curve_on_tiny_bundle(tmp_path: Path) -> None:
    bdir = tmp_path / "bundle"
    bdir.mkdir()
    _make_tiny_bundle(bdir)
    bundle = load_bundle(bdir)
    model = ExpressionDecoder(12, [32, 32, 32])
    model.eval()
    d = tmp_path / "dec"
    d.mkdir()
    safetensors.torch.save_model(model, str(d / "model.safetensors"))
    (d / "config.json").write_text(
        json.dumps({"input_dim": 12, "hidden_dims": [32, 32, 32]})
    )
    (d / "genes.json").write_text(json.dumps(bundle.genes))
    dec = load_decoder_dir(d, expected_genes=bundle.genes)

    gen_path = tmp_path / "gen.jsonl"
    lines = []
    for i, cid in enumerate(bundle.conditions["condition_id"].astype(str)):
        for m in range(bundle.m_samples):
            lines.append(
                json.dumps(
                    {
                        "condition_id": cid,
                        "draw_index": m,
                        "text": "+G0 -G1 +G2 -G3",
                        "n_tokens": 16,
                        "stopped_by_eos": True,
                        "stop_type": "word",
                        "finish_reason": "turn",
                    }
                )
            )
    gen_path.write_text("\n".join(lines) + "\n")
    records = load_generation_records(gen_path)
    ev = evaluate_decoder(
        bundle,
        records,
        dec,
        mode="official",
        decoder_label="custom",
        m_use=3,
        n_boot=100,
        bootstrap_seed=1,
    )
    assert ev.summary["n"] == 2
    assert ev.predictions is not None and ev.predictions.shape == (2, 3, 5)
    assert "1" in ev.summary["m_curve"] and "2" in ev.summary["m_curve"]
    assert ev.summary["eos_rate"] == pytest.approx(1.0)
    assert ev.summary["mean_tokens"] == pytest.approx(16.0)
    expected_ms = np.mean([r["ms_paired_mu_clamp"] for r in ev.condition_rows])
    assert ev.summary["ms_paired"] == pytest.approx(expected_ms)
    assert ev.summary["ms_paired_bundle"] == pytest.approx(0.26)
    assert ev.summary["ub_sh"] == pytest.approx(0.55)

    # Missing record fails strictly unless allow_incomplete
    partial_records = dict(records)
    partial_records.pop(("cond|A", 2))
    with pytest.raises(KeyError):
        evaluate_decoder(
            bundle,
            partial_records,
            dec,
            mode="official",
            decoder_label="custom",
            m_use=3,
        )
    ev_partial = evaluate_decoder(
        bundle,
        partial_records,
        dec,
        mode="official",
        decoder_label="custom",
        m_use=3,
        allow_incomplete=True,
        n_boot=10,
    )
    assert ev_partial.predictions is None
    assert ev_partial.summary["is_partial"] is True
    # Partial m_use works
    ev2 = evaluate_decoder(
        bundle, records, dec, mode="dedup", decoder_label="custom", m_use=2, n_boot=10
    )
    assert ev2.summary["m_samples_requested"] == 2
    assert "1" in ev2.summary["m_curve"] and "2" in ev2.summary["m_curve"]
