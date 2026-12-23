from __future__ import annotations

import numpy as np
import pytest
from conftest import BUNDLE_DIR, MODEL_DIR, REPRO_DIR

from cellgemma_stack.bundle import (
    build_prompt_items,
    load_bundle,
    load_hf_tokenizer,
    prompt_item_manifest_row,
    resolve_condition_prior,
)
from cellgemma_stack.parity import (
    verify_formatting_functions_match,
    verify_llama_tokenize_matches_hf,
    verify_prior_specs_match,
    verify_prompt_items_against_reproduction,
    verify_wrapper_match,
)
from cellgemma_stack.prompting import (
    PRIOR_SPECS,
    build_prompt,
    top_genes,
    wrap_gemma4_user_turn,
    wrap_llama_prompt,
)


def test_prior_specs_match_reproduction() -> None:
    res = verify_prior_specs_match(REPRO_DIR)
    assert res["all_equal"], res


def test_formatting_matches_reproduction() -> None:
    res = verify_formatting_functions_match(REPRO_DIR)
    assert res["all_equal"], res


def test_wrapper_contract() -> None:
    res = verify_wrapper_match(REPRO_DIR)
    assert res["hf_wrapper_equal"]
    assert res["expected_suffix"]
    assert res["llama_wrapper_no_bos"]
    p = "PREAMBLE\n\npert\n\nSource: A B\n\nMean Cell Line prediction: A B\nTarget: "
    wrapped_hf = wrap_gemma4_user_turn(p)
    wrapped_llama = wrap_llama_prompt(p)
    assert wrapped_hf == "<bos><|turn>user\n" + p + "<turn|>\n<|turn>model\n"
    assert wrapped_llama == "<|turn>user\n" + p + "<turn|>\n<|turn>model\n"
    assert wrapped_hf.removeprefix("<bos>") == wrapped_llama


def test_top_genes_top1000_positive_descending() -> None:
    genes = [f"G{i}" for i in range(1200)]
    expr = np.zeros(1200, dtype=np.float32)
    expr[:1100] = np.linspace(1.0, 100.0, 1100, dtype=np.float32)
    expr[1100:] = -1.0  # non-positive excluded
    s = top_genes(expr, genes, k=1000)
    toks = s.split()
    assert len(toks) == 1000
    assert toks[0] == "G1099"
    assert toks[-1] == "G100"
    assert "G1100" not in toks


def test_build_prompt_cell_prior_structure() -> None:
    genes = [f"G{i}" for i in range(5)]
    ctrl = np.array([5.0, 1.0, 0.0, -1.0, 3.0], dtype=np.float32)
    base = np.array([0.0, 2.0, 4.0, 0.0, 1.0], dtype=np.float32)
    raw = build_prompt(
        "Gene activation: FOO\nCell name: K562", genes, ctrl, base, "cell"
    )
    assert raw.startswith(PRIOR_SPECS["cell"].preamble)
    assert "\n\nGene activation: FOO\nCell name: K562\n\nSource: G0 G4 G1\n\n" in raw
    assert "Mean Cell Line prediction: G2 G1 G4\nTarget: " in raw
    assert raw.endswith("Target: ")
    assert PRIOR_SPECS["cell"].task_slot == 2
    assert PRIOR_SPECS["cell"].prior_label == "Mean Cell Line prediction"
    with pytest.raises(ValueError):
        build_prompt("x", genes, ctrl, None, "cell")
    with pytest.raises(ValueError):
        build_prompt("x", genes, ctrl, None, "bogus")


@pytest.mark.skipif(
    not BUNDLE_DIR.exists(), reason="prepared Norman bundle not present"
)
def test_all_160_prompts_match_reference_and_tokenizer() -> None:
    bundle = load_bundle(BUNDLE_DIR)
    tokenizer = load_hf_tokenizer(MODEL_DIR)
    items = build_prompt_items(bundle, tokenizer, m_use=16, base_seed=1000)
    assert len(items) == 160
    assert len({it.condition_id for it in items}) == 10
    # Deterministic seeds match reproduction formula base_seed + i*100 + m
    for it in items:
        assert it.seed == 1000 + 100 * it.condition_index + it.draw_index
        assert it.prior_mode == "cell"
        assert it.task_slot == 2
        assert it.hf_token_ids[0] == 2
        assert sum(1 for t in it.hf_token_ids if t == 2) == 1
        assert it.hf_prompt == "<bos>" + it.llama_prompt
    # Exactly one BOS in HF ids; turn tags present via llama tokenizer ids 105/106
    ids = items[0].hf_token_ids
    assert 105 in ids and 106 in ids
    res = verify_prompt_items_against_reproduction(
        bundle, items, m_use=16, repro_dir=REPRO_DIR
    )
    assert res["all_equal"] and res["compared"] == 160, res
    # Verify prompt-item baseline resolution matches bundle precomputed baselines
    for c in range(bundle.n_conditions):
        mode, bases, pdelta = resolve_condition_prior(bundle, c, 16)
        assert mode == "cell"
        assert np.array_equal(bases, bundle.sampled_baselines[c])
        assert np.array_equal(pdelta, bundle.prior_delta[c])
        recon = np.maximum(0.0, bundle.sampled_ctrls[c] + pdelta[None, :])
        assert np.allclose(bases, recon, atol=1e-6)
    row = prompt_item_manifest_row(items[0])
    assert row["hf_token_count"] == items[0].hf_token_count
    assert len(row["raw_prompt_sha256"]) == 64


@pytest.mark.skipif(
    not BUNDLE_DIR.exists(), reason="prepared Norman bundle not present"
)
def test_llama_tokenizer_parity_live() -> None:
    from cellgemma_stack.llama_client import LlamaServerClient

    client = LlamaServerClient("http://127.0.0.1:8120", timeout=30)
    try:
        client.health()
    except Exception as exc:  # noqa: BLE001  # pragma: no cover - live server dependent
        pytest.skip(f"fixed llama server not running: {exc}")
    bundle = load_bundle(BUNDLE_DIR)
    tokenizer = load_hf_tokenizer(MODEL_DIR)
    items = build_prompt_items(
        bundle,
        tokenizer,
        m_use=16,
        base_seed=1000,
        condition_indices=[0],
        draw_indices=[0, 1],
    )
    res = verify_llama_tokenize_matches_hf(client, items)
    assert res["all_equal"], res
