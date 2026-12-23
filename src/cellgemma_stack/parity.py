"""Parity checks against the read-only ``cellgemma-reproduction`` reference package."""

from __future__ import annotations

import importlib
import os
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from cellgemma_stack.bundle import EvalBundle, PromptItem, resolve_condition_prior
from cellgemma_stack.prompting import PRIOR_SPECS

DEFAULT_REPRO_DIR = Path(
    os.environ.get(
        "CELLGEMMA_REPRO_DIR", "/home/bioarmbox/stuff/cellgemma-reproduction"
    )
)


def import_reproduction(repro_dir: Path | None = None) -> tuple[Any, Any, Any]:
    """Import reference specs/prompts/vllm_runner read-only (no bytecode writes)."""
    d = Path(repro_dir) if repro_dir is not None else DEFAULT_REPRO_DIR
    sys.dont_write_bytecode = True
    if str(d) not in sys.path:
        sys.path.insert(0, str(d))
    specs = importlib.import_module("cellgemma_benchmark.specs")
    prompts = importlib.import_module("cellgemma_benchmark.prompts")
    vllm_runner = importlib.import_module("cellgemma_benchmark.vllm_runner")
    return specs, prompts, vllm_runner


def verify_prior_specs_match(repro_dir: Path | None = None) -> dict[str, Any]:
    specs, _, _ = import_reproduction(repro_dir)
    mismatches: list[str] = []
    ref_specs = specs.PRIOR_SPECS
    if set(ref_specs) != set(PRIOR_SPECS):
        mismatches.append(
            f"modes differ: ours={sorted(PRIOR_SPECS)} ref={sorted(ref_specs)}"
        )
    for mode, ours in PRIOR_SPECS.items():
        ref = ref_specs.get(mode)
        if ref is None:
            continue
        for field in ("task_slot", "preamble", "prior_label"):
            if getattr(ours, field) != getattr(ref, field):
                mismatches.append(f"{mode}.{field} mismatch")
    return {
        "compared_modes": len(PRIOR_SPECS),
        "mismatches": mismatches,
        "all_equal": not mismatches,
    }


def verify_formatting_functions_match(repro_dir: Path | None = None) -> dict[str, Any]:
    from cellgemma_stack import prompting as ours

    _, ref_prompts, _ = import_reproduction(repro_dir)
    kg = {"MYC": " MYC is a regulator. ", "BRD4": " BRD4 binds chromatin. "}
    checks: list[tuple[str, Any, Any]] = [
        (
            "genetic_activation",
            ours.format_genetic_pert_text(
                ["MYC"], cell_name="K562", modality="CRISPRa", kg_sentences=kg
            ),
            ref_prompts.format_genetic_pert_text(
                ["MYC"], cell_name="K562", modality="CRISPRa", kg_sentences=kg
            ),
        ),
        (
            "genetic_knockdown",
            ours.format_genetic_pert_text(
                ["MYC"], cell_name="K562", modality="CRISPRi", kg_sentences=kg
            ),
            ref_prompts.format_genetic_pert_text(
                ["MYC"], cell_name="K562", modality="CRISPRi", kg_sentences=kg
            ),
        ),
        (
            "small_molecule",
            ours.format_small_molecule_pert_text(
                [("DrugX", "CCO", 0.5, "uM")], cell_name="A549"
            ),
            ref_prompts.format_small_molecule_pert_text(
                [("DrugX", "CCO", 0.5, "uM")], cell_name="A549"
            ),
        ),
        (
            "cytokine",
            ours.format_cytokine_pert_text(["IFNG"], "T cell", kg_sentences=kg),
            ref_prompts.format_cytokine_pert_text(["IFNG"], "T cell", kg_sentences=kg),
        ),
        (
            "clinical",
            ours.format_clinical_pert_text("DrugY", "CD4 T"),
            ref_prompts.format_clinical_pert_text("DrugY", "CD4 T"),
        ),
    ]
    mismatches = [name for name, a, b in checks if a != b]
    return {
        "checked": [name for name, _, _ in checks],
        "mismatches": mismatches,
        "all_equal": not mismatches,
    }


def verify_wrapper_match(repro_dir: Path | None = None) -> dict[str, Any]:
    from cellgemma_stack.prompting import wrap_gemma4_user_turn, wrap_llama_prompt

    _, _, ref_runner = import_reproduction(repro_dir)
    p = "sample prompt\nTarget: "
    wrapped_ref = ref_runner.wrap_gemma4_user_turn(p)
    wrapped_ours = wrap_gemma4_user_turn(p)
    return {
        "hf_wrapper_equal": wrapped_ours == wrapped_ref,
        "expected_suffix": wrapped_ours.endswith("<turn|>\n<|turn>model\n"),
        "llama_wrapper_no_bos": wrap_llama_prompt(p)
        == wrapped_ours.removeprefix("<bos>"),
    }


def verify_prompt_items_against_reproduction(
    bundle: EvalBundle,
    items: Sequence[PromptItem],
    *,
    m_use: int,
    repro_dir: Path | None = None,
    prior_mode_override: str | None = None,
    use_hf_global_prior: bool = False,
    hf_mean_delta_global: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compare every selected prompt string to reference ``prompts.build_prompt``."""
    _, ref_prompts, _ = import_reproduction(repro_dir)
    by_key = {(it.condition_index, it.draw_index): it for it in items}
    mismatches: list[dict[str, Any]] = []
    for (cond_idx, draw_idx), item in sorted(by_key.items()):
        row = bundle.conditions.iloc[cond_idx]
        mode, bases, _ = resolve_condition_prior(
            bundle,
            cond_idx,
            m_use,
            prior_mode_override=prior_mode_override,
            use_hf_global_prior=use_hf_global_prior,
            hf_mean_delta_global=hf_mean_delta_global,
        )
        ctrl = bundle.sampled_ctrls[cond_idx, draw_idx]
        base = None if mode == "zero" else bases[draw_idx]
        ref_prompt = ref_prompts.build_prompt(
            str(row["pert_text"]), bundle.genes, ctrl, base, mode
        )
        if ref_prompt != item.raw_prompt:
            mismatches.append(
                {
                    "condition_index": cond_idx,
                    "draw_index": draw_idx,
                    "ours_len": len(item.raw_prompt),
                    "ref_len": len(ref_prompt),
                }
            )
        if mode != item.prior_mode:
            mismatches.append(
                {
                    "condition_index": cond_idx,
                    "draw_index": draw_idx,
                    "error": f"prior mode mismatch ours={item.prior_mode} ref={mode}",
                }
            )
    return {
        "compared": len(by_key),
        "mismatches": mismatches[:10],
        "n_mismatches": len(mismatches),
        "all_equal": len(mismatches) == 0,
    }


def verify_llama_tokenize_matches_hf(
    client: Any,
    items: Sequence[PromptItem],
    *,
    verbose: bool = False,
) -> dict[str, Any]:
    """Call llama.cpp ``/tokenize`` for each prompt and compare against HF token ids."""
    mismatches: list[dict[str, Any]] = []
    for item in items:
        # llama.cpp adds BOS when add_special=True; HF prompt includes <bos> explicitly.
        llama_ids = client.tokenize(item.llama_prompt, add_special=True)
        hf_ids = list(item.hf_token_ids)
        if llama_ids != hf_ids:
            mismatches.append(
                {
                    "condition_index": item.condition_index,
                    "draw_index": item.draw_index,
                    "llama_len": len(llama_ids),
                    "hf_len": len(hf_ids),
                    "first_divergence": next(
                        (
                            i
                            for i, (a, b) in enumerate(zip(llama_ids, hf_ids))
                            if a != b
                        ),
                        min(len(llama_ids), len(hf_ids)),
                    ),
                }
            )
            if verbose and len(mismatches) <= 3:
                print(f"token mismatch: {mismatches[-1]}", flush=True)
    return {
        "compared": len(items),
        "n_mismatches": len(mismatches),
        "mismatches": mismatches[:10],
        "all_equal": len(mismatches) == 0,
        "sample_token_counts": [it.hf_token_count for it in items[:5]],
    }
