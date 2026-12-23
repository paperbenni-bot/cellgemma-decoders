"""Exact CellGemma prompt construction matching ``cellgemma-reproduction``.

Character-for-character reimplementation of ``cellgemma_benchmark.specs.PRIOR_SPECS``
and ``cellgemma_benchmark.prompts.build_prompt`` (Apache-2.0 reproduction package),
plus ``vllm_runner.wrap_gemma4_user_turn`` for the HF/vLLM chat wrapper.

The HF/vLLM wrapper includes ``<bos>``; llama.cpp ``/completion`` adds BOS itself, so
the llama prompt is the same string with the leading ``<bos>`` omitted.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class PriorSpec:
    mode: str
    task_slot: int
    preamble: str
    prior_label: str | None


PRIOR_SPECS: dict[str, PriorSpec] = {
    "zero": PriorSpec(
        mode="zero",
        task_slot=0,
        preamble=(
            "Given the stated experimental parameters, estimate the transcriptional adaptation of "
            "the single-cell sample, as represented by the cell sentence in 'Source:', in response "
            "to the perturbation."
        ),
        prior_label=None,
    ),
    "pert": PriorSpec(
        mode="pert",
        task_slot=1,
        preamble=(
            "Infer the transcriptional shifts in the single-cell sample, using 'Source:' as a "
            "reference, upon treatment with the given perturbation under the defined conditions. "
            "You are given the mean perturbation prediction in 'Mean Perturbation prediction:' "
            "and you need to predict the residual."
        ),
        prior_label="Mean Perturbation prediction",
    ),
    "cell": PriorSpec(
        mode="cell",
        task_slot=2,
        preamble=(
            "Infer the transcriptional shifts in the single-cell sample, using 'Source:' as a "
            "reference, upon treatment with the given perturbation under the defined conditions. "
            "You are given the mean cell line reactivity prediction in 'Mean Cell Line prediction:' "
            "and you need to predict the residual from that mean to the true final expression."
        ),
        prior_label="Mean Cell Line prediction",
    ),
    "mechanism": PriorSpec(
        mode="mechanism",
        task_slot=3,
        preamble=(
            "Infer the transcriptional shifts in the single-cell sample, using 'Source:' as a "
            "reference, upon treatment with the given perturbation under the defined conditions. "
            "You are given the mean mechanism prediction in 'Mean Mechanism prediction:' "
            "and you need to predict the residual from that mean to the true final expression."
        ),
        prior_label="Mean Mechanism prediction",
    ),
    "additive": PriorSpec(
        mode="additive",
        task_slot=6,
        preamble=(
            "Infer the transcriptional shifts in the single-cell sample, using 'Source:' as a "
            "reference, upon treatment with the given perturbation under the defined conditions. "
            "You are given the linear additive combination prediction in 'Mean Additive prediction:' "
            "and you need to predict the residual from that mean to the true final expression."
        ),
        prior_label="Mean Additive prediction",
    ),
    "global": PriorSpec(
        mode="global",
        task_slot=7,
        preamble=(
            "Examine how the single-cell sample, captured in 'Source:', responds "
            "transcriptionally to the perturbation under the stated experimental "
            "conditions. You are given the dataset-wide average prediction in 'Mean "
            "Global prediction:' and you need to predict the residual from that mean "
            "to the true final expression."
        ),
        prior_label="Mean Global prediction",
    ),
}


def top_genes(expr: np.ndarray, genes: Sequence[str], k: int = 1000) -> str:
    """Format top-``k`` strictly positive expressed genes in descending order.

    Matches reproduction ``prompts.top_genes`` exactly (including stable mergesort
    and reversed tie order).
    """
    v = np.asarray(expr)
    nz = np.flatnonzero(v > 0)
    if len(nz) == 0:
        return ""
    order = nz[np.argsort(v[nz], kind="mergesort")[::-1][:k]]
    return " ".join(genes[i] for i in order)


def build_prompt(
    pert_text: str,
    genes: Sequence[str],
    ctrl_expr: np.ndarray,
    baseline_expr: np.ndarray | None,
    prior_mode: str,
    *,
    top_k_genes: int = 1000,
) -> str:
    """Construct the canonical CellGemma prompt for a ``PRIOR_SPECS`` mode."""
    if prior_mode not in PRIOR_SPECS:
        raise ValueError(
            f"Unknown prior_mode {prior_mode!r}; expected one of {sorted(PRIOR_SPECS)}"
        )
    spec = PRIOR_SPECS[prior_mode]
    src_str = top_genes(ctrl_expr, genes, k=top_k_genes)
    if spec.prior_label is None:
        return f"{spec.preamble}\n\n{pert_text}\n\nSource: {src_str}\nTarget: "
    if baseline_expr is None:
        raise ValueError(f"baseline_expr is required for prior_mode={prior_mode!r}")
    base_str = top_genes(baseline_expr, genes, k=top_k_genes)
    return (
        f"{spec.preamble}\n\n{pert_text}\n\n"
        f"Source: {src_str}\n\n"
        f"{spec.prior_label}: {base_str}\n"
        "Target: "
    )


def wrap_gemma4_user_turn(prompt: str) -> str:
    """Wrap a prompt in exact Gemma 4 single-turn chat tags (HF/vLLM form with ``<bos>``)."""
    return f"<bos><|turn>user\n{prompt}<turn|>\n<|turn>model\n"


def wrap_llama_prompt(prompt: str) -> str:
    """Wrap a prompt for llama.cpp without ``<bos>`` because the server adds it."""
    return f"<|turn>user\n{prompt}<turn|>\n<|turn>model\n"


def format_cytokine_pert_text(
    hgnc_symbols: Sequence[str],
    cell_type: str,
    kg_sentences: Mapping[str, str] | None = None,
) -> str:
    """Format cytokine prompt block using canonical ``Cytokine: <kg>`` prefix."""
    kg = kg_sentences or {}
    blocks = [f"Cytokine: {kg.get(g.upper(), g.upper()).strip()}" for g in hgnc_symbols]
    return "\n\n".join(blocks) + f"\nCell type: {cell_type}"


def format_small_molecule_pert_text(
    drugs: Sequence[tuple[str, str, float | str, str]],
    cell_name: str = "",
) -> str:
    """Format chemical perturbation block for single or combination small molecules."""
    blocks: list[str] = []
    for name, smiles, dose, unit in drugs:
        u = (
            "uM"
            if str(unit).strip().lower() in ("um", "μm", "µm")
            else str(unit).strip()
        )
        lines = [f"Drug name: {name}"]
        if smiles:
            lines.append(f"Drug SMILES: {smiles}")
        if dose != "" and dose is not None:
            lines.append(f"Concentration: {dose} {u}".strip())
        blocks.append("\n".join(lines))
    text = "\n\n".join(blocks)
    if cell_name:
        text += f"\nCell name: {cell_name}"
    return text


def format_genetic_pert_text(
    genes: Sequence[str],
    cell_name: str = "",
    modality: str = "CRISPRi",
    kg_sentences: Mapping[str, str] | None = None,
) -> str:
    """Format genetic perturbation block matching reproduction ``prompts.py``."""
    kg = kg_sentences or {}
    prefix = (
        "Gene activation"
        if modality.strip().lower() in ("crispra", "activation")
        else "Gene knockdown"
    )
    blocks = [f"{prefix}: {kg.get(g.upper(), g.upper()).strip()}" for g in genes]
    text = "\n\n".join(blocks)
    if cell_name:
        text += f"\nCell name: {cell_name}"
    return text


def format_clinical_pert_text(treatment: str, cell_type: str = "") -> str:
    """Format clinical cohort perturbation block (TISCH2)."""
    lines = [f"Treatment: {treatment}"]
    if cell_type:
        lines.append(f"Cell type: {cell_type}")
    return "\n".join(lines)
