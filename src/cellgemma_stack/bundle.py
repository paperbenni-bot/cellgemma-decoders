"""Prepared EvalBundle loading, manifests, prompt planning, and tokenizer contract."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from cellgemma_stack.prompting import (
    PRIOR_SPECS,
    build_prompt,
    wrap_gemma4_user_turn,
    wrap_llama_prompt,
)
from cellgemma_stack.sampling import SeedSchedule


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_text(text: str) -> str:
    return sha256_bytes(text.encode("utf-8"))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def hash_token_ids(ids: Sequence[int]) -> str:
    payload = ",".join(str(int(x)) for x in ids).encode("ascii")
    return sha256_bytes(payload)


@dataclass
class EvalBundle:
    bundle_dir: Path
    metadata: dict[str, Any]
    genes: list[str]
    conditions: pd.DataFrame
    true_treated_mean: np.ndarray
    true_ctrl_mean: np.ndarray
    prior_delta: np.ndarray
    sampled_ctrls: np.ndarray
    sampled_baselines: np.ndarray
    top20_deg_idx: np.ndarray
    top100_deg_idx: np.ndarray | None = None
    measured_gene_mask: np.ndarray | None = None

    @property
    def dataset(self) -> str:
        return str(self.metadata["dataset"])

    @property
    def split(self) -> str:
        return str(self.metadata["split"])

    @property
    def n_conditions(self) -> int:
        return len(self.conditions)

    @property
    def n_genes(self) -> int:
        return len(self.genes)

    @property
    def m_samples(self) -> int:
        return int(self.sampled_ctrls.shape[1])

    def manifest(self) -> dict[str, Any]:
        files = {}
        for name in ("metadata.json", "genes.json", "conditions.parquet", "arrays.npz"):
            p = self.bundle_dir / name
            files[name] = {
                "sha256": sha256_file(p),
                "size_bytes": p.stat().st_size,
            }
        combined = sha256_text(
            "".join(
                f"{name}:{info['sha256']}\n" for name, info in sorted(files.items())
            )
        )
        return {
            "bundle_dir": str(self.bundle_dir),
            "dataset": self.dataset,
            "split": self.split,
            "n_conditions": self.n_conditions,
            "n_genes": self.n_genes,
            "m_samples": self.m_samples,
            "files": files,
            "combined_sha256": combined,
        }


def load_bundle(bundle_dir: str | Path) -> EvalBundle:
    """Load a prepared EvalBundle directory (metadata.json/genes.json/conditions/arrays)."""
    d = Path(bundle_dir)
    metadata = json.loads((d / "metadata.json").read_text(encoding="utf-8"))
    genes = [str(g) for g in json.loads((d / "genes.json").read_text(encoding="utf-8"))]
    conditions = pd.read_parquet(d / "conditions.parquet")
    with np.load(d / "arrays.npz") as arrays:
        bundle = EvalBundle(
            bundle_dir=d,
            metadata=metadata,
            genes=genes,
            conditions=conditions,
            true_treated_mean=arrays["true_treated_mean"].astype(np.float32),
            true_ctrl_mean=arrays["true_ctrl_mean"].astype(np.float32),
            prior_delta=arrays["prior_delta"].astype(np.float32),
            sampled_ctrls=arrays["sampled_ctrls"].astype(np.float32),
            sampled_baselines=arrays["sampled_baselines"].astype(np.float32),
            top20_deg_idx=arrays["top20_deg_idx"].astype(np.int32),
            top100_deg_idx=(
                arrays["top100_deg_idx"].astype(np.int32)
                if "top100_deg_idx" in arrays
                else None
            ),
            measured_gene_mask=(
                arrays["measured_gene_mask"].astype(bool)
                if "measured_gene_mask" in arrays
                else None
            ),
        )
    _validate_bundle(bundle)
    return bundle


def _validate_bundle(bundle: EvalBundle) -> None:
    n, m, g = bundle.n_conditions, bundle.m_samples, bundle.n_genes
    if bundle.true_treated_mean.shape != (n, g):
        raise ValueError(
            f"true_treated_mean shape {bundle.true_treated_mean.shape} != {(n, g)}"
        )
    if bundle.true_ctrl_mean.shape != (n, g):
        raise ValueError(
            f"true_ctrl_mean shape {bundle.true_ctrl_mean.shape} != {(n, g)}"
        )
    if bundle.prior_delta.shape != (n, g):
        raise ValueError(f"prior_delta shape {bundle.prior_delta.shape} != {(n, g)}")
    if bundle.sampled_ctrls.shape != (n, m, g):
        raise ValueError(
            f"sampled_ctrls shape {bundle.sampled_ctrls.shape} != {(n, m, g)}"
        )
    if bundle.sampled_baselines.shape != (n, m, g):
        raise ValueError(
            f"sampled_baselines shape {bundle.sampled_baselines.shape} != {(n, m, g)}"
        )
    if "condition_id" not in bundle.conditions.columns:
        raise ValueError("conditions.parquet missing condition_id column")
    if bundle.conditions["condition_id"].nunique() != n:
        raise ValueError("condition_id values are not unique")


def resolve_condition_prior(
    bundle: EvalBundle,
    cond_idx: int,
    m_use: int,
    *,
    prior_mode_override: str | None = None,
    use_hf_global_prior: bool = False,
    hf_mean_delta_global: np.ndarray | None = None,
) -> tuple[str, np.ndarray, np.ndarray]:
    """Bind prior mode to its matching baseline arrays, matching reproduction semantics.

    Returns ``(effective_prior_mode, baselines (m_use, G), prior_delta (G,))``.
    For prepared bundle ``cell``/``pert``/``additive`` conditions, baselines are the
    precomputed ``max(0, sampled_ctrl + prior_delta)`` draws.
    """
    row = bundle.conditions.iloc[cond_idx]
    stored_mode = str(row.get("prior_mode") or bundle.metadata["prior_mode"])
    ctrls = bundle.sampled_ctrls[cond_idx, :m_use]
    zero = np.zeros_like(bundle.prior_delta[cond_idx])

    if prior_mode_override is None:
        if (
            stored_mode == "global"
            and use_hf_global_prior
            and hf_mean_delta_global is not None
        ):
            bases = np.maximum(0.0, ctrls + hf_mean_delta_global[None, :]).astype(
                np.float32
            )
            return "global", bases, hf_mean_delta_global.astype(np.float32)
        if stored_mode == "zero":
            return "zero", ctrls.copy(), zero
        return (
            stored_mode,
            bundle.sampled_baselines[cond_idx, :m_use].copy(),
            bundle.prior_delta[cond_idx].copy(),
        )

    if prior_mode_override == "zero":
        return "zero", ctrls.copy(), zero
    if prior_mode_override == "global":
        if hf_mean_delta_global is None:
            raise ValueError("global override requires hf_mean_delta_global")
        bases = np.maximum(0.0, ctrls + hf_mean_delta_global[None, :]).astype(
            np.float32
        )
        return "global", bases, hf_mean_delta_global.astype(np.float32)
    if prior_mode_override == stored_mode:
        return (
            stored_mode,
            bundle.sampled_baselines[cond_idx, :m_use].copy(),
            bundle.prior_delta[cond_idx].copy(),
        )
    raise ValueError(
        f"Cannot override prior_mode from {stored_mode!r} to {prior_mode_override!r} "
        "without matching baseline vectors"
    )


@dataclass(frozen=True)
class PromptItem:
    condition_id: str
    condition_index: int
    pert_id: str
    prior_mode: str
    task_slot: int
    draw_index: int
    seed: int
    raw_prompt: str
    llama_prompt: str
    hf_prompt: str
    raw_prompt_sha256: str
    llama_prompt_sha256: str
    hf_prompt_sha256: str
    hf_token_count: int
    hf_token_ids_sha256: str
    hf_token_ids: tuple[int, ...]


def load_hf_tokenizer(model_dir: str | Path) -> Any:
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(model_dir))
    return tok


def tokenize_hf(tokenizer: Any, text: str) -> list[int]:
    ids = tokenizer.encode(text, add_special_tokens=False)
    return [int(x) for x in ids]


def build_prompt_items(
    bundle: EvalBundle,
    tokenizer: Any,
    *,
    m_use: int | None = None,
    base_seed: int = 1000,
    condition_indices: Sequence[int] | None = None,
    draw_indices: Sequence[int] | None = None,
    prior_mode_override: str | None = None,
    use_hf_global_prior: bool = False,
    hf_mean_delta_global: np.ndarray | None = None,
    verify_hf_bos: bool = True,
) -> list[PromptItem]:
    """Construct exact prompts and token ids for selected conditions/draws."""
    n_cond = bundle.n_conditions
    m_full = bundle.m_samples
    m_req = m_full if m_use is None else min(int(m_use), m_full)
    cond_list = (
        list(range(n_cond))
        if condition_indices is None
        else [int(i) for i in condition_indices]
    )
    draw_list = (
        list(range(m_req)) if draw_indices is None else [int(m) for m in draw_indices]
    )
    for i in cond_list:
        if not (0 <= i < n_cond):
            raise IndexError(f"condition index {i} out of range 0..{n_cond - 1}")
    for m in draw_list:
        if not (0 <= m < m_req):
            raise IndexError(f"draw index {m} out of range 0..{m_req - 1}")
    schedule = SeedSchedule(base_seed=base_seed, m_samples=m_req)
    items: list[PromptItem] = []
    for i in cond_list:
        row = bundle.conditions.iloc[i]
        mode, bases, _ = resolve_condition_prior(
            bundle,
            i,
            m_req,
            prior_mode_override=prior_mode_override,
            use_hf_global_prior=use_hf_global_prior,
            hf_mean_delta_global=hf_mean_delta_global,
        )
        slot = PRIOR_SPECS[mode].task_slot
        pert_text = str(row["pert_text"])
        pert_id = str(row.get("pert_id", row["condition_id"]))
        for m in draw_list:
            ctrl = bundle.sampled_ctrls[i, m]
            base = None if mode == "zero" else bases[m]
            raw = build_prompt(pert_text, bundle.genes, ctrl, base, mode)
            llama_prompt = wrap_llama_prompt(raw)
            hf_prompt = wrap_gemma4_user_turn(raw)
            ids = tokenize_hf(tokenizer, hf_prompt)
            if verify_hf_bos:
                ids_no_bos = tokenize_hf(tokenizer, llama_prompt)
                if int(ids_no_bos[0] if ids_no_bos else -1) == 2:
                    raise ValueError("Unexpected BOS in llama prompt tokenization")
                if ids != [2, *ids_no_bos]:
                    raise ValueError(
                        "HF tokenization with <bos> != [2] + tokenization without <bos>"
                    )
                if sum(1 for x in ids if x == 2) != 1:
                    raise ValueError(
                        "HF prompt token ids must contain exactly one BOS (id 2)"
                    )
            items.append(
                PromptItem(
                    condition_id=str(row["condition_id"]),
                    condition_index=i,
                    pert_id=pert_id,
                    prior_mode=mode,
                    task_slot=slot,
                    draw_index=m,
                    seed=schedule.seed_for(i, m),
                    raw_prompt=raw,
                    llama_prompt=llama_prompt,
                    hf_prompt=hf_prompt,
                    raw_prompt_sha256=sha256_text(raw),
                    llama_prompt_sha256=sha256_text(llama_prompt),
                    hf_prompt_sha256=sha256_text(hf_prompt),
                    hf_token_count=len(ids),
                    hf_token_ids_sha256=hash_token_ids(ids),
                    hf_token_ids=tuple(ids),
                )
            )
    return items


def prompt_item_manifest_row(item: PromptItem) -> dict[str, Any]:
    return {
        "condition_id": item.condition_id,
        "condition_index": item.condition_index,
        "pert_id": item.pert_id,
        "prior_mode": item.prior_mode,
        "task_slot": item.task_slot,
        "draw_index": item.draw_index,
        "seed": item.seed,
        "raw_prompt_sha256": item.raw_prompt_sha256,
        "llama_prompt_sha256": item.llama_prompt_sha256,
        "hf_prompt_sha256": item.hf_prompt_sha256,
        "hf_token_count": item.hf_token_count,
        "hf_token_ids_sha256": item.hf_token_ids_sha256,
    }


def write_prompt_manifest(
    path: Path, items: Sequence[PromptItem], metadata: dict[str, Any]
) -> str:
    """Write prompt manifest JSONL atomically and return its sha256."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        f.write(
            json.dumps({"type": "manifest_metadata", **metadata}, sort_keys=True) + "\n"
        )
        for item in items:
            f.write(
                json.dumps(
                    {"type": "prompt", **prompt_item_manifest_row(item)}, sort_keys=True
                )
                + "\n"
            )
        f.flush()
        import os

        os.fsync(f.fileno())
    tmp.replace(path)
    return sha256_file(path)
