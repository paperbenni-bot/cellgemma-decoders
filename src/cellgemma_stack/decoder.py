"""CellGemma ``ExpressionDecoder`` loading and official/dedup reconstruction.

Faithful reimplementation of ``cellgemma_benchmark.decoder`` (reproduction) with
support for both the released HF decoder directory and custom HF-compatible
decoder artifacts.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import torch
from torch import nn

ReconstructMode = Literal["official", "dedup", "signclamp", "halfrank"]
ALL_MODES: tuple[ReconstructMode, ...] = ("official", "dedup", "signclamp", "halfrank")


class ExpressionDecoder(nn.Module):
    """Rank-to-expression-delta MLP compatible with released CellGemma weights."""

    def __init__(
        self, input_dim: int, hidden_dims: Sequence[int], max_exp_arg: float = 88.0
    ):
        super().__init__()
        self.input_dim = int(input_dim)
        self.max_exp_arg = float(max_exp_arg)
        self.bn0 = nn.BatchNorm1d(self.input_dim + 1)
        layers: list[nn.Module] = [self.bn0]
        d = self.input_dim + 1
        for h in hidden_dims:
            layers += [nn.Linear(d, int(h)), nn.ReLU()]
            d = int(h)
        self.mlp = nn.Sequential(*layers, nn.Linear(d, 1))

    def forward(
        self, features: torch.Tensor, control_expression: torch.Tensor
    ) -> torch.Tensor:
        eps = 1e-6
        ctrl = control_expression.view(-1, 1)
        x = self.mlp(torch.cat([features, ctrl], dim=1))
        ctrl_safe = ctrl - torch.where(x >= 0, eps, -eps)
        exp_term = (x / ctrl_safe).clamp(max=self.max_exp_arg)
        neg_delta = ctrl_safe * (torch.exp(exp_term) - 1.0)
        return torch.where(x > 0, x, neg_delta) + eps


@dataclass(frozen=True)
class DecoderBundle:
    decoder: ExpressionDecoder
    genes: list[str]
    mean_delta_global: np.ndarray | None
    decoder_dir: str
    config: dict[str, object]


@dataclass(frozen=True)
class ReconstructResult:
    pred_expr: np.ndarray
    pred_delta: np.ndarray
    n_up: int
    n_dn: int
    n_raw_up: int
    n_raw_dn: int
    duplicate_frac: float
    wrong_sign_frac: float


def _load_json(path: Path) -> object:
    return json.loads(path.read_text(encoding="utf-8"))


def load_decoder_dir(
    decoder_dir: str | Path,
    *,
    expected_genes: Sequence[str] | None = None,
    expected_n_genes: int | None = None,
) -> DecoderBundle:
    """Load an HF-compatible CellGemma decoder directory.

    Supports released layout ``config.json`` + ``model.safetensors`` +
    ``mean_delta_global.json`` and custom artifacts with ``genes.json`` and/or
    ``decoder_config.json``.
    """
    import safetensors.torch

    d = Path(decoder_dir)
    if not d.exists():
        raise FileNotFoundError(f"Decoder directory not found: {d}")
    config_path = next(
        (p for p in (d / "config.json", d / "decoder_config.json") if p.exists()), None
    )
    weights_path = next(
        (p for p in (d / "model.safetensors", d / "weights.safetensors") if p.exists()),
        None,
    )
    if config_path is None or weights_path is None:
        raise FileNotFoundError(
            f"Decoder directory {d} needs config.json (or decoder_config.json) and model.safetensors"
        )
    raw_cfg = _load_json(config_path)
    if not isinstance(raw_cfg, dict):
        raise TypeError(f"Invalid decoder config in {config_path}")
    input_dim = int(raw_cfg.get("input_dim", 12))
    hidden_dims = [int(x) for x in raw_cfg.get("hidden_dims", [32, 32, 32])]
    max_exp_arg = float(raw_cfg.get("max_exp_arg", 88.0))
    decoder = ExpressionDecoder(input_dim, hidden_dims, max_exp_arg=max_exp_arg)
    state = dict(safetensors.torch.load_file(str(weights_path)))
    # ``bn0`` and ``mlp.0`` share the same BatchNorm module; official files store
    # both aliases, while safetensors.save_model may store only one. Normalize.
    for suffix in (
        "weight",
        "bias",
        "running_mean",
        "running_var",
        "num_batches_tracked",
    ):
        a, b = f"bn0.{suffix}", f"mlp.0.{suffix}"
        in_a, in_b = a in state, b in state
        if in_a and not in_b:
            state[b] = state[a]
        elif in_b and not in_a:
            state[a] = state[b]
        elif in_a and in_b and not torch.equal(state[a], state[b]):
            raise ValueError(
                f"Inconsistent BatchNorm alias tensors {a} vs {b} in {weights_path}"
            )
    decoder.load_state_dict(state, strict=True)
    decoder.eval()

    genes: list[str] | None = None
    md_vec: np.ndarray | None = None
    md_path = d / "mean_delta_global.json"
    if md_path.exists():
        md = _load_json(md_path)
        if isinstance(md, dict):
            genes = [str(g).upper() for g in md]
            md_vec = np.asarray([float(v) for v in md.values()], dtype=np.float32)
    genes_path = next(
        (p for p in (d / "genes.json", d / "decoder_genes.json") if p.exists()), None
    )
    if genes_path is not None:
        raw_genes = _load_json(genes_path)
        if isinstance(raw_genes, dict):
            file_genes = [str(g).upper() for g in raw_genes.get("genes", [])]
        elif isinstance(raw_genes, list):
            file_genes = [str(g).upper() for g in raw_genes]
        else:
            file_genes = []
        if file_genes:
            if genes is not None and file_genes != genes:
                raise ValueError(
                    f"Gene order mismatch between mean_delta_global.json and {genes_path}"
                )
            genes = file_genes
    if genes is None:
        raise FileNotFoundError(
            f"Decoder directory {d} needs mean_delta_global.json or genes.json for gene ordering"
        )
    if expected_genes is not None:
        exp = [str(g).upper() for g in expected_genes]
        if genes != exp:
            # Allow set equality only if order differs? No: rank/ctrl index depends on order.
            raise ValueError(
                f"Decoder gene vocabulary mismatch: decoder has {len(genes)} genes, "
                f"bundle has {len(exp)} (exact order required)"
            )
    if expected_n_genes is not None and len(genes) != int(expected_n_genes):
        raise ValueError(
            f"Decoder gene count {len(genes)} != expected {expected_n_genes}"
        )
    return DecoderBundle(
        decoder=decoder,
        genes=genes,
        mean_delta_global=md_vec,
        decoder_dir=str(d),
        config={
            "input_dim": input_dim,
            "hidden_dims": hidden_dims,
            "max_exp_arg": max_exp_arg,
        },
    )


def load_official_decoder(
    model_dir: str | Path,
    decoder_name: str = "norman",
    *,
    expected_genes: Sequence[str] | None = None,
) -> DecoderBundle:
    return load_decoder_dir(
        Path(model_dir) / "decoders" / decoder_name,
        expected_genes=expected_genes,
    )


def parse_signed_genes(
    text: str,
    gene_to_idx: Mapping[str, int],
    *,
    deduplicate: bool = True,
) -> tuple[list[str], list[str], int, int]:
    """Parse ``+GENE``/``-GENE`` tokens against the decoder vocabulary."""
    tokens = text.split()
    raw_up = [
        t[1:].upper()
        for t in tokens
        if t.startswith("+") and t[1:].upper() in gene_to_idx
    ]
    raw_dn = [
        t[1:].upper()
        for t in tokens
        if t.startswith("-") and t[1:].upper() in gene_to_idx
    ]
    if not deduplicate:
        return raw_up, raw_dn, len(raw_up), len(raw_dn)
    seen: set[str] = set()
    up: list[str] = []
    dn: list[str] = []
    for tok in tokens:
        if len(tok) < 2 or tok[0] not in ("+", "-"):
            continue
        sym = tok[1:].upper()
        if sym not in gene_to_idx or sym in seen:
            continue
        seen.add(sym)
        if tok[0] == "+":
            up.append(sym)
        else:
            dn.append(sym)
    return up, dn, len(raw_up), len(raw_dn)


def reconstruct_expression(
    text: str,
    gene_to_idx: Mapping[str, int],
    ctrl_expr: np.ndarray,
    baseline_expr: np.ndarray,
    decoder: ExpressionDecoder,
    task_slot: int,
    *,
    mode: ReconstructMode = "official",
    sciplex_shift: bool = False,
) -> ReconstructResult:
    """Decode generated ``+GENE``/``-GENE`` tokens into expression predictions.

    Matches ``cellgemma_benchmark.decoder.reconstruct_expression`` exactly,
    including duplicate handling and wrong-sign diagnostics.
    """
    if mode not in ALL_MODES:
        raise ValueError(f"Unsupported reconstruct mode: {mode!r}")
    if not (0 <= task_slot < 8):
        raise ValueError(f"task_slot must be in [0, 7], got {task_slot}")
    dedup = mode != "official"
    up, dn, n_raw_up, n_raw_dn = parse_signed_genes(
        text, gene_to_idx, deduplicate=dedup
    )
    n_raw_total = n_raw_up + n_raw_dn
    n_unique_total = len(set(up) | set(dn))
    dup_frac = (n_raw_total - n_unique_total) / n_raw_total if n_raw_total > 0 else 0.0

    ctrl = np.asarray(ctrl_expr, dtype=np.float32)
    base = np.asarray(baseline_expr, dtype=np.float32)
    n_genes = len(base)
    residual_vec = np.zeros_like(base, dtype=np.float32)
    wrong_sign_frac = 0.0

    if up or dn:
        rank_scale = 0.5 if mode == "halfrank" else 1.0
        task_oh = [0.0] * 8
        task_oh[task_slot] = 1.0
        feats: list[list[float]] = []
        ctrl_vals: list[float] = []
        idxs: list[int] = []
        signs: list[float] = []
        n_up_f, n_dn_f = float(len(up)), float(len(dn))
        for is_up, g_list in ((1.0, up), (0.0, dn)):
            for rank, g in enumerate(g_list):
                idx = gene_to_idx[g]
                if sciplex_shift:
                    idx += 1
                    if idx >= n_genes:
                        continue
                feats.append(
                    [is_up, float(rank) * rank_scale, n_up_f, n_dn_f, *task_oh]
                )
                ctrl_vals.append(float(base[idx]))
                idxs.append(idx)
                signs.append(1.0 if is_up > 0.5 else -1.0)

        if feats:
            with torch.no_grad():
                deltas = (
                    decoder(
                        torch.tensor(feats, dtype=torch.float32),
                        torch.tensor(ctrl_vals, dtype=torch.float32),
                    )
                    .cpu()
                    .numpy()
                    .ravel()
                )
            signs_arr = np.asarray(signs, dtype=np.float32)
            wrong_sign_frac = float(np.mean(deltas * signs_arr < 0.0))
            if mode == "signclamp":
                deltas = np.where(
                    signs_arr > 0.0, np.maximum(0.0, deltas), np.minimum(0.0, deltas)
                )
            residual_vec[idxs] = deltas

    pred_expr = base + residual_vec
    pred_delta = pred_expr - ctrl
    return ReconstructResult(
        pred_expr=pred_expr,
        pred_delta=pred_delta,
        n_up=len(up),
        n_dn=len(dn),
        n_raw_up=n_raw_up,
        n_raw_dn=n_raw_dn,
        duplicate_frac=float(dup_frac),
        wrong_sign_frac=float(wrong_sign_frac),
    )
