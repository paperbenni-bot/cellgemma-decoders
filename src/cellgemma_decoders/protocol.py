"""Official CellGemma ExpressionDecoder protocol primitives.

Implements:
- Exact released ``ExpressionDecoder`` architecture / forward pass (Eq. M.9)
  matching ``google/cellgemma-e4b/decoders/<name>/model.safetensors``
  (``input_dim=12`` + 1 baseline scalar = 13 BatchNorm1d inputs; 3x32 ReLU MLP).
- Bounded exponential non-negativity activation (Eq. M.9, eps=1e-6).
- Asymmetric MSE loss (Eq. M.10, alpha=50 overprediction penalty).
- Signed residual response sequence construction (Eq. M.8) and 12-dim
  sequence/task feature rows (plus scalar ``x_base``).
- HF-compatible decoder save/load layout (config.json, model.safetensors,
  mean_delta_global.json).
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

TASK_SLOTS = (0, 1, 2, 6, 7)
INPUT_FEATURES = 12
TOTAL_DECODER_INPUT = 13
DEFAULT_EPS = 1e-6
DEFAULT_MAX_EXP_ARG = 88.0
DEFAULT_ALPHA = 50.0
DEFAULT_BATCH_SIZE = 4096
DEFAULT_LR = 1e-3
DEFAULT_EPOCHS = 1
DEFAULT_HIDDEN_DIMS = (32, 32, 32)


class ExpressionDecoder(nn.Module):
    """Rank-to-expression-delta MLP decoder compatible with ``google/cellgemma-e4b``."""

    def __init__(
        self,
        input_dim: int = 12,
        hidden_dims: Sequence[int] = DEFAULT_HIDDEN_DIMS,
        max_exp_arg: float = DEFAULT_MAX_EXP_ARG,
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

    def forward(self, features: torch.Tensor, control_expression: torch.Tensor) -> torch.Tensor:
        eps = 1e-6
        ctrl = control_expression.view(-1, 1)
        x = self.mlp(torch.cat([features, ctrl], dim=1))
        ctrl_safe = ctrl - torch.where(x >= 0, eps, -eps)
        exp_term = (x / ctrl_safe).clamp(max=self.max_exp_arg)
        neg_delta = ctrl_safe * (torch.exp(exp_term) - 1.0)
        return torch.where(x > 0, x, neg_delta) + eps


def bounded_exp_delta(
    raw: torch.Tensor,
    x_base: torch.Tensor,
    *,
    eps: float = DEFAULT_EPS,
    max_exp_arg: float = DEFAULT_MAX_EXP_ARG,
) -> torch.Tensor:
    """Reference Eq. M.9 function matching ``ExpressionDecoder.forward``."""
    ctrl = x_base.view(-1, 1)
    x = raw
    ctrl_safe = ctrl - torch.where(x >= 0, eps, -eps)
    exp_term = (x / ctrl_safe).clamp(max=max_exp_arg)
    neg_delta = ctrl_safe * (torch.exp(exp_term) - 1.0)
    return torch.where(x > 0, x, neg_delta) + eps


def asymmetric_mse_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    *,
    alpha: float = DEFAULT_ALPHA,
) -> torch.Tensor:
    """Eq. M.10 asymmetric per-gene MSE: weight alpha if |pred| > |target| else 1."""
    pred = pred.reshape(-1)
    target = target.reshape(-1)
    w = torch.where(pred.abs() > target.abs(), torch.full_like(pred, float(alpha)), torch.ones_like(pred))
    return torch.mean(w * (pred - target) ** 2)


def load_decoder(
    decoder_dir: Path,
) -> tuple[ExpressionDecoder, list[str], np.ndarray]:
    """Load an HF-layout decoder directory (official or custom)."""
    from safetensors.torch import load_file

    d = Path(decoder_dir)
    cfg = json.loads((d / "config.json").read_text(encoding="utf-8"))
    decoder = ExpressionDecoder(cfg["input_dim"], cfg["hidden_dims"])
    state = load_file(str(d / "model.safetensors"))
    decoder.load_state_dict(state)
    decoder.eval()
    md = json.loads((d / "mean_delta_global.json").read_text(encoding="utf-8"))
    genes = [str(g).upper() for g in md.keys()]
    md_vec = np.array([float(v) for v in md.values()], dtype=np.float32)
    return decoder, genes, md_vec


def load_official_decoder(
    model_dir: str | Path,
    decoder_name: str = "norman",
) -> tuple[ExpressionDecoder, list[str], np.ndarray]:
    return load_decoder(Path(model_dir) / "decoders" / decoder_name)


def save_decoder(
    decoder: ExpressionDecoder,
    out_dir: Path,
    *,
    genes: Sequence[str],
    mean_delta_global: np.ndarray,
    metadata: Mapping[str, Any] | None = None,
    extra_config: Mapping[str, Any] | None = None,
) -> Path:
    """Save decoder in exact HF-compatible layout (config.json, model.safetensors, mean_delta_global.json)."""
    from safetensors.torch import save_file

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    config = {
        "input_dim": int(decoder.input_dim),
        "hidden_dims": [32, 32, 32],
    }
    if extra_config:
        config.update(dict(extra_config))
    (out / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    # Clone tensors so safetensors sees no shared-storage aliases (official checkpoints
    # physically store both bn0.* and mlp.0.* copies of the shared BatchNorm module).
    state = {k: v.detach().cpu().clone().contiguous() for k, v in decoder.state_dict().items()}
    save_file(state, str(out / "model.safetensors"))
    md = {
        str(g).upper(): float(v)
        for g, v in zip(genes, np.asarray(mean_delta_global, dtype=np.float32), strict=True)
    }
    (out / "mean_delta_global.json").write_text(json.dumps(md) + "\n", encoding="utf-8")
    if metadata is not None:
        (out / "decoder_metadata.json").write_text(json.dumps(dict(metadata), indent=2) + "\n", encoding="utf-8")
    return out


@dataclass(frozen=True)
class SequenceFeatures:
    """Gene-level feature rows for a signed residual sequence."""

    genes: list[str]
    gene_indices: np.ndarray  # (K,) decoder vocab indices in interleaved token order
    is_up: np.ndarray  # (K,) 1.0 for +GENE, 0.0 for -GENE
    rank: np.ndarray  # (K,) 0-based rank within sign list
    n_up: int
    n_down: int
    tokens: list[str]  # interleaved "+GENE"/"-GENE"
    feature_matrix: np.ndarray  # (K, 12) float32: [is_up, rank, N_up, N_down, one_hot(8)]
    delta_target: np.ndarray  # (K,) float32 residual target δ_g in token order
    x_base: np.ndarray  # (K,) float32 baseline values in token order


def ranked_sign_lists(
    delta: np.ndarray,
    gene_indices: np.ndarray | Sequence[int] | None = None,
    *,
    responsive_mask: np.ndarray | None = None,
    zero_policy: str = "drop",
) -> tuple[list[int], list[int]]:
    """Rank responsive genes by |delta| descending within positive and negative signs.

    ``zero_policy`` controls exact zero residuals (frequent for sparse paired
    micro-pseudobulks after baseline clamping):
      - ``"drop"`` (Eq. M.8 literal: δ>0 up, δ<0 down; zeros omitted)
      - ``"up"``   (δ>=0 up, δ<0 down)
      - ``"down"`` (δ>0 up, δ<=0 down)
    """
    d = np.asarray(delta, dtype=np.float64)
    if responsive_mask is not None:
        mask = np.asarray(responsive_mask, dtype=bool)
    else:
        mask = np.ones(d.shape[0], dtype=bool)
    if zero_policy == "drop":
        pos_mask = mask & (d > 0.0)
        neg_mask = mask & (d < 0.0)
    elif zero_policy == "up":
        pos_mask = mask & (d >= 0.0)
        neg_mask = mask & (d < 0.0)
    elif zero_policy == "down":
        pos_mask = mask & (d > 0.0)
        neg_mask = mask & (d <= 0.0)
    else:
        raise ValueError(f"Unknown zero_policy: {zero_policy!r}")
    pos = np.flatnonzero(pos_mask)
    neg = np.flatnonzero(neg_mask)
    # Deterministic tie-break by gene index ascending.
    pos = pos[np.lexsort((pos, -np.abs(d[pos])))]
    neg = neg[np.lexsort((neg, -np.abs(d[neg])))]
    return pos.tolist(), neg.tolist()


def interleave_signed_genes(up_idx: Sequence[int], down_idx: Sequence[int]) -> list[tuple[int, bool]]:
    """Interleave + and - genes alternately with unipolar tail (Eq. M.8).

    Returns list of (gene_index, is_up) in token order.
    """
    out: list[tuple[int, bool]] = []
    n = max(len(up_idx), len(down_idx))
    for i in range(n):
        if i < len(up_idx):
            out.append((int(up_idx[i]), True))
        if i < len(down_idx):
            out.append((int(down_idx[i]), False))
    return out


def build_sequence_features(
    delta: np.ndarray,
    x_base: np.ndarray,
    genes: Sequence[str],
    *,
    task_slot: int,
    responsive_mask: np.ndarray | None = None,
    gene_limit: int | None = None,
    zero_policy: str = "drop",
) -> SequenceFeatures:
    """Construct Eq. M.8 sequence and 12-dim input feature rows for one residual vector.

    Args:
        delta: (G,) residual vector δ_res = y_pert - x_base in decoder vocab order.
        x_base: (G,) reference baseline expression vector.
        genes: decoder vocab gene symbols (length G, uppercase).
        task_slot: conditioning task one-hot slot in {0,1,2,3,6,7}.
        responsive_mask: optional (G,) bool mask of DE-selected genes (Table M.4).
        gene_limit: optional cap on number of selected genes (applied after ranking by |δ|).
        zero_policy: treatment of exact-zero residuals ("drop", "up", "down").
    """
    if not (0 <= task_slot < 8):
        raise ValueError(f"task_slot must be in [0,7], got {task_slot}")
    d = np.asarray(delta, dtype=np.float64).ravel()
    xb = np.asarray(x_base, dtype=np.float32).ravel()
    if d.shape != xb.shape or d.shape[0] != len(genes):
        raise ValueError(f"Shape mismatch: delta {d.shape}, x_base {xb.shape}, genes {len(genes)}")
    if responsive_mask is not None:
        mask = np.asarray(responsive_mask, dtype=bool).ravel()
        if mask.shape != d.shape:
            raise ValueError(f"responsive_mask shape {mask.shape} != {d.shape}")
    else:
        mask = np.ones(d.shape[0], dtype=bool)

    if gene_limit is not None:
        # Rank all responsive genes by |delta| and retain top gene_limit before sign split.
        idx = np.flatnonzero(mask & (d != 0.0))
        idx = idx[np.lexsort((idx, -np.abs(d[idx])))]
        keep = idx[: int(gene_limit)]
        mask = np.zeros_like(mask)
        mask[keep] = True

    up_idx, down_idx = ranked_sign_lists(d, responsive_mask=mask, zero_policy=zero_policy)
    n_up, n_down = len(up_idx), len(down_idx)
    ordered = interleave_signed_genes(up_idx, down_idx)

    # Ranks are positions in the sign-specific |δ|-sorted lists.
    rank_of: dict[int, int] = {}
    for r, gi in enumerate(up_idx):
        rank_of[gi] = r
    for r, gi in enumerate(down_idx):
        rank_of[gi] = r

    task_oh = np.zeros(8, dtype=np.float32)
    task_oh[int(task_slot)] = 1.0
    k = len(ordered)
    feats = np.zeros((k, INPUT_FEATURES), dtype=np.float32)
    idx_arr = np.zeros(k, dtype=np.int64)
    is_up_arr = np.zeros(k, dtype=np.float32)
    rank_arr = np.zeros(k, dtype=np.float32)
    target_arr = np.zeros(k, dtype=np.float32)
    xb_arr = np.zeros(k, dtype=np.float32)
    tokens: list[str] = []
    seq_genes: list[str] = []
    for row_i, (gi, is_up) in enumerate(ordered):
        idx_arr[row_i] = gi
        is_up_arr[row_i] = 1.0 if is_up else 0.0
        rank_arr[row_i] = float(rank_of[gi])
        feats[row_i, 0] = 1.0 if is_up else 0.0
        feats[row_i, 1] = float(rank_of[gi])
        feats[row_i, 2] = float(n_up)
        feats[row_i, 3] = float(n_down)
        feats[row_i, 4:12] = task_oh
        target_arr[row_i] = float(d[gi])
        xb_arr[row_i] = float(xb[gi])
        sym = str(genes[gi]).upper()
        seq_genes.append(sym)
        tokens.append(("+" if is_up else "-") + sym)
    return SequenceFeatures(
        genes=seq_genes,
        gene_indices=idx_arr,
        is_up=is_up_arr,
        rank=rank_arr,
        n_up=n_up,
        n_down=n_down,
        tokens=tokens,
        feature_matrix=feats,
        delta_target=target_arr,
        x_base=xb_arr,
    )


def sequence_from_arrays(
    condition_id: str,
    delta: np.ndarray,
    x_base: np.ndarray,
    genes: Sequence[str],
    *,
    task_slot: int,
    responsive_mask: np.ndarray,
) -> dict[str, Any]:
    """Convenience wrapper returning a serialisable sequence record."""
    sf = build_sequence_features(delta, x_base, genes, task_slot=task_slot, responsive_mask=responsive_mask)
    return {
        "condition_id": condition_id,
        "task_slot": int(task_slot),
        "n_up": sf.n_up,
        "n_down": sf.n_down,
        "genes": sf.genes,
        "tokens": sf.tokens,
        "feature_matrix": sf.feature_matrix,
        "x_base": sf.x_base,
        "delta_target": sf.delta_target,
    }


def predict_deltas(
    decoder: ExpressionDecoder,
    features: np.ndarray,
    x_base: np.ndarray,
    *,
    device: str | torch.device = "cpu",
    batch_size: int = 65536,
) -> np.ndarray:
    """Run decoder forward pass on feature rows with bounded-exp output."""
    decoder.eval()
    feats = np.asarray(features, dtype=np.float32)
    xb = np.asarray(x_base, dtype=np.float32)
    if feats.ndim != 2 or feats.shape[1] != INPUT_FEATURES:
        raise ValueError(f"Expected features shape (K, 12), got {feats.shape}")
    out = np.empty(len(feats), dtype=np.float32)
    with torch.no_grad():
        for start in range(0, len(feats), batch_size):
            end = min(start + batch_size, len(feats))
            f_t = torch.from_numpy(feats[start:end]).to(device)
            x_t = torch.from_numpy(xb[start:end]).to(device)
            out[start:end] = decoder(f_t, x_t).reshape(-1).cpu().numpy()
    return out


def reconstruct_profile(
    decoder: ExpressionDecoder,
    delta: np.ndarray,
    x_base: np.ndarray,
    genes: Sequence[str],
    *,
    task_slot: int,
    responsive_mask: np.ndarray,
    device: str | torch.device = "cpu",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Reconstruct predicted expression / residual delta using a decoder on an oracle sequence.

    Returns ``(pred_expr, pred_residual, sf)`` where ``pred_residual`` is δ̂ and
    genes outside the sequence remain at ``x_base`` (δ̂=0).
    """
    sf = build_sequence_features(delta, x_base, genes, task_slot=task_slot, responsive_mask=responsive_mask)
    pred_res = np.zeros_like(np.asarray(x_base, dtype=np.float32))
    if len(sf.gene_indices) > 0:
        d_hat = predict_deltas(decoder, sf.feature_matrix, sf.x_base, device=device)
        pred_res[sf.gene_indices] = d_hat
    pred_expr = np.asarray(x_base, dtype=np.float32) + pred_res
    return pred_expr, pred_res, sf
