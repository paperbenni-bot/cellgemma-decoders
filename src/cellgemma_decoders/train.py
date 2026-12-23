"""Train custom CellGemma ExpressionDecoders from extracted ground-truth slabs.

Matches the official recipe (report §M.1.3 / §M.3.2):
- Architecture: BatchNorm1d(13) -> 3 x [Linear(32)+ReLU] -> Linear(32,1),
  bounded exponential non-negativity (Eq. M.9).
- Loss: asymmetric MSE (Eq. M.10), alpha=50 (overprediction penalty) primary;
  alpha=1 symmetric ablation.
- Optimizer: Adam, lr=1e-3, 1 epoch, mini-batch 4,096 gene-level instances.
- Saves HF-compatible decoder layout (config.json, model.safetensors,
  mean_delta_global.json) plus decoder_metadata.json and loss curve CSV.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from cellgemma_decoders.protocol import (
    DEFAULT_HIDDEN_DIMS,
    ExpressionDecoder,
    asymmetric_mse_loss,
    save_decoder,
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def train_decoder(
    data_dir: Path,
    work_dir: Path,
    out_dir: Path,
    *,
    variant: str,
    seed: int,
    alpha: float = 50.0,
    dataset: str = "norman",
    epochs: int = 1,
    batch_size: int = 4096,
    lr: float = 1e-3,
    device: str | None = None,
    log_every: int = 50,
    deterministic: bool = False,
    extra_metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    t0 = time.time()
    data_dir = Path(data_dir)
    work_dir = Path(work_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.use_deterministic_algorithms(True)

    # Seeds
    np.random.seed(int(seed) % (2**32))
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))
    gen = torch.Generator(device=device)
    gen.manual_seed(int(seed))

    features_np = np.load(data_dir / "features.npy")
    xbase_np = np.load(data_dir / "x_base.npy")
    target_np = np.load(data_dir / "target.npy")
    n_rows = int(features_np.shape[0])
    if features_np.shape != (n_rows, 12) or xbase_np.shape != (n_rows,) or target_np.shape != (n_rows,):
        raise ValueError(f"Bad dataset shapes in {data_dir}")
    features_t = torch.from_numpy(features_np.astype(np.float32, copy=False)).to(device)
    xbase_t = torch.from_numpy(xbase_np.astype(np.float32, copy=False)).to(device)
    target_t = torch.from_numpy(target_np.astype(np.float32, copy=False)).to(device)

    model = ExpressionDecoder(input_dim=12, hidden_dims=DEFAULT_HIDDEN_DIMS).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=float(lr))
    model.train()

    loss_rows: list[dict[str, Any]] = []
    total_loss_sum = 0.0
    total_instances = 0
    n_batches = 0
    epoch_losses: list[float] = []
    step = 0
    t_train = time.time()
    for epoch in range(int(epochs)):
        perm = torch.randperm(n_rows, generator=gen, device=device)
        f_ep = features_t[perm]
        x_ep = xbase_t[perm]
        y_ep = target_t[perm]
        del perm
        for start in range(0, n_rows, int(batch_size)):
            end = min(start + int(batch_size), n_rows)
            cur = end - start
            if cur < 2:
                continue  # BatchNorm1d cannot train on a singleton batch
            fb = f_ep[start:end]
            xb = x_ep[start:end]
            yb = y_ep[start:end]
            optimizer.zero_grad(set_to_none=True)
            pred = model(fb, xb).reshape(-1)
            loss = asymmetric_mse_loss(pred, yb, alpha=float(alpha))
            loss.backward()
            optimizer.step()
            lv = float(loss.detach().cpu())
            total_loss_sum += lv * cur
            total_instances += cur
            n_batches += 1
            step += 1
            if step == 1 or step % int(log_every) == 0:
                loss_rows.append({"step": step, "epoch": epoch, "instances": cur, "loss": lv})
        epoch_losses.append(float(total_loss_sum / max(total_instances, 1)))
        del f_ep, x_ep, y_ep
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    train_wall = time.time() - t_train
    model.eval()

    genes = json.loads((work_dir / "genes.json").read_text())
    pri = np.load(work_dir / "priors.npz")
    mean_delta_global = pri["delta_global"].astype(np.float32)
    ds_meta_path = data_dir / "dataset_metadata.json"
    ds_meta = json.loads(ds_meta_path.read_text()) if ds_meta_path.exists() else {}
    data_hashes = {
        fname: _sha256_file(data_dir / fname)
        for fname in ("features.npy", "x_base.npy", "target.npy", "slot.npy")
        if (data_dir / fname).exists()
    }

    params_total = int(sum(p.numel() for p in model.parameters()))
    state_dict_numel = int(sum(v.numel() for v in model.state_dict().values()))
    metadata: dict[str, Any] = {
        "dataset": dataset,
        "variant": variant,
        "seed": int(seed),
        "architecture": {
            "input_dim": 12,
            "total_inputs_with_xbase": 13,
            "hidden_dims": list(DEFAULT_HIDDEN_DIMS),
            "activation": "ReLU",
            "bounded_exp_eps": 1e-6,
            "max_exp_arg": 88.0,
        },
        "hyperparameters": {
            "loss": "asymmetric_mse",
            "alpha": float(alpha),
            "optimizer": "Adam",
            "lr": float(lr),
            "epochs": int(epochs),
            "batch_size": int(batch_size),
            "gene_level_instances": int(n_rows),
            "steps": int(n_batches),
            "instances_processed": int(total_instances),
        },
        "loss_final_epoch": float(epoch_losses[-1]) if epoch_losses else None,
        "loss_epochs": epoch_losses,
        "loss_curve_file": "loss_curve.csv",
        "params_trainable": params_total,
        "state_dict_numel": state_dict_numel,
        "data_dir": str(data_dir),
        "data_metadata": {
            k: ds_meta.get(k)
            for k in (
                "mode",
                "sample_cap",
                "pairing_method",
                "zero_policy",
                "include_slot6",
                "active_slots",
                "n_rows",
                "slot_row_fractions",
                "slot_sequences",
                "x_base_mean",
                "x_base_var",
            )
        },
        "data_file_sha256": data_hashes,
        "device": str(device),
        "torch_version": torch.__version__,
        "deterministic": bool(deterministic),
        "wall_seconds_total": None,
    }
    if extra_metadata:
        metadata.update(extra_metadata)
    save_decoder(
        model,
        out_dir,
        genes=genes,
        mean_delta_global=mean_delta_global,
        metadata=metadata,
    )
    import pandas as pd

    pd.DataFrame(loss_rows).to_csv(out_dir / "loss_curve.csv", index=False)
    metadata["wall_seconds_total"] = time.time() - t0
    metadata["wall_seconds_train"] = train_wall
    # Re-write metadata with final wall times included
    (out_dir / "decoder_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    (out_dir / "run_summary.json").write_text(
        json.dumps(
            {
                "variant": variant,
                "seed": int(seed),
                "alpha": float(alpha),
                "n_rows": n_rows,
                "steps": n_batches,
                "instances_processed": total_instances,
                "final_loss": metadata["loss_final_epoch"],
                "wall_seconds_total": metadata["wall_seconds_total"],
                "wall_seconds_train": train_wall,
                "params_trainable": params_total,
                "state_dict_numel": state_dict_numel,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return metadata


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--variant", type=str, required=True)
    parser.add_argument("--dataset", type=str, default="norman")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--alpha", type=float, default=50.0)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=4096)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--deterministic", action="store_true")
    args = parser.parse_args(argv)
    meta = train_decoder(
        args.data_dir,
        args.work_dir,
        args.out_dir,
        variant=args.variant,
        seed=args.seed,
        alpha=args.alpha,
        dataset=args.dataset,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        device=args.device,
        log_every=args.log_every,
        deterministic=args.deterministic,
    )
    print(
        json.dumps(
            {
                "variant": meta["variant"],
                "seed": meta["seed"],
                "steps": meta["hyperparameters"]["steps"],
                "final_loss": meta["loss_final_epoch"],
                "wall_seconds": meta["wall_seconds_total"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    import sys

    sys.exit(main())
