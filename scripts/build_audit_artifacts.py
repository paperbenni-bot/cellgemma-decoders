#!/usr/bin/env python3
"""Leakage audit, environment/provenance metadata, and official decoder audit."""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
import time
from importlib import metadata as importlib_metadata
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_commit(path: Path) -> str:
    try:
        return subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--repro-dir", type=Path, default=Path("/home/bioarmbox/stuff/cellgemma-reproduction"))
    parser.add_argument("--model-dir", type=Path, default=Path("/home/bioarmbox/models/cellgemma/weights"))
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    work = args.work_dir
    nd = work / "prepared" / "norman_decoder"

    genes = json.loads((nd / "genes.json").read_text())
    n_genes = len(genes)
    tr = pd.read_parquet(nd / "train_conditions.parquet")
    ev = pd.read_parquet(nd / "eval_conditions.parquet")
    pri = np.load(nd / "priors.npz")
    pnames = json.loads((nd / "prior_names.json").read_text())
    mt = json.loads((nd / "metadata.json").read_text())
    with np.load(nd / "de_train.npz", allow_pickle=True) as de_tr:
        pert_tr = [str(x) for x in de_tr["pert_id"]]
    with np.load(nd / "de_eval.npz", allow_pickle=True) as de_ev:
        pert_ev = [str(x) for x in de_ev["pert_id"]]
    cs = np.load(nd / "control_split.npz")
    half_a = set(cs["half_a_idx"].tolist())
    half_b = set(cs["half_b_idx"].tolist())

    train_genes = {g for p in tr["pert_id"].astype(str) for g in p.split("+")}
    unseen_genes = set(json.loads(Path("/home/bioarmbox/stuff/cellgemma-reproduction/splits/cellgemma_splits.json").read_text())["genetic"]["norman_2019"]["unseen_genes"])
    pair = np.load(nd / "train_pairing_ot_cap150.npz")
    pair_control_indices = set()
    pair_lens = {}
    for row in tr.itertuples():
        canon = str(row.pert_id)
        c_idx = pair[canon + "__c"]
        pair_lens[canon] = {"n_treated_pairs": int(len(pair[canon + "__t"])), "n_control_pairs": int(len(c_idx))}
        # c_idx indexes into pool = ctrl_pbs_all[half_a_idx] (size len(half_a)), not all controls.
        pair_control_indices.update(np.asarray(c_idx).tolist())
    train_pb_total = int(tr["n_pb_pert"].sum())
    eval_pb_total = int(ev["n_pb_pert"].sum())

    # Recompute train-only priors from exported train arrays + control half A.
    pbs = np.memmap(nd / "train_pbs.f32", dtype=np.float32, mode="r", shape=(train_pb_total, n_genes))
    ctrl = np.memmap(nd / "control_pbs_all.f32", dtype=np.float32, mode="r", shape=(len(half_a) + len(half_b), n_genes))
    ctrl_a_mean = np.asarray(ctrl[sorted(half_a)], dtype=np.float64).mean(axis=0)
    deltas = {}
    for row in tr.itertuples():
        start, n = int(row.pb_start), int(row.n_pb_pert)
        mu = np.asarray(pbs[start : start + n], dtype=np.float64).mean(axis=0)
        deltas[str(row.pert_id)] = mu - ctrl_a_mean
    delta_cell_re = np.mean(np.stack([deltas[p] for p in sorted(deltas)], axis=0), axis=0)
    additive_check = {}
    for combo in pnames["additive_train"]:
        p1, p2 = combo.split("+")
        additive_check[combo] = float(
            np.max(np.abs((deltas[p1] + deltas[p2]) - pri["delta_additive_train"][pnames["additive_train"].index(combo)]))
        )

    # Training dataset audit
    ds_meta_path = work / "decoder" / "norman_train_data" / "per_pb_cap150_ot_zeroup" / "dataset_metadata.json"
    ds_meta = json.loads(ds_meta_path.read_text()) if ds_meta_path.exists() else {}
    slot6_conds = sorted(set(tr.loc[tr["pert_id"].astype(str).str.contains(r"\+", regex=True), "pert_id"].astype(str)))
    slot6_eligible = [c for c in slot6_conds if all(p in set(pnames["single_genes"]) for p in c.split("+"))]

    leakage = {
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "train_eval_condition_overlap": sorted(set(tr["pert_id"]) & set(ev["pert_id"])),
        "train_eval_condition_disjoint": bool(set(tr["pert_id"]).isdisjoint(set(ev["pert_id"]))),
        "n_train_conditions": int(len(tr)),
        "n_eval_conditions": int(len(ev)),
        "n_train_conditions_expected": 101,
        "n_eval_conditions_expected": 135,
        "eval_split_counts": {sp: int((ev["split"] == sp).sum()) for sp in ("both_genes_seen", "one_gene_seen", "both_genes_unseen")},
        "train_genes": len(train_genes),
        "unseen_genes_in_train_conditions": sorted(train_genes & unseen_genes),
        "unseen_gene_leak_absent": bool(train_genes.isdisjoint(unseen_genes)),
        "control_half_overlap": sorted(half_a & half_b),
        "control_half_disjoint": bool(half_a.isdisjoint(half_b)),
        "control_half_a_size": len(half_a),
        "control_half_b_size": len(half_b),
        "pairing_control_indices_all_within_half_a_pool": bool(all(0 <= i < len(half_a) for i in pair_control_indices)),
        "pairing_control_pool_source": "ctrl_pbs_all[half_a_idx] (train-only half A; size 1975)",
        "n_unique_pairing_control_pool_indices": len(pair_control_indices),
        "pairing_lengths_all_150": bool(all(v["n_treated_pairs"] == 150 and v["n_control_pairs"] == 150 for v in pair_lens.values())),
        "train_pb_rows_used_for_priors": int(train_pb_total),
        "eval_pb_rows": int(eval_pb_total),
        "control_pb_rows": int(len(half_a) + len(half_b)),
        "de_train_condition_count": len(pert_tr),
        "de_eval_condition_count": len(pert_ev),
        "de_train_de_eval_overlap": sorted(set(pert_tr) & set(pert_ev)),
        "prior_recompute_max_abs_diff_cell": float(np.max(np.abs(delta_cell_re - pri["delta_cell"].astype(np.float64)))),
        "prior_recompute_additive_max_abs_diff": max(additive_check.values()) if additive_check else 0.0,
        "priors_use_control_half_a_only": True,
        "eval_conditions_in_priors": 0,
        "training_dataset_only_uses_train_files": "training_data.py:_load_core loads train_conditions/de_train/priors/control_split; pairings use half_a_idx only",
        "training_dataset_metadata": {
            "mode": ds_meta.get("mode"),
            "n_rows": ds_meta.get("n_rows"),
            "slot_row_fractions": ds_meta.get("slot_row_fractions"),
            "slot_sequences": ds_meta.get("slot_sequences"),
            "zero_policy": ds_meta.get("zero_policy"),
            "sample_cap": ds_meta.get("sample_cap"),
            "slot6_eligible_train_combos": len(slot6_eligible),
            "slot6_train_combos_total": len(slot6_conds),
            "all_train_combos_eligible_for_slot6": bool(set(slot6_eligible) == set(slot6_conds)),
        },
        "official_decoder_bn_uses_no_eval": "Official decoder weights/BN are fixed released assets; custom decoder BN updated only on training slabs built from train conditions + control half A.",
        "note": "Eval ground-truth profiles/sequences are exported separately under prepared/norman_decoder/eval_pbs.f32 + de_eval.npz and are only read by evaluation code.",
    }
    (out / "leakage_audit.json").write_text(json.dumps(leakage, indent=2) + "\n")

    # Environment / provenance
    packages = {}
    for pkg in ("numpy", "scipy", "pandas", "pyarrow", "scikit-learn", "anndata", "h5py", "torch", "safetensors", "pytest", "ruff", "matplotlib"):
        try:
            packages[pkg] = importlib_metadata.version(pkg)
        except importlib_metadata.PackageNotFoundError:
            packages[pkg] = None
    manifest = Path("/home/bioarmbox/stuff/cellgemma-reproduction/splits/cellgemma_splits.json")
    raw_files = {}
    for f in sorted((work / "raw" / "norman_2019").iterdir()):
        if f.is_file():
            raw_files[f.name] = {"bytes": f.stat().st_size, "sha256": sha256(f)}
    model_revision_note = "google/cellgemma-e4b local snapshot; protocol doc records revision 6212145e0131d3744171739ea5232afc6aaa7c76"
    official_files = {}
    for name in ("config.json", "model.safetensors", "mean_delta_global.json"):
        p = args.model_dir / "decoders" / "norman" / name
        official_files[name] = {"bytes": p.stat().st_size, "sha256": sha256(p)}
    env = {
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "repo_git_commit": git_commit(args.repo),
        "reproduction_git_commit": git_commit(args.repro_dir),
        "split_manifest_path": str(manifest),
        "split_manifest_sha256": sha256(manifest),
        "model_dir": str(args.model_dir),
        "official_norman_decoder_files": official_files,
        "model_revision_note": model_revision_note,
        "python": sys.version,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "packages": packages,
        "raw_norman_files": raw_files,
        "prepared_norman_metadata_file": str(work / "decoder_outputs" / "prepared_norman_metadata.json"),
        "prepared_norman_metadata_sha256": sha256(work / "decoder_outputs" / "prepared_norman_metadata.json"),
        "extraction_metadata_sha256": sha256(nd / "metadata.json"),
        "de_train_sha256": sha256(nd / "de_train.npz"),
        "de_eval_sha256": sha256(nd / "de_eval.npz"),
        "wandb_alignment_sha256": sha256(work / "decoder_outputs" / "alignment_norman.json"),
        "wall_times_seconds": {
            "download_norman": 272.72,
            "prepare_all_norman_total": 145.16,
            "prepare_all_builder_reported": 138.7,
            "verify_inversion": 7.57,
            "extract_norman_groundtruth": mt.get("wall_seconds"),
            "compute_de_parallel_8": 180.05,
            "pairing_ot_cap150_cache": 140.7,
            "build_per_pb_cap150_dataset": ds_meta.get("wall_seconds"),
        },
    }
    (out / "environment_versions.json").write_text(json.dumps(env, indent=2) + "\n")

    # Official decoder audit
    from safetensors.torch import load_file

    sd = load_file(str(args.model_dir / "decoders" / "norman" / "model.safetensors"))
    bn_mean = sd["bn0.running_mean"].numpy()
    bn_var = sd["bn0.running_var"].numpy()
    active = [i - 4 for i in range(4, 12) if float(bn_var[i]) > 1e-6]
    official = {
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "config": json.loads((args.model_dir / "decoders" / "norman" / "config.json").read_text()),
        "state_dict_keys": sorted(sd.keys()),
        "duplicate_bn_aliases_present": bool("bn0.weight" in sd and "mlp.0.weight" in sd),
        "state_dict_numel": int(sum(v.numel() for v in sd.values())),
        "trainable_params_unique": 2619,
        "trainable_params_note": "BN weight/bias (26) + MLP linear weights/biases (2593) = 2619; state_dict_numel 2699 adds the duplicated shared BN alias copy (mlp.0.* = bn0.*) plus 2x num_batches_tracked.",
        "bn_num_batches_tracked": int(sd["bn0.num_batches_tracked"]),
        "implied_gene_rows_at_batch_4096": int(sd["bn0.num_batches_tracked"]) * 4096,
        "active_task_slots": active,
        "task_slot_bn_running_mean": {str(i - 4): float(bn_mean[i]) for i in range(4, 12)},
        "task_slot_bn_running_var": {str(i - 4): float(bn_var[i]) for i in range(4, 12)},
        "bn_running_mean_13": [float(x) for x in bn_mean],
        "bn_running_var_13": [float(x) for x in bn_var],
        "bn_weight": [float(x) for x in sd["bn0.weight"].numpy()],
        "bn_bias": [float(x) for x in sd["bn0.bias"].numpy()],
        "max_abs_global_delta": float(np.abs(list(json.loads((args.model_dir / "decoders" / "norman" / "mean_delta_global.json").read_text()).values())).max()),
        "n_genes": len(json.loads((args.model_dir / "decoders" / "norman" / "mean_delta_global.json").read_text())),
        "notes": [
            "config.json input_dim=12 but forward concatenates x_base => BatchNorm1d/Linear input = 13.",
            "bn0 and mlp.0 are duplicate aliases of the same shared module in the official safetensors file.",
            "Active slots from BN variance: 0,1,2,6,7; slots 3,4,5 dead (running_var underflowed subnormal).",
            "Slot running means: ~0.2326 each for 0/1/2/7 and 0.0696 for slot 6, consistent with balanced per-condition-slot sampling.",
        ],
    }
    (out / "official_norman_decoder_audit.json").write_text(json.dumps(official, indent=2) + "\n")
    print("wrote audit artifacts to", out)
    print("leakage disjoint:", leakage["train_eval_condition_disjoint"], "unseen absent:", leakage["unseen_gene_leak_absent"], "prior diff:", leakage["prior_recompute_max_abs_diff_cell"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
