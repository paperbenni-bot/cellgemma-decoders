#!/usr/bin/env python3
"""Lightweight, dependency-free audit of local CellGemma decoder assets & split manifest.

Reads:
  * `<model-dir>/decoders/<name>/{config.json,model.safetensors,mean_delta_global.json}`
  * `<repro-dir>/splits/cellgemma_splits.json`

Prints:
  * decoder architecture checks (12 features + baseline => BN input 13; MLP 32/32/32)
  * active task one-hot slots inferred from BatchNorm running variance of features 4..11
  * gene-vocabulary sizes in mean_delta_global.json
  * split manifest structural checks (32 settings; tier counts; headline entity counts)

No torch/safetensors/numpy needed: safetensors headers are parsed with stdlib `struct`.
No dataset download or model generation is performed.
"""
from __future__ import annotations

import argparse
import json
import struct
import sys
from pathlib import Path

EXPECTED_DECODERS = (
    "dong",
    "emeraldbay",
    "hepg2",
    "jurkat",
    "k562",
    "l1000",
    "norman",
    "parse",
    "rpe1",
    "sciplex",
    "tahoe",
    "tisch",
    "vcc",
)
EXPECTED_TIERS = {"exact": 7, "eqm6_locked": 9, "eqm6_partial": 9, "proxy": 7}


def read_safetensors_header(path: Path) -> tuple[dict, int]:
    with path.open("rb") as f:
        raw = f.read(8)
        if len(raw) != 8:
            raise ValueError(f"short safetensors file: {path}")
        (header_len,) = struct.unpack("<Q", raw)
        header = json.loads(f.read(header_len).decode("utf-8"))
    return header, 8 + header_len


def read_f32_tensor(path: Path, header: dict, data_start: int, name: str) -> list[float]:
    meta = header[name]
    if meta.get("dtype") not in ("F32", "FLOAT32"):
        raise ValueError(f"{path}: {name} dtype is {meta.get('dtype')}, expected F32")
    start, end = meta["data_offsets"]
    n = (end - start) // 4
    if n != int(meta["shape"][0]):
        raise ValueError(f"{path}: {name} offsets/shape mismatch")
    with path.open("rb") as f:
        f.seek(data_start + start)
        buf = f.read(end - start)
    return list(struct.unpack(f"<{n}f", buf))


def audit_decoders(model_dir: Path) -> list[str]:
    errors: list[str] = []
    base = model_dir / "decoders"
    present = sorted(p.name for p in base.iterdir() if p.is_dir()) if base.exists() else []
    if sorted(EXPECTED_DECODERS) != present:
        errors.append(f"decoder directory mismatch: expected {sorted(EXPECTED_DECODERS)}, got {present}")

    print(f"{'decoder':10s} {'n_genes':>8s} {'active task slots (BN var > 1e-6)':32s} max_abs_delta")
    for name in EXPECTED_DECODERS:
        d = base / name
        if not d.is_dir():
            continue
        cfg = json.loads((d / "config.json").read_text(encoding="utf-8"))
        if cfg.get("input_dim") != 12 or cfg.get("hidden_dims") != [32, 32, 32]:
            errors.append(f"{name}: unexpected decoder config {cfg}")
        md = json.loads((d / "mean_delta_global.json").read_text(encoding="utf-8"))
        st_path = d / "model.safetensors"
        header, data_start = read_safetensors_header(st_path)
        mean = read_f32_tensor(st_path, header, data_start, "bn0.running_mean")
        var = read_f32_tensor(st_path, header, data_start, "bn0.running_var")
        if len(mean) != 13 or len(var) != 13:
            errors.append(f"{name}: BN stats length {len(mean)}/{len(var)} != 13")
        active = [i for i in range(8) if var[4 + i] > 1e-6]
        # sanity: active slots should have roughly non-degenerate variance, dead slots ~5.6e-45
        dead = [i for i in range(8) if i not in active]
        print(
            f"{name:10s} {len(md):8d} {' '.join(map(str, active)):32s} "
            f"{max(abs(float(v)) for v in md.values()):.3f}"
        )
        if not active:
            errors.append(f"{name}: no active task slots found")
        if dead:
            # slots 4/5 are dead in every released decoder; print but do not fail
            pass
    return errors


def audit_manifest(repro_dir: Path) -> list[str]:
    errors: list[str] = []
    p = repro_dir / "splits" / "cellgemma_splits.json"
    if not p.exists():
        return [f"missing split manifest: {p}"]
    m = json.loads(p.read_text(encoding="utf-8"))
    settings = m.get("settings_32", [])
    if len(settings) != 32:
        errors.append(f"expected 32 settings, got {len(settings)}")
    tiers: dict[str, int] = {}
    for s in settings:
        tiers[s["confidence_tier"]] = tiers.get(s["confidence_tier"], 0) + 1
    if tiers != EXPECTED_TIERS:
        errors.append(f"tier counts {tiers} != {EXPECTED_TIERS}")
    if m.get("confidence_tier_counts") != tiers:
        errors.append("declared confidence_tier_counts mismatch")

    gen = m.get("genetic", {})
    vcc = gen.get("vcc_2025", {})
    for key, n in (("train_genes", 150), ("val_genes", 50), ("test_genes", 100)):
        if len(vcc.get(key, [])) != n:
            errors.append(f"vcc {key}: expected {n}, got {len(vcc.get(key, []))}")
    norman = gen.get("norman_2019", {})
    ts = norman.get("test_splits", {})
    for key, n in (("both_genes_seen", 36), ("one_gene_seen", 89), ("both_genes_unseen", 10)):
        if len(ts.get(key, [])) != n:
            errors.append(f"norman {key}: expected {n}, got {len(ts.get(key, []))}")
    if len(norman.get("seen_genes", [])) != 71 or len(norman.get("unseen_genes", [])) != 34:
        errors.append("norman seen/unseen gene counts != 71/34")

    cyto = m.get("cytokine", {})
    p10 = cyto.get("parse_10m_pbmc", {})
    if len(p10.get("unseen_cell_type", [])) != 3 or len(p10.get("unseen_donor", [])) != 4:
        errors.append("parse unseen cell type/donor counts != 3/4")
    if len(p10.get("unseen_perturbation", [])) != 20:
        errors.append("parse unseen perturbation count != 20")
    dong = cyto.get("dong_pbmc", {})
    if len(dong.get("unseen_cell_type", [])) != 1 or len(dong.get("unseen_donor", [])) != 1:
        errors.append("dong unseen cell type/donor counts != 1/1")

    clin = m.get("clinical", {}).get("tisch2", {})
    if len(clin.get("train_cohorts", [])) != 11 or len(clin.get("heldout_test_cohorts", [])) != 9:
        errors.append("tisch2 train/test cohort counts != 11/9")

    chem = m.get("chemical", {})
    if len(chem.get("global_unseen_cell_lines", {})) != 5:
        errors.append("chemical global unseen cell lines != 5")
    if "plate13" not in [str(x).lower() for x in chem.get("per_dataset", {}).get("tahoe", {}).get("excluded_plates", [])]:
        errors.append("tahoe plate13 exclusion missing")

    print("\nSplit manifest:")
    print(f"  path: {p}")
    print(f"  version={m.get('version')} seed={m.get('seed')} settings={len(settings)} tiers={tiers}")
    print("  key checks: VCC 150/50/100; Norman 36/89/10 (71 seen / 34 unseen genes); "
          "Parse unseen 3/4/20; Dong 1/1; TISCH2 11/9 cohorts")
    return errors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=Path("/home/bioarmbox/models/cellgemma/weights"),
        help="CellGemma weights directory containing decoders/",
    )
    parser.add_argument(
        "--repro-dir",
        type=Path,
        default=Path("/home/bioarmbox/stuff/cellgemma-reproduction"),
        help="Checkout of ingenix/cellgemma-reproduction containing splits/cellgemma_splits.json",
    )
    args = parser.parse_args(argv)
    errors = audit_decoders(args.model_dir) + audit_manifest(args.repro_dir)
    if errors:
        print("\nAUDIT FAILED:")
        for e in errors:
            print(f"  - {e}")
        return 1
    print("\nAUDIT PASSED (decoder architecture, active slots parsed; manifest structural checks OK)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
