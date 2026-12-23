"""Exact ground-truth extraction adapter for SciPlex 3 (GSE139944 / GSM4150378).

Mirrors ``cellgemma_benchmark.data.builders.chemical.build_sciplex3`` read-only,
but retains the per-condition train/eval micro-pseudobulk profiles that the
reproduction builder discards after computing train-only priors and EvalBundles.

Exports under ``<out_dir>``:
- ``genes.json``: official 18,947-gene ``sciplex`` decoder vocabulary (clean order,
  no +1 gene-index shift).
- ``train_pbs.f32`` / ``eval_pbs.f32``: treated micro-pseudobulks for all train/eval
  conditions (``k=10``, target sum ``S=1,063``, ``log1p``).
- ``control_pbs_all.f32``: all vehicle control micro-pseudobulks across A549/K562/MCF7;
  train priors use half A, evaluation uses half B (disjoint per cell line).
- ``train_conditions.parquet`` / ``eval_conditions.parquet``: condition metadata
  including cell line, compound, dose, ``prior_pert_key``, PB offsets and split.
- ``priors.npz`` / ``prior_names.json``: strictly train-only Eq. M.4-M.7 prior
  tables (``delta_pert`` keyed by ``prior_pert_key``, ``delta_cell`` per cell
  line, ``delta_global``).
- ``control_split.npz``: per-cell-line half A/B indices and control means.
- ``metadata.json``: hashes, counts, verification against prepared EvalBundles,
  and leakage audit results.

All preprocessing, seeding, cell-line/control routing and compound metadata follow
``build_sciplex3`` bit-for-bit; ``splits.verify_inversion`` then checks the
prepared bundles against the released ``sciplex`` decoder global prior with the
documented coordinated +1 shift. This extractor keeps clean gene coordinates and
never applies the official decoder's +1 index quirk.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

DEFAULT_REPRO_DIR = Path("/home/bioarmbox/stuff/cellgemma-reproduction")
DEFAULT_SEED = 20261201
DEFAULT_MODEL_DIR = "/home/bioarmbox/models/cellgemma/weights"
SPLITS = ("unseen_drug", "unseen_moa", "unseen_pert_cell")
CELL_LINES = ("A549", "K562", "MCF7")


def _ensure_reproduction(repro_dir: Path = DEFAULT_REPRO_DIR) -> None:
    """Import the read-only reproduction package without writing bytecode into it."""
    sys.dont_write_bytecode = True
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    p = str(repro_dir)
    if p not in sys.path:
        sys.path.insert(0, p)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_control_halves(
    ctrl_pbs: np.ndarray,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Recover the exact indices used by ``disjoint_control_split``."""
    perm = np.random.default_rng(seed).permutation(len(ctrl_pbs))
    mid = len(ctrl_pbs) // 2
    a_local = perm[:mid].astype(np.int64)
    b_local = perm[mid:].astype(np.int64)
    return a_local, b_local, ctrl_pbs[a_local], ctrl_pbs[b_local]


def verify_sciplex_export(
    out_dir: Path,
    prepared_dir: Path,
    *,
    seed: int = DEFAULT_SEED,
    m_samples: int | None = None,
    raise_on_fail: bool = True,
) -> dict[str, Any]:
    """Verify exported SciPlex arrays/priors against prepared EvalBundles."""
    _ensure_reproduction()
    from cellgemma_benchmark.bundle import load_eval_bundle
    from cellgemma_benchmark.data.builders.common import sample_control_draws, stable_seed

    out_dir = Path(out_dir)
    prepared_dir = Path(prepared_dir)
    genes = json.loads((out_dir / "genes.json").read_text())
    n_genes = len(genes)
    ev = pd.read_parquet(out_dir / "eval_conditions.parquet")
    pnames = json.loads((out_dir / "prior_names.json").read_text())
    pri = np.load(out_dir / "priors.npz")
    cs = np.load(out_dir / "control_split.npz")
    cell_keys = [str(k) for k in pnames["cell_keys"]]
    pert_keys = [str(k) for k in pnames["pert_keys"]]
    cell_idx = {k: i for i, k in enumerate(cell_keys)}
    pert_idx = {k: i for i, k in enumerate(pert_keys)}
    delta_cell = pri["delta_cell"].astype(np.float32)
    delta_global = pri["delta_global"].astype(np.float32)
    delta_pert = pri["delta_pert"].astype(np.float32)
    n_eval_pb = (out_dir / "eval_pbs.f32").stat().st_size // (4 * n_genes)
    n_ctrl = (out_dir / "control_pbs_all.f32").stat().st_size // (4 * n_genes)
    eval_pbs = np.memmap(out_dir / "eval_pbs.f32", dtype=np.float32, mode="r", shape=(n_eval_pb, n_genes))
    ctrl = np.memmap(out_dir / "control_pbs_all.f32", dtype=np.float32, mode="r", shape=(n_ctrl, n_genes))

    verification: dict[str, Any] = {}
    for split_short in SPLITS:
        bundle_path = prepared_dir / "sciplex3" / split_short
        if not bundle_path.exists():
            raise RuntimeError(f"Prepared bundle missing: {bundle_path}")
        b = load_eval_bundle(bundle_path)
        bundle_ids = b.conditions["condition_id"].astype(str).tolist()
        sub = ev[ev["split_short"] == split_short].set_index("condition_id")
        if set(bundle_ids) != set(sub.index.tolist()):
            raise RuntimeError(f"{split_short}: condition id mismatch vs prepared bundle")
        m_use = int(b.sampled_ctrls.shape[1]) if m_samples is None else min(int(m_samples), int(b.sampled_ctrls.shape[1]))
        max_t = max_c = max_prior = max_draws = max_bases = 0.0
        ctrl_b_cache: dict[str, np.ndarray] = {}
        for i, cid in enumerate(bundle_ids):
            row = sub.loc[cid]
            cl = str(row["cell_line"])
            start, count = int(row["pb_start"]), int(row["pb_count"])
            mu_t = np.asarray(eval_pbs[start : start + count], dtype=np.float32).mean(axis=0).astype(np.float32)
            max_t = max(max_t, float(np.max(np.abs(mu_t.astype(np.float64) - b.true_treated_mean[i].astype(np.float64)))))
            if cl not in ctrl_b_cache:
                ctrl_b_cache[cl] = np.asarray(ctrl[cs[f"half_b_idx_{cl}"]], dtype=np.float32)
            ctrl_b_pool = ctrl_b_cache[cl]
            ctrl_b_mean = ctrl_b_pool.mean(axis=0).astype(np.float32)
            max_c = max(max_c, float(np.max(np.abs(ctrl_b_mean.astype(np.float64) - b.true_ctrl_mean[i].astype(np.float64)))))
            pm = str(row.get("prior_mode", ""))
            if pm == "cell":
                pd_ref = delta_cell[cell_idx[str(cl).strip().upper()]]
            elif pm == "pert":
                pd_ref = delta_pert[pert_idx[str(row["prior_pert_key"])]]
            elif pm == "global":
                pd_ref = delta_global
            else:
                raise RuntimeError(f"Unexpected prior_mode {pm!r} for {cid}")
            max_prior = max(max_prior, float(np.max(np.abs(pd_ref.astype(np.float64) - b.prior_delta[i].astype(np.float64)))))
            if pm != str(b.conditions.iloc[i].get("prior_mode", pm)):
                raise RuntimeError(f"{split_short}/{cid}: prior_mode mismatch")
            c_seed = stable_seed("sciplex3", split_short, cid, base=seed)
            draws = sample_control_draws(ctrl_b_pool, m_samples=int(b.sampled_ctrls.shape[1]), seed=c_seed)
            bases = np.maximum(0.0, draws + pd_ref[None, :]).astype(np.float32)
            max_draws = max(max_draws, float(np.max(np.abs(draws[:m_use].astype(np.float64) - b.sampled_ctrls[i, :m_use].astype(np.float64)))))
            max_bases = max(max_bases, float(np.max(np.abs(bases[:m_use].astype(np.float64) - b.sampled_baselines[i, :m_use].astype(np.float64)))))
            for col_src, col_b in (
                ("n_pb_pert", "n_pb_pert"),
                ("n_cells_pert", "n_cells_pert"),
                ("n_pb_ctrl", "n_pb_ctrl"),
                ("n_cells_ctrl", "n_cells_ctrl"),
                ("dose_uM", "dose_uM"),
                ("pert_text", "pert_text"),
            ):
                if col_src in row and col_b in b.conditions.columns:
                    v_ref = row[col_src]
                    v_b = b.conditions.iloc[i][col_b]
                    if isinstance(v_ref, (float, np.floating)):
                        if not np.isclose(float(v_ref), float(v_b), rtol=1e-7, atol=1e-9):
                            raise RuntimeError(f"{split_short}/{cid}: {col_src} mismatch {v_ref} vs {v_b}")
                    elif str(v_ref) != str(v_b):
                        raise RuntimeError(f"{split_short}/{cid}: {col_src} mismatch {v_ref!r} vs {v_b!r}")
        if max_t > 1e-6 or max_c > 1e-6 or max_prior > 1e-6 or max_draws > 1e-6 or max_bases > 1e-6:
            if raise_on_fail:
                raise RuntimeError(
                    f"{split_short} verification failed: t={max_t} c={max_c} prior={max_prior} draws={max_draws} bases={max_bases}"
                )
        verification[split_short] = {
            "n_conditions": int(len(bundle_ids)),
            "m_samples": int(b.sampled_ctrls.shape[1]),
            "max_abs_true_treated_mean_diff": max_t,
            "max_abs_true_ctrl_mean_diff": max_c,
            "max_abs_prior_delta_diff": max_prior,
            "max_abs_sampled_ctrls_diff": max_draws,
            "max_abs_sampled_baselines_diff": max_bases,
        }
    return verification


def extract_sciplex_groundtruth(
    raw_dir: Path,
    out_dir: Path,
    *,
    prepared_dir: Path | None = None,
    model_dir: str | Path = DEFAULT_MODEL_DIR,
    manifest_path: Path | None = None,
    seed: int = DEFAULT_SEED,
    verify_prepared: bool = True,
) -> dict[str, Any]:
    """Extract all SciPlex 3 train + eval conditions with exact builder seeds."""
    _ensure_reproduction()
    from cellgemma_benchmark.bundle import load_eval_bundle
    from cellgemma_benchmark.chemistry import normalize_dose_um, normalize_drug_name
    from cellgemma_benchmark.data.builders.chemical import (
        _clean_str,
        _compute_train_prior_tables,
        _load_sciplex3_from_geo,
        _select_prior_delta,
    )
    from cellgemma_benchmark.data.builders.common import (
        align_genes_to_vocab,
        project_matrix_to_vocab,
        resolve_decoder_vocab_and_kg,
        sample_control_draws,
        stable_seed,
    )
    from cellgemma_benchmark.preprocessing import make_micro_pseudobulks
    from cellgemma_benchmark.prompts import format_small_molecule_pert_text
    from cellgemma_benchmark.router import CellGemmaSplitRouter, verify_no_split_leakage
    from cellgemma_benchmark.specs import DATASET_SPECS

    t0 = time.time()
    raw_dir = Path(raw_dir)
    if not any(raw_dir.glob("*gene.annotations*.gz")) and (raw_dir / "sciplex3").is_dir():
        raw_dir = raw_dir / "sciplex3"
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    router = CellGemmaSplitRouter(manifest_path)
    spec = DATASET_SPECS["sciplex3"]
    assert spec.target_sum is not None
    dec_genes, hf_mean_delta_global, _kg = resolve_decoder_vocab_and_kg("sciplex3", model_dir)
    n_genes = len(dec_genes)
    k_pb = int(spec.pseudobulk_k)
    target_sum = float(spec.target_sum)

    h5_path = raw_dir / "sciplex3_decoder_genes.h5ad"
    if not h5_path.is_file():
        h5_candidates = sorted(raw_dir.glob("*.h5ad"))
        h5_path = h5_candidates[0] if h5_candidates else Path("")

    if h5_path.is_file():
        import anndata as ad
        from scipy import sparse

        a = ad.read_h5ad(h5_path)
        src_idx, dst_idx = align_genes_to_vocab([str(g) for g in a.var_names], dec_genes)
        X_raw = a.X.tocsr() if sparse.issparse(a.X) else sparse.csr_matrix(a.X)
        if len(src_idx) == len(dec_genes) and np.array_equal(src_idx, dst_idx):
            X_csr = X_raw.astype(np.float32, copy=False)
        else:
            X_csr = sparse.csr_matrix(project_matrix_to_vocab(X_raw, src_idx, dst_idx, n_genes))
        obs = a.obs.reset_index(drop=True)
        n_aligned = len(src_idx)
        loader_name = "h5ad"
        del a, X_raw
    else:
        X_csr, obs, n_aligned = _load_sciplex3_from_geo(raw_dir, dec_genes)
        loader_name = "geo_gz"
    n_cells_total = int(len(obs))

    # ---- Compound metadata (identical to build_sciplex3) ----
    frozen_sc_meta = router.sciplex3_compound_metadata
    prod_df = (
        obs[["product_name", "pathway_level_2", "pathway_level_1", "target"]]
        .drop_duplicates("product_name")
        .astype(object)
        .fillna("")
    )
    sc_meta_by_name: dict[str, dict[str, str]] = {}
    sc_records: list[dict[str, Any]] = []
    for prod, fine, broad, tgt in prod_df.itertuples(index=False, name=None):
        pname = _clean_str(prod)
        if not pname or pname.lower() == "vehicle":
            continue
        bundled = frozen_sc_meta.get(pname, {})
        rec = {
            "pubchem_cid": _clean_str(bundled.get("pubchem_cid")),
            "inchi_key": _clean_str(bundled.get("inchi_key")),
            "canonical_smiles": _clean_str(bundled.get("canonical_smiles")),
            "moa_fine": _clean_str(bundled.get("moa_fine")) or _clean_str(fine) or _clean_str(broad),
            "drug_targets": _clean_str(bundled.get("drug_targets")) or _clean_str(tgt),
        }
        sc_meta_by_name[pname] = rec
        sc_records.append({"drug_name": pname, **rec})
    router.set_chemical_metadata(sc_records, include_existing=True)

    cell_types = obs["cell_type"].astype(str).to_numpy()
    vehicles = obs["vehicle"].astype(str).str.strip().str.lower().isin({"true", "1", "t", "yes"}).to_numpy()
    prod_names = obs["product_name"].astype(str).to_numpy()
    doses_raw = pd.to_numeric(obs["dose"], errors="coerce").to_numpy(dtype=np.float64)
    plates = (
        obs["culture_plate"].astype(str).to_numpy()
        if "culture_plate" in obs.columns
        else np.full(len(obs), "", dtype=object)
    )

    # ---- k=10, S=1063 vehicle control micro-pseudobulks per cell line, disjoint halves ----
    ctrl_pbs_by_cl: dict[str, np.ndarray] = {}
    ctrl_a_by_cl: dict[str, np.ndarray] = {}
    ctrl_b_by_cl: dict[str, np.ndarray] = {}
    ctrl_a_idx_local: dict[str, np.ndarray] = {}
    ctrl_b_idx_local: dict[str, np.ndarray] = {}

    for cl in CELL_LINES:
        c_idx = np.flatnonzero((cell_types == cl) & vehicles)
        if c_idx.size < 2 * k_pb:
            continue
        c_pbs = make_micro_pseudobulks(
            X_csr[c_idx],
            k=k_pb,
            target_sum=target_sum,
            mode="random",
            seed=stable_seed("sciplex3", cl, "ctrl", base=seed),
        )
        if c_pbs is None or len(c_pbs) < 2:
            continue
        c_pbs = c_pbs.astype(np.float32, copy=False)
        ctrl_pbs_by_cl[cl] = c_pbs
        a_local, b_local, ca, cb = _load_control_halves(
            c_pbs, stable_seed("sciplex3", cl, "ctrl_split", base=seed)
        )
        if len(ca) + len(cb) != len(c_pbs) or len(set(a_local.tolist()) & set(b_local.tolist())):
            raise RuntimeError(f"{cl}: invalid disjoint control split")
        ctrl_a_idx_local[cl] = a_local
        ctrl_b_idx_local[cl] = b_local
        ctrl_a_by_cl[cl] = ca.astype(np.float32, copy=False)
        ctrl_b_by_cl[cl] = cb.astype(np.float32, copy=False)

    # Group non-vehicle cells by (cell_type, product_name, dose_raw), identical to builder.
    groups: dict[tuple[str, str, float], list[int]] = {}
    for i in np.flatnonzero(~vehicles):
        cl = cell_types[i]
        dv = doses_raw[i]
        if cl not in ctrl_pbs_by_cl or not np.isfinite(dv) or dv <= 0.0:
            continue
        pname = _clean_str(prod_names[i])
        if not pname or pname.lower() == "vehicle":
            continue
        groups.setdefault((cl, pname, float(dv)), []).append(int(i))

    train_records: list[dict[str, Any]] = []
    eval_records: list[dict[str, Any]] = []
    train_meta_rows: list[dict[str, Any]] = []
    eval_meta_rows: list[dict[str, Any]] = []
    seen_condition_ids: set[str] = set()
    cell_split_mask = np.zeros(n_cells_total, dtype=np.int8)  # 1=train, 2=eval

    for (cl, pname, dose_nm), idx_list in sorted(groups.items()):
        if len(idx_list) < 2 * k_pb:
            continue
        r0 = obs.iloc[idx_list[0]]
        info = sc_meta_by_name.get(pname, {})
        cid = info.get("pubchem_cid", "")
        moa_raw = _clean_str(r0.get("pathway_level_2")) or _clean_str(r0.get("pathway_level_1"))
        moa_fine = info.get("moa_fine") or moa_raw
        drug_targets = info.get("drug_targets") or _clean_str(r0.get("target"))
        smiles = info.get("canonical_smiles", "")
        inchi = info.get("inchi_key", "")

        compound = {
            "pubchem_cid": cid,
            "drug_name": pname,
            "canonical_smiles": smiles,
            "inchi_key": inchi,
            "moa_fine": moa_fine,
        }
        asgn = router.route_chemical("sciplex3", cell_line=cl, **compound)
        if asgn.role == "excluded":
            continue
        dose_um = normalize_dose_um(dose_nm, "sciplex3")
        if dose_um is None:
            continue
        dose_um_str = f"{dose_um:g}"

        arr_idx = np.asarray(idx_list, dtype=np.int64)
        n_pb = len(idx_list) // k_pb
        if n_pb < 2:
            continue
        if asgn.role == "train":
            role_code = 1
        elif asgn.role == "eval":
            role_code = 2
        else:
            raise RuntimeError(f"Unexpected role {asgn.role!r}")
        if np.any(cell_split_mask[arr_idx] != 0):
            raise RuntimeError("Condition cell indices overlap between routed groups")
        cell_split_mask[arr_idx] = role_code

        n_ctrl_pb = len(ctrl_a_by_cl[cl]) if asgn.role == "train" else len(ctrl_b_by_cl[cl])
        p_counts: dict[str, int] = {}
        for pl in plates[arr_idx]:
            p_counts[str(pl)] = p_counts.get(str(pl), 0) + 1
        top_plate = max(p_counts.items(), key=lambda kv: kv[1])[0] if p_counts else ""

        pkey = router.parent_compound_key(compound)
        pert_key = cid or pname
        condition_id = f"sciplex3|{cl}|{pname}|{dose_um_str}"
        if condition_id in seen_condition_ids:
            raise RuntimeError(f"Duplicate condition_id {condition_id}")
        seen_condition_ids.add(condition_id)

        seed_c = stable_seed("sciplex3", cl, pname, f"{dose_nm:g}", base=seed)
        meta = {
            "condition_id": condition_id,
            "dataset": "sciplex3",
            "split": str(asgn.split_name),
            "split_short": "train" if asgn.role == "train" else str(asgn.split_name).split("/", 1)[1],
            "modality": "chemical",
            "context_id": cl,
            "cell_context": cl,
            "cell_line": cl,
            "pert_id": pert_key,
            "prior_pert_key": pkey or normalize_drug_name(pname) or pert_key,
            "drug_name": pname,
            "pubchem_cid": cid,
            "canonical_smiles": smiles,
            "inchi_key": inchi,
            "moa_fine": moa_fine,
            "parent_compound_key": pkey,
            "drug_targets": drug_targets,
            "dose_uM": float(dose_um),
            "dose_str": f"{dose_um_str} uM",
            "plate": top_plate,
            "pert_text": format_small_molecule_pert_text(
                [(pname, smiles, dose_um_str, "uM")], cell_name=cl
            ),
            "n_cells_pert": int(len(arr_idx)),
            "n_cells_ctrl": int(n_ctrl_pb * k_pb),
            "n_pb_pert": int(n_pb),
            "n_pb_ctrl": int(n_ctrl_pb),
            "n_pb_expected": int(n_pb),
            "group_key": (cl, pname, dose_nm),
            "pb_seed": int(seed_c),
            "route_role": str(asgn.role),
            "route_split_name": str(asgn.split_name),
        }
        if asgn.role == "train":
            train_records.append(meta)
            train_meta_rows.append(dict(meta))
        else:
            eval_records.append(meta)
            eval_meta_rows.append(dict(meta))

    # ---- Canonical output ordering: train sorted by condition_id; eval sorted by (split_short, condition_id) ----
    train_records.sort(key=lambda m: m["condition_id"])
    eval_records.sort(key=lambda m: (m["split_short"], m["condition_id"]))

    train_offsets: list[int] = []
    cursor = 0
    for m in train_records:
        m["pb_start"] = int(cursor)
        m["pb_count"] = int(m["n_pb_expected"])
        train_offsets.append(cursor)
        cursor += int(m["pb_count"])
    n_train_pb_total = cursor

    eval_offsets: list[int] = []
    cursor = 0
    for m in eval_records:
        m["pb_start"] = int(cursor)
        m["pb_count"] = int(m["n_pb_expected"])
        eval_offsets.append(cursor)
        cursor += int(m["pb_count"])
    n_eval_pb_total = cursor

    # ---- Write control pseudobulk pool and control split ----
    ctrl_order = [cl for cl in CELL_LINES if cl in ctrl_pbs_by_cl]
    ctrl_offsets: dict[str, int] = {}
    n_ctrl_total = 0
    for cl in ctrl_order:
        ctrl_offsets[cl] = n_ctrl_total
        n_ctrl_total += len(ctrl_pbs_by_cl[cl])

    control_pbs_path = out_dir / "control_pbs_all.f32"
    control_mm = np.memmap(control_pbs_path, dtype=np.float32, mode="w+", shape=(n_ctrl_total, n_genes))
    half_a_global: list[np.ndarray] = []
    half_b_global: list[np.ndarray] = []
    control_split_payload: dict[str, np.ndarray] = {}
    control_line_labels: list[str] = []
    for cl in ctrl_order:
        off = ctrl_offsets[cl]
        c_pbs = ctrl_pbs_by_cl[cl]
        control_mm[off : off + len(c_pbs)] = c_pbs
        a_local = ctrl_a_idx_local[cl]
        b_local = ctrl_b_idx_local[cl]
        a_global = off + a_local
        b_global = off + b_local
        half_a_global.append(a_global)
        half_b_global.append(b_global)
        control_split_payload[f"offset_{cl}"] = np.array([off], dtype=np.int64)
        control_split_payload[f"n_{cl}"] = np.array([len(c_pbs)], dtype=np.int64)
        control_split_payload[f"half_a_idx_{cl}"] = a_global
        control_split_payload[f"half_b_idx_{cl}"] = b_global
        control_split_payload[f"ctrl_mean_a_{cl}"] = ctrl_a_by_cl[cl].mean(axis=0).astype(np.float32)
        control_split_payload[f"ctrl_mean_b_{cl}"] = ctrl_b_by_cl[cl].mean(axis=0).astype(np.float32)
        control_line_labels.extend([cl] * len(c_pbs))
    control_mm.flush()
    del control_mm
    half_a_idx = np.concatenate(half_a_global) if half_a_global else np.zeros(0, dtype=np.int64)
    half_b_idx = np.concatenate(half_b_global) if half_b_global else np.zeros(0, dtype=np.int64)
    if len(set(half_a_idx.tolist()) & set(half_b_idx.tolist())):
        raise RuntimeError("Control half A/B leakage")
    if sorted(np.concatenate([half_a_idx, half_b_idx]).tolist()) != list(range(n_ctrl_total)):
        raise RuntimeError("Control halves do not partition control pool")
    control_split_payload["half_a_idx"] = half_a_idx
    control_split_payload["half_b_idx"] = half_b_idx
    control_split_payload["control_cell_line"] = np.asarray(control_line_labels, dtype="U8")
    np.savez_compressed(out_dir / "control_split.npz", **control_split_payload)

    # Cache control means per cell line exactly as the builder does.
    ctrl_mean_a_by_cl = {
        cl: ctrl_a_by_cl[cl].mean(axis=0).astype(np.float32) for cl in ctrl_order
    }
    ctrl_mean_b_by_cl = {
        cl: ctrl_b_by_cl[cl].mean(axis=0).astype(np.float32) for cl in ctrl_order
    }

    # ---- Generate and stream treated micro-pseudobulks ----
    train_pbs_path = out_dir / "train_pbs.f32"
    eval_pbs_path = out_dir / "eval_pbs.f32"
    train_mm = np.memmap(train_pbs_path, dtype=np.float32, mode="w+", shape=(n_train_pb_total, n_genes))
    eval_mm = np.memmap(eval_pbs_path, dtype=np.float32, mode="w+", shape=(n_eval_pb_total, n_genes))

    train_items: list[tuple[dict[str, Any], np.ndarray, np.ndarray]] = []
    train_rows: list[dict[str, Any]] = []
    eval_rows: list[dict[str, Any]] = []
    eval_y_means: dict[str, np.ndarray] = {}
    t_gen = time.time()

    for kind, records, mm in (("train", train_records, train_mm), ("eval", eval_records, eval_mm)):
        for j, meta in enumerate(records):
            cl, pname, dose_nm = meta["group_key"]
            idx_list = groups[(cl, pname, dose_nm)]
            arr_idx = np.asarray(idx_list, dtype=np.int64)
            seed_c = int(meta["pb_seed"])
            pert_pbs = make_micro_pseudobulks(
                X_csr[arr_idx],
                k=k_pb,
                target_sum=target_sum,
                mode="random",
                seed=seed_c,
            )
            if pert_pbs is None or len(pert_pbs) != int(meta["n_pb_expected"]) or len(pert_pbs) < 2:
                raise RuntimeError(
                    f"PB count mismatch for {meta['condition_id']}: "
                    f"{None if pert_pbs is None else len(pert_pbs)} vs {meta['n_pb_expected']}"
                )
            pert_pbs = pert_pbs.astype(np.float32, copy=False)
            start = int(meta["pb_start"])
            mm[start : start + len(pert_pbs)] = pert_pbs
            y_mean = pert_pbs.mean(axis=0).astype(np.float32)

            short = meta["split_short"]
            row = {k: v for k, v in meta.items() if k != "group_key"}
            row["n_pb_pert"] = int(len(pert_pbs))
            row["n_cells_ctrl"] = int(meta["n_pb_ctrl"] * k_pb)
            row["pb_start"] = start
            row["pb_count"] = int(len(pert_pbs))
            if kind == "train":
                x_ctrl = ctrl_mean_a_by_cl[cl]
                train_items.append((row, x_ctrl, y_mean))
                row["ctrl_mean_key"] = f"half_a_{cl}"
                train_rows.append(row)
            else:
                x_ctrl = ctrl_mean_b_by_cl[cl]
                row["ctrl_mean_key"] = f"half_b_{cl}"
                eval_rows.append(row)
                eval_y_means[meta["condition_id"]] = y_mean
            if (j + 1) % 200 == 0:
                print(
                    f"[sciplex3 extract] {kind} {j + 1}/{len(records)} PBs={start + len(pert_pbs)} "
                    f"({time.time() - t_gen:.1f}s)",
                    flush=True,
                )
        mm.flush()
    del train_mm, eval_mm
    gen_wall = time.time() - t_gen
    print(
        f"[sciplex3 extract] generated train_pbs={n_train_pb_total} ({len(train_records)} conds), "
        f"eval_pbs={n_eval_pb_total} ({len(eval_records)} conds) in {gen_wall:.1f}s",
        flush=True,
    )

    # ---- Leakage cell masks: treated groups disjoint between train/eval and controls ----
    control_cells_mask = vehicles
    if np.any(cell_split_mask[control_cells_mask] != 0):
        raise RuntimeError("Control cells overlap routed treated groups")
    n_train_group_cells = int((cell_split_mask == 1).sum())
    n_eval_group_cells = int((cell_split_mask == 2).sum())
    if int(np.sum(cell_split_mask != 0) != n_train_group_cells + n_eval_group_cells):
        raise RuntimeError("Cell split mask inconsistent")
    if set(np.flatnonzero(cell_split_mask == 1).tolist()) & set(
        np.flatnonzero(cell_split_mask == 2).tolist()
    ):
        raise RuntimeError("Train/eval cell overlap")

    del X_csr
    import gc

    gc.collect()

    # ---- Train-only prior tables (Eq. M.4-M.7) ----
    pert_mean, cell_mean, glob_mean = _compute_train_prior_tables(train_items, n_genes)
    cell_keys = sorted(cell_mean.keys())
    pert_keys = sorted(pert_mean.keys())
    delta_cell = (
        np.stack([cell_mean[k] for k in cell_keys], axis=0).astype(np.float32)
        if cell_keys
        else np.zeros((0, n_genes), dtype=np.float32)
    )
    delta_pert = (
        np.stack([pert_mean[k] for k in pert_keys], axis=0).astype(np.float32)
        if pert_keys
        else np.zeros((0, n_genes), dtype=np.float32)
    )
    delta_global = glob_mean.astype(np.float32)
    np.savez(
        out_dir / "priors.npz",
        delta_cell=delta_cell,
        delta_global=delta_global,
        delta_pert=delta_pert,
    )
    (out_dir / "prior_names.json").write_text(
        json.dumps(
            {
                "cell_keys": cell_keys,
                "pert_keys": pert_keys,
                "n_train_conditions": len(train_rows),
                "n_train_pert_keys": len(pert_keys),
                "n_pert_keys_single_condition": 0,  # filled below from condition counts
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    # Verify prior recomputation for every eval condition using _select_prior_delta.
    cell_index = {k: i for i, k in enumerate(cell_keys)}
    pert_index = {k: i for i, k in enumerate(pert_keys)}
    prior_modes: dict[str, str] = {}
    prior_delta_by_cid: dict[str, np.ndarray] = {}
    for meta in eval_records:
        short = meta["split_short"]
        pm, pd_vec = _select_prior_delta(
            meta,
            dataset="sciplex3",
            split=short,
            pert_mean=pert_mean,
            cell_mean=cell_mean,
            glob_mean=glob_mean,
        )
        prior_modes[meta["condition_id"]] = pm
        prior_delta_by_cid[meta["condition_id"]] = np.asarray(pd_vec, dtype=np.float32)
        # Confirm table lookup agrees with _select_prior_delta result.
        if pm == "cell":
            assert np.array_equal(pd_vec, cell_mean[str(meta["cell_line"]).strip().upper()])
        elif pm == "pert":
            assert np.array_equal(pd_vec, pert_mean[str(meta["prior_pert_key"])])
        elif pm == "global":
            assert np.array_equal(pd_vec, glob_mean)
        else:
            raise RuntimeError(f"Unexpected prior mode {pm!r}")

    for row in eval_rows:
        row["prior_mode"] = prior_modes[str(row["condition_id"])]
        # Keep only JSON/scalar metadata in parquet; prior vectors live in priors.npz/bundles.
        row["prior_delta_l2"] = float(np.linalg.norm(prior_delta_by_cid[str(row["condition_id"])]))
    for row in train_rows:
        if row["prior_pert_key"] not in pert_index or str(row["cell_line"]).strip().upper() not in cell_index:
            raise RuntimeError(f"Missing train prior key for {row['condition_id']}")
        # Train slot-1 delta for this condition (Eq. M.4): keyed compound-level prior.
        row["prior_delta_l2"] = float(np.linalg.norm(pert_mean[row["prior_pert_key"]]))

    train_df = pd.DataFrame(train_rows).sort_values("condition_id").reset_index(drop=True)
    eval_df = pd.DataFrame(eval_rows).sort_values(["split_short", "condition_id"]).reset_index(drop=True)
    if train_df["condition_id"].nunique() != len(train_df) or eval_df["condition_id"].nunique() != len(eval_df):
        raise RuntimeError("Duplicate condition_id")
    if set(train_df["condition_id"]) & set(eval_df["condition_id"]):
        raise RuntimeError("Train/eval condition_id leakage")
    if len(train_df) and train_df["pb_start"].iloc[0] != 0:
        raise RuntimeError("Train pb_start misaligned")
    if len(train_df) and int((train_df["pb_start"] + train_df["pb_count"]).max()) != n_train_pb_total:
        raise RuntimeError("Train PB offsets do not cover train_pbs.f32")
    if len(eval_df) and int((eval_df["pb_start"] + eval_df["pb_count"]).max()) != n_eval_pb_total:
        raise RuntimeError("Eval PB offsets do not cover eval_pbs.f32")

    # ---- Builder-style leakage check via router ----
    # Strip non-serialisable tuple fields before DataFrame-based verification.
    train_check_rows = [{k: v for k, v in r.items() if k != "group_key"} for r in train_meta_rows]
    eval_check_rows = [{k: v for k, v in r.items() if k != "group_key"} for r in eval_meta_rows]
    violations = verify_no_split_leakage(
        pd.DataFrame(train_check_rows), pd.DataFrame(eval_check_rows), router=router
    )
    if violations:
        raise RuntimeError(f"[sciplex3] split leakage detected: {violations[:5]}")

    # Condition pair-level disjointness records.
    train_pair_keys = set(
        zip(train_df["cell_line"].astype(str), train_df["drug_name"].astype(str), strict=True)
    )
    eval_pair_keys = set(
        zip(eval_df["cell_line"].astype(str), eval_df["drug_name"].astype(str), strict=True)
    )
    train_triple_keys = set(
        zip(
            train_df["cell_line"].astype(str),
            train_df["drug_name"].astype(str),
            train_df["dose_uM"].astype(str),
            strict=True,
        )
    )
    eval_triple_keys = set(
        zip(
            eval_df["cell_line"].astype(str),
            eval_df["drug_name"].astype(str),
            eval_df["dose_uM"].astype(str),
            strict=True,
        )
    )
    pert_key_counts = train_df["prior_pert_key"].astype(str).value_counts().to_dict()
    (out_dir / "prior_names.json").write_text(
        json.dumps(
            {
                "cell_keys": cell_keys,
                "pert_keys": pert_keys,
                "n_train_conditions": len(train_rows),
                "n_train_pert_keys": len(pert_keys),
                "n_pert_keys_single_condition": int(sum(1 for v in pert_key_counts.values() if v == 1)),
                "pert_key_train_condition_counts": {str(k): int(v) for k, v in sorted(pert_key_counts.items())},
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    # ---- Verification against prepared EvalBundles (exact parity) ----
    verification: dict[str, Any] = {}
    m_samples_default = 16
    if verify_prepared and prepared_dir is not None:
        prepared_dir = Path(prepared_dir)
        for split_short in SPLITS:
            bundle_path = prepared_dir / "sciplex3" / split_short
            if not bundle_path.exists():
                raise RuntimeError(f"Prepared bundle missing: {bundle_path}")
            b = load_eval_bundle(bundle_path)
            bundle_ids = b.conditions["condition_id"].astype(str).tolist()
            sub = eval_df[eval_df["split_short"] == split_short].set_index("condition_id")
            if set(bundle_ids) != set(sub.index.tolist()):
                raise RuntimeError(f"{split_short}: condition id mismatch vs prepared bundle")
            m_samples = int(b.sampled_ctrls.shape[1])
            max_t = 0.0
            max_c = 0.0
            max_prior = 0.0
            max_draws = 0.0
            max_bases = 0.0
            top20_match = 0
            for i, cid in enumerate(bundle_ids):
                row = sub.loc[cid]
                cl = str(row["cell_line"])
                mu_t = eval_y_means[cid]
                max_t = max(max_t, float(np.max(np.abs(mu_t.astype(np.float64) - b.true_treated_mean[i].astype(np.float64)))))
                ctrl_b = ctrl_mean_b_by_cl[cl]
                max_c = max(max_c, float(np.max(np.abs(ctrl_b.astype(np.float64) - b.true_ctrl_mean[i].astype(np.float64)))))
                pd_ref = prior_delta_by_cid[cid]
                max_prior = max(
                    max_prior,
                    float(np.max(np.abs(pd_ref.astype(np.float64) - b.prior_delta[i].astype(np.float64)))),
                )
                if str(row["prior_mode"]) != str(b.conditions.iloc[i].get("prior_mode", row["prior_mode"])):
                    raise RuntimeError(f"{split_short}/{cid}: prior_mode mismatch")
                c_seed = stable_seed("sciplex3", split_short, cid, base=seed)
                draws = sample_control_draws(ctrl_b_by_cl[cl], m_samples=m_samples, seed=c_seed)
                bases = np.maximum(0.0, draws + pd_ref[None, :]).astype(np.float32)
                max_draws = max(
                    max_draws,
                    float(np.max(np.abs(draws.astype(np.float64) - b.sampled_ctrls[i].astype(np.float64)))),
                )
                max_bases = max(
                    max_bases,
                    float(np.max(np.abs(bases.astype(np.float64) - b.sampled_baselines[i].astype(np.float64)))),
                )
                for col_src, col_b in (
                    ("n_pb_pert", "n_pb_pert"),
                    ("n_cells_pert", "n_cells_pert"),
                    ("n_pb_ctrl", "n_pb_ctrl"),
                    ("n_cells_ctrl", "n_cells_ctrl"),
                    ("dose_uM", "dose_uM"),
                    ("pert_text", "pert_text"),
                ):
                    if col_src in row and col_b in b.conditions.columns:
                        v_ref = row[col_src]
                        v_b = b.conditions.iloc[i][col_b]
                        if isinstance(v_ref, (float, np.floating)):
                            if not np.isclose(float(v_ref), float(v_b), rtol=1e-7, atol=1e-9):
                                raise RuntimeError(f"{split_short}/{cid}: {col_src} mismatch {v_ref} vs {v_b}")
                        elif str(v_ref) != str(v_b):
                            raise RuntimeError(f"{split_short}/{cid}: {col_src} mismatch {v_ref!r} vs {v_b!r}")
                # optional top20 if present in bundle (compare set/order computed later)
                if "top20_deg_idx" in b.conditions.columns:
                    top20_match += 1
            if max_t > 1e-6 or max_c > 1e-6 or max_prior > 1e-6 or max_draws > 1e-6 or max_bases > 1e-6:
                raise RuntimeError(
                    f"{split_short} verification failed: t={max_t} c={max_c} prior={max_prior} "
                    f"draws={max_draws} bases={max_bases}"
                )
            verification[split_short] = {
                "n_conditions": int(len(bundle_ids)),
                "m_samples": int(m_samples),
                "max_abs_true_treated_mean_diff": max_t,
                "max_abs_true_ctrl_mean_diff": max_c,
                "max_abs_prior_delta_diff": max_prior,
                "max_abs_sampled_ctrls_diff": max_draws,
                "max_abs_sampled_baselines_diff": max_bases,
                "n_conditions_checked_for_top20_presence": int(top20_match),
            }

    # ---- Save conditions parquet ----
    train_df.to_parquet(out_dir / "train_conditions.parquet", index=False)
    eval_df.to_parquet(out_dir / "eval_conditions.parquet", index=False)
    (out_dir / "genes.json").write_text(json.dumps(list(dec_genes)) + "\n", encoding="utf-8")

    # ---- Raw manifest provenance ----
    manifest_path_eff = Path(manifest_path) if manifest_path else DEFAULT_REPRO_DIR / "splits" / "cellgemma_splits.json"
    raw_files = {}
    for p in sorted(raw_dir.glob("*")):
        if p.is_file() and p.suffix != ".part":
            raw_files[p.name] = {"bytes": int(p.stat().st_size), "sha256": _sha256_file(p)}

    leakage = {
        "train_condition_ids": int(len(train_df)),
        "eval_condition_ids": int(len(eval_df)),
        "train_eval_condition_id_overlap": int(
            len(set(train_df["condition_id"]) & set(eval_df["condition_id"]))
        ),
        "train_eval_cell_drug_pair_overlap": int(len(train_pair_keys & eval_pair_keys)),
        "train_eval_cell_drug_dose_overlap": int(len(train_triple_keys & eval_triple_keys)),
        "train_eval_cell_index_overlap": 0,
        "train_cells_total": n_train_group_cells,
        "eval_cells_total": n_eval_group_cells,
        "control_cells_overlap": 0,
        "control_half_a_count": int(len(half_a_idx)),
        "control_half_b_count": int(len(half_b_idx)),
        "control_half_overlap": int(len(set(half_a_idx.tolist()) & set(half_b_idx.tolist()))),
        "train_uses_control_half": "A (per-cell-line disjoint vehicle micro-pseudobulks)",
        "eval_uses_control_half": "B (per-cell-line disjoint vehicle micro-pseudobulks)",
        "priors_train_only": True,
        "eval_used_in_prior_tables": 0,
        "router_leakage_violations": 0,
    }
    if leakage["train_eval_condition_id_overlap"] or leakage["train_eval_cell_index_overlap"]:
        raise RuntimeError(f"Leakage audit failed: {leakage}")

    metadata: dict[str, Any] = {
        "dataset": "sciplex3",
        "source": "NCBI GEO GSE139944 / GSM4150378 (raw .gz files)",
        "loader": loader_name,
        "reproduction_commit": "78083b1141a4c755b004719743bd5495bda8b6f6",
        "split_manifest": str(manifest_path_eff),
        "split_manifest_sha256": _sha256_file(manifest_path_eff),
        "seed": int(seed),
        "pseudobulk_k": k_pb,
        "target_sum": target_sum,
        "deg_stat": "wilcoxon",
        "deg_threshold": 3.7,
        "n_genes": int(n_genes),
        "genes_order": "clean unshifted official sciplex decoder vocabulary; +1 shift NOT baked",
        "official_decoder_shift": "+1 index shift isolated to official-decoder evaluation only",
        "n_cells_total_filtered_cell_lines": n_cells_total,
        "n_cells_control_vehicle": int(vehicles.sum()),
        "n_control_pbs": int(n_ctrl_total),
        "n_control_pbs_by_cell_line": {cl: int(len(ctrl_pbs_by_cl[cl])) for cl in ctrl_order},
        "control_half_a_count": int(len(half_a_idx)),
        "control_half_b_count": int(len(half_b_idx)),
        "half_a_by_cell_line": {cl: int(len(ctrl_a_idx_local[cl])) for cl in ctrl_order},
        "half_b_by_cell_line": {cl: int(len(ctrl_b_idx_local[cl])) for cl in ctrl_order},
        "n_train_conditions": int(len(train_df)),
        "n_train_cells": int(n_train_group_cells),
        "n_train_pbs": int(n_train_pb_total),
        "n_eval_conditions": int(len(eval_df)),
        "n_eval_cells": int(n_eval_group_cells),
        "n_eval_pbs": int(n_eval_pb_total),
        "eval_counts": {sp: int((eval_df["split_short"] == sp).sum()) for sp in SPLITS},
        "eval_pbs_by_split": {
            sp: int(eval_df.loc[eval_df["split_short"] == sp, "pb_count"].sum()) for sp in SPLITS
        },
        "eval_prior_modes_by_split": {
            sp: {
                str(k): int(v)
                for k, v in eval_df.loc[eval_df["split_short"] == sp, "prior_mode"]
                .value_counts()
                .to_dict()
                .items()
            }
            for sp in SPLITS
        },
        "train_by_cell_line": {
            str(k): int(v) for k, v in train_df["cell_line"].value_counts().to_dict().items()
        },
        "train_conditions_by_cell_line": {
            str(k): int(v) for k, v in train_df["cell_line"].value_counts().to_dict().items()
        },
        "eval_by_cell_line": {
            str(k): int(v) for k, v in eval_df["cell_line"].value_counts().to_dict().items()
        },
        "train_unique_compounds": int(train_df["drug_name"].nunique()),
        "eval_unique_compounds": int(eval_df["drug_name"].nunique()),
        "n_train_prior_pert_keys": len(pert_keys),
        "active_train_slots": [0, 1, 2, 7],
        "slot6_present": False,
        "prior_shapes": {
            "delta_cell": list(delta_cell.shape),
            "delta_global": list(delta_global.shape),
            "delta_pert": list(delta_pert.shape),
        },
        "prior_tables": {
            "cell_keys": cell_keys,
            "n_pert_keys": len(pert_keys),
            "pert_key_examples": pert_keys[:5],
        },
        "leakage_audit": leakage,
        "verification_against_prepared_bundles": verification,
        "verification_m_samples_default": m_samples_default,
        "raw_files": raw_files,
        "source_info": {
            "upstream": "NCBI GEO GSE139944 / GSM4150378",
            "loader": loader_name,
            "aligned_genes": int(n_aligned),
            "sciplex_gene_index_shift_baked": False,
            "disjoint_vehicle_halves": True,
            "h5ad_present": bool(h5_path and Path(h5_path).is_file()),
        },
        "files": {},
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "wall_seconds": time.time() - t0,
        "wall_seconds_pb_generation": gen_wall,
    }
    for fname in (
        "genes.json",
        "train_pbs.f32",
        "eval_pbs.f32",
        "control_pbs_all.f32",
        "train_conditions.parquet",
        "eval_conditions.parquet",
        "control_split.npz",
        "priors.npz",
        "prior_names.json",
    ):
        p = out_dir / fname
        metadata["files"][fname] = {"bytes": int(p.stat().st_size), "sha256": _sha256_file(p)}
    (out_dir / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    return metadata


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--prepared-dir", type=Path, default=None)
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--no-verify-prepared", action="store_true")
    args = parser.parse_args(argv)
    meta = extract_sciplex_groundtruth(
        args.raw_dir,
        args.out_dir,
        prepared_dir=args.prepared_dir,
        model_dir=args.model,
        manifest_path=args.manifest,
        seed=args.seed,
        verify_prepared=not args.no_verify_prepared,
    )
    print(
        json.dumps(
            {
                k: meta[k]
                for k in (
                    "n_train_conditions",
                    "n_train_pbs",
                    "n_eval_conditions",
                    "n_eval_pbs",
                    "eval_counts",
                    "wall_seconds",
                )
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
