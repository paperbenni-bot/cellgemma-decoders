#!/usr/bin/env python3
"""Independent adversarial audit of the completed Norman stack-validation run.

Reads the frozen JSONL cache, prepared EvalBundle, released reproduction package,
custom decoder artifacts, and stack reports read-only.  Recomputes cache/prompt
integrity, independent scoring (official + seed0 custom decoder, raw-order and
dedup modes), bootstrap CIs, M-curve, sampler/Bifrost evidence, and Q8/BF16 smoke
diagnostics.  Writes a machine-readable summary; no stack code is imported.
"""

from __future__ import annotations

import argparse
import csv
import difflib
import hashlib
import json
import math
import sys
import time
import urllib.error
import urllib.request
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

DEFAULT_WORK = Path("/home/bioarmbox/stuff/cellgemma-decoders-work")
DEFAULT_REPRO = Path("/home/bioarmbox/stuff/cellgemma-reproduction")
DEFAULT_STACK_REPORTS = Path("/home/bioarmbox/stuff/cellgemma-decoders-stack/reports")
DEFAULT_MODEL_DIR = "/home/bioarmbox/models/cellgemma/weights"
DEFAULT_BUNDLE = DEFAULT_WORK / "prepared" / "norman" / "both_genes_unseen"
DEFAULT_GENERATIONS = (
    DEFAULT_WORK / "stack" / "generations" / "norman_both_genes_unseen" / "main.jsonl"
)
DEFAULT_SCORES = DEFAULT_STACK_REPORTS / "norman_both_genes_unseen_scores.json"
DEFAULT_CUSTOM_SEED0 = (
    DEFAULT_WORK
    / "decoder"
    / "norman_custom"
    / "asym_a50"
    / "per_pb_cap150_ot_zeroup_seed0"
)
DEFAULT_CUSTOM_SEED_ROOT = DEFAULT_WORK / "decoder" / "norman_custom" / "asym_a50"
DEFAULT_OUT = Path("reports/audit_stack/audit_summary.json")

SCORE_KEYS = [
    "cg_pop",
    "cg_paired",
    "prior_pop",
    "prior_paired",
    "prior_delta",
    "ms_raw",
    "ms_paired",
    "ms_paired_bundle",
    "r2_20_cod_direct",
    "r2_20_pearson",
    "dir_match_100",
    "wrong_sign_frac",
    "duplicate_frac",
    "eos_rate",
    "mean_tokens",
    "max_tokens",
]


def utc_now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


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


def hash_token_ids(ids: list[int]) -> str:
    return sha256_bytes(",".join(str(int(x)) for x in ids).encode("ascii"))


def pearson(a: np.ndarray, b: np.ndarray) -> float:
    x = np.asarray(a, dtype=np.float64).ravel()
    y = np.asarray(b, dtype=np.float64).ravel()
    if x.shape != y.shape or x.size < 2:
        raise ValueError(f"Invalid Pearson inputs: {x.shape}, {y.shape}")
    xm = x - x.mean()
    ym = y - y.mean()
    denom = math.sqrt(float(np.dot(xm, xm)) * float(np.dot(ym, ym)))
    if not math.isfinite(denom) or denom < 1e-12:
        return 0.0
    val = float(np.dot(xm, ym) / denom)
    return val if math.isfinite(val) else 0.0


def bootstrap_mean(
    values: list[float],
    *,
    n_boot: int = 10000,
    seed: int = 20261223,
    alpha: float = 0.05,
) -> dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    n = int(arr.size)
    mean = float(arr.mean()) if n else float("nan")
    sem = float(arr.std(ddof=1) / math.sqrt(n)) if n > 1 else 0.0
    if n <= 1:
        return {"n": n, "mean": mean, "sem": sem, "ci_low": mean, "ci_high": mean}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot = arr[idx].mean(axis=1)
    lo, hi = np.quantile(boot, [alpha / 2.0, 1.0 - alpha / 2.0])
    return {
        "n": n,
        "mean": mean,
        "sem": sem,
        "ci_low": float(lo),
        "ci_high": float(hi),
        "bootstrap_n": int(n_boot),
    }


def paired_bootstrap(
    official: list[float],
    custom: list[float],
    *,
    n_boot: int = 10000,
    seed: int = 20261223,
    alpha: float = 0.05,
) -> dict[str, float]:
    a = np.asarray(official, dtype=np.float64)
    b = np.asarray(custom, dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError("Paired arrays differ in shape")
    diffs = a - b
    n = int(diffs.size)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot = diffs[idx].mean(axis=1)
    lo, hi = np.quantile(boot, [alpha / 2.0, 1.0 - alpha / 2.0])
    return {
        "n": n,
        "mean_diff": float(diffs.mean()),
        "ci_low": float(lo),
        "ci_high": float(hi),
        "n_a_gt_b": int(np.sum(diffs > 0)),
        "n_a_lt_b": int(np.sum(diffs < 0)),
        "n_equal": int(np.sum(diffs == 0)),
    }


def _http_json(
    url: str,
    *,
    body: dict[str, Any] | None = None,
    timeout: float = 120.0,
) -> dict[str, Any]:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"} if body is not None else {},
        method="POST" if body is not None else "GET",
    )
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(req, timeout=timeout) as resp:
        return json.load(resp)


def load_native_bundle(bundle_dir: Path) -> dict[str, Any]:
    metadata = json.loads((bundle_dir / "metadata.json").read_text(encoding="utf-8"))
    raw_genes = json.loads((bundle_dir / "genes.json").read_text(encoding="utf-8"))
    genes = [str(g) for g in raw_genes]
    conditions = pd.read_parquet(bundle_dir / "conditions.parquet")
    with np.load(bundle_dir / "arrays.npz") as arrays:
        payload = {k: arrays[k] for k in arrays.files}
    return {
        "dir": bundle_dir,
        "metadata": metadata,
        "genes": genes,
        "conditions": conditions,
        "condition_ids": conditions["condition_id"].astype(str).tolist(),
        "arrays": payload,
    }


def check_cache_and_prompts(
    args: argparse.Namespace,
    *,
    bundle: dict[str, Any],
    records: list[dict[str, Any]],
    raw_cache: bytes,
) -> dict[str, Any]:
    from cellgemma_benchmark import prompts as ref_prompts
    from cellgemma_benchmark import vllm_runner as ref_runner
    from transformers import AutoTokenizer

    gen_path = args.generations
    cond_ids = bundle["condition_ids"]
    conditions = bundle["conditions"]
    keys = [(r["condition_id"], int(r["draw_index"])) for r in records]
    grid_complete = all(
        sorted(d for c, d in keys if c == cid) == list(range(16)) for cid in cond_ids
    )
    cond_index_map = {r["condition_id"]: int(r["condition_index"]) for r in records}
    condition_order_ok = all(
        cond_index_map.get(cid) == i for i, cid in enumerate(cond_ids)
    )
    seed_formula_max100 = all(
        int(r["seed"]) == 1000 + 100 * int(r["condition_index"]) + int(r["draw_index"])
        for r in records
    )
    seed_formula_i16 = all(
        int(r["seed"]) == 1000 + 16 * int(r["condition_index"]) + int(r["draw_index"])
        for r in records
    )

    tokenizer: Any = AutoTokenizer.from_pretrained(args.model_dir)
    if tokenizer is None:
        raise RuntimeError("HF tokenizer failed to load")
    eos_id = int(tokenizer.eos_token_id)
    eot_id = int(tokenizer.convert_tokens_to_ids("<turn|>"))
    eos_count = 0
    length_count = 0
    record_errors: list[Any] = []
    decode_text_mismatches = 0
    stop_inside = 0
    prompt_mismatches = Counter()
    token_lengths: list[int] = []
    t0 = time.time()

    for r in records:
        cid = r["condition_id"]
        d = int(r["draw_index"])
        n_tokens = int(r["n_tokens"])
        if n_tokens != int(r["token_ids_count"]) or n_tokens != len(r["token_ids"]):
            record_errors.append(["n_tokens_vs_token_ids", cid, d])
        if r["text"] != str(r["raw_text"]).strip():
            record_errors.append(["text_strip", cid, d])
        last = int(r["token_ids"][-1]) if r["token_ids"] else None
        if r["finish_reason"] == "eos":
            eos_count += 1
            ok = (
                r["stop_type"] == "eos"
                and bool(r["stopped_by_eos"])
                and bool(r["stopped_eos"])
                and bool(r["stopped_by_stop_token"])
                and not bool(r["stopped_limit"])
                and not bool(r["truncated"])
                and n_tokens < 8192
                and last == eos_id
            )
            if not ok:
                record_errors.append(["eos_fields", cid, d])
            if eos_id in r["token_ids"][:-1]:
                record_errors.append(["eos_inside", cid, d])
        elif r["finish_reason"] == "length":
            length_count += 1
            ok = (
                r["stop_type"] == "limit"
                and not bool(r["stopped_by_eos"])
                and not bool(r["stopped_eos"])
                and not bool(r["stopped_by_stop_token"])
                and bool(r["stopped_limit"])
                and n_tokens == 8192
            )
            if not ok:
                record_errors.append(["length_fields", cid, d])
        else:
            record_errors.append(["unknown_finish_reason", cid, d, r["finish_reason"]])
        if r.get("stopping_word") is not None:
            record_errors.append(["stopping_word_nonnull", cid, d])
        if eot_id in r["token_ids"] or eos_id in r["token_ids"][:-1]:
            stop_inside += 1
        ids = r["token_ids"][:-1] if last == eos_id else r["token_ids"]
        if tokenizer.decode(ids, skip_special_tokens=False).strip() != r["text"].strip():
            decode_text_mismatches += 1

        # Rebuild prompt from reproduction builder and compare stored artifacts.
        cond_idx = int(r["condition_index"])
        row = conditions.iloc[cond_idx]
        mode = str(row["prior_mode"])
        assert mode == "cell"
        ctrl = bundle["arrays"]["sampled_ctrls"][cond_idx, d]
        base = bundle["arrays"]["sampled_baselines"][cond_idx, d]
        raw_prompt = ref_prompts.build_prompt(
            str(row["pert_text"]), bundle["genes"], ctrl, base, mode, top_k_genes=1000
        )
        sent_prompt = ref_runner.wrap_gemma4_user_turn(raw_prompt).removeprefix("<bos>")
        hf_prompt = ref_runner.wrap_gemma4_user_turn(raw_prompt)
        if r["prompt"] != raw_prompt:
            prompt_mismatches["raw_prompt"] += 1
        if r["prompt_sent"] != sent_prompt:
            prompt_mismatches["sent_prompt"] += 1
        if r["prompt_sha256"] != sha256_text(raw_prompt):
            prompt_mismatches["raw_prompt_sha256"] += 1
        if r["prompt_sent_sha256"] != sha256_text(sent_prompt):
            prompt_mismatches["sent_prompt_sha256"] += 1
        if r["hf_full_prompt_sha256"] != sha256_text(hf_prompt):
            prompt_mismatches["hf_full_prompt_sha256"] += 1
        if int(r["prompt_token_count"]) != int(r["llama_tokens_evaluated"]):
            prompt_mismatches["token_count_vs_evaluated"] += 1
        ids_hf = [int(x) for x in tokenizer.encode(hf_prompt, add_special_tokens=False)]
        if len(ids_hf) != int(r["prompt_token_count"]):
            prompt_mismatches["hf_token_count"] += 1
        if not ids_hf or ids_hf[0] != 2 or sum(x == 2 for x in ids_hf) != 1:
            prompt_mismatches["single_bos"] += 1
        if hash_token_ids(ids_hf) != r["prompt_token_ids_sha256"]:
            prompt_mismatches["hf_token_ids_sha256"] += 1
        if r["seed"] != 1000 + 100 * cond_idx + d:
            prompt_mismatches["seed"] += 1
        token_lengths.append(len(ids_hf))

    # Prompt manifest comparison
    manifest_path = args.stack_reports / "norman_both_genes_unseen_prompt_manifest.jsonl"
    manifest_rows: dict[tuple[str, int], dict[str, Any]] = {}
    manifest_meta: dict[str, Any] = {}
    for line in manifest_path.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if row.get("type") == "manifest_metadata":
            manifest_meta = row
        elif row.get("type") == "prompt":
            manifest_rows[(str(row["condition_id"]), int(row["draw_index"]))] = row
    manifest_mismatches = 0
    for r in records:
        m = manifest_rows.get((r["condition_id"], int(r["draw_index"])))
        if (
            not m
            or m.get("raw_prompt_sha256") != r["prompt_sha256"]
            or m.get("llama_prompt_sha256") != r["prompt_sent_sha256"]
            or m.get("hf_prompt_sha256") != r["hf_full_prompt_sha256"]
            or m.get("hf_token_ids_sha256") != r["prompt_token_ids_sha256"]
            or int(m.get("hf_token_count", -1)) != int(r["prompt_token_count"])
            or int(m.get("seed", -1)) != int(r["seed"])
        ):
            manifest_mismatches += 1

    # Live llama.cpp /tokenize re-check if requested (read-only tokenizer endpoint)
    live_tok: dict[str, Any] = {"checked": 0, "total": len(records), "n_mismatches": 0, "mismatches": []}
    if args.llama_tokenize_url:
        t1 = time.time()
        for r in records:
            try:
                payload = _http_json(
                    args.llama_tokenize_url,
                    body={"content": r["prompt_sent"], "add_special": True},
                    timeout=120.0,
                )
                ids = [int(x) for x in payload["tokens"]]
                if (
                    len(ids) != int(r["prompt_token_count"])
                    or hash_token_ids(ids) != r["prompt_token_ids_sha256"]
                ):
                    live_tok["mismatches"].append(
                        {"condition_id": r["condition_id"], "draw_index": r["draw_index"]}
                    )
                live_tok["checked"] += 1
            except Exception as exc:  # noqa: BLE001 - record availability failure
                live_tok["mismatches"].append(
                    {
                        "condition_id": r["condition_id"],
                        "draw_index": r["draw_index"],
                        "error": str(exc),
                    }
                )
                break
        live_tok["n_mismatches"] = len(live_tok["mismatches"])
        live_tok["elapsed_sec"] = round(time.time() - t1, 2)
        live_tok["url"] = args.llama_tokenize_url
    else:
        live_tok["skipped"] = True

    # Bundle manifest recompute and raw-data hashes
    files = {}
    for name in ("metadata.json", "genes.json", "conditions.parquet", "arrays.npz"):
        p = bundle["dir"] / name
        files[name] = {"sha256": sha256_file(p), "size_bytes": p.stat().st_size}
    combined = sha256_text(
        "".join(f"{name}:{info['sha256']}\n" for name, info in sorted(files.items()))
    )
    preflight = json.loads(
        (args.stack_reports / "norman_both_genes_unseen_preflight.json").read_text(
            encoding="utf-8"
        )
    )
    manifest_ok = (
        preflight.get("bundle_manifest", {}).get("combined_sha256") == combined
        and all(
            preflight.get("bundle_manifest", {})
            .get("files", {})
            .get(name, {})
            .get("sha256")
            == info["sha256"]
            for name, info in files.items()
        )
    )
    raw_meta = json.loads(
        (
            DEFAULT_WORK / "decoder_outputs" / "prepared_norman_metadata.json"
        ).read_text(encoding="utf-8")
    )
    split_sha = sha256_file(args.repro_dir / "splits" / "cellgemma_splits.json")
    raw_hashes = {}
    for name, info in raw_meta.get("raw_files", {}).items():
        p = Path(raw_meta["raw_dir"]) / name
        expected = info.get("sha256") if isinstance(info, dict) else info
        actual = sha256_file(p) if p.exists() else None
        raw_hashes[name] = {"exists": p.exists(), "match": actual == expected}
    status = json.loads((args.generations.parent / "main.jsonl.status.json").read_text())
    gen_status = json.loads((args.stack_reports / "generation_status.json").read_text())
    finish_counts = dict(Counter(r["finish_reason"] for r in records))
    stop_counts = dict(Counter(r["stop_type"] for r in records))
    tokens = [int(r["n_tokens"]) for r in records]
    status_matches = (
        gen_status.get("n_records") == len(records)
        and gen_status.get("eos_count") == eos_count
        and gen_status.get("finish_reason_counts") == finish_counts
        and gen_status.get("stop_type_counts") == stop_counts
        and abs(float(gen_status.get("n_tokens_mean", -1)) - float(np.mean(tokens)))
        < 1e-9
        and gen_status.get("n_tokens_max") == max(tokens)
        and gen_status.get("generations_sha256") == sha256_bytes(raw_cache)
    )
    per_cond_status = {
        row["condition_id"]: row for row in gen_status.get("per_condition", [])
    }
    per_cond_ok = True
    for cid in cond_ids:
        rs = [r for r in records if r["condition_id"] == cid]
        row = per_cond_status.get(cid)
        if not row:
            per_cond_ok = False
            break
        if (
            row.get("draws") != sorted(int(r["draw_index"]) for r in rs)
            or row.get("finish_reasons")
            != dict(Counter(r["finish_reason"] for r in rs))
            or abs(
                float(row.get("tokens_mean", -1))
                - float(np.mean([int(r["n_tokens"]) for r in rs]))
            )
            > 1e-9
        ):
            per_cond_ok = False
            break
    times = [str(r["generated_at"]) for r in records]
    return {
        "cache": {
            "path": str(gen_path),
            "bytes": len(raw_cache),
            "sha256": sha256_bytes(raw_cache),
            "n_records": len(records),
            "unique_condition_draw_keys": len(set(keys)),
            "n_conditions": len({c for c, _ in keys}),
            "condition_draw_grid_complete": grid_complete,
            "condition_order_matches_bundle": condition_order_ok,
            "seed_formula": {
                "base_plus_i_max100_M_plus_draw": seed_formula_max100,
                "base_plus_i_16_plus_draw": seed_formula_i16,
                "range": [min(int(r["seed"]) for r in records), max(int(r["seed"]) for r in records)],
                "note": "actual seeds are 1000 + condition_index*max(100,16) + draw; +16 formula does not match",
            },
            "finish_reason_counts": finish_counts,
            "stop_type_counts": stop_counts,
            "eos_count": eos_count,
            "eos_rate": eos_count / len(records),
            "length_count": length_count,
            "length_rate": length_count / len(records),
            "n_tokens_total": int(sum(tokens)),
            "n_tokens_mean": float(np.mean(tokens)),
            "n_tokens_max": int(max(tokens)),
            "n_tokens_min": int(min(tokens)),
            "record_field_errors": record_errors,
            "eos_token_id": eos_id,
            "turn_token_id": eot_id,
            "stop_token_inside_generation_count": stop_inside,
            "decoded_token_ids_text_mismatches": decode_text_mismatches,
            "generated_at_non_decreasing": all(
                times[i] <= times[i + 1] for i in range(len(times) - 1)
            ),
            "generated_at_range": [times[0], times[-1]],
            "elapsed_sec_sum": float(sum(float(r["elapsed_sec"]) for r in records)),
            "runner_elapsed_sec": status.get("run_elapsed_sec"),
            "metadata_uniform": {
                k: sorted({json.dumps(r.get(k), sort_keys=True) for r in records})
                for k in (
                    "dataset",
                    "split",
                    "backend",
                    "llama_url",
                    "llama_binary",
                    "llama_version",
                    "model_dir",
                    "model_revision",
                    "model_path",
                    "model_alias",
                    "model_ftype",
                    "bundle_manifest_sha256",
                    "prior_mode",
                    "task_slot",
                )
            },
            "sampling_uniform": len({json.dumps(r["sampling"], sort_keys=True) for r in records}) == 1,
            "sampling": records[0]["sampling"],
            "server_default_params_uniform": len(
                {json.dumps(r["server_default_params"], sort_keys=True) for r in records}
            )
            == 1,
            "server_default_params": records[0]["server_default_params"],
            "uses_fixed_8120_only": all(
                r["llama_url"] == "http://127.0.0.1:8120"
                and r["sampling"]["min_p"] == 0.0
                and r["sampling"]["samplers"] == ["temperature", "top_k", "top_p"]
                and r["server_default_params"]["min_p"] == 0.0
                and r["server_default_params"]["samplers"]
                == ["temperature", "top_k", "top_p"]
                for r in records
            ),
            "generation_status_report_matches_cache": status_matches,
            "generation_status_per_condition_matches_cache": per_cond_ok,
        },
        "prompts": {
            "rebuilt_with_reproduction_builder": len(records),
            "mismatches": dict(prompt_mismatches),
            "token_length_min": min(token_lengths),
            "token_length_max": max(token_lengths),
            "manifest_meta_matches": (
                manifest_meta.get("items") == len(records)
                and manifest_meta.get("m_use") == 16
                and manifest_meta.get("bundle_manifest_sha256") == combined
            ),
            "manifest_rows": len(manifest_rows),
            "manifest_mismatches": manifest_mismatches,
            "stored_preflight": {
                "selected_prompt_count": preflight.get("selected_prompt_count"),
                "prompt_token_count_min": preflight.get("prompt_token_count_min"),
                "prompt_token_count_max": preflight.get("prompt_token_count_max"),
                "reproduction_prompts_all_equal": preflight.get("reproduction_parity", {})
                .get("prompts", {})
                .get("all_equal"),
                "reproduction_prompts_compared": preflight.get("reproduction_parity", {})
                .get("prompts", {})
                .get("compared"),
                "reproduction_prompts_mismatches": preflight.get("reproduction_parity", {})
                .get("prompts", {})
                .get("n_mismatches"),
                "hf_vs_llama_all_equal": preflight.get("hf_vs_llama_tokenization", {}).get(
                    "all_equal"
                ),
                "hf_vs_llama_compared": preflight.get("hf_vs_llama_tokenization", {}).get(
                    "compared"
                ),
                "hf_vs_llama_mismatches": preflight.get("hf_vs_llama_tokenization", {}).get(
                    "n_mismatches"
                ),
            },
            "live_llama_tokenize": live_tok,
        },
        "bundle": {
            "files": files,
            "combined_sha256": combined,
            "preflight_manifest_matches": manifest_ok,
            "prepared_metadata_split_sha256": raw_meta.get("split_manifest_sha256"),
            "split_manifest_sha256": split_sha,
            "split_manifest_matches": split_sha == raw_meta.get("split_manifest_sha256"),
            "raw_file_hashes": raw_hashes,
            "raw_file_hashes_all_match": all(v["match"] for v in raw_hashes.values()),
            "prior_delta_identical_across_conditions": bool(
                np.all(bundle["arrays"]["prior_delta"] == bundle["arrays"]["prior_delta"][0])
            ),
            "prior_delta_negative_entries": int(
                np.sum(bundle["arrays"]["prior_delta"] < 0)
            ),
            "prior_delta_min": float(np.min(bundle["arrays"]["prior_delta"])),
            "prior_delta_max": float(np.max(bundle["arrays"]["prior_delta"])),
            "expression_arrays_nonnegative": bool(
                all(
                    np.all(bundle["arrays"][k] >= 0)
                    for k in (
                        "true_treated_mean",
                        "true_ctrl_mean",
                        "sampled_ctrls",
                        "sampled_baselines",
                    )
                )
            ),
            "all_arrays_finite": bool(
                all(
                    np.isfinite(bundle["arrays"][k]).all()
                    for k in (
                        "true_treated_mean",
                        "true_ctrl_mean",
                        "prior_delta",
                        "sampled_ctrls",
                        "sampled_baselines",
                    )
                )
            ),
            "baseline_reconstruction_float32_max_abs_diff": float(
                np.max(
                    np.abs(
                        np.maximum(
                            0.0,
                            bundle["arrays"]["sampled_ctrls"]
                            + bundle["arrays"]["prior_delta"][:, None, :],
                        )
                        - bundle["arrays"]["sampled_baselines"]
                    )
                )
            ),
        },
        "elapsed_sec": round(time.time() - t0, 2),
    }


def _load_custom_decoder(
    decoder_dir: Path,
    genes: list[str],
    ExpressionDecoder: Any,
) -> Any:
    from safetensors.torch import load_file

    cfg = json.loads((decoder_dir / "config.json").read_text(encoding="utf-8"))
    md = json.loads((decoder_dir / "mean_delta_global.json").read_text(encoding="utf-8"))
    dgenes = [str(g).upper() for g in md]
    expected = [g.upper() for g in genes]
    if dgenes != expected:
        raise ValueError("Custom decoder gene vocabulary differs from bundle")
    dec = ExpressionDecoder(cfg["input_dim"], cfg["hidden_dims"])
    state = load_file(str(decoder_dir / "model.safetensors"))
    dec.load_state_dict(state, strict=True)
    dec.eval()
    return dec


def score_independently(
    args: argparse.Namespace,
    *,
    bundle: dict[str, Any],
    records_by_key: dict[tuple[str, int], dict[str, Any]],
    report_scores: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    from cellgemma_benchmark import decoder as ref_dec
    from recipes import score_predictions as ref_scorer

    genes = [g.upper() for g in bundle["genes"]]
    gene_to_idx = {g: i for i, g in enumerate(genes)}
    cond_ids = bundle["condition_ids"]
    conditions = bundle["conditions"]
    arrays = bundle["arrays"]
    true_t = arrays["true_treated_mean"].astype(np.float64)
    true_c = arrays["true_ctrl_mean"].astype(np.float64)
    prior_delta = arrays["prior_delta"].astype(np.float64)
    sampled_ctrls = arrays["sampled_ctrls"]
    sampled_bases = arrays["sampled_baselines"]
    top20 = arrays["top20_deg_idx"].astype(np.int64)

    official_decoder, official_genes, _ = ref_dec.load_decoder(
        args.model_dir, "norman"
    )
    if official_genes != genes:
        raise ValueError("Official decoder genes differ from bundle")
    custom_decoder = _load_custom_decoder(
        args.custom_seed0, bundle["genes"], ref_dec.ExpressionDecoder
    )
    decoders = {"official": official_decoder, "custom": custom_decoder}
    saved_preds_root = (
        args.work
        / "stack"
        / "outputs"
        / "norman_both_genes_unseen"
        / "predictions"
    )

    means: dict[str, Any] = {}
    per_condition_all: dict[str, list[dict[str, Any]]] = {}
    predictions_out: dict[str, np.ndarray] = {}
    maxdiff_score: dict[str, float] = {}
    maxdiff_pred_array: dict[str, float] = {}
    maxdiff_ci: dict[str, float] = {}
    maxdiff_mcurve_ci: dict[str, float] = {}
    maxdiff_repro: dict[str, float] = {}
    mcurve_means: dict[str, Any] = {}
    mcurve_full: dict[str, Any] = {}
    ci_keys = [
        "cg_pop",
        "cg_paired",
        "prior_pop",
        "prior_paired",
        "prior_delta",
        "ms_raw",
        "ms_paired",
        "ms_paired_bundle",
        "r2_20_cod_direct",
        "r2_20_pearson",
        "wrong_sign_frac",
        "duplicate_frac",
        "eos_rate",
        "mean_tokens",
        "max_tokens",
    ]
    repro_keys = [
        "n",
        "cg_pop",
        "cg_paired",
        "prior_pop",
        "prior_paired",
        "ms_raw",
        "ms_paired",
        "ub_sh",
        "ub_hvf",
        "ub_hvf_ic",
        "r2_20_cod_direct",
        "r2_20_pearson",
        "dir_match_100",
    ]

    for label, dec in decoders.items():
        for mode in ("official", "dedup"):
            t0 = time.time()
            rows: list[dict[str, Any]] = []
            preds = np.empty((len(cond_ids), 16, len(genes)), dtype=np.float32)
            for i, cid in enumerate(cond_ids):
                ctrl = sampled_ctrls[i].astype(np.float32)
                base = sampled_bases[i].astype(np.float32)
                mu_t = true_t[i]
                mu_c = true_c[i]
                true_delta = mu_t - mu_c
                ws_vals: list[float] = []
                dup_vals: list[float] = []
                eos_vals: list[float] = []
                token_vals: list[float] = []
                for d in range(16):
                    rec = records_by_key[(cid, d)]
                    rr = ref_dec.reconstruct_expression(
                        rec["text"],
                        gene_to_idx,
                        ctrl[d],
                        base[d],
                        dec,
                        2,
                        mode=mode,
                    )
                    preds[i, d] = rr.pred_expr.astype(np.float32)
                    ws_vals.append(float(rr.wrong_sign_frac))
                    dup_vals.append(float(rr.duplicate_frac))
                    eos_vals.append(1.0 if rec.get("stopped_by_eos") else 0.0)
                    token_vals.append(float(rec["n_tokens"]))
                pd_f = preds[i].astype(np.float64)
                pred_pop = pd_f.mean(axis=0)
                cg_pop = pearson(pred_pop - mu_c, true_delta)
                cg_paired = pearson(
                    (pd_f - ctrl.astype(np.float64)).mean(axis=0), true_delta
                )
                prior_paired = pearson(
                    (base.astype(np.float64) - ctrl.astype(np.float64)).mean(axis=0),
                    true_delta,
                )
                prior_d = pearson(prior_delta[i], true_delta)
                ms_paired = pearson(
                    np.maximum(0.0, mu_c + prior_delta[i]) - mu_c, true_delta
                )
                idx20 = top20[i]
                yt = mu_t[idx20]
                yp = pred_pop[idx20]
                ss_res = float(np.sum((yt - yp) ** 2))
                ss_tot = float(np.sum((yt - yt.mean()) ** 2))
                cod20 = 1.0 - ss_res / ss_tot if ss_tot >= 1e-12 else 0.0
                r20 = pearson(yp, yt)
                idx100 = np.argsort(np.abs(true_delta))[::-1][: min(100, len(true_delta))]
                nz = true_delta[idx100] != 0.0
                dir100 = float(
                    np.mean(
                        np.sign((pred_pop - mu_c)[idx100][nz])
                        == np.sign(true_delta[idx100][nz])
                    )
                )
                m_curve = {}
                m_curve_pop = {}
                for m in range(1, 17):
                    m_curve[m] = pearson(
                        (pd_f[:m] - ctrl.astype(np.float64)[:m]).mean(axis=0),
                        true_delta,
                    )
                    m_curve_pop[m] = pearson(pd_f[:m].mean(axis=0) - mu_c, true_delta)
                rows.append(
                    {
                        "condition_id": cid,
                        "cg_pop": cg_pop,
                        "cg_paired": cg_paired,
                        "prior_pop": pearson(
                            base.astype(np.float64).mean(axis=0) - mu_c, true_delta
                        ),
                        "prior_paired": prior_paired,
                        "prior_delta": prior_d,
                        "ms_raw": prior_d,
                        "ms_paired": ms_paired,
                        "ms_paired_bundle": float(conditions.iloc[i]["ms_paired"]),
                        "r2_20_cod_direct": cod20,
                        "r2_20_pearson": r20 * r20,
                        "dir_match_100": dir100,
                        "wrong_sign_frac": float(np.mean(ws_vals)),
                        "duplicate_frac": float(np.mean(dup_vals)),
                        "eos_rate": float(np.mean(eos_vals)),
                        "mean_tokens": float(np.mean(token_vals)),
                        "max_tokens": float(np.max(token_vals)),
                        "m_curve": m_curve,
                        "m_curve_pop": m_curve_pop,
                    }
                )
            summary: dict[str, Any] = {}
            sem: dict[str, float] = {}
            for key in SCORE_KEYS:
                vals = [float(r[key]) for r in rows]
                summary[key] = float(np.mean(vals))
                sem[f"{key}_sem"] = (
                    float(np.std(vals, ddof=1) / math.sqrt(len(vals)))
                    if len(vals) > 1
                    else 0.0
                )
            summary.update(sem)
            summary["n"] = len(rows)
            summary["m_curve"] = {
                str(m): {
                    "mean": float(np.mean([r["m_curve"][m] for r in rows])),
                    "sem": float(
                        np.std([r["m_curve"][m] for r in rows], ddof=1)
                        / math.sqrt(len(rows))
                    ),
                }
                for m in (1, 2, 4, 8, 16)
            }
            summary["m_curve_pop"] = {
                str(m): {
                    "mean": float(np.mean([r["m_curve_pop"][m] for r in rows])),
                    "sem": float(
                        np.std([r["m_curve_pop"][m] for r in rows], ddof=1)
                        / math.sqrt(len(rows))
                    ),
                }
                for m in (1, 2, 4, 8, 16)
            }
            maxdiff_score[f"{label}/{mode}"] = 0.0
            for key in SCORE_KEYS:
                if key in report_scores[label][mode]:
                    maxdiff_score[f"{label}/{mode}"] = max(
                        maxdiff_score[f"{label}/{mode}"],
                        abs(summary[key] - float(report_scores[label][mode][key])),
                    )
            # CI parity
            md_ci = 0.0
            md_mc_ci = 0.0
            for key in ci_keys:
                if key not in report_scores[label][mode].get("bootstrap_ci", {}):
                    continue
                ci = bootstrap_mean([float(r[key]) for r in rows])
                ref_ci = report_scores[label][mode]["bootstrap_ci"][key]
                for kk in ("mean", "sem", "ci_low", "ci_high"):
                    md_ci = max(md_ci, abs(ci[kk] - float(ref_ci[kk])))
            for curve_key in ("m_curve", "m_curve_pop"):
                for m in (1, 2, 4, 8, 16):
                    ci = bootstrap_mean([float(r[curve_key][m]) for r in rows])
                    ref_ci = report_scores[label][mode]["m_curve_ci"][curve_key][str(m)]
                    for kk in ("mean", "sem", "ci_low", "ci_high"):
                        md_mc_ci = max(md_mc_ci, abs(ci[kk] - float(ref_ci[kk])))
            maxdiff_ci[f"{label}/{mode}"] = md_ci
            maxdiff_mcurve_ci[f"{label}/{mode}"] = md_mc_ci

            # Compare saved prediction arrays (stack output) with independent decode.
            pred_path = (
                saved_preds_root
                / label
                / mode
                / "norman"
                / "both_genes_unseen"
                / "predictions.npz"
            )
            with np.load(pred_path) as pred_data:
                saved_ids = pred_data["condition_ids"].astype(str).tolist()
                saved_expr = pred_data["pred_exprs"].astype(np.float32)
            if saved_ids != cond_ids:
                maxdiff_pred_array[f"{label}/{mode}"] = float("inf")
            else:
                maxdiff_pred_array[f"{label}/{mode}"] = float(
                    np.max(np.abs(saved_expr - preds))
                )

            # Reproduction score_setting parity on the saved stack predictions.
            repro_row = ref_scorer.score_setting(
                args.bundle_dir, pred_path.parent, allow_partial=False
            )
            md_repro = 0.0
            for key in repro_keys:
                if key in report_scores[label][mode] and key in repro_row:
                    md_repro = max(
                        md_repro,
                        abs(
                            float(report_scores[label][mode][key])
                            - float(repro_row[key])
                        ),
                    )
            maxdiff_repro[f"{label}/{mode}"] = md_repro

            means[f"{label}/{mode}"] = summary
            per_condition_all[f"{label}/{mode}"] = rows
            predictions_out[f"{label}/{mode}"] = preds
            mcurve_means[f"{label}/{mode}"] = {
                "paired": {str(m): summary["m_curve"][str(m)]["mean"] for m in (1, 2, 4, 8, 16)},
                "pop": {str(m): summary["m_curve_pop"][str(m)]["mean"] for m in (1, 2, 4, 8, 16)},
            }
            mcurve_full[f"{label}/{mode}"] = {
                "paired": {
                    str(m): float(np.mean([r["m_curve"][m] for r in rows]))
                    for m in range(1, 17)
                },
                "pop": {
                    str(m): float(np.mean([r["m_curve_pop"][m] for r in rows]))
                    for m in range(1, 17)
                },
            }
            print(
                f"[audit-score] {label}/{mode} pop={summary['cg_pop']:.9f} "
                f"pair={summary['cg_paired']:.9f} ws={summary['wrong_sign_frac']:.6f} "
                f"elapsed={time.time() - t0:.1f}s",
                flush=True,
            )

    # Paired official - custom comparisons and CI parity.
    paired: dict[str, Any] = {}
    maxdiff_paired = {}
    for mode in ("official", "dedup"):
        o_rows = per_condition_all[f"official/{mode}"]
        c_rows = per_condition_all[f"custom/{mode}"]
        mode_out: dict[str, Any] = {}
        md = 0.0
        for key in (
            "cg_pop",
            "cg_paired",
            "r2_20_cod_direct",
            "r2_20_pearson",
            "wrong_sign_frac",
            "dir_match_100",
        ):
            pb = paired_bootstrap(
                [float(r[key]) for r in o_rows], [float(r[key]) for r in c_rows]
            )
            ref_p = report_scores["comparisons"][mode]["metrics"][key]
            for kk in ("mean_diff", "ci_low", "ci_high"):
                md = max(md, abs(pb[kk] - float(ref_p[kk])))
            for kk in ("n_a_gt_b", "n_a_lt_b"):
                if pb[kk] != int(ref_p[kk]):
                    md = float("inf")
            mode_out[key] = {
                "official_mean": float(np.mean([float(r[key]) for r in o_rows])),
                "custom_mean": float(np.mean([float(r[key]) for r in c_rows])),
                "official_minus_custom": pb["mean_diff"],
                "ci_low": pb["ci_low"],
                "ci_high": pb["ci_high"],
                "ci_nominal": [float(ref_p["ci_low"]), float(ref_p["ci_high"])],
                "n_a_gt_b": pb["n_a_gt_b"],
                "n_a_lt_b": pb["n_a_lt_b"],
                "n": pb["n"],
            }
        paired[mode] = mode_out
        maxdiff_paired[mode] = md

    # Compare per-condition CSV and M-curve CSV files in reports.
    pc_path = args.stack_reports / "norman_both_genes_unseen_per_condition.csv"
    maxdiff_csv_pc = 0.0
    with pc_path.open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            key = f"{row['decoder']}/{row['mode']}"
            if key not in per_condition_all:
                continue
            match = next(
                r
                for r in per_condition_all[key]
                if r["condition_id"] == row["condition_id"]
            )
            for k in SCORE_KEYS:
                if k in row and row[k] != "":
                    maxdiff_csv_pc = max(
                        maxdiff_csv_pc, abs(float(row[k]) - float(match[k]))
                    )
    mc_path = args.stack_reports / "norman_both_genes_unseen_m_curve.csv"
    maxdiff_csv_mc = 0.0
    with mc_path.open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            key = f"{row['decoder']}/{row['mode']}"
            curve = "paired" if row["curve"] == "m_curve" else "pop"
            val = mcurve_means[key][curve].get(row["m"])
            if val is not None:
                maxdiff_csv_mc = max(maxdiff_csv_mc, abs(float(row["mean"]) - val))
    metrics_csv_diff = 0.0
    with (args.stack_reports / "norman_both_genes_unseen_metrics_table.csv").open(
        encoding="utf-8"
    ) as f:
        for row in csv.DictReader(f):
            s = means[f"{row['decoder']}/{row['mode']}"]
            if row["metric"] in s:
                metrics_csv_diff = max(
                    metrics_csv_diff,
                    abs(float(row["mean"]) - float(s[row["metric"]])),
                )
                metrics_csv_diff = max(
                    metrics_csv_diff,
                    abs(float(row["sem"]) - float(s[f"{row['metric']}_sem"])),
                )

    # Optional seed sensitivity across asym_a50 seeds.
    seed_sensitivity: dict[str, Any] = {}
    if not args.skip_custom_seed_check and args.custom_seed_root.exists():
        for seed in range(5):
            seed_dir = args.custom_seed_root / f"per_pb_cap150_ot_zeroup_seed{seed}"
            if not seed_dir.exists():
                continue
            dec = _load_custom_decoder(
                seed_dir, bundle["genes"], ref_dec.ExpressionDecoder
            )
            seed_row: dict[str, Any] = {}
            for mode in ("official", "dedup"):
                pops, pairs, ws, dup = [], [], [], []
                for i, cid in enumerate(cond_ids):
                    ctrl = sampled_ctrls[i].astype(np.float32)
                    base = sampled_bases[i].astype(np.float32)
                    preds = np.empty((16, len(genes)), dtype=np.float32)
                    w_vals, du_vals = [], []
                    for d in range(16):
                        rec = records_by_key[(cid, d)]
                        rr = ref_dec.reconstruct_expression(
                            rec["text"],
                            gene_to_idx,
                            ctrl[d],
                            base[d],
                            dec,
                            2,
                            mode=mode,
                        )
                        preds[d] = rr.pred_expr.astype(np.float32)
                        w_vals.append(float(rr.wrong_sign_frac))
                        du_vals.append(float(rr.duplicate_frac))
                    td = true_t[i] - true_c[i]
                    pd_f = preds.astype(np.float64)
                    pops.append(pearson(pd_f.mean(axis=0) - true_c[i], td))
                    pairs.append(
                        pearson(
                            (pd_f - ctrl.astype(np.float64)).mean(axis=0), td
                        )
                    )
                    ws.append(float(np.mean(w_vals)))
                    dup.append(float(np.mean(du_vals)))
                seed_row[mode] = {
                    "cg_pop": float(np.mean(pops)),
                    "cg_paired": float(np.mean(pairs)),
                    "wrong_sign_frac": float(np.mean(ws)),
                    "duplicate_frac": float(np.mean(dup)),
                }
            seed_sensitivity[str(seed)] = seed_row
        print(
            f"[audit-score] seed sensitivity: {len(seed_sensitivity)} seeds",
            flush=True,
        )

    return (
        {
            "means": means,
            "max_abs_diff_vs_report_scores_json": maxdiff_score,
            "max_abs_diff_vs_saved_prediction_arrays": maxdiff_pred_array,
            "max_abs_diff_vs_reported_bootstrap_ci": maxdiff_ci,
            "max_abs_diff_vs_reported_mcurve_ci": maxdiff_mcurve_ci,
            "reproduction_score_setting_max_abs_diff": maxdiff_repro,
            "paired_official_minus_custom": paired,
            "max_abs_diff_paired_vs_report": maxdiff_paired,
            "max_abs_diff_vs_per_condition_csv": maxdiff_csv_pc,
            "max_abs_diff_vs_m_curve_csv": maxdiff_csv_mc,
            "max_abs_diff_vs_metrics_table_csv": metrics_csv_diff,
            "m_curve": {
                "definition": (
                    "first M draws by draw_index 0..M-1; paired = corr(mean_m(pred_m - "
                    "ctrl_m), true_delta); pop = corr(mean_m(pred_m) - mu_ctrl, true_delta)"
                ),
                "reported_grid": [1, 2, 4, 8, 16],
                "grid_means": mcurve_means,
                "full_M_1_to_16_means": mcurve_full,
            },
            "custom_asym_a50_seed_sensitivity": seed_sensitivity,
        },
        predictions_out,
    )


def check_baselines(
    args: argparse.Namespace,
    *,
    bundle: dict[str, Any],
    report_baselines: dict[str, Any],
) -> dict[str, Any]:
    from cellgemma_benchmark.specs import PAPER_TABLE_A9

    arrays = bundle["arrays"]
    true_t = arrays["true_treated_mean"].astype(np.float64)
    true_c = arrays["true_ctrl_mean"].astype(np.float64)
    prior_delta = arrays["prior_delta"].astype(np.float64)
    ctrls = arrays["sampled_ctrls"].astype(np.float64)
    bases = arrays["sampled_baselines"].astype(np.float64)
    pp, pr, pdv, msp = [], [], [], []
    for i in range(len(bundle["condition_ids"])):
        td = true_t[i] - true_c[i]
        pp.append(pearson(bases[i].mean(axis=0) - true_c[i], td))
        pr.append(pearson((bases[i] - ctrls[i]).mean(axis=0), td))
        pdv.append(pearson(prior_delta[i], td))
        msp.append(
            pearson(np.maximum(0.0, true_c[i] + prior_delta[i]) - true_c[i], td)
        )
    cond = bundle["conditions"]
    ours = {
        "prior_pop_m16": float(np.mean(pp)),
        "prior_pop_m16_sem": float(np.std(pp, ddof=1) / math.sqrt(len(pp))),
        "prior_paired_m16": float(np.mean(pr)),
        "prior_paired_m16_sem": float(np.std(pr, ddof=1) / math.sqrt(len(pr))),
        "prior_delta": float(np.mean(pdv)),
        "prior_delta_sem": float(np.std(pdv, ddof=1) / math.sqrt(len(pdv))),
        "ms_raw": float(np.mean(pdv)),
        "ms_paired_mu_clamp": float(np.mean(msp)),
        "ms_paired_mu_clamp_sem": float(np.std(msp, ddof=1) / math.sqrt(len(msp))),
        "ms_paired_bundle_all_ctrl_pbs": float(cond["ms_paired"].mean()),
        "ub_sh_bundle": float(cond["ub_sh"].mean()),
        "ub_hvf_bundle": float(cond["ub_hvf"].mean()),
        "ub_hvf_ic_bundle": float(cond["ub_hvf_ic"].mean()),
    }
    paper = PAPER_TABLE_A9[("norman", "both_genes_unseen")]
    results_row = None
    for line in (args.repro_dir / "recipes" / "RESULTS.md").read_text(
        encoding="utf-8"
    ).splitlines():
        if "`norman`" in line and "`both_genes_unseen`" in line:
            results_row = line.strip()
            break
    report_map = {
        "prior_pop_m16": "prior_pop_m16",
        "prior_paired_m16": "prior_paired_m16",
        "prior_delta": "prior_delta",
        "ms_paired_mu_clamp": "ms_paired_mu_clamp",
        "ms_paired_bundle_all_ctrl_pbs": "ms_paired_bundle_all_ctrl_pbs",
        "ub_sh_bundle": "bundle_ub_sh",
        "ub_hvf_bundle": "bundle_ub_hvf",
    }
    report_diffs = {}
    for our_key, report_key in report_map.items():
        val = report_baselines.get(report_key)
        if isinstance(val, dict):
            val = val.get("mean")
        if val is not None:
            report_diffs[our_key] = abs(float(ours[our_key]) - float(val))
    return {
        "independent_bundle_baselines": ours,
        "report_baselines_match": report_diffs,
        "paper_table_a9": {
            "cg": paper.cg,
            "cg_sem": paper.cg_sem,
            "ms": paper.ms,
            "ub": paper.ub,
            "confidence_tier": paper.confidence_tier,
        },
        "results_md_row": results_row,
    }


def check_sampler_and_precision(
    args: argparse.Namespace,
    *,
    records_by_key: dict[tuple[str, int], dict[str, Any]],
) -> dict[str, Any]:
    sampler = json.loads(
        (args.stack_reports / "sampler_verification.json").read_text(encoding="utf-8")
    )
    ovf = sampler["old_vs_fixed"]
    per_seed = []
    for row in ovf["per_seed"]:
        a = [int(x) for x in row["old_defaults"]["tokens"]]
        b = [int(x) for x in row["fixed_defaults"]["tokens"]]
        o = [int(x) for x in row["old_with_request_override"]["tokens"]]
        prefix = next(
            (i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b))
        )
        pos = sum(1 for x, y in zip(a, b) if x == y) / max(min(len(a), len(b)), 1)
        per_seed.append(
            {
                "seed": int(row["seed"]),
                "exact_equal": a == b,
                "common_prefix_len": prefix,
                "first_divergence_index": None if a == b else prefix,
                "position_match_fraction": pos,
                "sequence_matcher_ratio": difflib.SequenceMatcher(
                    a=a, b=b, autojunk=False
                ).ratio(),
                "old_override_exact_equal_fixed": o == b,
                "old_settings_min_p": row["old_defaults"]["generation_settings"].get(
                    "min_p"
                ),
                "old_settings_samplers": row["old_defaults"]["generation_settings"].get(
                    "samplers"
                ),
                "fixed_settings_min_p": row["fixed_defaults"]["generation_settings"].get(
                    "min_p"
                ),
                "fixed_settings_samplers": row["fixed_defaults"][
                    "generation_settings"
                ].get("samplers"),
            }
        )
    contract = sampler["fixed_sampler_contract"]
    t1 = [int(x) for x in contract["top_k_1"]["runs"][0]["tokens"]]
    t64 = [int(x) for x in contract["top_k_64"]["runs"][0]["tokens"]]
    contract_summary = {
        "top_k_1_repeat_identical": bool(contract["top_k_1"]["repeat_identical"]),
        "top_k_64_repeat_identical": bool(contract["top_k_64"]["repeat_identical"]),
        "top_k_1_vs_64_different": t1 != t64,
        "top_k_1_vs_64_first_divergence": next(
            (i for i, (x, y) in enumerate(zip(t1, t64)) if x != y),
            min(len(t1), len(t64)),
        ),
        "top_k_1_vs_64_position_match": sum(1 for x, y in zip(t1, t64) if x == y)
        / max(min(len(t1), len(t64)), 1),
        "top_k_1_settings": {
            "min_p": contract["top_k_1"].get("settings_min_p"),
            "samplers": contract["top_k_1"].get("settings_samplers"),
        },
        "top_k_64_settings": {
            "min_p": contract["top_k_64"].get("settings_min_p"),
            "samplers": contract["top_k_64"].get("settings_samplers"),
        },
    }
    bif = sampler["bifrost_passthrough"]
    bifrost_summary = {}
    for key in ("without_header", "with_header"):
        bifrost_summary[key] = {}
        for topk in ("top_k_1", "top_k_64"):
            runs = bif[key][topk]["runs"]
            texts = [r.get("text", "") for r in runs]
            bifrost_summary[key][topk] = {
                "http_statuses": bif[key][topk]["http_statuses"],
                "repeat_identical_text": texts[0] == texts[1],
                "n_runs": len(runs),
            }
        bifrost_summary[key]["top_k1_vs_64_identical"] = bif[key].get(
            "top_k1_vs_top_k64_identical"
        )

    q8 = json.loads(
        (
            args.work / "stack" / "evidence" / "bf16_smoke_q8.json"
        ).read_text(encoding="utf-8")
    )
    bf = json.loads(
        (args.work / "stack" / "evidence" / "bf16_smoke.json").read_text(
            encoding="utf-8"
        )
    )
    q8_tokens = [int(x) for x in q8["greedy"]["tokens"]]
    bf_tokens = [int(x) for x in bf["greedy"]["tokens"]]
    prefix = next(
        (i for i, (x, y) in enumerate(zip(q8_tokens, bf_tokens)) if x != y),
        min(len(q8_tokens), len(bf_tokens)),
    )
    pos = sum(1 for x, y in zip(q8_tokens, bf_tokens) if x == y) / max(
        min(len(q8_tokens), len(bf_tokens)), 1
    )
    ratio = difflib.SequenceMatcher(
        a=q8_tokens, b=bf_tokens, autojunk=False
    ).ratio()
    rec = records_by_key[("norman|K562|CBL+PTPN12", 0)]
    q8_prompt_ids = [int(x) for x in q8["greedy"]["prompt_token_ids"]]
    precision_compact = json.loads(
        (args.stack_reports / "precision_smoke_q8_vs_bf16.json").read_text(
            encoding="utf-8"
        )
    )
    smoke_ev = json.loads(
        (args.stack_reports / "smoke_evidence.json").read_text(encoding="utf-8")
    )

    live_probe: dict[str, Any] = {}
    for name, url in (
        ("old_8090_props", "http://127.0.0.1:8090/props"),
        ("fixed_8120_props", "http://127.0.0.1:8120/props"),
        ("bifrost_8081_health", "http://127.0.0.1:8081/health"),
    ):
        try:
            payload = _http_json(url, timeout=3.0)
            if name.startswith(("old", "fixed")):
                params = (
                    payload.get("default_generation_settings", {}).get("params", {})
                )
                live_probe[name] = {
                    "reachable": True,
                    "min_p": params.get("min_p"),
                    "samplers": params.get("samplers"),
                    "model_ftype": payload.get("model_ftype"),
                    "model_alias": payload.get("model_alias"),
                }
            else:
                live_probe[name] = {"reachable": True, "status": payload.get("status")}
        except Exception as exc:  # noqa: BLE001 - optional live confirmation
            live_probe[name] = {"reachable": False, "error": str(exc)[:200]}

    sampler_checks = {
        "exact_equal_seeds_recomputed": sum(
            1 for x in per_seed if x["exact_equal"]
        ),
        "mean_position_match_recomputed": float(
            np.mean([x["position_match_fraction"] for x in per_seed])
        ),
        "mean_sequence_ratio_recomputed": float(
            np.mean([x["sequence_matcher_ratio"] for x in per_seed])
        ),
        "old_override_matches_fixed_recomputed": sum(
            1 for x in per_seed if x["old_override_exact_equal_fixed"]
        ),
        "report_summary": ovf["summary"],
        "per_seed": per_seed,
        "fixed_contract": contract_summary,
        "bifrost": bifrost_summary,
        "live_probe": live_probe,
    }
    precision = {
        "q8_prompt_matches_cache_prompt_ids": len(q8_prompt_ids)
        == int(rec["prompt_token_count"])
        and hash_token_ids(q8_prompt_ids) == rec["prompt_token_ids_sha256"],
        "bf16_prompt_matches_cache_prompt_sha": bf["prompt_sha256"]
        == rec["prompt_sha256"]
        and bf["hf_full_prompt_sha256"] == rec["hf_full_prompt_sha256"],
        "q8_greedy_tokens": len(q8_tokens),
        "bf16_greedy_tokens": len(bf_tokens),
        "q8_elapsed_sec": q8["greedy"]["elapsed_sec"],
        "bf16_elapsed_sec": bf["greedy"]["elapsed_sec"],
        "bf16_load_sec": bf.get("load_sec"),
        "bf16_device": bf.get("device"),
        "bf16_param_dtype": bf.get("param_dtype"),
        "bf16_gpu_mem_allocated_gb": bf.get("gpu_mem_allocated_gb"),
        "q8_greedy_settings": q8["greedy"]["generation_settings"],
        "bf16_greedy_setting": "do_sample=False in scripts/bf16_smoke.py (Transformers BF16 path)",
        "recomputed_greedy_comparison": {
            "exact_equal": q8_tokens == bf_tokens,
            "common_prefix_len": prefix,
            "first_divergence_index": None if q8_tokens == bf_tokens else prefix,
            "position_match_fraction": pos,
            "sequence_matcher_ratio": ratio,
        },
        "stored_greedy_comparison": {
            k: bf["q8_vs_bf16_greedy"][k]
            for k in (
                "exact_equal",
                "common_prefix_len",
                "first_divergence_index",
                "position_match_fraction",
                "sequence_matcher_ratio",
            )
        },
        "precision_compact_matches_raw": {
            "greedy_tokens": precision_compact["q8_0_llama_cpp"]["greedy_tokens"] == len(q8_tokens),
            "elapsed_sec": precision_compact["q8_0_llama_cpp"]["greedy_elapsed_sec"] == q8["greedy"]["elapsed_sec"],
            "prefix": precision_compact["greedy_comparison"]["common_prefix_len"] == prefix,
            "position_match": precision_compact["greedy_comparison"]["position_match_fraction"] == pos,
        },
        "q8_head_snippet_chars": len(str(precision_compact["q8_0_llama_cpp"]["greedy_text_head"])),
        "q8_head_snippet_120chars": str(
            precision_compact["q8_0_llama_cpp"]["greedy_text_head"]
        )[:120],
        "q8_report_head_ends_with_dangling_plus": str(
            precision_compact["q8_0_llama_cpp"]["greedy_text_head"]
        )[:120].endswith("+"),
        "precision_json_head_chars": 300,
        "precision_json_head_truncated_before_token_boundary": not str(
            precision_compact["q8_0_llama_cpp"]["greedy_text_head"]
        ).endswith(" "),
        "smoke_evidence_files_present": sorted(smoke_ev.keys()),
    }
    return {"sampler_bifrost": sampler_checks, "precision_smoke": precision}


def check_report_consistency(
    args: argparse.Namespace,
    *,
    report_scores: dict[str, Any],
    bundle: dict[str, Any],
) -> dict[str, Any]:
    report_path = args.stack_reports / "stack_validation_norman.md"
    text = report_path.read_text(encoding="utf-8")
    mismatches: list[Any] = []
    # Parse section 6 main table, M-curve table, per-condition table, and section 7 table.
    sec6 = text[text.index("## 6. Full M=16 results") : text.index("## 7. Official vs custom decoder comparison")]
    sec7 = text[text.index("## 7. Official vs custom decoder comparison") : text.index("## 8. Scorer and decoder parity validation")]

    def cells_split(line: str) -> list[str]:
        s = line.strip().removeprefix("|").removesuffix("|")
        return [c.strip() for c in s.split(" | ")]

    row_map = {
        "Pop Δ (§M.3 primary)": "cg_pop",
        "Pair Δ": "cg_paired",
        "Prior m16 Pop": "prior_pop",
        "Prior m16 Pair": "prior_paired",
        "Prior Δ": "prior_delta",
        "MS raw (Eq. M.12 computed)": "ms_raw",
        "MS paired (mu clamp)": "ms_paired",
        "MS paired (bundle all-ctrl PBs)": "ms_paired_bundle",
        "UB_sh (bundle)": "ub_sh",
        "UB_hvf (bundle)": "ub_hvf",
        "CoD@20 direct": "r2_20_cod_direct",
        "WS %": "wrong_sign_frac",
        "Duplicate %": "duplicate_frac",
        "EOS/stop %": "eos_rate",
        "Mean tokens": "mean_tokens",
        "Max tokens (per-cond mean)": "max_tokens",
    }

    # Main table: check non-CI rows (cells contain ± and not brackets).
    main_checked = 0
    for line in sec6.splitlines():
        if not line.startswith("| ") or "---" in line:
            continue
        if "±" not in line:
            continue
        cells = cells_split(line)
        if cells[0] not in row_map:
            continue
        key = row_map[cells[0]]
        for cell, (dec, mode) in zip(
            cells[1:5],
            (("official", "official"), ("official", "dedup"), ("custom", "official"), ("custom", "dedup")),
        ):
            # Skip CI table rows that happen to match names.
            if cell.startswith("["):
                continue
            main_checked += 1
            parts = cell.split("±")
            if len(parts) != 2:
                mismatches.append(["main_parse", cells[0], cell])
                continue
            nd = 1 if key in ("mean_tokens", "max_tokens") else 3
            s = report_scores[dec][mode]
            if parts[0].strip() != f"{float(s[key]):.{nd}f}" or parts[1].strip() != f"{float(s[key + '_sem']):.{nd}f}":
                mismatches.append(["main", cells[0], dec, mode, cell])
    # M-curve table
    mcurve_checked = 0
    for line in sec6.splitlines():
        if not line.startswith("| ") or "---" in line:
            continue
        cells = cells_split(line)
        if len(cells) != 7 or "/" not in cells[0]:
            continue
        if "paired" not in cells[1] and "pop" not in cells[1]:
            continue
        dec, mode = [x.strip() for x in cells[0].split("/")]
        curve = "m_curve" if "paired" in cells[1] else "m_curve_pop"
        for m, cell in zip((1, 2, 4, 8, 16), cells[2:]):
            mcurve_checked += 1
            expected = report_scores[dec][mode][curve][str(m)]["mean"]
            if cell != f"{float(expected):.3f}":
                mismatches.append(["mcurve", dec, mode, curve, m, cell, expected])
    # Per-condition table values and raw pipe count.
    cond_checked = 0
    cond_pipe_counts: set[int] = set()
    per_cond_path = args.stack_reports / "norman_both_genes_unseen_per_condition.csv"
    with per_cond_path.open(encoding="utf-8") as f:
        pc_rows = list(csv.DictReader(f))
    pc_map = {
        (r["decoder"], r["mode"], r["condition_id"]): r for r in pc_rows
    }
    for line in sec6.splitlines():
        if line.startswith("| `norman|"):
            cond_pipe_counts.add(line.count("|"))
            cells = cells_split(line)
            cid = cells[0].strip("`")
            off = pc_map[("official", "official", cid)]
            cus = pc_map[("custom", "official", cid)]
            expected = [
                f"{float(off['cg_pop']):.3f}",
                f"{float(off['cg_paired']):.3f}",
                f"{float(off['wrong_sign_frac']):.3f}",
                f"{float(off['eos_rate']):.3f}",
                f"{float(cus['cg_pop']):.3f}",
                f"{float(cus['cg_paired']):.3f}",
                f"{float(cus['wrong_sign_frac']):.3f}",
                f"{float(off['mean_tokens']):.1f}",
            ]
            cond_checked += 1
            if cells[1:] != expected:
                mismatches.append(["per_condition", cid, cells[1:], expected])
    # Paired comparison table in section 7.
    paired_checked = 0
    for line in sec7.splitlines():
        if not line.startswith("| ") or "---" in line:
            continue
        cells = cells_split(line)
        if len(cells) != 7 or cells[0] not in ("official", "dedup"):
            continue
        mode, key = cells[0], cells[1]
        if key not in report_scores["comparisons"][mode]["metrics"]:
            continue
        m = report_scores["comparisons"][mode]["metrics"][key]
        expected = [
            f"{float(m['official_mean']):.3f}",
            f"{float(m['custom_mean']):.3f}",
            f"{float(m['mean_diff']):.3f}",
            f"[{float(m['ci_low']):.3f}, {float(m['ci_high']):.3f}]",
            f"{m['n_a_gt_b']}/{m['n']}",
        ]
        paired_checked += 1
        if cells[2:] != expected:
            mismatches.append(["paired", mode, key, cells[2:], expected])

    report_issues = [
        {
            "severity": "premise_correction",
            "location": "audit task headline / seed schedule (report §9 is correct)",
            "finding": (
                "Cache seeds follow base_seed + condition_index*max(100,M) + draw = "
                "1000 + 100*condition_index + draw, NOT base_seed + condition_index*16 + draw; "
                "the +16 formula matches 0/160 records."
            ),
            "recommendation": "Keep the report's max(100,M) formula; correct any summary that says *16.",
        },
        {
            "severity": "minor_report_wording",
            "location": "stack_validation_norman.md §4.1",
            "finding": (
                "Report says 'all arrays finite/nonnegative'; prior_delta is finite but signed "
                f"({int(np.sum(bundle['arrays']['prior_delta'] < 0))} negative entries, min "
                f"{float(np.min(bundle['arrays']['prior_delta'])):.6f}). Expression/baseline arrays are nonnegative."
            ),
            "recommendation": "Say 'all arrays finite; expression/control/baseline arrays nonnegative; prior_delta signed'.",
        },
        {
            "severity": "minor_report_formatting",
            "location": "stack_validation_norman.md §6.2 per-condition table",
            "finding": (
                "Condition IDs contain unescaped '|' characters inside a GFM table; each row has "
                f"{sorted(cond_pipe_counts)} pipe delimiters (expect 9 cells/10 delimiters), so the table renders with extra columns."
            ),
            "recommendation": "Escape pipes as '\\|' in render_report.py (or use a table-safe condition display) and re-render.",
        },
        {
            "severity": "minor_report_labeling",
            "location": "stack_validation_norman.md §6 and §7 tables",
            "finding": (
                "Rows labelled 'WS %', 'Duplicate %', and 'EOS/stop %' display fractions (e.g. 0.413, "
                "0.069, 0.863), not percentages. Headline prose correctly converts them (41.3%, 6.9%, 86.3%)."
            ),
            "recommendation": "Rename columns to fractions or multiply displayed values by 100 with a % sign.",
        },
        {
            "severity": "minor_report_formatting",
            "location": "stack_validation_norman.md §5.2 and reports/precision_smoke_q8_vs_bf16.json",
            "finding": (
                "Greedy 'head' snippets are sliced mechanically to 120/300 chars without ellipsis; "
                "the Q8 report snippet ends in a dangling '+'. Full 128-token lists are intact in raw evidence and comparison metrics are exact."
            ),
            "recommendation": "Mark snippets as truncated or show complete token lists / first N whole tokens.",
        },
        {
            "severity": "caveat_scope",
            "location": "stack_validation_norman.md §9 precision caveat",
            "finding": (
                "The Q8-vs-BF16 probe is a single-prompt, 128-token greedy comparison (7/128 shared prefix; "
                "position match 0.555). It proves greedy divergence, not distributional metric preservation; "
                "the report's phrase 'top-gene structure and distributional metrics are the meaningful comparison target' "
                "is a hypothesis, not something the smoke measured."
            ),
            "recommendation": "State explicitly that no BF16 score comparison was run on this split; quantify BF16/Pop-Pair gap before interpreting score parity with H100/BF16.",
        },
        {
            "severity": "caveat_omission",
            "location": "stack_validation_norman.md §7/§9",
            "finding": (
                "Custom artifact provenance/selection is not disclosed: it is a locally trained 2,619-parameter MLP "
                "on train-only Norman data (101 train conditions, disjoint from these 10 eval conditions; no test prior/control leakage "
                "in sibling leakage_audit.json), and is one of multiple variants/seeds. Seed0 is not cherry-picked for best "
                "score (5 asym_a50 seeds Pop 0.4445-0.4669, Pair 0.5268-0.5449 official mode; seed0 near low end) but selection still warrants disclosure."
            ),
            "recommendation": "Add artifact provenance/training-data provenance and a seed/variant sensitivity note.",
        },
        {
            "severity": "caveat_omission",
            "location": "stack_validation_norman.md §9",
            "finding": (
                "22/160 (13.75%) generations hit the 8192-token cap and are included in scoring using their partial token lists; "
                "EOS/stop rate is 86.25% vs 86.9% in the H100/BF16 reproduction. EOS/stop and truncation sensitivity is not explicitly caveated."
            ),
            "recommendation": "State that length-capped draws are included as-is and report truncation rate alongside EOS rate; consider truncation sensitivity.",
        },
        {
            "severity": "caveat_clarification",
            "location": "stack_validation_norman.md §4.2",
            "finding": (
                "'parity_diffs max = 6.55e-15' includes the independent direct-formula check; reproduction score_setting vs "
                "bundle prior baselines is exact 0.0 for prior Pop/Pair/Delta. ms_paired_bundle (0.640218, copied from prepared "
                "conditions metadata) is a different definition from reproduction deterministic ms_paired (0.638744)."
            ),
            "recommendation": "Clarify which baseline parity is 0.0 vs direct comparison and mark ms_paired_bundle as builder metadata, not recomputed from bundle arrays.",
        },
        {
            "severity": "caveat_clarification",
            "location": "stack_validation_norman.md §9 M assumption / UB caveat",
            "finding": (
                "Paper text defines pseudobulk counts as M=floor(N_cells/k) per condition (this split n_pb_pert 19-111) and does not state M=16; "
                "M=16 is reproduction-specific. Stored ub_sh=0.696341 vs Paper UB=0.937 (stored ub_hvf=0.919307 is closer) cannot be "
                "reconciled from released code; report's 'different definition/evaluation granularity' is plausible but unverified."
            ),
            "recommendation": "Keep the M=16 assumption explicit (as done) and label UB comparison as unresolved rather than directly comparable.",
        },
        {
            "severity": "note",
            "location": "reports/partial_condition0_m16_{summary,parity}.json",
            "finding": "Preliminary partial-condition artifacts remain in reports/ after complete run; final report no longer uses them, but they add clutter.",
            "recommendation": "Optionally remove stale partial artifacts or label them historical.",
        },
    ]
    return {
        "numeric_table_mismatches": mismatches,
        "main_table_cells_checked": main_checked,
        "m_curve_cells_checked": mcurve_checked,
        "per_condition_rows_checked": cond_checked,
        "paired_rows_checked": paired_checked,
        "condition_row_pipe_counts": sorted(cond_pipe_counts),
        "issues": report_issues,
        "verified_claims": [
            "Headline Pop/Pair/CI/WS/CoD/EOS/mean/max token values verified against independent scoring.",
            "Per-condition and M-curve table numeric values verified (rounding to displayed precision).",
            "Official-vs-custom paired differences, CIs, and win counts verified.",
            "Prompt/reproduction builder parity, HF/llama tokenization parity, bundle hashes, raw file hashes verified.",
            "Sampler contract, old-vs-fixed smoke, Bifrost header passthrough, Q8-vs-BF16 stored token comparison verified from artifacts.",
        ],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", type=Path, default=DEFAULT_WORK)
    parser.add_argument("--repro-dir", type=Path, default=DEFAULT_REPRO)
    parser.add_argument("--stack-reports", type=Path, default=DEFAULT_STACK_REPORTS)
    parser.add_argument("--bundle-dir", type=Path, default=DEFAULT_BUNDLE)
    parser.add_argument("--generations", type=Path, default=DEFAULT_GENERATIONS)
    parser.add_argument("--model-dir", type=str, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--custom-seed0", type=Path, default=DEFAULT_CUSTOM_SEED0)
    parser.add_argument(
        "--custom-seed-root", type=Path, default=DEFAULT_CUSTOM_SEED_ROOT
    )
    parser.add_argument(
        "--llama-tokenize-url",
        type=str,
        default=None,
        help="Optional read-only llama.cpp /tokenize URL to re-check all 160 prompts (e.g. http://127.0.0.1:8090/tokenize).",
    )
    parser.add_argument("--skip-custom-seed-check", action="store_true")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args(argv)
    args.work = args.work_dir
    t0 = time.time()
    sys.dont_write_bytecode = True
    if str(args.repro_dir) not in sys.path:
        sys.path.insert(0, str(args.repro_dir))

    raw_cache = args.generations.read_bytes()
    records = [json.loads(line) for line in raw_cache.splitlines()]
    records_by_key = {
        (str(r["condition_id"]), int(r["draw_index"])): r for r in records
    }
    bundle = load_native_bundle(args.bundle_dir)
    report_scores = json.loads(args.stack_reports.joinpath(
        "norman_both_genes_unseen_scores.json"
    ).read_text(encoding="utf-8"))
    report_baselines = json.loads(
        args.stack_reports.joinpath("norman_both_genes_unseen_baselines.json").read_text(
            encoding="utf-8"
        )
    )
    print("[audit] cache/prompt/bundle checks...", flush=True)
    cache_prompt = check_cache_and_prompts(
        args, bundle=bundle, records=records, raw_cache=raw_cache
    )
    print("[audit] baseline checks...", flush=True)
    baselines = check_baselines(
        args, bundle=bundle, report_baselines=report_baselines
    )
    print("[audit] independent scoring...", flush=True)
    independent_scoring, _ = score_independently(
        args,
        bundle=bundle,
        records_by_key=records_by_key,
        report_scores=report_scores,
    )
    print("[audit] sampler / precision smoke checks...", flush=True)
    sampler_precision = check_sampler_and_precision(
        args, records_by_key=records_by_key
    )
    print("[audit] report consistency checks...", flush=True)
    report_consistency = check_report_consistency(
        args,
        report_scores=report_scores,
        bundle=bundle,
    )

    # Aggregate headline verified values.
    headline = {}
    for key in (
        "official/official",
        "official/dedup",
        "custom/official",
        "custom/dedup",
    ):
        m = independent_scoring["means"][key]
        headline[key] = {
            "cg_pop": m["cg_pop"],
            "cg_pop_sem": m["cg_pop_sem"],
            "cg_pop_ci": [
                report_scores[key.split("/")[0]][key.split("/")[1]]["bootstrap_ci"]["cg_pop"]["ci_low"],
                report_scores[key.split("/")[0]][key.split("/")[1]]["bootstrap_ci"]["cg_pop"]["ci_high"],
            ],
            "cg_paired": m["cg_paired"],
            "cg_paired_sem": m["cg_paired_sem"],
            "cg_paired_ci": [
                report_scores[key.split("/")[0]][key.split("/")[1]]["bootstrap_ci"]["cg_paired"]["ci_low"],
                report_scores[key.split("/")[0]][key.split("/")[1]]["bootstrap_ci"]["cg_paired"]["ci_high"],
            ],
            "r2_20_cod_direct": m["r2_20_cod_direct"],
            "r2_20_cod_direct_ci": [
                report_scores[key.split("/")[0]][key.split("/")[1]]["bootstrap_ci"]["r2_20_cod_direct"]["ci_low"],
                report_scores[key.split("/")[0]][key.split("/")[1]]["bootstrap_ci"]["r2_20_cod_direct"]["ci_high"],
            ],
            "wrong_sign_frac": m["wrong_sign_frac"],
            "duplicate_frac": m["duplicate_frac"],
            "eos_rate": m["eos_rate"],
            "mean_tokens": m["mean_tokens"],
        }
    checks = {
        "cache_160_unique_records": cache_prompt["cache"]["n_records"] == 160
        and cache_prompt["cache"]["unique_condition_draw_keys"] == 160
        and cache_prompt["cache"]["condition_draw_grid_complete"],
        "seeds_follow_reproduction_formula": cache_prompt["cache"]["seed_formula"][
            "base_plus_i_max100_M_plus_draw"
        ]
        and not cache_prompt["cache"]["seed_formula"]["base_plus_i_16_plus_draw"],
        "record_counts_and_stop_fields_consistent": not cache_prompt["cache"][
            "record_field_errors"
        ],
        "generation_status_matches_cache": cache_prompt["cache"][
            "generation_status_report_matches_cache"
        ]
        and cache_prompt["cache"]["generation_status_per_condition_matches_cache"],
        "metadata_fixed_8120_fixed_sampler": cache_prompt["cache"][
            "uses_fixed_8120_only"
        ],
        "all_160_prompts_match_reproduction_builder": not cache_prompt["prompts"][
            "mismatches"
        ],
        "all_160_hf_token_hashes_match": cache_prompt["prompts"]["mismatches"].get(
            "hf_token_ids_sha256", 0
        )
        == 0,
        "llama_tokenization_all_160_parity": (
            cache_prompt["prompts"]["live_llama_tokenize"].get("n_mismatches", 1) == 0
            and cache_prompt["prompts"]["live_llama_tokenize"].get("checked", 0) == 160
        )
        or (
            cache_prompt["prompts"]["live_llama_tokenize"].get("skipped")
            and cache_prompt["prompts"]["stored_preflight"]["hf_vs_llama_all_equal"]
            and cache_prompt["prompts"]["stored_preflight"]["hf_vs_llama_compared"] == 160
        ),
        "bundle_manifest_and_raw_hashes_match": cache_prompt["bundle"][
            "preflight_manifest_matches"
        ]
        and cache_prompt["bundle"]["raw_file_hashes_all_match"]
        and cache_prompt["bundle"]["split_manifest_matches"],
        "baselines_match_reproduction": all(
            v <= 1e-12
            for v in baselines["report_baselines_match"].values()
            if isinstance(v, float) and math.isfinite(v)
        ),
        "independent_scores_match_report": all(
            v == 0.0
            for v in independent_scoring["max_abs_diff_vs_report_scores_json"].values()
        ),
        "independent_prediction_arrays_match_saved": all(
            v == 0.0
            for v in independent_scoring[
                "max_abs_diff_vs_saved_prediction_arrays"
            ].values()
        ),
        "bootstrap_ci_match_report": all(
            v == 0.0
            for v in independent_scoring["max_abs_diff_vs_reported_bootstrap_ci"].values()
        ),
        "paired_ci_match_report": all(
            v == 0.0
            for v in independent_scoring["max_abs_diff_paired_vs_report"].values()
        ),
        "reproduction_score_setting_parity": all(
            v == 0.0
            for v in independent_scoring[
                "reproduction_score_setting_max_abs_diff"
            ].values()
        ),
        "m_curve_parity": independent_scoring["max_abs_diff_vs_m_curve_csv"] == 0.0,
        "sampler_old_vs_fixed_evidence_recomputed": (
            sampler_precision["sampler_bifrost"]["exact_equal_seeds_recomputed"] == 0
            and abs(
                sampler_precision["sampler_bifrost"][
                    "mean_position_match_recomputed"
                ]
                - 0.5208333333333334
            )
            < 1e-12
            and sampler_precision["sampler_bifrost"][
                "old_override_matches_fixed_recomputed"
            ]
            == 3
        ),
        "bifrost_passthrough_evidence_consistent": (
            sampler_precision["sampler_bifrost"]["bifrost"]["without_header"][
                "top_k_1"
            ]["repeat_identical_text"]
            is False
            and sampler_precision["sampler_bifrost"]["bifrost"]["with_header"][
                "top_k_1"
            ]["repeat_identical_text"]
            is True
        ),
        "bf16_greedy_comparison_recomputed": (
            sampler_precision["precision_smoke"]["recomputed_greedy_comparison"]
            == sampler_precision["precision_smoke"]["stored_greedy_comparison"]
        ),
        "report_numeric_tables_match": not report_consistency[
            "numeric_table_mismatches"
        ],
    }
    material_numeric_discrepancies = [
        k for k, v in checks.items() if not v
    ]
    summary = {
        "audit_metadata": {
            "generated_at": utc_now(),
            "script": "scripts/independent_audit_stack_validation.py",
            "base_commit": "1c8e3dd",
            "branch": "audit-stack-validation",
            "worktree": str(Path.cwd()),
            "cpu_only": True,
            "shared_data_read_only": True,
            "live_llama_tokenize_url": args.llama_tokenize_url,
            "elapsed_sec": round(time.time() - t0, 2),
        },
        "verdict": {
            "overall": "PASS_WITH_MINOR_REPORT_ISSUES"
            if not material_numeric_discrepancies
            else "FAIL_CHECKS",
            "material_numeric_discrepancies": material_numeric_discrepancies,
            "statement": (
                "All headline numerical results, cache integrity, prompt/tokenizer hashes, "
                "independent scoring, bootstrap CIs, M-curve, and stored sampler/precision evidence "
                "were independently reproduced to 0.0 difference; report issues are wording/formatting/caveat scope, "
                "plus the audit-premise seed-formula correction (actual stride is max(100,M)=100, not 16)."
            ),
        },
        "headline_verified": headline,
        "headline_counts": {
            "cache_records": cache_prompt["cache"]["n_records"],
            "eos_count": cache_prompt["cache"]["eos_count"],
            "eos_rate": cache_prompt["cache"]["eos_rate"],
            "length_count": cache_prompt["cache"]["length_count"],
            "length_rate": cache_prompt["cache"]["length_rate"],
            "n_tokens_mean": cache_prompt["cache"]["n_tokens_mean"],
            "n_tokens_max": cache_prompt["cache"]["n_tokens_max"],
            "n_tokens_total": cache_prompt["cache"]["n_tokens_total"],
        },
        "checks": checks,
        "cache_prompt_integrity": cache_prompt,
        "baselines": baselines,
        "independent_scoring": independent_scoring,
        "sampler_and_precision": sampler_precision,
        "report_consistency": report_consistency,
        "residual_risks": [
            "Q8_0 llama.cpp headline run vs BF16 paper/H100 reproduction; only a single-prompt 128-token greedy Q8-vs-BF16 probe exists (7/128 shared prefix, position match 0.555), no BF16 score comparison on this split.",
            "M=16 sampled control draws assumption (reproduction-specific; paper uses M=floor(N_cells/k) pseudobulks per condition and does not state M=16).",
            "Only N=10 conditions in this split; all CIs/paired intervals are condition-level percentile bootstraps with wide uncertainty and no multiplicity adjustment; paired differences are exploratory.",
            "22/160 (13.75%) draws are length-capped at 8192 tokens and scored from partial outputs; EOS 86.25% vs 86.9% in H100/BF16 reproduction.",
            "UB_sh=0.696341 vs Paper Table A.9 UB=0.937 (stored UB_hvf=0.919307 closer); unresolved due to different/unreleased evaluation granularity; stored builder UB values not recomputable from bundle arrays.",
            "Custom decoder is a locally trained artifact (one of multiple seeds/variants); seed0 is near low end of 5 asym_a50 seeds, but selection/provenance should be disclosed.",
            "::8120 fixed server was stopped at audit time; fixed-server defaults confirmed from stored preflight/records and live :8090 only for tokenizer/old-defaults probes.",
        ],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[audit] wrote {args.out} elapsed={time.time() - t0:.1f}s")
    print(json.dumps(checks, indent=2))
    return 0 if not material_numeric_discrepancies else 1


if __name__ == "__main__":
    raise SystemExit(main())
