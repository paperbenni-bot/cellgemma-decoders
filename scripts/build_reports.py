#!/usr/bin/env python3
"""Collect machine-readable validation artifacts into the repository ``reports/`` directory."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from cellgemma_stack.bundle import load_bundle
from cellgemma_stack.decoder import load_official_decoder, reconstruct_expression
from cellgemma_stack.prompting import PRIOR_SPECS
from cellgemma_stack.scoring import load_generation_records

DEFAULT_WORK = Path("/home/bioarmbox/stuff/cellgemma-decoders-work")
DEFAULT_MODEL_DIR = "/home/bioarmbox/models/cellgemma/weights"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _copy(src: Path, dst: Path) -> bool:
    if not src.exists():
        return False
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, dst)
    return True


def compact_bf16_evidence(work: Path) -> dict[str, Any] | None:
    p = work / "stack" / "evidence" / "bf16_smoke.json"
    if not p.exists():
        return None
    b = json.loads(p.read_text(encoding="utf-8"))
    q8_path = work / "stack" / "evidence" / "bf16_smoke_q8.json"
    q8 = json.loads(q8_path.read_text(encoding="utf-8")) if q8_path.exists() else {}
    compare = b["q8_vs_bf16_greedy"]
    return {
        "generated_at": b.get("generated_at"),
        "bundle_condition": {
            "condition_id": b.get("prompt_condition_id"),
            "condition_index": b.get("condition_index"),
            "draw_index": b.get("draw_index"),
            "prompt_token_count": b.get("prompt_token_count"),
            "prompt_sha256": b.get("prompt_sha256"),
            "hf_full_prompt_sha256": b.get("hf_full_prompt_sha256"),
        },
        "max_new_tokens": b.get("max_new_tokens"),
        "q8_0_llama_cpp": {
            "backend": "llama.cpp",
            "model_ftype": "Q8_0",
            "greedy_tokens": compare["len_a"],
            "greedy_elapsed_sec": q8.get("greedy", {}).get("elapsed_sec"),
            "greedy_text_head": str(q8.get("greedy", {}).get("content", ""))[:300],
            "greedy_generation_settings": q8.get("greedy", {}).get(
                "generation_settings"
            ),
        },
        "bf16_transformers": {
            "backend": b.get("backend"),
            "precision": b.get("precision"),
            "device": b.get("device"),
            "param_dtype": b.get("param_dtype"),
            "load_sec": b.get("load_sec"),
            "gpu_mem_allocated_gb": b.get("gpu_mem_allocated_gb"),
            "torch_version": b.get("torch_version"),
            "transformers_version": b.get("transformers_version"),
            "greedy_tokens": compare["len_b"],
            "greedy_elapsed_sec": b["greedy"]["elapsed_sec"],
            "greedy_text_head": b["greedy"]["text"][:300],
            "stochastic_m64": (
                {
                    "tokens": len(b["stochastic_m64"]["tokens"]),
                    "elapsed_sec": b["stochastic_m64"]["elapsed_sec"],
                    "tokens_per_sec": b["stochastic_m64"]["tokens_per_sec"],
                    "text_head": b["stochastic_m64"]["text"][:300],
                }
                if b.get("stochastic_m64")
                else None
            ),
        },
        "greedy_comparison": {
            "exact_equal_raw": compare["exact_equal"],
            "common_prefix_len": compare["common_prefix_len"],
            "first_divergence_index": compare["first_divergence_index"],
            "position_match_fraction": compare["position_match_fraction"],
            "sequence_matcher_ratio": compare["sequence_matcher_ratio"],
            "comparison_excluding_stop": compare["comparison_excluding_stop"],
        },
    }


def collect_smoke_evidence(
    work: Path, bundle_dir: Path, model_dir: str
) -> dict[str, Any]:
    gen_dir = work / "stack" / "generations" / "norman_both_genes_unseen"
    out: dict[str, Any] = {}
    bundle = load_bundle(bundle_dir)
    dec = load_official_decoder(model_dir, "norman", expected_genes=bundle.genes)
    g2i = {g: i for i, g in enumerate(bundle.genes)}
    for name in ("smoke_cond0_m1_256.jsonl", "smoke_cond0_m1_8192.jsonl"):
        path = gen_dir / name
        if not path.exists():
            continue
        records = load_generation_records(path)
        rec_rows = []
        for (cid, draw), rec in sorted(records.items()):
            i = next(
                idx
                for idx, c in enumerate(bundle.conditions["condition_id"].astype(str))
                if c == cid
            )
            mode = str(
                bundle.conditions.iloc[i].get("prior_mode")
                or bundle.metadata["prior_mode"]
            )
            slot = PRIOR_SPECS[mode].task_slot
            text = str(rec.get("text", rec.get("raw_text", "")))
            tmp: dict[str, Any] = {
                "condition_id": cid,
                "draw_index": draw,
                "seed": rec.get("seed"),
                "n_tokens": rec.get("n_tokens"),
                "token_ids_count": rec.get("token_ids_count"),
                "finish_reason": rec.get("finish_reason"),
                "stop_type": rec.get("stop_type"),
                "stopping_word": rec.get("stopping_word"),
                "stopped_by_eos": rec.get("stopped_by_eos"),
                "prompt_token_count": rec.get("prompt_token_count"),
                "llama_tokens_evaluated": rec.get("llama_tokens_evaluated"),
                "prompt_sha256": rec.get("prompt_sha256"),
                "prompt_sent_sha256": rec.get("prompt_sent_sha256"),
                "hf_full_prompt_sha256": rec.get("hf_full_prompt_sha256"),
                "timings": rec.get("timings"),
                "elapsed_sec": rec.get("elapsed_sec"),
                "decoder": {},
            }
            for rmode in ("official", "dedup"):
                r = reconstruct_expression(
                    text,
                    g2i,
                    bundle.sampled_ctrls[i, draw],
                    bundle.sampled_baselines[i, draw],
                    dec.decoder,
                    slot,
                    mode=rmode,
                )
                tmp["decoder"][rmode] = {
                    "n_up": r.n_up,
                    "n_dn": r.n_dn,
                    "n_raw_up": r.n_raw_up,
                    "n_raw_dn": r.n_raw_dn,
                    "duplicate_frac": r.duplicate_frac,
                    "wrong_sign_frac": r.wrong_sign_frac,
                    "pred_expr_min": float(np.min(r.pred_expr)),
                    "pred_expr_max": float(np.max(r.pred_expr)),
                }
            rec_rows.append(tmp)
        out[name] = {
            "path": str(path),
            "sha256": _sha256_file(path),
            "records": rec_rows,
        }
    return out


def generation_status(work: Path, bundle_dir: Path, gen_path: Path) -> dict[str, Any]:
    bundle = load_bundle(bundle_dir)
    status: dict[str, Any] = {
        "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "generations_path": str(gen_path),
        "generations_exists": gen_path.exists(),
        "bundle_manifest_sha256": bundle.manifest()["combined_sha256"],
    }
    if not gen_path.exists():
        return status
    recs = load_generation_records(gen_path)
    cond_ids = bundle.conditions["condition_id"].astype(str).tolist()
    per_cond: dict[str, dict[str, Any]] = {
        cid: {"draws": [], "n_tokens": [], "finish_reasons": Counter()}
        for cid in cond_ids
    }
    for (cid, draw), rec in sorted(recs.items()):
        if cid not in per_cond:
            continue
        per_cond[cid]["draws"].append(draw)
        per_cond[cid]["n_tokens"].append(int(rec.get("n_tokens", 0)))
        per_cond[cid]["finish_reasons"][str(rec.get("finish_reason", "unknown"))] += 1
    total_expected = bundle.n_conditions * bundle.m_samples
    per_cond_summary = []
    completed_conditions = 0
    all_tokens: list[int] = []
    finish_all: Counter[str] = Counter()
    stop_type_all: Counter[str] = Counter()
    for cid in cond_ids:
        draws = sorted(per_cond[cid]["draws"])
        toks = per_cond[cid]["n_tokens"]
        all_tokens.extend(toks)
        finish_all.update(per_cond[cid]["finish_reasons"])
        for d in draws:
            rec = recs.get((cid, d))
            if rec:
                stop_type_all[str(rec.get("stop_type", "none"))] += 1
        if len(draws) == bundle.m_samples:
            completed_conditions += 1
        per_cond_summary.append(
            {
                "condition_id": cid,
                "n_draws_completed": len(draws),
                "draws": draws,
                "tokens_total": int(sum(toks)),
                "tokens_mean": float(np.mean(toks)) if toks else None,
                "finish_reasons": dict(per_cond[cid]["finish_reasons"]),
            }
        )
    eos_count = sum(
        1 for rec in recs.values() if bool(rec.get("stopped_by_eos", False))
    )
    status.update(
        {
            "n_records": len(recs),
            "total_expected_draws": total_expected,
            "completed_fraction": len(recs) / total_expected if total_expected else 0.0,
            "conditions_completed": completed_conditions,
            "conditions_expected": bundle.n_conditions,
            "n_tokens_total": int(sum(all_tokens)),
            "n_tokens_mean": float(np.mean(all_tokens)) if all_tokens else None,
            "n_tokens_max": int(max(all_tokens)) if all_tokens else None,
            "eos_count": eos_count,
            "eos_rate": eos_count / len(recs) if recs else 0.0,
            "finish_reason_counts": dict(finish_all),
            "stop_type_counts": dict(stop_type_all),
            "per_condition": per_cond_summary,
            "generations_sha256": _sha256_file(gen_path),
            "generations_size_bytes": gen_path.stat().st_size,
        }
    )
    pid_path = work / "stack" / "logs" / "full_m16.pid"
    if pid_path.exists():
        status["runner_pid"] = pid_path.read_text(encoding="utf-8").strip()
    status["runner_log"] = str(work / "stack" / "logs" / "full_m16.log")
    status["resume_command"] = (
        "cd /home/bioarmbox/stuff/cellgemma-decoders-stack && "
        "PYTHONPATH=src /home/bioarmbox/stuff/cellgemma-decoders-work/stack/.venv/bin/python "
        "-m cellgemma_stack.runner --bundle-dir "
        "/home/bioarmbox/stuff/cellgemma-decoders-work/prepared/norman/both_genes_unseen "
        "--out-jsonl /home/bioarmbox/stuff/cellgemma-decoders-work/stack/generations/"
        "norman_both_genes_unseen/main.jsonl --max-tokens 8192 --temperature 0.7 "
        "--top-k 64 --top-p 0.95 --min-p 0.0 --base-seed 1000"
    )
    return status


def write_metrics_table(summary: dict[str, Any], path: Path) -> None:
    keys = [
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
        "r2_100_cod_direct",
        "r2_100_pearson",
        "dir_match_100",
        "wrong_sign_frac",
        "duplicate_frac",
        "eos_rate",
        "mean_tokens",
        "max_tokens",
    ]
    rows: list[dict[str, Any]] = []
    for decoder_label in ("official", "custom"):
        d = summary.get(decoder_label) or {}
        for mode, m in d.items():
            if not isinstance(m, dict):
                continue
            for key in keys:
                ci = (m.get("bootstrap_ci") or {}).get(key)
                if not ci:
                    continue
                rows.append(
                    {
                        "decoder": decoder_label,
                        "mode": mode,
                        "metric": key,
                        "n_conditions": ci.get("n"),
                        "mean": ci.get("mean"),
                        "sem": ci.get("sem"),
                        "ci_low": ci.get("ci_low"),
                        "ci_high": ci.get("ci_high"),
                        "summary_mean": m.get(key),
                        "summary_sem": m.get(f"{key}_sem"),
                    }
                )
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        fields = [
            "decoder",
            "mode",
            "metric",
            "n_conditions",
            "mean",
            "sem",
            "ci_low",
            "ci_high",
            "summary_mean",
            "summary_sem",
        ]
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work-dir", type=Path, default=DEFAULT_WORK)
    p.add_argument("--reports-dir", type=Path, required=True)
    p.add_argument(
        "--bundle-dir",
        type=Path,
        default=DEFAULT_WORK / "prepared" / "norman" / "both_genes_unseen",
    )
    p.add_argument(
        "--scoring-dir",
        type=Path,
        default=DEFAULT_WORK / "stack" / "outputs" / "norman_both_genes_unseen",
    )
    p.add_argument("--model-dir", type=str, default=DEFAULT_MODEL_DIR)
    p.add_argument("--custom-decoder-dir", type=str, default=None)
    args = p.parse_args(argv)
    work = args.work_dir
    reports = args.reports_dir
    reports.mkdir(parents=True, exist_ok=True)
    gen_dir = work / "stack" / "generations" / "norman_both_genes_unseen"
    gen_path = gen_dir / "main.jsonl"

    if gen_path.exists():
        status = generation_status(work, args.bundle_dir, gen_path)
        (reports / "generation_status.json").write_text(
            json.dumps(status, indent=2) + "\n", encoding="utf-8"
        )
        print(
            f"[reports] generation status: {status['n_records']}/{status['total_expected_draws']} "
            f"({100 * status['completed_fraction']:.1f}%), EOS={status['eos_rate']:.3f}, "
            f"mean_tokens={status['n_tokens_mean']}",
            flush=True,
        )

    _copy(
        gen_dir / "prompt_manifest.jsonl",
        reports / "norman_both_genes_unseen_prompt_manifest.jsonl",
    )
    if (gen_dir / "main.jsonl.preflight.json").exists():
        pf = json.loads(
            (gen_dir / "main.jsonl.preflight.json").read_text(encoding="utf-8")
        )
        pf_compact = {
            "generated_at": pf.get("generated_at"),
            "bundle_manifest": pf.get("bundle_manifest"),
            "selected_prompt_count": pf.get("selected_prompt_count"),
            "prompt_token_count_min": pf.get("prompt_token_count_min"),
            "prompt_token_count_max": pf.get("prompt_token_count_max"),
            "server": pf.get("server"),
            "reproduction_parity": {
                "prior_specs": pf.get("reproduction_parity", {}).get("prior_specs"),
                "formatting": pf.get("reproduction_parity", {}).get("formatting"),
                "wrapper": pf.get("reproduction_parity", {}).get("wrapper"),
                "prompts": pf.get("reproduction_parity", {}).get("prompts"),
            },
            "hf_vs_llama_tokenization": pf.get("hf_vs_llama_tokenization"),
        }
        (reports / "norman_both_genes_unseen_preflight.json").write_text(
            json.dumps(pf_compact, indent=2) + "\n", encoding="utf-8"
        )

    _copy(
        work / "stack" / "evidence" / "sampler_verification.json",
        reports / "sampler_verification.json",
    )
    _copy(
        work / "stack" / "evidence" / "baselines_parity.json",
        reports / "baselines_parity.json",
    )
    bf16 = compact_bf16_evidence(work)
    if bf16 is not None:
        (reports / "precision_smoke_q8_vs_bf16.json").write_text(
            json.dumps(bf16, indent=2) + "\n", encoding="utf-8"
        )
    smoke = collect_smoke_evidence(work, args.bundle_dir, args.model_dir)
    if smoke:
        (reports / "smoke_evidence.json").write_text(
            json.dumps(smoke, indent=2) + "\n", encoding="utf-8"
        )
    partial_path = (
        work / "stack" / "evidence" / "partial_condition0_score" / "summary.json"
    )
    if partial_path.exists():
        ps = json.loads(partial_path.read_text(encoding="utf-8"))
        partial_compact: dict[str, Any] = {
            "condition_id": "norman|K562|CBL+PTPN12",
            "n_conditions": 1,
            "conditions_expected": 10,
            "m_samples": 16,
            "is_partial": True,
            "note": (
                "Preliminary complete M=16 scoring on condition 0 only (16/16 draws); "
                "full N=10 run in progress."
            ),
            "official": {},
            "custom": {},
        }
        for decoder_label in ("official", "custom"):
            for mode, m in (ps.get(decoder_label) or {}).items():
                if not isinstance(m, dict):
                    continue
                partial_compact[decoder_label][mode] = {
                    k: m.get(k)
                    for k in (
                        "n",
                        "cg_pop",
                        "cg_pop_sem",
                        "cg_paired",
                        "cg_paired_sem",
                        "wrong_sign_frac",
                        "duplicate_frac",
                        "eos_rate",
                        "mean_tokens",
                        "max_tokens",
                        "m_curve",
                        "m_curve_pop",
                    )
                }
        (reports / "partial_condition0_m16_summary.json").write_text(
            json.dumps(partial_compact, indent=2) + "\n", encoding="utf-8"
        )
    _copy(
        work / "stack" / "evidence" / "partial_condition0_parity.json",
        reports / "partial_condition0_m16_parity.json",
    )

    _copy(
        work / "stack" / "evidence" / "scorer_parity.json",
        reports / "scorer_parity.json",
    )

    scoring_dir = args.scoring_dir
    if (scoring_dir / "summary.json").exists():
        summary = json.loads((scoring_dir / "summary.json").read_text(encoding="utf-8"))
        if args.custom_decoder_dir:
            summary["custom_decoder_dir_requested"] = args.custom_decoder_dir
        (reports / "norman_both_genes_unseen_scores.json").write_text(
            json.dumps(summary, indent=2) + "\n", encoding="utf-8"
        )
        _copy(
            scoring_dir / "per_condition.csv",
            reports / "norman_both_genes_unseen_per_condition.csv",
        )
        _copy(
            scoring_dir / "m_curve.csv",
            reports / "norman_both_genes_unseen_m_curve.csv",
        )
        _copy(
            scoring_dir / "baselines.json",
            reports / "norman_both_genes_unseen_baselines.json",
        )
        write_metrics_table(
            summary, reports / "norman_both_genes_unseen_metrics_table.csv"
        )
        print(f"[reports] copied scoring artifacts from {scoring_dir}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
