"""Resumable CellGemma generation runner for a prepared EvalBundle via llama.cpp."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from cellgemma_stack.bundle import (
    EvalBundle,
    PromptItem,
    build_prompt_items,
    load_bundle,
    load_hf_tokenizer,
    write_prompt_manifest,
)
from cellgemma_stack.cache import ResumableJSONLCache, atomic_write_json
from cellgemma_stack.llama_client import LlamaServerClient
from cellgemma_stack.parity import (
    DEFAULT_REPRO_DIR,
    verify_formatting_functions_match,
    verify_llama_tokenize_matches_hf,
    verify_prior_specs_match,
    verify_prompt_items_against_reproduction,
    verify_wrapper_match,
)
from cellgemma_stack.sampling import SamplingConfig

DEFAULT_MODEL_DIR = "/home/bioarmbox/models/cellgemma/weights"
DEFAULT_MODEL_REVISION = "6212145e0131d3744171739ea5232afc6aaa7c76"
DEFAULT_LLAMA_BINARY = "/home/bioarmbox/.local/bin/llama"
DEFAULT_LLAMA_URL = "http://127.0.0.1:8120"


def utc_now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def llama_version(binary: str) -> str:
    try:
        out = subprocess.run(
            [binary, "--version"],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        return (out.stdout + out.stderr).strip()
    except (
        OSError,
        subprocess.SubprocessError,
    ) as exc:  # pragma: no cover - environment dependent
        return f"unavailable: {exc}"


def select_condition_indices(
    bundle: EvalBundle, requested: list[str] | None
) -> list[int]:
    if not requested:
        return list(range(bundle.n_conditions))
    selected: list[int] = []
    ids = bundle.conditions["condition_id"].astype(str).tolist()
    perts = (
        bundle.conditions.get("pert_id", bundle.conditions["condition_id"])
        .astype(str)
        .tolist()
    )
    for raw in requested:
        token = str(raw).strip()
        if token.isdigit() and 0 <= int(token) < bundle.n_conditions:
            idx = int(token)
            if idx not in selected:
                selected.append(idx)
            continue
        matches = [
            i for i, (cid, pert) in enumerate(zip(ids, perts)) if token in (cid, pert)
        ]
        if not matches:
            raise ValueError(f"Condition {token!r} not found in bundle")
        for idx in matches:
            if idx not in selected:
                selected.append(idx)
    return sorted(selected)


def verify_existing_record(
    existing: dict[str, Any],
    item: PromptItem,
    sampling: SamplingConfig,
    bundle_manifest_sha: str,
) -> None:
    expected = {
        "bundle_manifest_sha256": bundle_manifest_sha,
        "prompt_sha256": item.raw_prompt_sha256,
        "prompt_sent_sha256": item.llama_prompt_sha256,
        "seed": item.seed,
        "prior_mode": item.prior_mode,
        "task_slot": item.task_slot,
        "condition_index": item.condition_index,
        "sampling": sampling.as_dict(),
    }
    for key, val in expected.items():
        if existing.get(key) != val:
            raise RuntimeError(
                f"Cache conflict for {item.condition_id} draw {item.draw_index} field {key!r}: "
                f"existing={existing.get(key)!r} expected={val!r}. Use a separate output file."
            )


def run_preflight(
    bundle: EvalBundle,
    items: list[PromptItem],
    *,
    tokenizer: Any,
    client: LlamaServerClient,
    sampling: SamplingConfig,
    model_dir: str,
    model_revision: str,
    llama_binary: str,
    repro_dir: Path,
    check_repro: bool = True,
) -> dict[str, Any]:
    server_info = client.verify_default_settings(sampling, expected_ftype=None)
    server_info["llama_version"] = llama_version(llama_binary)
    server_info["llama_binary"] = llama_binary
    server_info["llama_url"] = client.base_url
    server_info["sampling"] = sampling.as_dict()
    server_info["model_dir"] = model_dir
    server_info["model_revision"] = model_revision

    repro: dict[str, Any] = {}
    if check_repro:
        repro["prior_specs"] = verify_prior_specs_match(repro_dir)
        repro["formatting"] = verify_formatting_functions_match(repro_dir)
        repro["wrapper"] = verify_wrapper_match(repro_dir)
        repro["prompts"] = verify_prompt_items_against_reproduction(
            bundle, items, m_use=bundle.m_samples, repro_dir=repro_dir
        )
        if not all(
            bool(v.get("all_equal", True))
            for k, v in repro.items()
            if isinstance(v, dict)
        ):
            raise RuntimeError(
                f"Prompt parity with reproduction failed: {json.dumps(repro, indent=2)}"
            )
    token_parity = verify_llama_tokenize_matches_hf(client, items)
    if not token_parity["all_equal"]:
        raise RuntimeError(
            f"llama/HF tokenizer parity failed: {json.dumps(token_parity, indent=2)}"
        )
    preflight = {
        "generated_at": utc_now(),
        "bundle_manifest": bundle.manifest(),
        "server": server_info,
        "reproduction_parity": repro,
        "hf_vs_llama_tokenization": token_parity,
        "selected_prompt_count": len(items),
        "selected_condition_ids": sorted({it.condition_id for it in items}),
        "prompt_token_count_min": min(it.hf_token_count for it in items),
        "prompt_token_count_max": max(it.hf_token_count for it in items),
    }
    return preflight


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bundle-dir", type=Path, required=True)
    p.add_argument("--out-jsonl", type=Path, required=True)
    p.add_argument("--model-dir", type=str, default=DEFAULT_MODEL_DIR)
    p.add_argument("--model-revision", type=str, default=DEFAULT_MODEL_REVISION)
    p.add_argument("--llama-url", type=str, default=DEFAULT_LLAMA_URL)
    p.add_argument("--llama-binary", type=str, default=DEFAULT_LLAMA_BINARY)
    p.add_argument("--max-tokens", type=int, default=8192)
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--top-k", type=int, default=64)
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("--min-p", type=float, default=0.0)
    p.add_argument("--base-seed", type=int, default=1000)
    p.add_argument(
        "--m-samples",
        type=int,
        default=None,
        help="Maximum draws per condition (default bundle M).",
    )
    p.add_argument(
        "--conditions",
        nargs="*",
        default=None,
        help="Condition indices or IDs / pert_ids.",
    )
    p.add_argument(
        "--draws", nargs="*", type=int, default=None, help="Draw indices to generate."
    )
    p.add_argument("--prompt-manifest", type=Path, default=None)
    p.add_argument("--preflight-json", type=Path, default=None)
    p.add_argument("--preflight-only", action="store_true")
    p.add_argument("--skip-preflight", action="store_true")
    p.add_argument("--no-reproduction-parity", action="store_true")
    p.add_argument("--timeout-sec", type=float, default=7200.0)
    p.add_argument("--repro-dir", type=Path, default=DEFAULT_REPRO_DIR)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    bundle = load_bundle(args.bundle_dir)
    sampling = SamplingConfig(
        temperature=args.temperature,
        top_k=args.top_k,
        top_p=args.top_p,
        min_p=args.min_p,
        max_new_tokens=args.max_tokens,
        base_seed=args.base_seed,
    )
    cond_indices = select_condition_indices(bundle, args.conditions)
    m_use = (
        bundle.m_samples
        if args.m_samples is None
        else min(int(args.m_samples), bundle.m_samples)
    )
    tokenizer = load_hf_tokenizer(args.model_dir)
    items = build_prompt_items(
        bundle,
        tokenizer,
        m_use=m_use,
        base_seed=args.base_seed,
        condition_indices=cond_indices,
        draw_indices=args.draws,
    )
    manifest_path = args.prompt_manifest or (
        args.out_jsonl.parent / "prompt_manifest.jsonl"
    )
    preflight_path = args.preflight_json or Path(
        str(args.out_jsonl) + ".preflight.json"
    )
    client = LlamaServerClient(args.llama_url, timeout=args.timeout_sec)

    preflight: dict[str, Any]
    if not args.skip_preflight:
        preflight = run_preflight(
            bundle,
            items,
            tokenizer=tokenizer,
            client=client,
            sampling=sampling,
            model_dir=args.model_dir,
            model_revision=args.model_revision,
            llama_binary=args.llama_binary,
            repro_dir=args.repro_dir,
            check_repro=not args.no_reproduction_parity,
        )
    else:
        preflight = {
            "generated_at": utc_now(),
            "skipped": True,
            "server": client.verify_default_settings(sampling, expected_ftype=None),
            "llama_version": llama_version(args.llama_binary),
            "llama_binary": args.llama_binary,
            "llama_url": args.llama_url,
            "sampling": sampling.as_dict(),
            "model_dir": args.model_dir,
            "model_revision": args.model_revision,
        }
        preflight["server"].update(
            {
                "llama_version": preflight["llama_version"],
                "llama_binary": preflight["llama_binary"],
                "llama_url": args.llama_url,
                "sampling": sampling.as_dict(),
                "model_dir": args.model_dir,
                "model_revision": args.model_revision,
            }
        )
    atomic_write_json(preflight_path, preflight)
    manifest_sha = write_prompt_manifest(
        manifest_path,
        items,
        {
            "dataset": bundle.dataset,
            "split": bundle.split,
            "bundle_manifest_sha256": preflight["bundle_manifest"]["combined_sha256"],
            "sampling": sampling.as_dict(),
            "base_seed": args.base_seed,
            "m_use": m_use,
            "model_dir": args.model_dir,
            "model_revision": args.model_revision,
            "llama_url": args.llama_url,
            "items": len(items),
        },
    )
    server: dict[str, Any] = preflight["server"]
    print(
        f"[preflight] bundle={bundle.dataset}/{bundle.split} "
        f"manifest={preflight['bundle_manifest']['combined_sha256'][:12]} "
        f"items={len(items)} prompt_tokens={preflight.get('prompt_token_count_min')}-"
        f"{preflight.get('prompt_token_count_max')} "
        f"server={server.get('model_ftype')} {server.get('model_alias')} "
        f"samplers={sampling.samplers} min_p={sampling.min_p} "
        f"manifest_sha={manifest_sha[:12]}",
        flush=True,
    )
    if args.preflight_only:
        print(
            f"[preflight-only] wrote {preflight_path} and {manifest_path}", flush=True
        )
        return 0

    cache = ResumableJSONLCache(
        args.out_jsonl, key_fields=("condition_id", "draw_index")
    )
    try:
        existing_before = len(cache)
        pending: list[PromptItem] = []
        for item in items:
            key = (item.condition_id, item.draw_index)
            existing = cache.get(key)
            if existing is not None:
                verify_existing_record(
                    existing,
                    item,
                    sampling,
                    preflight["bundle_manifest"]["combined_sha256"],
                )
                continue
            pending.append(item)
        print(
            f"[resume] cache={args.out_jsonl} existing={existing_before} "
            f"selected={len(items)} pending={len(pending)}",
            flush=True,
        )
        if not pending:
            print("[done] nothing to generate", flush=True)
            return 0

        status_path = Path(str(args.out_jsonl) + ".status.json")
        run_start = time.time()
        generated = 0
        total_generated_tokens = 0
        total_generated_seconds = 0.0
        for loop_i, item in enumerate(pending, start=1):
            result = client.completion(
                item.llama_prompt,
                sampling,
                seed=item.seed,
                n_predict=sampling.max_new_tokens,
                strict_settings=True,
            )
            expected_returned = "<bos>" + item.llama_prompt
            if result.prompt_returned != expected_returned:
                raise RuntimeError(
                    f"Server prompt mismatch for {item.condition_id} draw {item.draw_index}: "
                    f"returned len {len(result.prompt_returned)} vs {len(expected_returned)}"
                )
            if result.tokens_evaluated != item.hf_token_count:
                raise RuntimeError(
                    f"Prompt token count mismatch for {item.condition_id} draw {item.draw_index}: "
                    f"server evaluated {result.tokens_evaluated} vs HF {item.hf_token_count}"
                )
            record = {
                "schema_version": 1,
                "dataset": bundle.dataset,
                "split": bundle.split,
                "bundle_dir": str(bundle.bundle_dir),
                "bundle_manifest_sha256": preflight["bundle_manifest"][
                    "combined_sha256"
                ],
                "condition_id": item.condition_id,
                "condition_index": item.condition_index,
                "pert_id": item.pert_id,
                "pert": item.pert_id,
                "prior_mode": item.prior_mode,
                "task_slot": item.task_slot,
                "draw_index": item.draw_index,
                "seed": item.seed,
                "prompt": item.raw_prompt,
                "prompt_sha256": item.raw_prompt_sha256,
                "prompt_sent": item.llama_prompt,
                "prompt_sent_sha256": item.llama_prompt_sha256,
                "hf_full_prompt_sha256": item.hf_prompt_sha256,
                "prompt_token_count": item.hf_token_count,
                "prompt_token_ids_sha256": item.hf_token_ids_sha256,
                "llama_tokens_evaluated": result.tokens_evaluated,
                "raw_text": result.content,
                "text": result.content.strip(),
                "token_ids": result.tokens,
                "token_ids_count": len(result.tokens),
                "n_tokens": result.tokens_predicted,
                "finish_reason": result.finish_reason,
                "stopped_by_eos": result.stopped_by_eos,
                "stopped_by_stop_token": result.stopped_by_stop_token,
                "stop_type": result.stop_type,
                "stopping_word": result.stopping_word,
                "stopped_eos": result.stopped_eos,
                "stopped_word": result.stopped_word,
                "stopped_limit": result.stopped_limit,
                "truncated": result.truncated,
                "stop": result.stop,
                "backend": "llama.cpp",
                "llama_url": args.llama_url,
                "llama_binary": args.llama_binary,
                "llama_version": server.get("llama_version"),
                "model_dir": args.model_dir,
                "model_revision": args.model_revision,
                "model_path": server.get("model_path"),
                "model_alias": server.get("model_alias"),
                "model_ftype": server.get("model_ftype"),
                "sampling": sampling.as_dict(),
                "server_default_params": server.get("default_params"),
                "timings": result.timings,
                "elapsed_sec": round(result.elapsed_sec, 4),
                "generated_at": utc_now(),
            }
            appended = cache.append(record)
            if not appended:
                continue
            generated += 1
            total_generated_tokens += result.tokens_predicted
            total_generated_seconds += result.elapsed_sec
            avg_tok_s = total_generated_tokens / max(total_generated_seconds, 1e-9)
            avg_sec_per_draw = total_generated_seconds / generated
            remaining = len(pending) - loop_i
            eta_sec = remaining * avg_sec_per_draw
            tok_s = result.tokens_predicted / max(result.elapsed_sec, 1e-9)
            print(
                f"[{loop_i}/{len(pending)}] {item.condition_id} m={item.draw_index} "
                f"seed={item.seed} tokens={result.tokens_predicted} finish={result.finish_reason} "
                f"stop={result.stop_type}/{result.stopping_word or ''} "
                f"elapsed={result.elapsed_sec:.1f}s rate={tok_s:.2f} tok/s "
                f"run_avg={avg_tok_s:.2f} tok/s eta={eta_sec / 3600.0:.2f}h",
                flush=True,
            )
            status = {
                "updated_at": utc_now(),
                "out_jsonl": str(args.out_jsonl),
                "total_selected": len(items),
                "existing_before_run": existing_before,
                "completed_in_selection": existing_before + generated,
                "pending_at_start": len(pending),
                "generated_this_run": generated,
                "remaining_selected": remaining,
                "condition_id": item.condition_id,
                "draw_index": item.draw_index,
                "seed": item.seed,
                "tokens": result.tokens_predicted,
                "finish_reason": result.finish_reason,
                "run_elapsed_sec": round(time.time() - run_start, 1),
                "avg_tok_s": round(avg_tok_s, 3),
                "eta_sec": round(eta_sec, 1),
                "sampling": sampling.as_dict(),
                "bundle_manifest_sha256": preflight["bundle_manifest"][
                    "combined_sha256"
                ],
            }
            atomic_write_json(status_path, status)
        print(
            f"[done] generated {generated} draws in {time.time() - run_start:.1f}s; "
            f"cache records={len(cache)} path={args.out_jsonl}",
            flush=True,
        )
        return 0
    finally:
        cache.close()


if __name__ == "__main__":
    sys.exit(main())
