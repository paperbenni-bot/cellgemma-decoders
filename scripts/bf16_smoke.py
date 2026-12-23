#!/usr/bin/env python3
"""Short deterministic Q8_0 (llama.cpp) vs BF16 (Transformers) precision comparison."""

from __future__ import annotations

import argparse
import difflib
import json
import time
import urllib.request
from pathlib import Path
from typing import Any

from cellgemma_stack.bundle import build_prompt_items, load_bundle, load_hf_tokenizer


def _opener() -> urllib.request.OpenerDirector:
    return urllib.request.build_opener(urllib.request.ProxyHandler({}))


def post_json(
    url: str, body: dict[str, Any], timeout: float = 1800.0
) -> dict[str, Any]:
    data = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(
        url, data=data, headers={"Content-Type": "application/json"}, method="POST"
    )
    with _opener().open(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def compare_sequences(a: list[int], b: list[int]) -> dict[str, Any]:
    prefix = 0
    for x, y in zip(a, b):
        if x != y:
            break
        prefix += 1
    zipped = sum(1 for x, y in zip(a, b) if x == y)
    denom = max(min(len(a), len(b)), 1)
    return {
        "len_a": len(a),
        "len_b": len(b),
        "exact_equal": a == b,
        "common_prefix_len": prefix,
        "first_divergence_index": None if a == b else prefix,
        "position_match_fraction": zipped / denom,
        "sequence_matcher_ratio": difflib.SequenceMatcher(
            a=a, b=b, autojunk=False
        ).ratio()
        if (a or b)
        else 1.0,
    }


def phase_q8(args: argparse.Namespace) -> int:
    bundle = load_bundle(args.bundle_dir)
    tokenizer = load_hf_tokenizer(args.model_dir)
    item = build_prompt_items(
        bundle,
        tokenizer,
        m_use=bundle.m_samples,
        base_seed=1000,
        condition_indices=[args.cond_index],
        draw_indices=[args.draw_index],
    )[0]
    assert item.llama_prompt.endswith("<turn|>\n<|turn>model\n")
    body_greedy = {
        "prompt": item.llama_prompt,
        "n_predict": args.max_new_tokens,
        "temperature": 0.7,
        "top_k": 1,
        "top_p": 1.0,
        "min_p": 0.0,
        "samplers": ["temperature", "top_k", "top_p"],
        "seed": 0,
        "stop": ["<eos>", "<turn|>"],
        "cache_prompt": False,
        "stream": False,
        "return_tokens": True,
    }
    t0 = time.time()
    greedy = post_json(f"{args.llama_url}/completion", body_greedy)
    elapsed = time.time() - t0
    body_stochastic = dict(body_greedy)
    body_stochastic.update(
        {"temperature": 0.7, "top_k": 64, "top_p": 0.95, "seed": item.seed}
    )
    t1 = time.time()
    stochastic = post_json(f"{args.llama_url}/completion", body_stochastic)
    elapsed_s = time.time() - t1
    payload = {
        "backend": "llama.cpp",
        "model_ftype": "Q8_0",
        "llama_url": args.llama_url,
        "prompt_condition_id": item.condition_id,
        "condition_index": item.condition_index,
        "draw_index": item.draw_index,
        "seed": item.seed,
        "prompt_token_count": item.hf_token_count,
        "prompt_sha256": item.raw_prompt_sha256,
        "hf_full_prompt_sha256": item.hf_prompt_sha256,
        "max_new_tokens": args.max_new_tokens,
        "greedy": {
            "prompt_token_ids": list(item.hf_token_ids),
            "tokens": [int(x) for x in greedy.get("tokens", [])],
            "tokens_predicted": greedy.get("tokens_predicted"),
            "tokens_evaluated": greedy.get("tokens_evaluated"),
            "content": greedy.get("content", ""),
            "stop_type": greedy.get("stop_type"),
            "stopping_word": greedy.get("stopping_word"),
            "elapsed_sec": round(elapsed, 3),
            "generation_settings": {
                k: greedy.get("generation_settings", {}).get(k)
                for k in ("temperature", "top_k", "top_p", "min_p", "samplers", "seed")
            },
        },
        "stochastic_m64": {
            "tokens": [int(x) for x in stochastic.get("tokens", [])],
            "tokens_predicted": stochastic.get("tokens_predicted"),
            "content": stochastic.get("content", ""),
            "stop_type": stochastic.get("stop_type"),
            "elapsed_sec": round(elapsed_s, 3),
            "generation_settings": {
                k: stochastic.get("generation_settings", {}).get(k)
                for k in ("temperature", "top_k", "top_p", "min_p", "samplers", "seed")
            },
        },
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    args.q8_json.parent.mkdir(parents=True, exist_ok=True)
    args.q8_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(
        f"[q8] greedy tokens={len(payload['greedy']['tokens'])} "
        f"content={payload['greedy']['content'][:120]!r}",
        flush=True,
    )
    print(f"wrote {args.q8_json}", flush=True)
    return 0


def phase_bf16(args: argparse.Namespace) -> int:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    q8 = json.loads(args.q8_json.read_text(encoding="utf-8"))
    bundle = load_bundle(args.bundle_dir)
    tokenizer: Any = AutoTokenizer.from_pretrained(args.model_dir)
    items = build_prompt_items(
        bundle,
        tokenizer,
        m_use=bundle.m_samples,
        base_seed=1000,
        condition_indices=[args.cond_index],
        draw_indices=[args.draw_index],
    )
    item = items[0]
    q8_prompt_ids = q8["greedy"]["prompt_token_ids"]
    hf_prompt_ids = list(item.hf_token_ids)
    assert q8_prompt_ids == hf_prompt_ids, "prompt tokenization mismatch"

    print("[bf16] loading model...", flush=True)
    t0 = time.time()
    model = AutoModelForCausalLM.from_pretrained(
        args.model_dir,
        dtype=torch.bfloat16,
        device_map="auto",
    )
    model.eval()
    load_sec = time.time() - t0
    device = str(next(model.parameters()).device)
    dtype = str(next(model.parameters()).dtype)
    gpu_mem = (
        round(torch.cuda.memory_allocated() / 1e9, 3)
        if torch.cuda.is_available()
        else None
    )
    print(
        f"[bf16] loaded in {load_sec:.1f}s device={device} dtype={dtype} mem={gpu_mem}GB",
        flush=True,
    )

    input_ids = torch.tensor([hf_prompt_ids], dtype=torch.long, device=device)
    attn_mask = torch.ones_like(input_ids)
    eot_id = int(tokenizer.convert_tokens_to_ids("<turn|>"))
    eos_id = int(tokenizer.eos_token_id)

    # Deterministic greedy comparison
    t1 = time.time()
    with torch.no_grad():
        out = model.generate(
            input_ids=input_ids,
            attention_mask=attn_mask,
            max_new_tokens=args.max_new_tokens,
            do_sample=False,
            eos_token_id=[eos_id, eot_id],
            pad_token_id=int(tokenizer.pad_token_id),
        )
    greedy_sec = time.time() - t1
    gen_ids = [int(x) for x in out[0, input_ids.shape[1] :].tolist()]
    gen_text = str(tokenizer.decode(gen_ids, skip_special_tokens=True))
    print(
        f"[bf16] greedy tokens={len(gen_ids)} in {greedy_sec:.1f}s content={gen_text[:120]!r}",
        flush=True,
    )

    q8_tokens = [int(x) for x in q8["greedy"]["tokens"]]
    comparison = compare_sequences(q8_tokens, gen_ids)
    # Did llama include EOS token id in tokens? Strip trailing stop token for fair text comparison
    q8_tokens_no_stop = [t for t in q8_tokens if t not in (eos_id, eot_id)]
    gen_no_stop = [t for t in gen_ids if t not in (eos_id, eot_id)]
    comparison_no_stop = compare_sequences(q8_tokens_no_stop, gen_no_stop)
    comparison["q8_raw_content_matches_bf16_text"] = (
        str(q8["greedy"]["content"]).strip() == gen_text.strip()
    )
    if comparison["q8_raw_content_matches_bf16_text"]:
        comparison["first_text_difference_token"] = None
    else:
        # find first differing token in decoded streams (after stripping stop)
        comparison["first_text_difference_token"] = comparison_no_stop[
            "first_divergence_index"
        ]
    # per-token decoded comparison up to first divergence
    q8["greedy"]["content"].split()[: comparison["common_prefix_len"]]
    bf16_first_tokens = gen_no_stop
    comparison["q8_tokens_excluding_stop"] = q8_tokens_no_stop
    comparison["bf16_tokens_excluding_stop"] = bf16_first_tokens
    comparison["comparison_excluding_stop"] = comparison_no_stop

    # Short stochastic sanity check (not compared for precision; documents BF16 stack path)
    stoch = None
    if args.stochastic_tokens > 0:
        torch.manual_seed(int(item.seed))
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(int(item.seed))
        t2 = time.time()
        with torch.no_grad():
            out_s = model.generate(
                input_ids=input_ids,
                attention_mask=attn_mask,
                max_new_tokens=args.stochastic_tokens,
                do_sample=True,
                temperature=0.7,
                top_k=64,
                top_p=0.95,
                eos_token_id=[eos_id, eot_id],
                pad_token_id=int(tokenizer.pad_token_id),
            )
        stoch_sec = time.time() - t2
        s_ids = [int(x) for x in out_s[0, input_ids.shape[1] :].tolist()]
        s_text = str(tokenizer.decode(s_ids, skip_special_tokens=True))
        stoch = {
            "seed": int(item.seed),
            "tokens": s_ids,
            "text": s_text,
            "elapsed_sec": round(stoch_sec, 3),
            "tokens_per_sec": round(len(s_ids) / max(stoch_sec, 1e-9), 3),
        }
        print(
            f"[bf16] stochastic tokens={len(s_ids)} in {stoch_sec:.1f}s "
            f"({stoch['tokens_per_sec']} tok/s) content={s_text[:120]!r}",
            flush=True,
        )

    payload = {
        "backend": "transformers",
        "precision": "bfloat16",
        "model_dir": args.model_dir,
        "device": device,
        "param_dtype": dtype,
        "load_sec": round(load_sec, 3),
        "gpu_mem_allocated_gb": gpu_mem,
        "torch_version": torch.__version__,
        "transformers_version": __import__("transformers").__version__,
        "prompt_condition_id": item.condition_id,
        "condition_index": item.condition_index,
        "draw_index": item.draw_index,
        "prompt_token_count": item.hf_token_count,
        "prompt_sha256": item.raw_prompt_sha256,
        "hf_full_prompt_sha256": item.hf_prompt_sha256,
        "max_new_tokens": args.max_new_tokens,
        "greedy": {
            "tokens": gen_ids,
            "text": gen_text,
            "elapsed_sec": round(greedy_sec, 3),
        },
        "stochastic_m64": stoch,
        "q8_vs_bf16_greedy": comparison,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(
        f"[compare] exact_raw={comparison['exact_equal']} "
        f"exact_excl_stop={comparison_no_stop['exact_equal']} "
        f"prefix_excl_stop={comparison_no_stop['common_prefix_len']}/{min(comparison_no_stop['len_a'], comparison_no_stop['len_b'])} "
        f"pos_match_excl_stop={comparison_no_stop['position_match_fraction']:.3f} "
        f"seq_ratio_excl_stop={comparison_no_stop['sequence_matcher_ratio']:.3f}",
        flush=True,
    )
    print(f"wrote {args.out}", flush=True)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=["q8", "bf16"], required=True)
    parser.add_argument("--bundle-dir", type=Path, required=True)
    parser.add_argument(
        "--model-dir", type=str, default="/home/bioarmbox/models/cellgemma/weights"
    )
    parser.add_argument("--llama-url", type=str, default="http://127.0.0.1:8120")
    parser.add_argument("--cond-index", type=int, default=0)
    parser.add_argument("--draw-index", type=int, default=0)
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--stochastic-tokens", type=int, default=64)
    parser.add_argument("--q8-json", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.phase == "q8":
        return phase_q8(args)
    return phase_bf16(args)


if __name__ == "__main__":
    raise SystemExit(main())
