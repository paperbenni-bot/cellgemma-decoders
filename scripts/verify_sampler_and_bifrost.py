#!/usr/bin/env python3
"""Verify sampler contract on old :8090 vs fixed :8120 and Bifrost :8081 passthrough."""

from __future__ import annotations

import argparse
import difflib
import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

STOP = ["<eos>", "<turn|>"]
FIXED_PROMPT = (
    "<|turn>user\n"
    "List genes regulated by MYC in K562 cells. Respond as +GENE or -GENE tokens.\n"
    "<turn|>\n<|turn>model\n"
)


def _opener() -> urllib.request.OpenerDirector:
    return urllib.request.build_opener(urllib.request.ProxyHandler({}))


def post_json(
    url: str,
    body: dict[str, Any],
    *,
    headers: dict[str, str] | None = None,
    timeout: float = 300.0,
) -> dict[str, Any]:
    data = json.dumps(body).encode("utf-8")
    hdrs = {"Content-Type": "application/json", **(headers or {})}
    req = urllib.request.Request(url, data=data, headers=hdrs, method="POST")
    try:
        with _opener().open(req, timeout=timeout) as resp:
            payload = resp.read().decode("utf-8", errors="replace")
            return {"http_status": resp.status, "json": json.loads(payload)}
    except urllib.error.HTTPError as exc:
        return {
            "http_status": exc.code,
            "error": exc.read().decode("utf-8", errors="replace")[:2000],
        }


def get_json(url: str) -> dict[str, Any]:
    req = urllib.request.Request(url, method="GET")
    with _opener().open(req, timeout=30.0) as resp:
        return json.loads(resp.read().decode("utf-8"))


def llama_body(
    *,
    prompt: str,
    n_predict: int,
    seed: int,
    top_k: int = 64,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    body: dict[str, Any] = {
        "prompt": prompt,
        "n_predict": n_predict,
        "temperature": 0.7,
        "top_k": top_k,
        "top_p": 0.95,
        "seed": seed,
        "stop": STOP,
        "cache_prompt": False,
        "stream": False,
        "return_tokens": True,
    }
    if extra:
        body.update(extra)
    return body


def compare_tokens(a: list[int], b: list[int]) -> dict[str, Any]:
    max(len(a), len(b))
    prefix = 0
    for x, y in zip(a, b):
        if x != y:
            break
        prefix += 1
    zipped_match = sum(1 for x, y in zip(a, b) if x == y)
    common_den = max(min(len(a), len(b)), 1)
    seq_ratio = (
        difflib.SequenceMatcher(a=a, b=b, autojunk=False).ratio() if (a or b) else 1.0
    )
    set_a, set_b = set(a), set(b)
    jacc = len(set_a & set_b) / max(len(set_a | set_b), 1)
    return {
        "len_a": len(a),
        "len_b": len(b),
        "exact_equal": a == b,
        "common_prefix_tokens": prefix,
        "first_divergence_index": None if a == b else prefix,
        "position_match_fraction": zipped_match / common_den,
        "sequence_matcher_ratio": seq_ratio,
        "unique_token_jaccard": jacc,
    }


def summarize_llama_result(resp: dict[str, Any]) -> dict[str, Any]:
    if resp.get("http_status") != 200:
        return {
            "http_status": resp.get("http_status"),
            "error": resp.get("error", "")[:1000],
        }
    j = resp["json"]
    gs = j.get("generation_settings", {})
    return {
        "http_status": 200,
        "content": j.get("content", ""),
        "text_preview": str(j.get("content", ""))[:300],
        "tokens": [int(x) for x in j.get("tokens", [])],
        "tokens_predicted": j.get("tokens_predicted"),
        "tokens_evaluated": j.get("tokens_evaluated"),
        "tokens_count": len(j.get("tokens", [])),
        "stop_type": j.get("stop_type"),
        "stopping_word": j.get("stopping_word"),
        "prompt_returned": j.get("prompt"),
        "generation_settings": {
            k: gs.get(k)
            for k in (
                "seed",
                "temperature",
                "top_k",
                "top_p",
                "min_p",
                "top_n_sigma",
                "xtc_probability",
                "typical_p",
                "repeat_penalty",
                "dry_multiplier",
                "samplers",
                "n_predict",
                "stop",
            )
        },
    }


def run_old_vs_fixed(args: argparse.Namespace) -> dict[str, Any]:
    seeds = [int(s) for s in args.seeds.split(",")]
    rows = []
    for seed in seeds:
        body = llama_body(prompt=FIXED_PROMPT, n_predict=args.n_predict, seed=seed)
        old = summarize_llama_result(
            post_json(f"{args.old_url}/completion", body, timeout=args.timeout)
        )
        fixed = summarize_llama_result(
            post_json(f"{args.fixed_url}/completion", body, timeout=args.timeout)
        )
        body_fix_req = llama_body(
            prompt=FIXED_PROMPT,
            n_predict=args.n_predict,
            seed=seed,
            extra={"min_p": 0.0, "samplers": ["temperature", "top_k", "top_p"]},
        )
        old_override = summarize_llama_result(
            post_json(f"{args.old_url}/completion", body_fix_req, timeout=args.timeout)
        )
        row: dict[str, Any] = {
            "seed": seed,
            "old_defaults": old,
            "fixed_defaults": fixed,
            "old_with_request_override": old_override,
            "old_vs_fixed_tokens": compare_tokens(
                old.get("tokens", []), fixed.get("tokens", [])
            ),
            "old_vs_fixed_text": compare_tokens(
                old.get("tokens", []), fixed.get("tokens", [])
            ),
            "old_vs_old_override_tokens": compare_tokens(
                old.get("tokens", []), old_override.get("tokens", [])
            ),
            "fixed_vs_old_override_tokens": compare_tokens(
                fixed.get("tokens", []), old_override.get("tokens", [])
            ),
        }
        rows.append(row)
        print(
            f"[old-vs-fixed seed={seed}] "
            f"old->fixed exact={row['old_vs_fixed_tokens']['exact_equal']} "
            f"pos_match={row['old_vs_fixed_tokens']['position_match_fraction']:.3f} "
            f"seq_ratio={row['old_vs_fixed_tokens']['sequence_matcher_ratio']:.3f} "
            f"fixed_vs_override_exact={row['fixed_vs_old_override_tokens']['exact_equal']}",
            flush=True,
        )
    old_settings = rows[0]["old_defaults"].get("generation_settings") if rows else None
    fixed_settings = (
        rows[0]["fixed_defaults"].get("generation_settings") if rows else None
    )
    return {
        "description": "Old :8090 server defaults (min_p=0.05, default sampler chain) vs fixed :8120 (min_p=0, temperature;top_k;top_p), same prompt/seed/body.",
        "prompt": FIXED_PROMPT,
        "n_predict": args.n_predict,
        "seeds": seeds,
        "per_seed": rows,
        "summary": {
            "old_settings": old_settings,
            "fixed_settings": fixed_settings,
            "mean_position_match_fraction": sum(
                r["old_vs_fixed_tokens"]["position_match_fraction"] for r in rows
            )
            / max(len(rows), 1),
            "mean_sequence_matcher_ratio": sum(
                r["old_vs_fixed_tokens"]["sequence_matcher_ratio"] for r in rows
            )
            / max(len(rows), 1),
            "exact_equal_seeds": sum(
                1 for r in rows if r["old_vs_fixed_tokens"]["exact_equal"]
            ),
            "old_override_matches_fixed_tokens": sum(
                1 for r in rows if r["fixed_vs_old_override_tokens"]["exact_equal"]
            ),
        },
    }


def run_fixed_contract(args: argparse.Namespace) -> dict[str, Any]:
    out: dict[str, Any] = {"prompt": FIXED_PROMPT, "n_predict": 64, "seed": 123}
    for top_k in (1, 64):
        runs = []
        for rep in range(2):
            body = llama_body(prompt=FIXED_PROMPT, n_predict=64, seed=123, top_k=top_k)
            runs.append(
                summarize_llama_result(
                    post_json(
                        f"{args.fixed_url}/completion", body, timeout=args.timeout
                    )
                )
            )
        out[f"top_k_{top_k}"] = {
            "runs": runs,
            "repeat_identical": compare_tokens(runs[0]["tokens"], runs[1]["tokens"])[
                "exact_equal"
            ],
            "settings_min_p": runs[0]["generation_settings"].get("min_p"),
            "settings_samplers": runs[0]["generation_settings"].get("samplers"),
            "settings_top_k": runs[0]["generation_settings"].get("top_k"),
        }
        print(
            f"[fixed top_k={top_k}] repeat_identical={out[f'top_k_{top_k}']['repeat_identical']} "
            f"samplers={out[f'top_k_{top_k}']['settings_samplers']} "
            f"min_p={out[f'top_k_{top_k}']['settings_min_p']}",
            flush=True,
        )
    out["top_k_1_vs_64"] = compare_tokens(
        out["top_k_1"]["runs"][0]["tokens"], out["top_k_64"]["runs"][0]["tokens"]
    )
    out["top_k_1_vs_64"]["different"] = not out["top_k_1_vs_64"]["exact_equal"]
    print(
        f"[fixed top_k=1 vs 64] different={out['top_k_1_vs_64']['different']} "
        f"pos_match={out['top_k_1_vs_64']['position_match_fraction']:.3f}",
        flush=True,
    )
    return out


def _bifrost_request(
    url: str, prompt: str, *, top_k: int, max_tokens: int, passthrough: bool
) -> dict[str, Any]:
    body = {
        "model": "cellgemma/cellgemma-e4b",
        "prompt": prompt,
        "max_tokens": max_tokens,
        "temperature": 0.7,
        "top_p": 0.95,
        "top_k": top_k,
    }
    headers = {"Authorization": "Bearer local"}
    if passthrough:
        headers["x-bf-passthrough-extra-params"] = "true"
    resp = post_json(url, body, headers=headers, timeout=300.0)
    if resp.get("http_status") != 200:
        return {
            "http_status": resp.get("http_status"),
            "error": resp.get("error", "")[:1000],
        }
    j = resp["json"]
    choices = j.get("choices") or []
    text = ""
    finish = None
    if choices:
        text = str(choices[0].get("text", ""))
        finish = choices[0].get("finish_reason")
    return {
        "http_status": 200,
        "text": text,
        "text_preview": text[:300],
        "finish_reason": finish,
        "keys": sorted(j.keys()),
        "usage": j.get("usage"),
    }


def run_bifrost(args: argparse.Namespace) -> dict[str, Any]:
    out: dict[str, Any] = {
        "description": (
            "Bifrost :8081 (backend old :8090). top_k=1 must be deterministic with the "
            "passthrough header (forwarded) and ignored/stripped without it."
        ),
        "url": args.bifrost_url,
        "prompt": FIXED_PROMPT,
        "max_tokens": 32,
    }
    for passthrough in (False, True):
        key = "with_header" if passthrough else "without_header"
        out[key] = {}
        for top_k in (1, 64):
            runs = []
            for _ in range(2):
                r = _bifrost_request(
                    args.bifrost_url,
                    FIXED_PROMPT,
                    top_k=top_k,
                    max_tokens=32,
                    passthrough=passthrough,
                )
                runs.append(r)
            texts = [r.get("text", "") for r in runs]
            identical = len(texts) == 2 and texts[0] == texts[1]
            out[key][f"top_k_{top_k}"] = {
                "runs": runs,
                "repeat_identical_text": identical,
                "http_statuses": [r.get("http_status") for r in runs],
            }
            print(
                f"[bifrost {key} top_k={top_k}] http={out[key][f'top_k_{top_k}']['http_statuses']} "
                f"repeat_identical={identical} preview={texts[0][:60]!r}",
                flush=True,
            )
        # Compare top_k=1 vs 64 first-run texts
        t1 = out[key]["top_k_1"]["runs"][0].get("text", "")
        t64 = out[key]["top_k_64"]["runs"][0].get("text", "")
        out[key]["top_k1_vs_top_k64_identical"] = t1 == t64
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--old-url", default="http://127.0.0.1:8090")
    parser.add_argument("--fixed-url", default="http://127.0.0.1:8120")
    parser.add_argument("--bifrost-url", default="http://127.0.0.1:8081/v1/completions")
    parser.add_argument("--seeds", default="123,456,789")
    parser.add_argument("--n-predict", type=int, default=128)
    parser.add_argument("--timeout", type=float, default=600.0)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    out_dir = args.out.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    evidence: dict[str, Any] = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "old_props_default_generation_settings": get_json(f"{args.old_url}/props")
        .get("default_generation_settings", {})
        .get("params", {}),
        "fixed_props_default_generation_settings": get_json(f"{args.fixed_url}/props")
        .get("default_generation_settings", {})
        .get("params", {}),
    }
    evidence["old_vs_fixed"] = run_old_vs_fixed(args)
    evidence["fixed_sampler_contract"] = run_fixed_contract(args)
    evidence["bifrost_passthrough"] = run_bifrost(args)
    args.out.write_text(json.dumps(evidence, indent=2) + "\n", encoding="utf-8")
    print(f"saved evidence to {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
