#!/usr/bin/env python3
"""Render ``reports/stack_validation_norman.md`` from collected machine-readable artifacts."""

from __future__ import annotations

import argparse
import csv
import json
import math
import time
from pathlib import Path
from typing import Any

DEFAULT_WORK = Path("/home/bioarmbox/stuff/cellgemma-decoders-work")


def _load(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _f(v: Any, nd: int = 3) -> str:
    try:
        x = float(v)
    except (TypeError, ValueError):
        return "—"
    if not isinstance(x, float) or math.isnan(x):
        return "—"
    return f"{x:.{nd}f}"


def _ms(m: dict[str, Any] | None, key: str, nd: int = 3) -> str:
    if not isinstance(m, dict):
        return "—"
    mean = m.get(key)
    sem = m.get(f"{key}_sem")
    if mean is None:
        return "—"
    return f"{_f(mean, nd)} ± {_f(sem, nd)}" if sem is not None else _f(mean, nd)


def _ci(summary: dict[str, Any] | None, key: str) -> str:
    if not isinstance(summary, dict):
        return "—"
    ci = (summary.get("bootstrap_ci") or {}).get(key)
    if not ci:
        return "—"
    return f"[{_f(ci.get('ci_low'))}, {_f(ci.get('ci_high'))}]"


def _mcurve_table(summary: dict[str, Any]) -> list[str]:
    lines = [
        "| Decoder / mode | Curve | M=1 | M=2 | M=4 | M=8 | M=16 |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for decoder_label in ("official", "custom"):
        d = summary.get(decoder_label) or {}
        for mode in ("official", "dedup"):
            m = d.get(mode)
            if not isinstance(m, dict):
                continue
            curves = m.get("m_curve") or {}
            curves_pop = m.get("m_curve_pop") or {}
            for label, curve in (
                ("paired (repro m_curve)", curves),
                ("pop (first-M draws)", curves_pop),
            ):
                cells = []
                for mm in ("1", "2", "4", "8", "16"):
                    v = curve.get(mm)
                    if isinstance(v, dict):
                        cells.append(_f(v.get("mean")))
                    elif isinstance(v, (int, float)):
                        cells.append(_f(v))
                    else:
                        cells.append("—")
                lines.append(
                    f"| {decoder_label} / {mode} | {label} | "
                    + " | ".join(cells)
                    + " |"
                )
    return lines


def _read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _score_table(summary: dict[str, Any]) -> list[str]:
    rows = [
        ("Pop Δ (§M.3 primary)", "cg_pop"),
        ("Pair Δ", "cg_paired"),
        ("Prior m16 Pop", "prior_pop"),
        ("Prior m16 Pair", "prior_paired"),
        ("Prior Δ", "prior_delta"),
        ("MS raw (Eq. M.12 computed)", "ms_raw"),
        ("MS paired (mu clamp)", "ms_paired"),
        ("MS paired (bundle all-ctrl PBs)", "ms_paired_bundle"),
        ("UB_sh (bundle)", "ub_sh"),
        ("UB_hvf (bundle)", "ub_hvf"),
        ("CoD@20 direct", "r2_20_cod_direct"),
        ("WS frac", "wrong_sign_frac"),
        ("Duplicate frac", "duplicate_frac"),
        ("EOS/stop frac", "eos_rate"),
        ("Mean tokens", "mean_tokens"),
        ("Max tokens (per-cond mean)", "max_tokens"),
    ]
    lines = [
        "| Metric | official / official | official / dedup | custom / official | custom / dedup |",
        "|---|---:|---:|---:|---:|",
    ]
    off = summary.get("official") or {}
    cus = summary.get("custom") or {}
    for label, key in rows:
        cells = []
        for d, mode in (
            (off, "official"),
            (off, "dedup"),
            (cus, "official"),
            (cus, "dedup"),
        ):
            cells.append(
                _ms(d.get(mode), key, 1 if key in ("mean_tokens", "max_tokens") else 3)
            )
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    lines.append("")
    lines.append(
        "| Metric | official/official 95% bootstrap CI | custom/official 95% bootstrap CI |"
    )
    lines.append("|---|---:|---:|")
    for label, key in (
        ("Pop Δ", "cg_pop"),
        ("Pair Δ", "cg_paired"),
        ("CoD@20 direct", "r2_20_cod_direct"),
        ("WS frac", "wrong_sign_frac"),
        ("Duplicate frac", "duplicate_frac"),
        ("EOS/stop frac", "eos_rate"),
        ("Mean tokens", "mean_tokens"),
    ):
        lines.append(
            f"| {label} | {_ci(off.get('official'), key)} | {_ci(cus.get('official'), key)} |"
        )
    return lines


def _paired_table(summary: dict[str, Any]) -> list[str]:
    comps = summary.get("comparisons") or {}
    if not comps:
        return ["_Custom decoder not available at scoring time; comparison pending._"]
    lines = [
        "| Mode | Metric | Official mean | Custom mean | Official − custom | 95% bootstrap CI | Official wins |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for mode in ("official", "dedup"):
        comp = comps.get(mode)
        if not comp:
            continue
        for key in ("cg_pop", "cg_paired", "r2_20_cod_direct", "wrong_sign_frac"):
            m = (comp.get("metrics") or {}).get(key)
            if not m:
                continue
            ci = f"[{_f(m.get('ci_low'))}, {_f(m.get('ci_high'))}]"
            lines.append(
                f"| {mode} | {key} | {_f(m.get('official_mean'))} | {_f(m.get('custom_mean'))} | "
                f"{_f(m.get('mean_diff'))} | {ci} | {m.get('n_a_gt_b')}/{m.get('n')} |"
            )
    return lines


def _condition_table_from_csv(per_cond_csv: Path, summary: dict[str, Any]) -> list[str]:
    rows = _read_csv(per_cond_csv)
    if not rows:
        return ["_Per-condition CSV not available yet._"]
    official_official = {
        r["condition_id"]: r
        for r in rows
        if r.get("decoder") == "official" and r.get("mode") == "official"
    }
    custom_official = {
        r["condition_id"]: r
        for r in rows
        if r.get("decoder") == "custom" and r.get("mode") == "official"
    }
    lines = [
        "| Condition | Official Pop | Official Pair | Official WS | Official EOS | Custom Pop | Custom Pair | Custom WS | Mean tokens |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for cid in sorted(official_official):
        r = official_official[cid]
        c = custom_official.get(cid)
        cid_escaped = cid.replace("|", "\\|")
        lines.append(
            f"| `{cid_escaped}` | {_f(r.get('cg_pop'))} | {_f(r.get('cg_paired'))} | "
            f"{_f(r.get('wrong_sign_frac'))} | {_f(r.get('eos_rate'))} | "
            f"{_f(c.get('cg_pop')) if c else '—'} | {_f(c.get('cg_paired')) if c else '—'} | "
            f"{_f(c.get('wrong_sign_frac')) if c else '—'} | {_f(r.get('mean_tokens'), 1)} |"
        )
    return lines


def render(reports_dir: Path) -> str:
    preflight = _load(reports_dir / "norman_both_genes_unseen_preflight.json") or {}
    baselines_parity = _load(reports_dir / "baselines_parity.json") or {}
    sampler = _load(reports_dir / "sampler_verification.json") or {}
    precision = _load(reports_dir / "precision_smoke_q8_vs_bf16.json") or {}
    smoke = _load(reports_dir / "smoke_evidence.json") or {}
    status = _load(reports_dir / "generation_status.json") or {}
    scores = _load(reports_dir / "norman_both_genes_unseen_scores.json")
    parity = _load(reports_dir / "scorer_parity.json")
    summary_sc = scores or {}
    server = preflight.get("server") or {}
    bundle = preflight.get("bundle_manifest") or {}
    results_ready = bool(
        scores
        and not summary_sc.get("official", {}).get("official", {}).get("is_partial")
    )

    lines: list[str] = []
    lines.append(
        "# CellGemma inference-stack validation: `norman/both_genes_unseen` (N=10, slot 2 `cell` prior, M=16)"
    )
    lines.append("")
    lines.append(
        f"**Report generated (UTC):** {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}  "
    )
    lines.append(
        "**Provenance:** originally generated on branch `stack-validation` (merged into `main` at `54bdd15`; "
        "independent audit merged at `543db5a`)  "
    )
    lines.append("**Worktree:** `/home/bioarmbox/stuff/cellgemma-decoders-stack`  ")
    lines.append(
        "**Shared work data:** `/home/bioarmbox/stuff/cellgemma-decoders-work/stack/`"
    )
    lines.append("")
    lines.append("## 1. Status summary")
    lines.append("")
    if results_ready:
        off = summary_sc.get("official", {}).get("official", {})
        offd = summary_sc.get("official", {}).get("dedup", {})
        lines.append(
            f"**Full M=16 generation and scoring complete.** "
            f"Cache records: {status.get('n_records', '—')}/{status.get('total_expected_draws', 160)} "
            f"({100 * float(status.get('completed_fraction', 0.0)):.1f}%). "
            f"Official decoder (raw-order `official` mode): Pop Δ = {_ms(off, 'cg_pop')} (95% CI {_ci(off, 'cg_pop')}), "
            f"Pair Δ = {_ms(off, 'cg_paired')}; `dedup` mode: Pop Δ = {_ms(offd, 'cg_pop')}, Pair Δ = {_ms(offd, 'cg_paired')}."
        )
    else:
        lines.append(
            f"**Full M=16 generation is still in progress at report time.** "
            f"Completed draws: {status.get('n_records', '—')}/{status.get('total_expected_draws', 160)} "
            f"({100 * float(status.get('completed_fraction', 0.0)):.1f}%), "
            f"completed conditions: {status.get('conditions_completed', 0)}/{status.get('conditions_expected', 10)}, "
            f"EOS/stop rate so far: {_f(status.get('eos_rate'))}, mean tokens so far: {_f(status.get('n_tokens_mean'), 1)}. "
            f"Runner PID: `{status.get('runner_pid', '—')}`, log: `{status.get('runner_log', '—')}`. "
            "A background post-processing watcher scores, verifies parity, and commits/pushes the final report when all "
            "160 cached draws are present (see §10). The stack/prompt/sampler/precision/baseline checks below are complete."
        )
    lines.append("")
    lines.append(
        "**Pre-registered primary metric:** Population-control Pearson Δ (`Pop Δ`, Paper §M.3): "
        "`corr(mean_m(pred_expr_m) - mean_ctrl, mean_true_treated - mean_ctrl)` over all 18,149 decoder genes. "
        "All secondary diagnostics are reported alongside it."
    )
    lines.append("")

    lines.append("## 2. Stack configuration and sampler verification")
    lines.append("")
    lines.append("### 2.1 Dedicated fixed llama.cpp server")
    lines.append("")
    lines.append(
        "Existing `:8090` (`llama serve`, PID 2827) was left untouched; it runs without `--min-p`/`--samplers` and "
        "therefore has default `min_p=0.05` and default sampler chain `penalties;dry;top_n_sigma;top_k;typ_p;top_p;min_p;xtc;temperature`. "
        "A separate fixed server was launched on loopback `:8120` using `/home/bioarmbox/.local/bin/llama` "
        "(version `1.1.1-dev build 13004`, commit `a105b1924`) and the same Q8_0 GGUF:"
    )
    lines.append("")
    lines.append("```bash")
    lines.append(
        "/home/bioarmbox/.local/bin/llama serve \\\n"
        "  --model /home/bioarmbox/models/cellgemma/gguf/cellgemma-e4b-Q8_0.gguf \\\n"
        "  --alias cellgemma-e4b-fixed --ctx-size 16384 --n-gpu-layers 99 --flash-attn on --jinja \\\n"
        "  --parallel 1 --batch-size 2048 --ubatch-size 512 --cache-ram 0 \\\n"
        "  --temp 0.7 --top-p 0.95 --top-k 64 --min-p 0.0 --top-nsigma -1 --typical 1.0 \\\n"
        "  --repeat-penalty 1.0 --dry-multiplier 0.0 --xtc-probability 0.0 \\\n"
        '  --samplers "temperature;top_k;top_p" --host 127.0.0.1 --port 8120 --lazy-mode on --load-mode mmap'
    )
    lines.append("```")
    lines.append("")
    dp = server.get("default_params") or {}
    lines.append(
        f"Verified `/props` defaults: `temperature={dp.get('temperature')}`, `top_k={dp.get('top_k')}`, "
        f"`top_p={dp.get('top_p')}`, `min_p={dp.get('min_p')}`, `samplers={dp.get('samplers')}`, "
        f"`top_n_sigma={dp.get('top_n_sigma')}`, `xtc_probability={dp.get('xtc_probability')}`, "
        f"`typical_p={dp.get('typical_p')}`, `repeat_penalty={dp.get('repeat_penalty')}`, "
        f"`dry_multiplier={dp.get('dry_multiplier')}`. Model `{server.get('model_ftype')}` "
        f"(`{server.get('model_path')}`), alias `{server.get('model_alias')}`."
    )
    lines.append("")
    old_vs_fixed = sampler.get("old_vs_fixed", {})
    sum_ovf = old_vs_fixed.get("summary", {})
    fc = sampler.get("fixed_sampler_contract", {})
    bif = sampler.get("bifrost_passthrough", {})
    lines.append("### 2.2 Old `:8090` defaults vs fixed `:8120` smoke")
    lines.append("")
    lines.append(
        f"Fixed short prompt, 128 new tokens, seeds {old_vs_fixed.get('seeds')}, identical request body. "
        f"Old defaults: `min_p={((sum_ovf.get('old_settings') or {}).get('min_p'))}`, "
        f"chain `{(sum_ovf.get('old_settings') or {}).get('samplers')}`. "
        f"Fixed defaults: `min_p={((sum_ovf.get('fixed_settings') or {}).get('min_p'))}`, "
        f"chain `{(sum_ovf.get('fixed_settings') or {}).get('samplers')}`."
    )
    lines.append("")
    lines.append(
        f"- Exact-equal seeds old vs fixed: **{sum_ovf.get('exact_equal_seeds', '—')}/{len(old_vs_fixed.get('seeds', []))}**; "
        f"mean per-position token match: **{_f(sum_ovf.get('mean_position_match_fraction'))}**; "
        f"mean SequenceMatcher ratio: **{_f(sum_ovf.get('mean_sequence_matcher_ratio'))}**."
    )
    lines.append(
        "- Per-seed first divergence indices: "
        + ", ".join(
            f"seed {r.get('seed')} → token {r.get('old_vs_fixed_tokens', {}).get('first_divergence_index')}"
            for r in old_vs_fixed.get("per_seed", [])
        )
        + "."
    )
    lines.append(
        f"- Sending explicit per-request `min_p=0` + `samplers=[temperature,top_k,top_p]` to old `:8090` reproduced the fixed "
        f"server token-for-token on **{sum_ovf.get('old_override_matches_fixed_tokens', '—')}/{len(old_vs_fixed.get('seeds', []))}** seeds, "
        "confirming the behavioral difference is the sampler defaults/chain."
    )
    lines.append("")
    tk1 = fc.get("top_k_1", {})
    tk64 = fc.get("top_k_64", {})
    lines.append("### 2.3 Fixed server sampler-contract tests")
    lines.append("")
    lines.append(
        f"- `top_k=1` vs `top_k=64` (same prompt seed, 64 tokens): different = "
        f"**{fc.get('top_k_1_vs_64', {}).get('different')}** "
        f"(first divergence token {fc.get('top_k_1_vs_64', {}).get('first_divergence_index')}, "
        f"position match {_f(fc.get('top_k_1_vs_64', {}).get('position_match_fraction'))})."
    )
    lines.append(
        f"- Repeat determinism at fixed seed: `top_k=1` repeats identical = **{tk1.get('repeat_identical')}**; "
        f"`top_k=64` repeats identical = **{tk64.get('repeat_identical')}**. "
        f"Response `generation_settings` show `min_p={tk1.get('settings_min_p')}` and "
        f"`samplers={tk1.get('settings_samplers')}`; the sampler chain structurally omits `min_p`, so `min_p` is inactive."
    )
    lines.append("")
    lines.append("### 2.4 Bifrost (`:8081`) passthrough verification")
    lines.append("")
    lines.append(
        "Bifrost routes to old `:8090`. Requests with `top_k=1` are deterministic at T=0.7 only when `top_k` is forwarded; "
        "omitting the passthrough header strips llama.cpp-native fields."
    )
    lines.append("")
    lines.append("| Header | top_k | HTTP | Repeat identical text |")
    lines.append("|---|---:|---:|---:|")
    for key, label in (
        ("without_header", "absent"),
        ("with_header", "`x-bf-passthrough-extra-params: true`"),
    ):
        d = bif.get(key) or {}
        for top_k in ("1", "64"):
            r = d.get(f"top_k_{top_k}") or {}
            lines.append(
                f"| {label} | {top_k} | {r.get('http_statuses')} | {r.get('repeat_identical_text')} |"
            )
    lines.append("")
    lines.append(
        "Without the header, `top_k=1` runs differed (`repeat_identical_text=False`), i.e. `top_k` was stripped/ignored; "
        "with the header, `top_k=1` repeated identically (forwarded). Benchmark generation bypassed Bifrost and used the dedicated "
        "fixed `:8120` server directly."
    )
    lines.append("")

    lines.append("## 3. Exact prompt and tokenizer contract")
    lines.append("")
    rep_par = preflight.get("reproduction_parity", {})
    tok_par = preflight.get("hf_vs_llama_tokenization", {})
    lines.append(
        "- `PRIOR_SPECS` preamble/label/task-slot equality with `cellgemma-reproduction/cellgemma_benchmark/specs.py`: "
        f"**{rep_par.get('prior_specs', {}).get('all_equal')}** (6 modes)."
    )
    lines.append(
        "- Genetic/small-molecule/cytokine/clinical perturbation formatting equality: "
        f"**{rep_par.get('formatting', {}).get('all_equal')}**; HF wrapper equality: "
        f"**{rep_par.get('wrapper', {}).get('hf_wrapper_equal')}** (`<turn|>\\n<|turn>model\\n` suffix)."
    )
    lines.append(
        f"- All **{rep_par.get('prompts', {}).get('compared')}/160** eval prompts (10 conditions × 16 draws) matched "
        f"reproduction `prompts.build_prompt` character-for-character: "
        f"**{rep_par.get('prompts', {}).get('all_equal')}** (mismatches: {rep_par.get('prompts', {}).get('n_mismatches')}). "
        "Prompt contract: `cell` preamble + `Mean Cell Line prediction:` label, genetic `Gene activation: <kg sentence>` + `\\nCell name: K562`, "
        "`Source:` top-1000 strictly-positive control genes descending, prior top-1000 of `max(0, x_ctrl + prior_delta)` descending, `Target: `, "
        "then `<turn|>\\n<|turn>model\\n`."
    )
    lines.append(
        f"- HF tokenizer (`tokenizers` backend from local snapshot) token IDs vs llama.cpp `/tokenize` (`add_special=True` on the no-BOS "
        f"wrapped prompt): **{tok_par.get('compared')}/160 exact matches**, mismatches: {tok_par.get('n_mismatches')}. "
        f"Prompt lengths: {preflight.get('prompt_token_count_min')}–{preflight.get('prompt_token_count_max')} tokens (including exactly one BOS id 2; "
        "llama.cpp adds BOS itself, so the sent prompt omits `<bos>`). Every generation record stores raw builder prompt + SHA256, sent prompt + SHA256, "
        "HF full-prompt SHA256, token count and token-ID SHA256."
    )
    lines.append(
        f"- EvalBundle manifest `combined_sha256`: `{bundle.get('combined_sha256')}`; per-file hashes in "
        "`reports/norman_both_genes_unseen_preflight.json` and `reports/baselines_parity.json`; prompt manifest in "
        "`reports/norman_both_genes_unseen_prompt_manifest.jsonl`."
    )
    lines.append("")

    lines.append("## 4. Prepared data, baselines, and scorer parity")
    lines.append("")
    our_b = baselines_parity.get("our_baselines", {})
    lines.append("### 4.1 Prepared `norman/both_genes_unseen` EvalBundle")
    lines.append("")
    lines.append(
        "- Source: `/home/bioarmbox/stuff/cellgemma-decoders-work/prepared/norman/both_genes_unseen` "
        "(prepared by sibling workstream with `prepare_all --datasets norman --m-samples 16`; `READY` present). "
        "10 conditions, 18,149 genes, M=16 sampled controls, train-only `cell` prior (slot 2), `eqm6_locked` tier; "
        "101 train conditions (71 singles), 17,170 overlapping raw genes; split manifest SHA256 "
        "`e6a45297e6322fc3649ea655ded5b42349213e2f43cc7da3d1257ac87a5b0244`; `splits.audit_splits` PASSED (32 settings, 0 violations); "
        "`splits.verify_inversion` reproduced `r(prior, HF global)=0.9653` for `both_genes_unseen`."
    )
    lines.append(
        "- Structural checks: all 10 rows `prior_mode=cell`, `prior_delta` identical across conditions (cell prior), "
        "`sampled_baselines == max(0, sampled_ctrls + prior_delta)` "
        f"(max abs diff {baselines_parity.get('checks', {}).get('baselines_eq_max0_ctrl_plus_prior_max_abs_diff')}), "
        "all arrays finite; expression, control, and baseline arrays are nonnegative, while `prior_delta` is signed "
        "(60,240 negative entries; range [-0.227025, 0.397217]); 16 distinct sampled control draws per condition; "
        "raw input file SHA256 hashes match prepared metadata."
    )
    lines.append("")
    lines.append("### 4.2 Baselines computed on the bundle vs reproduction")
    lines.append("")
    lines.append(
        "| Quantity | Our bundle computation | Reproduction reference | Note |"
    )
    lines.append("|---|---:|---:|---|")
    lines.append(
        f"| Prior m16 Pop | {_f((our_b.get('prior_pop_m16') or {}).get('mean'), 6)} | "
        f"0.335541 (`recipes/RESULTS.md` 0.336) | exact parity ≤ 6.6e-15 |"
    )
    lines.append(
        f"| Prior m16 Pair | {_f((our_b.get('prior_paired_m16') or {}).get('mean'), 6)} | "
        f"0.639364 (RESULTS 0.639) | exact parity |"
    )
    lines.append(
        f"| Prior Δ (deterministic) | {_f((our_b.get('prior_delta') or {}).get('mean'), 6)} | "
        f"0.638739 (RESULTS 0.639) | = computed MS raw |"
    )
    lines.append(
        f"| MS paired (bundle all control PBs) | {_f((our_b.get('ms_paired_bundle_all_ctrl_pbs') or {}).get('mean'), 6)} | "
        f"— | copied from builder metadata (all-control-PB definition), not recomputed from bundle arrays; "
        f"deterministic evaluator `ms_paired` (μ-clamp) {_f((our_b.get('ms_paired_mu_clamp') or {}).get('mean'), 6)} |"
    )
    lines.append(
        f"| Split-half UB (`ub_sh`, stored by builder) | {_f((our_b.get('bundle_ub_sh') or {}).get('mean'), 6)} | "
        f"0.696341 in repro leaderboard; Paper Table A.9 UB 0.937 | unresolved difference vs Paper UB (see caveats); `ub_hvf` 0.919307 is closer |"
    )
    lines.append(
        f"| UB_hvf (stored) | {_f((our_b.get('bundle_ub_hvf') or {}).get('mean'), 6)} | 0.919307 | stored builder diagnostic |"
    )
    lines.append("")
    lines.append(
        "Reproduction `recipes.score_predictions.score_setting` on the frozen MeanShift predictions matches the bundle prior "
        "baselines to float precision: scorer parity for the prior keys is exact (0.0); `parity_diffs max = 6.55e-15` in "
        "`reports/baselines_parity.json` includes the direct-formula check. `ms_paired_bundle = 0.640218` is copied from builder "
        "metadata (all-control-PB definition) and differs from deterministic reproduction `ms_paired` (μ-clamp) `0.638744`. "
        "Stored split-half `ub_sh = 0.696341` vs Paper Table A.9 UB `0.937` remains unresolved (`ub_hvf = 0.919307` is closer). "
        "Paper Table A.9 reference values for this setting: CG `0.550 ± 0.025`, MS `0.492`, UB `0.937`; independent H100/BF16/vLLM "
        "reproduction: CG Pop `0.435`, Pair `0.565`, Prior Pop `0.336`, Prior Pair `0.639`, EOS `86.9%`, WS `41.8%` (official mode)."
    )
    lines.append("")

    lines.append(
        "## 5. Smokes: generation/stop/decoder parse, Q8 vs BF16, precision caveat"
    )
    lines.append("")
    lines.append("### 5.1 Q8 llama.cpp smokes (condition 0, M=1)")
    lines.append("")
    for name in ("smoke_cond0_m1_256.jsonl", "smoke_cond0_m1_8192.jsonl"):
        s = smoke.get(name)
        if not s:
            continue
        for r in s.get("records", []):
            do = (r.get("decoder") or {}).get("official", {})
            lines.append(
                f"- `{name}` (`{r.get('condition_id')}`, draw {r.get('draw_index')}, seed {r.get('seed')}): "
                f"prompt tokens {r.get('prompt_token_count')} (llama evaluated {r.get('llama_tokens_evaluated')}); "
                f"generated tokens `{r.get('n_tokens')}` (token_ids `{r.get('token_ids_count')}`), "
                f"finish_reason `{r.get('finish_reason')}`, stop_type `{r.get('stop_type')}`, "
                f"stopping_word `{r.get('stopping_word')}`, stopped_by_eos `{r.get('stopped_by_eos')}`; "
                f"elapsed {_f(r.get('elapsed_sec'), 1)} s; official decode: n_up={do.get('n_up')}, n_dn={do.get('n_dn')}, "
                f"duplicate_frac={_f(do.get('duplicate_frac'))}, wrong_sign_frac={_f(do.get('wrong_sign_frac'))}."
            )
    lines.append(
        "- The realistic 8192-cap smoke stopped cleanly via `<eos>` (token id 1 recorded as last generated token; content excludes it); "
        "a unit test covers `<turn|>` word-stop parsing (`stop_type=word`, `stopping_word=<turn|>`), and full-run stop-type counts are "
        "reported in `reports/generation_status.json`. `n_tokens` is `tokens_predicted` from llama.cpp (includes the terminating stop token; "
        "documented for EOS% and mean-token interpretation)."
    )
    lines.append("")
    lines.append("### 5.2 Q8_0 vs BF16 (Transformers) deterministic greedy comparison")
    lines.append("")
    blue = precision.get("bundle_condition", {})
    q8i = precision.get("q8_0_llama_cpp", {})
    bf = precision.get("bf16_transformers", {})
    gc = precision.get("greedy_comparison", {})
    lines.append(
        f"Same condition 0 / draw 0 prompt (`{blue.get('condition_id')}`, {blue.get('prompt_token_count')} tokens, "
        f"HF full-prompt SHA256 `{blue.get('hf_full_prompt_sha256')}`), `max_new_tokens={precision.get('max_new_tokens')}`, greedy "
        "(`top_k=1`/T-scaling → argmax for Q8; `do_sample=False` for BF16). The NVIDIA vLLM container image "
        "`ghcr.io/nvidia-ai-iot/vllm:gemma4-jetson-orin` exists locally, but the container path requires the `vllm_patch/gemma4.py` "
        "k_norm-loading patch and is slower single-stream; Transformers BF16 from the local BF16 snapshot was used for the same-checkpoint "
        "precision probe."
    )
    lines.append("")
    lines.append(
        f"- Q8_0 greedy: {q8i.get('greedy_tokens')} tokens in {_f(q8i.get('greedy_elapsed_sec'), 1)} s; "
        f"head `{str(q8i.get('greedy_text_head', ''))[:120]}…`."
    )
    lines.append(
        f"- BF16 (`{bf.get('device')}`, `{bf.get('param_dtype')}`, load {_f(bf.get('load_sec'), 1)} s, "
        f"{bf.get('gpu_mem_allocated_gb')} GB): greedy {bf.get('greedy_tokens')} tokens in {_f(bf.get('greedy_elapsed_sec'), 1)} s; "
        f"stochastic T=0.7/64 tokens {bf.get('stochastic_m64', {}).get('tokens_per_sec')} tok/s; "
        f"head `{str(bf.get('greedy_text_head', ''))[:120]}…`."
    )
    lines.append(
        "- The displayed head snippets are prefix-truncated mid-token (120 chars in this report; 300 chars in "
        "`reports/precision_smoke_q8_vs_bf16.json`); full token lists remain intact in the raw evidence "
        "(`work/stack/evidence/bf16_smoke*.json`)."
    )
    lines.append(
        f"- Greedy agreement Q8 vs BF16: exact=`{gc.get('exact_equal_raw')}`, shared prefix **{gc.get('common_prefix_len')} tokens**, "
        f"first divergence at token index **{gc.get('first_divergence_index')}**, position match **{_f(gc.get('position_match_fraction'))}**, "
        f"SequenceMatcher ratio **{_f(gc.get('sequence_matcher_ratio'))}**. Both outputs share the same 7-token erythroid/MYC-axis prefix "
        "and then diverge. This single-prompt greedy smoke demonstrates token-level divergence between Q8_0 llama.cpp and BF16 "
        "Transformers; it does NOT establish distributional-metric preservation or quantify score parity, and no BF16 score comparison "
        "exists on this split."
    )
    lines.append(
        "- Full M=16 primary run uses Q8_0 llama.cpp (fast path) with fixed sampling; BF16 full evaluation would be ~3–4× slower on "
        "Transformers and is not used for the headline run. All Q8/quantization caveats are explicit in §9."
    )
    lines.append("")

    lines.append("## 6. Full M=16 results")
    lines.append("")
    if results_ready:
        lines.extend(_score_table(summary_sc))
        lines.append("")
        lines.append(
            "Fraction columns are shown as fractions (e.g., official/official WS 0.413 = 41.3%, official/dedup 0.419 = 41.9%, "
            "custom/official 0.068 = 6.8%, custom/dedup 0.070 = 7.0%; duplicate frac 0.0685 = 6.85%; EOS/stop frac 0.8625 = 86.3%)."
        )
        lines.append("")
        lines.append(
            "### 6.1 M-curve (first-M draws; paired Δ matches reproduction `evaluate_condition_predictions.m_curve`)"
        )
        lines.append("")
        lines.extend(_mcurve_table(summary_sc))
        lines.append("")
        lines.append(
            "### 6.2 Per-condition values (official vs custom, raw-order `official` decode mode)"
        )
        lines.append("")
        lines.extend(
            _condition_table_from_csv(
                reports_dir / "norman_both_genes_unseen_per_condition.csv", summary_sc
            )
        )
        lines.append("")
        lines.append(
            "Per-condition values for `dedup` mode and all diagnostics are in "
            "`reports/norman_both_genes_unseen_per_condition.csv`; full summary including bootstrap CIs is in "
            "`reports/norman_both_genes_unseen_scores.json`."
        )
    else:
        lines.append(
            f"_Pending: {status.get('n_records', '—')}/{status.get('total_expected_draws', 160)} draws completed at report time._ "
            "Partial generation status and per-condition progress are in `reports/generation_status.json`. "
            "When all 160 draws finish, the background watcher will run the official and custom decoders on the frozen cache, "
            "write `reports/norman_both_genes_unseen_scores.json`, `..._metrics_table.csv`, `..._m_curve.csv`, "
            "`..._per_condition.csv`, and re-render this section automatically."
        )
    lines.append("")

    lines.append("## 7. Official vs custom decoder comparison")
    lines.append("")
    if results_ready and summary_sc.get("custom"):
        lines.append(
            f"Custom artifact used: `{summary_sc.get('custom_decoder_dir_requested') or (summary_sc.get('custom', {}).get('official', {}) or {}).get('decoder_dir')}`. "
            "Same frozen token cache, same slot 2, same `max(0, x_ctrl + prior_delta)` baselines and same token parse; "
            "paired differences are official minus custom across the same 10 conditions (95% percentile bootstrap CI over conditions)."
        )
        lines.append("")
        lines.append(
            "**Provenance and seed selection:** this custom decoder (`asym_a50/per_pb_cap150_ot_zeroup_seed0`, 2,619 trainable "
            "parameters, 12-input/3×32 ReLU MLP with the same bounded-exp expression decoder) was locally trained on "
            "`norman_train_data/per_pb_cap150_ot_zeroup` (101 train conditions, 40,236,900 gene-level rows). Its train `pert_id`s "
            "have zero overlap with the 10 eval conditions; train/eval condition disjointness and train-half-A-only priors are "
            "recorded in the sibling leakage audit. It is one of multiple trained variants/seeds; seed 0 was chosen, not selected "
            "as best. Across the five `asym_a50/per_pb_cap150_ot_zeroup_seed{0..4}` artifacts on the same frozen cache (official "
            "mode), Pop Δ ranges 0.4445–0.4669, Pair Δ 0.5268–0.5449, and WS 3.87–7.79% (dedup mode: Pop 0.4569–0.4708, Pair "
            "0.5358–0.5462). Reported seed 0 (Pop 0.4485, Pair 0.5314, WS 6.79%) is near the low end for Pop/Pair and high for WS "
            "among these five, so it is not cherry-picked as the best; the qualitative direction vs official holds across seeds. "
            "Paired differences at N=10 are exploratory diagnostics, not a definitive model ranking: custom has higher Pop Δ and "
            "CoD@20 and far lower WS, but lower Pair Δ, so the direction is not a uniform improvement."
        )
        lines.append("")
        lines.extend(_paired_table(summary_sc))
    elif results_ready:
        lines.append(
            "Custom decoder artifacts exist under `/home/bioarmbox/stuff/cellgemma-decoders-work/decoder/norman_custom/`, "
            "but were not present/loaded at this scoring pass. Re-run the scoring CLI with `--decoder-dir <path>` to add the "
            "paired official-vs-custom comparison on the exact frozen generations."
        )
    else:
        lines.append(
            "Pending full generation; CLI supports `--decoder-dir /home/bioarmbox/stuff/cellgemma-decoders-work/decoder/norman_custom/<variant>` "
            "to decode the same frozen generations with any custom artifact as soon as the cache is complete."
        )
    lines.append("")

    lines.append("## 8. Scorer and decoder parity validation")
    lines.append("")
    if parity:
        dp = parity.get("decoder_reconstruction_parity", {})
        lines.append(
            f"- Decoder reconstruction parity vs reproduction `cellgemma_benchmark.decoder`: "
            f"{dp.get('n_generations')} generations × 2 modes = {dp.get('n_decodes_compared_official_and_dedup')} decodes; "
            f"max |Δpred_expr| = {dp.get('max_abs_diff_pred_expr')}, max |Δpred_delta| = {dp.get('max_abs_diff_pred_delta')}, "
            f"field mismatches = {dp.get('field_mismatches')}; all_equal = `{dp.get('all_equal')}`."
        )
        for key, val in (parity.get("scorer_parity") or {}).items():
            lines.append(
                f"- Reproduction `recipes.score_predictions.score_setting` parity for `{key}`: "
                f"max abs diff over compared keys = {val.get('max_abs_diff')} (all_equal_1e-9 = `{val.get('all_equal_1e-9')}`)."
            )
        for key, val in (parity.get("m_curve_parity") or {}).items():
            lines.append(
                f"- M-curve recomputation parity (`{key}`): max abs mean diff = {val.get('max_abs_diff')} "
                f"(all_equal_1e-9 = `{val.get('all_equal_1e-9')}`)."
            )
    else:
        lines.append(
            "_Full-run scorer parity file not generated yet (smoke scoring parity passed with max diff 0.0 for decoder reconstruction, "
            "reproduction scorer and M-curve on the single-draw smoke; see `work/stack/evidence/smoke_scorer_parity.json`)._"
        )
    lines.append("")

    lines.append("## 9. Caveats and limitations")
    lines.append("")
    lines.append(
        "- **Split tier:** `norman/both_genes_unseen` is `eqm6_locked` (recovered via Eq. M.6 inversion), not paper-named exact; "
        "Google's private split/eval code was not released. Frame comparisons as independent-reproduction/stack validation, not decimal Table A.9 reproduction."
    )
    lines.append(
        "- **Precision:** headline generation is Q8_0 GGUF via llama.cpp, while paper and H100 reproduction used BF16. "
        "The only Q8-vs-BF16 probe is a single prompt / 128 greedy tokens (shared prefix 7/128, position match 0.555); it demonstrates "
        "token-level divergence but does NOT establish distributional-metric preservation or quantify score parity, and no BF16 score "
        "comparison exists on this split. Q8-vs-BF16 shifts in Pop/Pair/WS/CoD remain unquantified."
    )
    lines.append(
        "- **Sampler:** fixed explicit chain `temperature;top_k;top_p` (HF order; T=0.7, top_k=64, top_p=0.95, min_p=0) with penalties/dry/xtc/typical/top_n_sigma disabled; "
        "old `:8090` defaults differed substantially (0/3 seeds equal, ~52% per-position token match). Seeds match reproduction formula "
        "`base_seed(1000) + condition_index*max(100,M=16) + draw = 1000 + 100*condition_index + draw` (range 1000–1915; "
        "matches 160/160 cache records; `condition_index*16` matches 0/160)."
    )
    lines.append(
        "- **M assumption:** M=16 is the independent reproduction default; the extracted report text does not explicitly state M=16 for the 32-setting benchmark "
        "(Paper defines M as all pseudobulks per condition, floor(N_cells/k); this split has 19–111 treated PBs). "
        "Report M-curve for grid M∈{1,2,4,8,16} only (not every integer 1..16)."
    )
    lines.append(
        "- **Truncation:** 22/160 (13.75%) draws hit the 8192-token cap (`finish_reason=length`, `stop_type=limit`) and are included in all "
        "scores from partial token lists; EOS/stop rate is 86.25% (138/160) vs 86.9% in the H100/BF16 reference. Truncation sensitivity is untested."
    )
    lines.append(
        "- **Custom decoder provenance/selection:** the custom artifact is locally trained on train-only data with zero condition overlap "
        "with the 10 eval conditions; seed 0 was chosen among five `asym_a50` seeds (audit sensitivity across seeds 0–4, official mode: "
        "Pop 0.4445–0.4669, Pair 0.5268–0.5449, WS 3.87–7.79%; seed 0 is near the low end, not cherry-picked as best). "
        "Single-seed/variant paired differences are exploratory."
    )
    lines.append(
        "- **Decoding modes:** raw-order `official` preserves duplicates (release behavior); `dedup` removes duplicate genes by first occurrence. "
        "Both are reported with duplicate fraction and wrong-sign fraction; never mixed in one table."
    )
    lines.append(
        "- **Baselines / UB:** computed bundle Prior m16 Pop/Pair and Prior Δ match reproduction RESULTS (0.336 / 0.639 / 0.639). "
        "`ms_paired_bundle = 0.640218` is copied from builder metadata (all-control-PB definition) and differs from deterministic evaluator "
        "`ms_paired` (μ-clamp) `0.638744`; computed deterministic MS raw equals Prior Δ (0.638739) and differs from Paper MS 0.492. "
        "Stored split-half `ub_sh = 0.696341` vs Paper Table A.9 UB `0.937` remains unresolved (stored `ub_hvf = 0.919307` is closer); "
        "treat UB numbers as builder-specific diagnostics, not directly comparable to Paper UB."
    )
    lines.append(
        "- **Controls / priors:** bundle uses disjoint control half B with 16 sampled controls per condition and train-only `cell` prior (slot 2, no leakage); "
        "no test statistics used for priors."
    )
    lines.append(
        "- **Hardware/throughput:** Orin 50W; GPU ~99% load single-stream at ~14–16 tok/s. Generation cache is deterministic/resumable; "
        "n_tokens includes terminating stop token from llama.cpp."
    )
    lines.append("")

    lines.append("## 10. Reproducibility, raw artifact paths, and job status")
    lines.append("")
    lines.append("### Commands")
    lines.append("")
    lines.append("```bash")
    lines.append("cd /home/bioarmbox/stuff/cellgemma-decoders-stack")
    lines.append("export PYTHONPATH=src PYTHONDONTWRITEBYTECODE=1")
    lines.append(
        "VENV=/home/bioarmbox/stuff/cellgemma-decoders-work/stack/.venv/bin/python"
    )
    lines.append("# Prompt/tokenizer/sampler preflight + resumable generation:")
    lines.append(
        "$VENV -m cellgemma_stack.runner --bundle-dir /home/bioarmbox/stuff/cellgemma-decoders-work/prepared/norman/both_genes_unseen \\\n"
        "  --out-jsonl /home/bioarmbox/stuff/cellgemma-decoders-work/stack/generations/norman_both_genes_unseen/main.jsonl \\\n"
        "  --max-tokens 8192 --temperature 0.7 --top-k 64 --top-p 0.95 --min-p 0.0 --base-seed 1000"
    )
    lines.append("# Score frozen cache (official + optional custom --decoder-dir):")
    lines.append(
        "$VENV -m cellgemma_stack.scoring \\\n"
        "  --bundle-dir /home/bioarmbox/stuff/cellgemma-decoders-work/prepared/norman/both_genes_unseen \\\n"
        "  --generations /home/bioarmbox/stuff/cellgemma-decoders-work/stack/generations/norman_both_genes_unseen/main.jsonl \\\n"
        "  --output-dir /home/bioarmbox/stuff/cellgemma-decoders-work/stack/outputs/norman_both_genes_unseen \\\n"
        "  --decoder-dir /home/bioarmbox/stuff/cellgemma-decoders-work/decoder/norman_custom/<variant> --n-boot 10000"
    )
    lines.append("# Tests and lint:")
    lines.append("PYTHONPATH=src $VENV -m pytest tests -q")
    lines.append(
        "uvx ruff check src tests scripts/bf16_smoke.py scripts/verify_baselines.py scripts/verify_scorer_parity.py scripts/verify_sampler_and_bifrost.py scripts/build_reports.py scripts/render_report.py scripts/run_postprocess.py"
    )
    lines.append("```")
    lines.append("")
    lines.append("### Raw artifact paths (not committed)")
    lines.append("")
    lines.append(
        "- Full frozen cache: `/home/bioarmbox/stuff/cellgemma-decoders-work/stack/generations/norman_both_genes_unseen/main.jsonl` "
        f"(SHA256 `{status.get('generations_sha256', '—')}`, {status.get('n_records', '—')} records, {status.get('generations_size_bytes', '—')} bytes)."
    )
    lines.append(
        "- Prompt manifest: `.../generations/norman_both_genes_unseen/prompt_manifest.jsonl`; preflight: `.../main.jsonl.preflight.json`."
    )
    lines.append(
        "- Smoke caches: `.../smoke_cond0_m1_256.jsonl`, `.../smoke_cond0_m1_8192.jsonl`."
    )
    lines.append(
        "- Scoring outputs: `/home/bioarmbox/stuff/cellgemma-decoders-work/stack/outputs/norman_both_genes_unseen/`."
    )
    lines.append(
        "- Raw evidence: `/home/bioarmbox/stuff/cellgemma-decoders-work/stack/evidence/`; logs: `.../stack/logs/`."
    )
    lines.append(
        "- Prepared bundle (read-only): `/home/bioarmbox/stuff/cellgemma-decoders-work/prepared/norman/both_genes_unseen/`; "
        "custom artifacts (read-only): `/home/bioarmbox/stuff/cellgemma-decoders-work/decoder/norman_custom/`."
    )
    lines.append("")
    lines.append("### Job status")
    lines.append("")
    lines.append(
        f"- Runner PID: `{status.get('runner_pid', '—')}`; log: `{status.get('runner_log', '—')}`; "
        f"completed {status.get('n_records', '—')}/{status.get('total_expected_draws', 160)} draws "
        f"({100 * float(status.get('completed_fraction', 0.0)):.1f}%), conditions complete: "
        f"{status.get('conditions_completed', 0)}/{status.get('conditions_expected', 10)}."
    )
    lines.append("- Resume command:")
    lines.append("```bash")
    lines.append(str(status.get("resume_command", "")))
    lines.append("```")
    lines.append(
        "- Dedicated fixed llama.cpp server on `:8120` should be stopped when idle (`kill $(cat /home/bioarmbox/stuff/cellgemma-decoders-work/stack/logs/llama_8120.pid)`); "
        "existing `:8090`/`:8091`/`:8081` services were not modified."
    )
    lines.append("")
    lines.append("## 11. Independent audit and corrections summary")
    lines.append("")
    lines.append(
        "**Audit reference:** `reports/independent_audit_stack_validation.md` (branch `audit-stack-validation`, commit `c46ee78`, "
        "merged into `main` at `543db5a`); machine-readable summary `reports/audit_stack/audit_summary.json`. Verdict: "
        "**PASS with minor report issues**; headline numbers, CIs, M-curve, prompt/token/bundle integrity, sampler/precision evidence, "
        "and parity checks were independently reproduced to 0.0 absolute difference. No headline result changed in this revision."
    )
    lines.append("")
    lines.append("Documentation corrections applied:")
    lines.append("")
    lines.append(
        "- **Seed formula:** documented actual seeds `base_seed(1000) + condition_index*max(100,M=16) + draw = "
        "1000 + 100*condition_index + draw` (range 1000–1915; 160/160 cache records; `condition_index*16` matches 0/160), "
        "and corrected the stale `i*16` seed mention in `docs/protocol-and-feasibility.md`."
    )
    lines.append(
        "- **§4.1 wording:** clarified that `prior_delta` is signed (60,240 negative entries; min -0.227025) and only "
        "expression/control/baseline arrays are nonnegative."
    )
    lines.append(
        "- **§6.2 formatting:** escaped `|` in condition IDs so the GFM per-condition table renders with the intended columns."
    )
    lines.append(
        "- **Table labels:** renamed fraction columns to `WS frac`, `Duplicate frac`, and `EOS/stop frac`, added explicit percentage "
        "equivalents in §6 (41.3%/41.9%/6.8%/7.0%, duplicate 6.85%, EOS/stop 86.3%), and kept values consistent with JSON/CSV."
    )
    lines.append(
        "- **§5.2 truncation:** marked displayed head snippets with ellipses and noted that they are truncated mid-token at 120 chars "
        "in the report (300 chars in `precision_smoke_q8_vs_bf16.json`); full token lists remain intact in raw evidence."
    )
    lines.append(
        "- **Precision caveat scope:** narrowed the Q8-vs-BF16 claim to token-level divergence on the single-prompt/128-token greedy "
        "smoke (7/128 shared prefix, position match 0.555); it does not establish distributional-metric preservation or quantify score "
        "parity, and no BF16 score comparison exists on this split."
    )
    lines.append(
        "- **Missing caveats:** added custom decoder local provenance and seed-selection disclosure (seed 0 chosen; audit sensitivity "
        "across seeds 0–4: Pop 0.4445–0.4669, Pair 0.5268–0.5449, WS 3.87–7.79%; seed 0 near low end, not best); stated that the "
        "22/160 length-capped draws are included in scores; noted `ms_paired_bundle = 0.640218` is copied from builder metadata and "
        "differs from deterministic μ-clamp `ms_paired = 0.638744`; noted stored `ub_sh = 0.696341` vs Paper UB 0.937 remains "
        "unresolved (`ub_hvf = 0.919307` is closer)."
    )
    lines.append(
        "- **Stale artifacts:** removed superseded `reports/partial_condition0_m16_{summary,parity}.json` from git and removed the "
        "partial-snapshot generator/fallback references from the reporting scripts."
    )
    lines.append(
        "- **README:** updated with the stack validation report and independent audit links (plus machine-readable audit summary)."
    )
    lines.append("")
    lines.append(
        "**Verification:** report regenerated from the committed JSON/CSV artifacts with no headline numeric changes; "
        "`uvx ruff check` on touched scripts and the stack prompt/sampler tests pass."
    )
    lines.append("")
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reports-dir", type=Path, required=True)
    args = parser.parse_args()
    md = render(args.reports_dir)
    out = args.reports_dir / "stack_validation_norman.md"
    out.write_text(md, encoding="utf-8")
    print(f"wrote {out} ({len(md)} chars)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
