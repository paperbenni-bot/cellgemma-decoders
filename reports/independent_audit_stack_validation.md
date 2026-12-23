# Independent audit of CellGemma inference-stack validation (`norman/both_genes_unseen`)

- **Audit date (UTC):** 2026-12-23
- **Auditor branch:** `audit-stack-validation` (based on `1c8e3dd`, not merged)
- **Worktree:** `/home/bioarmbox/stuff/cellgemma-decoders-audit-stack`
- **Audit script:** `scripts/independent_audit_stack_validation.py`
- **Machine-readable summary:** `reports/audit_stack/audit_summary.json`
- **Scope:** read-only audit of the frozen cache, prepared EvalBundle, official/custom decoders, stack reports, and reproduction reference; CPU-only, no GPU jobs, no services restarted.

## Verdict

**PASS WITH MINOR REPORT ISSUES.** No material numerical discrepancy was found in the completed run:

- **Cache completeness:** 160/160 unique `condition_id × draw_index` records covering all 10 conditions × 16 draws; SHA256 `bdc214e12c46cd66d7f0e9aec01648891a488a27c4eb11ea534df0bda7ffc6ea`; 11,934,848 bytes.
- **Independent scoring:** all reported per-condition means, bootstrap CIs, paired official-vs-custom differences/CIs, M-curve values, CSVs, and `score_setting` outputs reproduced to **0.0 absolute difference** using an independent code path built on the released reproduction decoder/scorer and our own Pearson/bootstrap computations.
- **Prompt/token/bundle integrity:** all 160 prompts match the reproduction `build_prompt` character-for-character; all prompt/token hashes, prompt manifest rows, bundle hashes, raw input hashes, split-manifest hash, and generation-status counts match. HF token IDs were recomputed for all 160, and llama.cpp `/tokenize` was re-run for all 160 against the same Q8_0 model tokenizer on the available `:8090` endpoint (the dedicated `:8120` server was stopped): 160/160 exact ID-hash matches.
- **Sampler/Bifrost/precision artifacts:** stored token-level evidence was independently re-compared and supports the report's claims; live `:8090` `/props` confirms default `min_p=0.05` and the default sampler chain; `:8120` is stopped as expected; Bifrost `:8081` health is OK.
- **Report issues:** only wording, table formatting, missing caveats, and one premise correction (seed stride below). None changes the Headline results.

**Premise correction — seed formula:** The task headline says seeds follow `base_seed + condition_index*16 + draw`. The actual cache follows the reproduction formula **`base_seed + condition_index*max(100, M) + draw = 1000 + 100*condition_index + draw`** (range 1000–1915). This formula matches **160/160** records; the `*16` formula matches **0/160**. The stack report §9 states the correct `max(100,M=16)` formula.

## 1. Independently recomputed headline numbers

| Decoder / mode | Pop Δ (±SEM) | Pop Δ 95% CI | Pair Δ (±SEM) | Pair Δ 95% CI | CoD@20 direct | WS fraction | Duplicate fraction | EOS fraction |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| official / official | 0.431722 ± 0.026518 | [0.382011, 0.479655] | 0.558430 ± 0.025429 | [0.509803, 0.604752] | 0.898860 | 0.413326 (41.33%) | 0.068514 (6.85%) | 0.8625 (86.25%) |
| official / dedup | 0.440387 ± 0.026084 | [0.390899, 0.487358] | 0.554846 ± 0.024652 | [0.508067, 0.600388] | 0.896900 | 0.419273 (41.93%) | 0.068514 (6.85%) | 0.8625 (86.25%) |
| custom / official | 0.448500 ± 0.031417 | [0.389272, 0.505051] | 0.531437 ± 0.029056 | [0.474257, 0.583794] | 0.915496 | 0.067876 (6.79%) | 0.068514 (6.85%) | 0.8625 (86.25%) |
| custom / dedup | 0.456938 ± 0.030216 | [0.399841, 0.511063] | 0.536370 ± 0.027186 | [0.482991, 0.585281] | 0.914413 | 0.070340 (7.03%) | 0.068514 (6.85%) | 0.8625 (86.25%) |

- **Counts/tokens:** EOS 138/160 = 86.25%, length/limit 22/160 = 13.75%, mean `n_tokens` 2764.05625, max 8192, total 442,249 tokens. `n_tokens` includes the terminating `<eos>` token for EOS draws; token IDs also include it, while stored `text` excludes it. All 160 token-ID sequences decode to the stored text (0 mismatches), no EOS/turn token appears inside a generation, and no record has inconsistent finish/stop fields.
- **Baselines (slot 2 `cell` prior, prepared bundle):** Prior m16 Pop = **0.3355407555 ± 0.024973**, Prior m16 Pair = **0.6393636246 ± 0.022556**, Prior Δ = **0.6387391087 ± 0.022698**, MS raw = **0.6387391087**, MS paired μ-clamp = **0.6387441993**, MS paired bundle all-control-PB column = **0.6402181501**, `ub_sh` = **0.6963407416**, `ub_hvf` = **0.9193065435**, `ub_hvf_ic` = **0.9122215970**. All match `norman_both_genes_unseen_baselines.json`, `baselines_parity.json`, and reproduction `score_setting` (max diff 0.0 on the compared keys; direct independent Pearson matches to ≤6.6e-15).
- **Reference values confirmed:** Paper Table A.9 for this setting is CG `0.550 ± 0.025`, MS `0.492`, UB `0.937`; `cellgemma-reproduction/recipes/RESULTS.md` row has CG Pop `0.435`, dedup `0.447`, Pair `0.565`, Prior Pop `0.336`, Prior Pair `0.639`, Prior Δ `0.639`, EOS `86.9%`, WS `41.8%`.
- **Bootstrap CIs:** independently recomputed with the stack's documented condition-level percentile bootstrap (`n_boot=10000`, seed `20261223`, n=10 conditions) for all reported metrics, M-curve points, and paired official−custom differences: max absolute difference **0.0** across all compared means/SEMs/CI bounds/win counts. CIs resample conditions, not draws; they are wide and unadjusted for multiple comparisons.
- **Paired official − custom (official mode):** Pop `-0.016778` CI `[-0.032534, -0.003688]` (official wins 2/10); Pair `+0.026993` CI `[0.015424, 0.039666]` (10/10); CoD@20 `-0.016636` CI `[-0.027356, -0.008434]` (0/10); WS `+0.345450` CI `[0.300871, 0.406221]` (10/10). Dedup mode: Pop `-0.016551` CI `[-0.031833, -0.003084]` (2/10); Pair `+0.018476` CI `[0.005811, 0.031180]` (8/10); CoD@20 `-0.017513` CI `[-0.027538, -0.009753]` (0/10); WS `+0.348933` CI `[0.305188, 0.408740]` (10/10). Thus custom has higher Pop Δ and CoD@20, far lower wrong-sign fraction, but lower Pair Δ; direction is not a uniform improvement and should not be summarized as such.
- **M-curve:** verified as **first-M draws by `draw_index` 0..M−1**; paired curve reproduces `evaluate_condition_predictions.m_curve`, and Pop curve is `corr(mean_m(pred_expr_m) − μ_ctrl, true_delta)`. Reported grid is `{1,2,4,8,16}` only (not every integer); we also computed M=1..16 in the JSON summary.

| Decoder / mode | Curve | M=1 | M=2 | M=4 | M=8 | M=16 |
|---|---|---:|---:|---:|---:|---:|
| official / official | paired | 0.4334 | 0.4724 | 0.5115 | 0.5468 | 0.5584 |
| official / official | pop | 0.1490 | 0.1931 | 0.2969 | 0.3729 | 0.4317 |
| official / dedup | paired | 0.4671 | 0.4908 | 0.5241 | 0.5491 | 0.5548 |
| official / dedup | pop | 0.1703 | 0.2133 | 0.3182 | 0.3874 | 0.4404 |
| custom / official | paired | 0.4551 | 0.4731 | 0.4976 | 0.5259 | 0.5314 |
| custom / official | pop | 0.1845 | 0.2374 | 0.3356 | 0.4044 | 0.4485 |
| custom / dedup | paired | 0.4773 | 0.4935 | 0.5136 | 0.5342 | 0.5364 |
| custom / dedup | pop | 0.2017 | 0.2553 | 0.3531 | 0.4160 | 0.4569 |

Numbers are means over the 10 conditions and match `reports/norman_both_genes_unseen_m_curve.csv` exactly. The paired curve is slightly non-monotone between a few adjacent M values (e.g. official/official full M=12 0.5558 → M=13 0.5535); the report's coarse grid is fine but "M-curve for M=1..16" should not imply every integer is in the table.

## 2. Cache, prompt, tokenizer, and bundle integrity

- **Records/metadata:** 160 unique keys, 10 conditions in prepared bundle order, draws 0–15 complete per condition; all records uniformly `backend=llama.cpp`, `llama_url=http://127.0.0.1:8120`, Q8_0 GGUF path/alias `cellgemma-e4b-fixed`, model revision `6212145e...`, llama.cpp `1.1.1-dev build 13004 commit a105b1924`, `sampling` `{temperature:0.7, top_k:64, top_p:0.95, min_p:0.0, max_new_tokens:8192, base_seed:1000, samplers:[temperature,top_k,top_p], stop:[<eos>,<turn|>]}`, and `server_default_params` with `min_p=0.0` and fixed chain. No record references `:8090` or old defaults; every record's `llama_tokens_evaluated` equals `prompt_token_count`.
- **Stop/token semantics:** 138 records finish `eos` with last token ID 1, and 22 finish `length`/`limit` at exactly 8192 tokens. `text == raw_text.strip()` for all 160; no stopping word/turn stop was used in the main run (`stopping_word` null); token-ID decode matches text 160/160.
- **Prompt reconstruction:** rebuilding all 160 prompts with `cellgemma_benchmark.prompts.build_prompt` from the prepared `cell`, slot 2, `sampled_ctrls`/`sampled_baselines` and `pert_text` gives 0 mismatches in raw prompt, sent prompt (`<|turn>user\n...<turn|>\n<|turn>model\n`), HF full prompt (`<bos>` prefix), SHA256 hashes, token count, token-ID hash, single BOS id 2, and seed. Prompt manifest has 160 rows and zero mismatches; lengths 4419–5444. HF tokenization recomputed with the local tokenizer matches all 160 stored token-ID hashes.
- **Llama tokenization:** stored preflight documents 160/160 exact matches (`all_equal=true`, 0 mismatches) against `:8120`. We independently called `/tokenize` for all 160 prompts on `:8090` (same Q8_0 GGUF; `:8120` was stopping/stopped when audited) and got 160/160 exact ID-hash matches.
- **Bundle/raw data:** recomputed bundle file hashes and combined manifest SHA `c43c38ca11fd09704c29649135b0add2e5669fe9041f84bc7198aaf827ea39d5` match preflight; all four raw input file hashes match `prepared_norman_metadata.json`; split manifest SHA `e6a45297...` matches `READY` and `splits/audit_splits.py` rerun reports PASSED (32 settings, 0 violations). `prior_delta` is exactly identical across all 10 conditions (max row diff 0.0); `max(sampled_baselines − max(0, sampled_ctrls + prior_delta))` is exactly 0.0 in float32 (2.35e-7 if checked after casting to float64, a harmless rounding-order difference).
- **Known wording error in report:** §4.1 says "all arrays finite/nonnegative". All arrays are finite and expression/control/baseline arrays are nonnegative, but `prior_delta` is signed (**60,240 negative entries**, range `[-0.227025, 0.397217]`). Correct wording would distinguish signed priors from nonnegative expression arrays.

## 3. Sampler, Bifrost, Q8/BF16, and report-claim checks

- **Old `:8090` vs fixed `:8120` smoke:** recomputed from stored token lists: **0/3** seeds exact, mean position match **0.520833** (report says 0.521), mean SequenceMatcher ratio **0.40625** (0.406), first divergence indices 3/7/7; per-request `min_p=0 + explicit chain` on old `:8090` matched fixed tokens **3/3**. Stored response settings show fixed `min_p=0.0`, chain `[temperature, top_k, top_p]` vs old `min_p=0.05000000074505806`, chain `[penalties, dry, top_n_sigma, top_k, typ_p, top_p, min_p, xtc, temperature]`. Live `:8090 /props` confirms old defaults; `:8120` is stopped so its stored preflight is the live-default evidence for the fixed server.
- **Fixed sampler contract:** recomputed: `top_k=1` repeat identical true, `top_k=64` repeat identical true, `top_k=1` vs `top_k=64` differ at token 1 with position match 0.500; fixed response settings show `min_p=0.0` and chain `[temperature,top_k,top_p]`. Bifrost evidence: without header `top_k=1` repeat false; with `x-bf-passthrough-extra-params: true` `top_k=1` repeat true; `top_k=64` repeats false both ways; all HTTP 200. Live `:8081/health` OK. This supports the passthrough/header claim. Note we did not issue generation requests during audit (CPU-only/no-GPU constraint), so Bifrost and fixed-server claims are verified from stored evidence plus live health/props, not a fresh generation probe.
- **Q8 vs BF16 greedy smoke:** independent recomputation from the stored 128-token lists gives exact false, shared prefix 7, first divergence index 7, position match 0.5546875, SequenceMatcher ratio 0.34375; both lists have 128 tokens and no stop token. Prompt hashes/token IDs match the frozen cache. Evidence supports the report's numbers (Q8 11.836 s vs BF16 39.675 s, load 23.366 s/15.461 GB, stochastic 64 tokens 3.143 tok/s, BF16 `cuda:0`/`torch.bfloat16`). **What it does not show:** this is one prompt, 128 greedy tokens, with llama.cpp `top_k=1`/T=0.7/seed 0 vs Transformers `do_sample=False`; it does not measure BF16-vs-Q8 score or distributional-metric agreement on this split. The report's caveat correctly calls Q8 a confound and the shared prefix 7/128, but the phrase "top-gene structure and distributional metrics are the meaningful comparison target" is an inference/hypothesis, not established by this smoke. A BF16 score comparison would be needed to quantify the metric gap.
- **Head snippets:** the report's 120-char Q8 "head" ends mid-token with a dangling `+`; `reports/precision_smoke_q8_vs_bf16.json` truncates the head at 300 chars (ending mid-token at `-T`). Full 128-token lists remain intact in `work/stack/evidence/bf16_smoke*.json`; comparison metrics are exact. This is a presentation issue only.
- **Report numeric tables:** all 64 main-table cells, 40 M-curve cells, 10 per-condition rows, and 8 paired-comparison rows match the report values at displayed precision (0 mismatches). **Formatting bug:** §6.2 condition IDs contain unescaped `|` inside a GFM table, so each condition row has 12 pipes instead of 10 delimiters; the table will render with extra columns unless pipes are escaped (`\|`). Also rows labelled `WS %`, `Duplicate %`, `EOS/stop %` display fractions (0.413, 0.069, 0.863), not percentages; label or multiply consistently.

## 4. Custom decoder provenance and sensitivity

- The custom artifact (`asym_a50/per_pb_cap150_ot_zeroup_seed0`, 2,619 trainable params, 12-input/3×32 ReLU MLP with the same bounded-exp expression decoder) loads strictly and has the same 18,149-gene vocabulary/order as the bundle. Its metadata records training on `norman_train_data/per_pb_cap150_ot_zeroup` (101 train conditions, 40,236,900 gene-level rows); `condition_slot_rows.parquet` train `pert_id`s have **zero overlap** with the 10 eval conditions. Sibling `leakage_audit.json` records train/eval condition disjointness and train-half-A-only priors, but the stack report does not disclose the custom decoder's local provenance/selection.
- **Seed sensitivity (new audit check):** across the five `asym_a50/per_pb_cap150_ot_zeroup_seed{0..4}` artifacts on the same frozen cache, official-mode Pop Δ ranges **0.4445–0.4669**, Pair Δ **0.5268–0.5449**, WS **3.87–7.79%**; dedup Pop **0.4569–0.4708**, Pair **0.5358–0.5462**. Reported seed0 (Pop 0.4485, Pair 0.5314, WS 6.79%) is not cherry-picked as the best seed; it is near the low end for Pop/Pair and high for WS among these five. The qualitative direction (custom higher Pop/CoD, lower Pair, much lower WS than official) holds, but the report should disclose that this is one locally trained variant/seed.

## 5. Report discrepancies, caveats, and residual risks

### Report issues found

| Severity | Location | Issue / correction |
|---|---|---|
| Premise correction | Task headline vs cache (report §9 correct) | Seeds are `1000 + 100*i + draw`, not `1000 + 16*i + draw`. |
| Wording | §4.1 | "all arrays finite/nonnegative" is false for signed `prior_delta` (60,240 negatives). |
| Formatting | §6.2 | Unescaped `|` in condition IDs breaks GFM table cells; escape pipes. |
| Labeling | §6/§7 tables | `%` columns show fractions (0.413 = 41.3%); rename or multiply by 100. |
| Formatting | §5.2 / `precision_smoke_q8_vs_bf16.json` | 120/300-char "head" snippets truncate mid-token without ellipsis (Q8 report snippet ends in `+`). |
| Overstatement | §9 precision caveat | Single-prompt greedy smoke does not establish distributional-metric preservation; it only shows greedy token divergence; no BF16 score comparison exists for this split. |
| Missing caveat | §7/§9 | Custom decoder is locally trained on train-only data, disjoint from eval conditions, one of multiple seeds/variants; seed0 is near low end, not best, but selection/provenance should be stated. |
| Missing caveat | §9 | 22/160 (13.75%) draws hit the 8192 cap and are scored from partial token lists; EOS 86.25% vs 86.9% in the H100/BF16 reference. State truncation inclusion/sensitivity. |
| Clarification | §4.2 | `parity_diffs max=6.55e-15` includes the direct-formula check; reproduction scorer prior parity is exact 0.0. `ms_paired_bundle=0.640218` is copied from prepared conditions metadata (all-control-PB definition), not recomputed from bundle arrays; deterministic reproduction `ms_paired` is 0.638744. |
| Clarification | §9 M/UB caveat | Paper defines M as all pseudobulks per condition (`floor(N_cells/k)`; this split has 19–111 treated PBs) and does not state M=16. Stored `ub_sh=0.696341` vs Paper UB 0.937 is unresolved (stored `ub_hvf=0.919307` is closer); call the UB comparison unresolved, not directly comparable. |
| Hygiene | `reports/partial_condition0_m16_{summary,parity}.json` | Stale preliminary partial-condition artifacts remain beside the complete report; label or remove. |

### Residual risks

1. **Precision confound:** headline generation is Q8_0 llama.cpp; paper and H100 reference are BF16. The only Q8-vs-BF16 probe is one prompt/128 greedy tokens and already diverges after token 7. No BF16 score comparison on this exact split exists, so Q8-vs-BF16 shifts in Pop/Pair/WS/CoD remain unquantified.
2. **M=16 sampling assumption:** reproduction evaluates with 16 sampled control/latent draws; paper text describes using all per-condition pseudobulks and does not state M=16. Results are conditional on reproduction's M=16 protocol and split recovery tier (`eqm6_locked`), not a decimal reproduction of Paper Table A.9.
3. **Small N / analysis flexibility:** only 10 held-out conditions; CIs are condition-level percentile bootstraps with n=10 and no multiplicity correction. The small official-vs-custom differences (especially Pop ~0.017 and dedup Pair ~0.018) should be framed as exploratory diagnostics, not definitive model ranking.
4. **Truncation:** 22/160 generations are capped at 8192 tokens; metrics include partial generations. EOS/stop and tail behavior are close to the H100/BF16 reference (86.25% vs 86.9%) but truncation sensitivity is untested.
5. **UB definition:** stored split-half UB differs substantially from Paper Table A.9 UB (0.696 vs 0.937); the report discloses this but cannot resolve it from released code/bundle arrays. Treat reported UB numbers as builder-specific diagnostics.
6. **Operational-state caveat:** the dedicated `:8120` server was stopped at audit time; fixed-server defaults are supported by stored preflight/record metadata, while live checks were limited to `:8090` tokenizer/old defaults and `:8081` health. No generation/Bifrost requests were rerun (CPU-only/no-GPU audit).

## 6. Reproduction of this audit

```bash
cd /home/bioarmbox/stuff/cellgemma-decoders-audit-stack
PYTHONDONTWRITEBYTECODE=1 \
  /home/bioarmbox/stuff/cellgemma-decoders-work/stack/.venv/bin/python \
  scripts/independent_audit_stack_validation.py \
  --llama-tokenize-url http://127.0.0.1:8090/tokenize \
  --out reports/audit_stack/audit_summary.json
```

The script writes only the audit JSON summary, uses `/tmp` only for transport if needed, does not import `cellgemma_stack`, and does not modify the frozen work area, `main`, or other worktrees.
