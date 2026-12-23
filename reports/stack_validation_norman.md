# CellGemma inference-stack validation: `norman/both_genes_unseen` (N=10, slot 2 `cell` prior, M=16)

**Report generated (UTC):** 2026-12-23T21:09:23Z  
**Provenance:** originally generated on branch `stack-validation` (merged into `main` at `54bdd15`; independent audit merged at `543db5a`)  
**Worktree:** `/home/bioarmbox/stuff/cellgemma-decoders-stack`  
**Shared work data:** `/home/bioarmbox/stuff/cellgemma-decoders-work/stack/`

## 1. Status summary

**Full M=16 generation and scoring complete.** Cache records: 160/160 (100.0%). Official decoder (raw-order `official` mode): Pop Δ = 0.432 ± 0.027 (95% CI [0.382, 0.480]), Pair Δ = 0.558 ± 0.025; `dedup` mode: Pop Δ = 0.440 ± 0.026, Pair Δ = 0.555 ± 0.025.

**Pre-registered primary metric:** Population-control Pearson Δ (`Pop Δ`, Paper §M.3): `corr(mean_m(pred_expr_m) - mean_ctrl, mean_true_treated - mean_ctrl)` over all 18,149 decoder genes. All secondary diagnostics are reported alongside it.

## 2. Stack configuration and sampler verification

### 2.1 Dedicated fixed llama.cpp server

Existing `:8090` (`llama serve`, PID 2827) was left untouched; it runs without `--min-p`/`--samplers` and therefore has default `min_p=0.05` and default sampler chain `penalties;dry;top_n_sigma;top_k;typ_p;top_p;min_p;xtc;temperature`. A separate fixed server was launched on loopback `:8120` using `/home/bioarmbox/.local/bin/llama` (version `1.1.1-dev build 13004`, commit `a105b1924`) and the same Q8_0 GGUF:

```bash
/home/bioarmbox/.local/bin/llama serve \
  --model /home/bioarmbox/models/cellgemma/gguf/cellgemma-e4b-Q8_0.gguf \
  --alias cellgemma-e4b-fixed --ctx-size 16384 --n-gpu-layers 99 --flash-attn on --jinja \
  --parallel 1 --batch-size 2048 --ubatch-size 512 --cache-ram 0 \
  --temp 0.7 --top-p 0.95 --top-k 64 --min-p 0.0 --top-nsigma -1 --typical 1.0 \
  --repeat-penalty 1.0 --dry-multiplier 0.0 --xtc-probability 0.0 \
  --samplers "temperature;top_k;top_p" --host 127.0.0.1 --port 8120 --lazy-mode on --load-mode mmap
```

Verified `/props` defaults: `temperature=0.699999988079071`, `top_k=64`, `top_p=0.949999988079071`, `min_p=0.0`, `samplers=['temperature', 'top_k', 'top_p']`, `top_n_sigma=-1.0`, `xtc_probability=0.0`, `typical_p=1.0`, `repeat_penalty=1.0`, `dry_multiplier=0.0`. Model `Q8_0` (`/home/bioarmbox/models/cellgemma/gguf/cellgemma-e4b-Q8_0.gguf`), alias `cellgemma-e4b-fixed`.

### 2.2 Old `:8090` defaults vs fixed `:8120` smoke

Fixed short prompt, 128 new tokens, seeds [123, 456, 789], identical request body. Old defaults: `min_p=0.05000000074505806`, chain `['penalties', 'dry', 'top_n_sigma', 'top_k', 'typ_p', 'top_p', 'min_p', 'xtc', 'temperature']`. Fixed defaults: `min_p=0.0`, chain `['temperature', 'top_k', 'top_p']`.

- Exact-equal seeds old vs fixed: **0/3**; mean per-position token match: **0.521**; mean SequenceMatcher ratio: **0.406**.
- Per-seed first divergence indices: seed 123 → token 3, seed 456 → token 7, seed 789 → token 7.
- Sending explicit per-request `min_p=0` + `samplers=[temperature,top_k,top_p]` to old `:8090` reproduced the fixed server token-for-token on **3/3** seeds, confirming the behavioral difference is the sampler defaults/chain.

### 2.3 Fixed server sampler-contract tests

- `top_k=1` vs `top_k=64` (same prompt seed, 64 tokens): different = **True** (first divergence token 1, position match 0.500).
- Repeat determinism at fixed seed: `top_k=1` repeats identical = **True**; `top_k=64` repeats identical = **True**. Response `generation_settings` show `min_p=0.0` and `samplers=['temperature', 'top_k', 'top_p']`; the sampler chain structurally omits `min_p`, so `min_p` is inactive.

### 2.4 Bifrost (`:8081`) passthrough verification

Bifrost routes to old `:8090`. Requests with `top_k=1` are deterministic at T=0.7 only when `top_k` is forwarded; omitting the passthrough header strips llama.cpp-native fields.

| Header | top_k | HTTP | Repeat identical text |
|---|---:|---:|---:|
| absent | 1 | [200, 200] | False |
| absent | 64 | [200, 200] | False |
| `x-bf-passthrough-extra-params: true` | 1 | [200, 200] | True |
| `x-bf-passthrough-extra-params: true` | 64 | [200, 200] | False |

Without the header, `top_k=1` runs differed (`repeat_identical_text=False`), i.e. `top_k` was stripped/ignored; with the header, `top_k=1` repeated identically (forwarded). Benchmark generation bypassed Bifrost and used the dedicated fixed `:8120` server directly.

## 3. Exact prompt and tokenizer contract

- `PRIOR_SPECS` preamble/label/task-slot equality with `cellgemma-reproduction/cellgemma_benchmark/specs.py`: **True** (6 modes).
- Genetic/small-molecule/cytokine/clinical perturbation formatting equality: **True**; HF wrapper equality: **True** (`<turn|>\n<|turn>model\n` suffix).
- All **160/160** eval prompts (10 conditions × 16 draws) matched reproduction `prompts.build_prompt` character-for-character: **True** (mismatches: 0). Prompt contract: `cell` preamble + `Mean Cell Line prediction:` label, genetic `Gene activation: <kg sentence>` + `\nCell name: K562`, `Source:` top-1000 strictly-positive control genes descending, prior top-1000 of `max(0, x_ctrl + prior_delta)` descending, `Target: `, then `<turn|>\n<|turn>model\n`.
- HF tokenizer (`tokenizers` backend from local snapshot) token IDs vs llama.cpp `/tokenize` (`add_special=True` on the no-BOS wrapped prompt): **160/160 exact matches**, mismatches: 0. Prompt lengths: 4419–5444 tokens (including exactly one BOS id 2; llama.cpp adds BOS itself, so the sent prompt omits `<bos>`). Every generation record stores raw builder prompt + SHA256, sent prompt + SHA256, HF full-prompt SHA256, token count and token-ID SHA256.
- EvalBundle manifest `combined_sha256`: `c43c38ca11fd09704c29649135b0add2e5669fe9041f84bc7198aaf827ea39d5`; per-file hashes in `reports/norman_both_genes_unseen_preflight.json` and `reports/baselines_parity.json`; prompt manifest in `reports/norman_both_genes_unseen_prompt_manifest.jsonl`.

## 4. Prepared data, baselines, and scorer parity

### 4.1 Prepared `norman/both_genes_unseen` EvalBundle

- Source: `/home/bioarmbox/stuff/cellgemma-decoders-work/prepared/norman/both_genes_unseen` (prepared by sibling workstream with `prepare_all --datasets norman --m-samples 16`; `READY` present). 10 conditions, 18,149 genes, M=16 sampled controls, train-only `cell` prior (slot 2), `eqm6_locked` tier; 101 train conditions (71 singles), 17,170 overlapping raw genes; split manifest SHA256 `e6a45297e6322fc3649ea655ded5b42349213e2f43cc7da3d1257ac87a5b0244`; `splits.audit_splits` PASSED (32 settings, 0 violations); `splits.verify_inversion` reproduced `r(prior, HF global)=0.9653` for `both_genes_unseen`.
- Structural checks: all 10 rows `prior_mode=cell`, `prior_delta` identical across conditions (cell prior), `sampled_baselines == max(0, sampled_ctrls + prior_delta)` (max abs diff 0.0), all arrays finite; expression, control, and baseline arrays are nonnegative, while `prior_delta` is signed (60,240 negative entries; range [-0.227025, 0.397217]); 16 distinct sampled control draws per condition; raw input file SHA256 hashes match prepared metadata.

### 4.2 Baselines computed on the bundle vs reproduction

| Quantity | Our bundle computation | Reproduction reference | Note |
|---|---:|---:|---|
| Prior m16 Pop | 0.335541 | 0.335541 (`recipes/RESULTS.md` 0.336) | exact parity ≤ 6.6e-15 |
| Prior m16 Pair | 0.639364 | 0.639364 (RESULTS 0.639) | exact parity |
| Prior Δ (deterministic) | 0.638739 | 0.638739 (RESULTS 0.639) | = computed MS raw |
| MS paired (bundle all control PBs) | 0.640218 | — | copied from builder metadata (all-control-PB definition), not recomputed from bundle arrays; deterministic evaluator `ms_paired` (μ-clamp) 0.638744 |
| Split-half UB (`ub_sh`, stored by builder) | 0.696341 | 0.696341 in repro leaderboard; Paper Table A.9 UB 0.937 | unresolved difference vs Paper UB (see caveats); `ub_hvf` 0.919307 is closer |
| UB_hvf (stored) | 0.919307 | 0.919307 | stored builder diagnostic |

Reproduction `recipes.score_predictions.score_setting` on the frozen MeanShift predictions matches the bundle prior baselines to float precision: scorer parity for the prior keys is exact (0.0); `parity_diffs max = 6.55e-15` in `reports/baselines_parity.json` includes the direct-formula check. `ms_paired_bundle = 0.640218` is copied from builder metadata (all-control-PB definition) and differs from deterministic reproduction `ms_paired` (μ-clamp) `0.638744`. Stored split-half `ub_sh = 0.696341` vs Paper Table A.9 UB `0.937` remains unresolved (`ub_hvf = 0.919307` is closer). Paper Table A.9 reference values for this setting: CG `0.550 ± 0.025`, MS `0.492`, UB `0.937`; independent H100/BF16/vLLM reproduction: CG Pop `0.435`, Pair `0.565`, Prior Pop `0.336`, Prior Pair `0.639`, EOS `86.9%`, WS `41.8%` (official mode).

## 5. Smokes: generation/stop/decoder parse, Q8 vs BF16, precision caveat

### 5.1 Q8 llama.cpp smokes (condition 0, M=1)

- `smoke_cond0_m1_256.jsonl` (`norman|K562|CBL+PTPN12`, draw 0, seed 1000): prompt tokens 5189 (llama evaluated 5189); generated tokens `256` (token_ids `256`), finish_reason `length`, stop_type `limit`, stopping_word `None`, stopped_by_eos `False`; elapsed 21.2 s; official decode: n_up=64, n_dn=64, duplicate_frac=0.000, wrong_sign_frac=0.523.
- `smoke_cond0_m1_8192.jsonl` (`norman|K562|CBL+PTPN12`, draw 0, seed 1000): prompt tokens 5189 (llama evaluated 5189); generated tokens `3061` (token_ids `3061`), finish_reason `eos`, stop_type `eos`, stopping_word `None`, stopped_by_eos `True`; elapsed 227.2 s; official decode: n_up=339, n_dn=1181, duplicate_frac=0.101, wrong_sign_frac=0.123.
- The realistic 8192-cap smoke stopped cleanly via `<eos>` (token id 1 recorded as last generated token; content excludes it); a unit test covers `<turn|>` word-stop parsing (`stop_type=word`, `stopping_word=<turn|>`), and full-run stop-type counts are reported in `reports/generation_status.json`. `n_tokens` is `tokens_predicted` from llama.cpp (includes the terminating stop token; documented for EOS% and mean-token interpretation).

### 5.2 Q8_0 vs BF16 (Transformers) deterministic greedy comparison

Same condition 0 / draw 0 prompt (`norman|K562|CBL+PTPN12`, 5189 tokens, HF full-prompt SHA256 `d850a15fb3a3fb4e971c5a97f4091f1f0fb3205cc2e336f85009006c13ac1d62`), `max_new_tokens=128`, greedy (`top_k=1`/T-scaling → argmax for Q8; `do_sample=False` for BF16). The NVIDIA vLLM container image `ghcr.io/nvidia-ai-iot/vllm:gemma4-jetson-orin` exists locally, but the container path requires the `vllm_patch/gemma4.py` k_norm-loading patch and is slower single-stream; Transformers BF16 from the local BF16 snapshot was used for the same-checkpoint precision probe.

- Q8_0 greedy: 128 tokens in 11.8 s; head `+HBG2 -MTHFD2 +HBZ -DCTPP1 +HBG1 -MALSU1 +HBE1 -PKM +ALAS2 -DDX39A +BLVRB -FABP5 +HBA2 -ENO1 +HBA1 -PRMT1 +MYL4 -PGAM1 +…`.
- BF16 (`cuda:0`, `torch.bfloat16`, load 23.4 s, 15.461 GB): greedy 128 tokens in 39.7 s; stochastic T=0.7/64 tokens 3.143 tok/s; head `+HBG2 -MTHFD2 +HBZ -DDX39A +HBG1 -SNRPD3 +HBE1 -UBE2S +HBA1 -TEX30 +HBA2 -ZNF593 +BLVRB -CTSL +MYL4 -MALSU1 +ALAS2 -BID …`.
- The displayed head snippets are prefix-truncated mid-token (120 chars in this report; 300 chars in `reports/precision_smoke_q8_vs_bf16.json`); full token lists remain intact in the raw evidence (`work/stack/evidence/bf16_smoke*.json`).
- Greedy agreement Q8 vs BF16: exact=`False`, shared prefix **7 tokens**, first divergence at token index **7**, position match **0.555**, SequenceMatcher ratio **0.344**. Both outputs share the same 7-token erythroid/MYC-axis prefix and then diverge. This single-prompt greedy smoke demonstrates token-level divergence between Q8_0 llama.cpp and BF16 Transformers; it does NOT establish distributional-metric preservation or quantify score parity, and no BF16 score comparison exists on this split.
- Full M=16 primary run uses Q8_0 llama.cpp (fast path) with fixed sampling; BF16 full evaluation would be ~3–4× slower on Transformers and is not used for the headline run. All Q8/quantization caveats are explicit in §9.

## 6. Full M=16 results

| Metric | official / official | official / dedup | custom / official | custom / dedup |
|---|---:|---:|---:|---:|
| Pop Δ (§M.3 primary) | 0.432 ± 0.027 | 0.440 ± 0.026 | 0.448 ± 0.031 | 0.457 ± 0.030 |
| Pair Δ | 0.558 ± 0.025 | 0.555 ± 0.025 | 0.531 ± 0.029 | 0.536 ± 0.027 |
| Prior m16 Pop | 0.336 ± 0.025 | 0.336 ± 0.025 | 0.336 ± 0.025 | 0.336 ± 0.025 |
| Prior m16 Pair | 0.639 ± 0.023 | 0.639 ± 0.023 | 0.639 ± 0.023 | 0.639 ± 0.023 |
| Prior Δ | 0.639 ± 0.023 | 0.639 ± 0.023 | 0.639 ± 0.023 | 0.639 ± 0.023 |
| MS raw (Eq. M.12 computed) | 0.639 ± 0.023 | 0.639 ± 0.023 | 0.639 ± 0.023 | 0.639 ± 0.023 |
| MS paired (mu clamp) | 0.639 ± 0.023 | 0.639 ± 0.023 | 0.639 ± 0.023 | 0.639 ± 0.023 |
| MS paired (bundle all-ctrl PBs) | 0.640 ± 0.023 | 0.640 ± 0.023 | 0.640 ± 0.023 | 0.640 ± 0.023 |
| UB_sh (bundle) | 0.696 ± 0.049 | 0.696 ± 0.049 | 0.696 ± 0.049 | 0.696 ± 0.049 |
| UB_hvf (bundle) | 0.919 ± 0.014 | 0.919 ± 0.014 | 0.919 ± 0.014 | 0.919 ± 0.014 |
| CoD@20 direct | 0.899 ± 0.021 | 0.897 ± 0.021 | 0.915 ± 0.018 | 0.914 ± 0.018 |
| WS frac | 0.413 ± 0.019 | 0.419 ± 0.018 | 0.068 ± 0.013 | 0.070 ± 0.012 |
| Duplicate frac | 0.069 ± 0.010 | 0.069 ± 0.010 | 0.069 ± 0.010 | 0.069 ± 0.010 |
| EOS/stop frac | 0.863 ± 0.036 | 0.863 ± 0.036 | 0.863 ± 0.036 | 0.863 ± 0.036 |
| Mean tokens | 2764.1 ± 381.4 | 2764.1 ± 381.4 | 2764.1 ± 381.4 | 2764.1 ± 381.4 |
| Max tokens (per-cond mean) | 6743.4 ± 971.6 | 6743.4 ± 971.6 | 6743.4 ± 971.6 | 6743.4 ± 971.6 |

| Metric | official/official 95% bootstrap CI | custom/official 95% bootstrap CI |
|---|---:|---:|
| Pop Δ | [0.382, 0.480] | [0.389, 0.505] |
| Pair Δ | [0.510, 0.605] | [0.474, 0.584] |
| CoD@20 direct | [0.855, 0.935] | [0.881, 0.947] |
| WS frac | [0.385, 0.454] | [0.044, 0.092] |
| Duplicate frac | [0.049, 0.085] | [0.049, 0.085] |
| EOS/stop frac | [0.787, 0.925] | [0.787, 0.925] |
| Mean tokens | [1988.462, 3414.050] | [1988.462, 3414.050] |

Fraction columns are shown as fractions (e.g., official/official WS 0.413 = 41.3%, official/dedup 0.419 = 41.9%, custom/official 0.068 = 6.8%, custom/dedup 0.070 = 7.0%; duplicate frac 0.0685 = 6.85%; EOS/stop frac 0.8625 = 86.3%).

### 6.1 M-curve (first-M draws; paired Δ matches reproduction `evaluate_condition_predictions.m_curve`)

| Decoder / mode | Curve | M=1 | M=2 | M=4 | M=8 | M=16 |
|---|---|---:|---:|---:|---:|---:|
| official / official | paired (repro m_curve) | 0.433 | 0.472 | 0.511 | 0.547 | 0.558 |
| official / official | pop (first-M draws) | 0.149 | 0.193 | 0.297 | 0.373 | 0.432 |
| official / dedup | paired (repro m_curve) | 0.467 | 0.491 | 0.524 | 0.549 | 0.555 |
| official / dedup | pop (first-M draws) | 0.170 | 0.213 | 0.318 | 0.387 | 0.440 |
| custom / official | paired (repro m_curve) | 0.455 | 0.473 | 0.498 | 0.526 | 0.531 |
| custom / official | pop (first-M draws) | 0.184 | 0.237 | 0.336 | 0.404 | 0.448 |
| custom / dedup | paired (repro m_curve) | 0.477 | 0.494 | 0.514 | 0.534 | 0.536 |
| custom / dedup | pop (first-M draws) | 0.202 | 0.255 | 0.353 | 0.416 | 0.457 |

### 6.2 Per-condition values (official vs custom, raw-order `official` decode mode)

| Condition | Official Pop | Official Pair | Official WS | Official EOS | Custom Pop | Custom Pair | Custom WS | Mean tokens |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `norman\|K562\|CBL+PTPN12` | 0.410 | 0.511 | 0.383 | 0.875 | 0.427 | 0.499 | 0.047 | 2343.0 |
| `norman\|K562\|CDKN1A+CDKN1B` | 0.427 | 0.524 | 0.409 | 0.812 | 0.434 | 0.483 | 0.087 | 3365.9 |
| `norman\|K562\|CDKN1A+CDKN1C` | 0.526 | 0.560 | 0.427 | 0.938 | 0.534 | 0.533 | 0.077 | 2749.3 |
| `norman\|K562\|CDKN1B+CDKN1C` | 0.497 | 0.586 | 0.402 | 0.938 | 0.521 | 0.570 | 0.052 | 2684.0 |
| `norman\|K562\|CEBPB+LYL1` | 0.299 | 0.648 | 0.579 | 1.000 | 0.311 | 0.616 | 0.000 | 200.0 |
| `norman\|K562\|CEBPB+PTPN12` | 0.531 | 0.608 | 0.372 | 0.812 | 0.560 | 0.596 | 0.063 | 3550.6 |
| `norman\|K562\|FOXA3+FOXL2` | 0.482 | 0.681 | 0.416 | 1.000 | 0.557 | 0.674 | 0.033 | 1400.6 |
| `norman\|K562\|FOXL2+FOXL2NB` | 0.306 | 0.397 | 0.389 | 0.625 | 0.289 | 0.336 | 0.141 | 4286.8 |
| `norman\|K562\|PTPN12+SNAI1` | 0.462 | 0.508 | 0.360 | 0.812 | 0.482 | 0.504 | 0.066 | 3572.6 |
| `norman\|K562\|RHOXF2+SET` | 0.378 | 0.561 | 0.398 | 0.812 | 0.371 | 0.502 | 0.113 | 3487.8 |

Per-condition values for `dedup` mode and all diagnostics are in `reports/norman_both_genes_unseen_per_condition.csv`; full summary including bootstrap CIs is in `reports/norman_both_genes_unseen_scores.json`.

## 7. Official vs custom decoder comparison

Custom artifact used: `/home/bioarmbox/stuff/cellgemma-decoders-work/decoder/norman_custom/asym_a50/per_pb_cap150_ot_zeroup_seed0`. Same frozen token cache, same slot 2, same `max(0, x_ctrl + prior_delta)` baselines and same token parse; paired differences are official minus custom across the same 10 conditions (95% percentile bootstrap CI over conditions).

**Provenance and seed selection:** this custom decoder (`asym_a50/per_pb_cap150_ot_zeroup_seed0`, 2,619 trainable parameters, 12-input/3×32 ReLU MLP with the same bounded-exp expression decoder) was locally trained on `norman_train_data/per_pb_cap150_ot_zeroup` (101 train conditions, 40,236,900 gene-level rows). Its train `pert_id`s have zero overlap with the 10 eval conditions; train/eval condition disjointness and train-half-A-only priors are recorded in the sibling leakage audit. It is one of multiple trained variants/seeds; seed 0 was chosen, not selected as best. Across the five `asym_a50/per_pb_cap150_ot_zeroup_seed{0..4}` artifacts on the same frozen cache (official mode), Pop Δ ranges 0.4445–0.4669, Pair Δ 0.5268–0.5449, and WS 3.87–7.79% (dedup mode: Pop 0.4569–0.4708, Pair 0.5358–0.5462). Reported seed 0 (Pop 0.4485, Pair 0.5314, WS 6.79%) is near the low end for Pop/Pair and high for WS among these five, so it is not cherry-picked as the best; the qualitative direction vs official holds across seeds. Paired differences at N=10 are exploratory diagnostics, not a definitive model ranking: custom has higher Pop Δ and CoD@20 and far lower WS, but lower Pair Δ, so the direction is not a uniform improvement.

| Mode | Metric | Official mean | Custom mean | Official − custom | 95% bootstrap CI | Official wins |
|---|---|---:|---:|---:|---:|---:|
| official | cg_pop | 0.432 | 0.448 | -0.017 | [-0.033, -0.004] | 2/10 |
| official | cg_paired | 0.558 | 0.531 | 0.027 | [0.015, 0.040] | 10/10 |
| official | r2_20_cod_direct | 0.899 | 0.915 | -0.017 | [-0.027, -0.008] | 0/10 |
| official | wrong_sign_frac | 0.413 | 0.068 | 0.345 | [0.301, 0.406] | 10/10 |
| dedup | cg_pop | 0.440 | 0.457 | -0.017 | [-0.032, -0.003] | 2/10 |
| dedup | cg_paired | 0.555 | 0.536 | 0.018 | [0.006, 0.031] | 8/10 |
| dedup | r2_20_cod_direct | 0.897 | 0.914 | -0.018 | [-0.028, -0.010] | 0/10 |
| dedup | wrong_sign_frac | 0.419 | 0.070 | 0.349 | [0.305, 0.409] | 10/10 |

## 8. Scorer and decoder parity validation

- Decoder reconstruction parity vs reproduction `cellgemma_benchmark.decoder`: 160 generations × 2 modes = 320 decodes; max |Δpred_expr| = 0.0, max |Δpred_delta| = 0.0, field mismatches = 0; all_equal = `True`.
- Reproduction `recipes.score_predictions.score_setting` parity for `official/dedup`: max abs diff over compared keys = 0.0 (all_equal_1e-9 = `True`).
- Reproduction `recipes.score_predictions.score_setting` parity for `official/official`: max abs diff over compared keys = 0.0 (all_equal_1e-9 = `True`).
- Reproduction `recipes.score_predictions.score_setting` parity for `custom/dedup`: max abs diff over compared keys = 0.0 (all_equal_1e-9 = `True`).
- Reproduction `recipes.score_predictions.score_setting` parity for `custom/official`: max abs diff over compared keys = 0.0 (all_equal_1e-9 = `True`).
- M-curve recomputation parity (`official/dedup`): max abs mean diff = 0.0 (all_equal_1e-9 = `True`).
- M-curve recomputation parity (`official/official`): max abs mean diff = 0.0 (all_equal_1e-9 = `True`).
- M-curve recomputation parity (`custom/dedup`): max abs mean diff = 0.0 (all_equal_1e-9 = `True`).
- M-curve recomputation parity (`custom/official`): max abs mean diff = 0.0 (all_equal_1e-9 = `True`).

## 9. Caveats and limitations

- **Split tier:** `norman/both_genes_unseen` is `eqm6_locked` (recovered via Eq. M.6 inversion), not paper-named exact; Google's private split/eval code was not released. Frame comparisons as independent-reproduction/stack validation, not decimal Table A.9 reproduction.
- **Precision:** headline generation is Q8_0 GGUF via llama.cpp, while paper and H100 reproduction used BF16. The only Q8-vs-BF16 probe is a single prompt / 128 greedy tokens (shared prefix 7/128, position match 0.555); it demonstrates token-level divergence but does NOT establish distributional-metric preservation or quantify score parity, and no BF16 score comparison exists on this split. Q8-vs-BF16 shifts in Pop/Pair/WS/CoD remain unquantified.
- **Sampler:** fixed explicit chain `temperature;top_k;top_p` (HF order; T=0.7, top_k=64, top_p=0.95, min_p=0) with penalties/dry/xtc/typical/top_n_sigma disabled; old `:8090` defaults differed substantially (0/3 seeds equal, ~52% per-position token match). Seeds match reproduction formula `base_seed(1000) + condition_index*max(100,M=16) + draw = 1000 + 100*condition_index + draw` (range 1000–1915; matches 160/160 cache records; `condition_index*16` matches 0/160).
- **M assumption:** M=16 is the independent reproduction default; the extracted report text does not explicitly state M=16 for the 32-setting benchmark (Paper defines M as all pseudobulks per condition, floor(N_cells/k); this split has 19–111 treated PBs). Report M-curve for grid M∈{1,2,4,8,16} only (not every integer 1..16).
- **Truncation:** 22/160 (13.75%) draws hit the 8192-token cap (`finish_reason=length`, `stop_type=limit`) and are included in all scores from partial token lists; EOS/stop rate is 86.25% (138/160) vs 86.9% in the H100/BF16 reference. Truncation sensitivity is untested.
- **Custom decoder provenance/selection:** the custom artifact is locally trained on train-only data with zero condition overlap with the 10 eval conditions; seed 0 was chosen among five `asym_a50` seeds (audit sensitivity across seeds 0–4, official mode: Pop 0.4445–0.4669, Pair 0.5268–0.5449, WS 3.87–7.79%; seed 0 is near the low end, not cherry-picked as best). Single-seed/variant paired differences are exploratory.
- **Decoding modes:** raw-order `official` preserves duplicates (release behavior); `dedup` removes duplicate genes by first occurrence. Both are reported with duplicate fraction and wrong-sign fraction; never mixed in one table.
- **Baselines / UB:** computed bundle Prior m16 Pop/Pair and Prior Δ match reproduction RESULTS (0.336 / 0.639 / 0.639). `ms_paired_bundle = 0.640218` is copied from builder metadata (all-control-PB definition) and differs from deterministic evaluator `ms_paired` (μ-clamp) `0.638744`; computed deterministic MS raw equals Prior Δ (0.638739) and differs from Paper MS 0.492. Stored split-half `ub_sh = 0.696341` vs Paper Table A.9 UB `0.937` remains unresolved (stored `ub_hvf = 0.919307` is closer); treat UB numbers as builder-specific diagnostics, not directly comparable to Paper UB.
- **Controls / priors:** bundle uses disjoint control half B with 16 sampled controls per condition and train-only `cell` prior (slot 2, no leakage); no test statistics used for priors.
- **Hardware/throughput:** Orin 50W; GPU ~99% load single-stream at ~14–16 tok/s. Generation cache is deterministic/resumable; n_tokens includes terminating stop token from llama.cpp.

## 10. Reproducibility, raw artifact paths, and job status

### Commands

```bash
cd /home/bioarmbox/stuff/cellgemma-decoders-stack
export PYTHONPATH=src PYTHONDONTWRITEBYTECODE=1
VENV=/home/bioarmbox/stuff/cellgemma-decoders-work/stack/.venv/bin/python
# Prompt/tokenizer/sampler preflight + resumable generation:
$VENV -m cellgemma_stack.runner --bundle-dir /home/bioarmbox/stuff/cellgemma-decoders-work/prepared/norman/both_genes_unseen \
  --out-jsonl /home/bioarmbox/stuff/cellgemma-decoders-work/stack/generations/norman_both_genes_unseen/main.jsonl \
  --max-tokens 8192 --temperature 0.7 --top-k 64 --top-p 0.95 --min-p 0.0 --base-seed 1000
# Score frozen cache (official + optional custom --decoder-dir):
$VENV -m cellgemma_stack.scoring \
  --bundle-dir /home/bioarmbox/stuff/cellgemma-decoders-work/prepared/norman/both_genes_unseen \
  --generations /home/bioarmbox/stuff/cellgemma-decoders-work/stack/generations/norman_both_genes_unseen/main.jsonl \
  --output-dir /home/bioarmbox/stuff/cellgemma-decoders-work/stack/outputs/norman_both_genes_unseen \
  --decoder-dir /home/bioarmbox/stuff/cellgemma-decoders-work/decoder/norman_custom/<variant> --n-boot 10000
# Tests and lint:
PYTHONPATH=src $VENV -m pytest tests -q
uvx ruff check src tests scripts/bf16_smoke.py scripts/verify_baselines.py scripts/verify_scorer_parity.py scripts/verify_sampler_and_bifrost.py scripts/build_reports.py scripts/render_report.py scripts/run_postprocess.py
```

### Raw artifact paths (not committed)

- Full frozen cache: `/home/bioarmbox/stuff/cellgemma-decoders-work/stack/generations/norman_both_genes_unseen/main.jsonl` (SHA256 `bdc214e12c46cd66d7f0e9aec01648891a488a27c4eb11ea534df0bda7ffc6ea`, 160 records, 11934848 bytes).
- Prompt manifest: `.../generations/norman_both_genes_unseen/prompt_manifest.jsonl`; preflight: `.../main.jsonl.preflight.json`.
- Smoke caches: `.../smoke_cond0_m1_256.jsonl`, `.../smoke_cond0_m1_8192.jsonl`.
- Scoring outputs: `/home/bioarmbox/stuff/cellgemma-decoders-work/stack/outputs/norman_both_genes_unseen/`.
- Raw evidence: `/home/bioarmbox/stuff/cellgemma-decoders-work/stack/evidence/`; logs: `.../stack/logs/`.
- Prepared bundle (read-only): `/home/bioarmbox/stuff/cellgemma-decoders-work/prepared/norman/both_genes_unseen/`; custom artifacts (read-only): `/home/bioarmbox/stuff/cellgemma-decoders-work/decoder/norman_custom/`.

### Job status

- Runner PID: `1256114`; log: `/home/bioarmbox/stuff/cellgemma-decoders-work/stack/logs/full_m16.log`; completed 160/160 draws (100.0%), conditions complete: 10/10.
- Resume command:
```bash
cd /home/bioarmbox/stuff/cellgemma-decoders-stack && PYTHONPATH=src /home/bioarmbox/stuff/cellgemma-decoders-work/stack/.venv/bin/python -m cellgemma_stack.runner --bundle-dir /home/bioarmbox/stuff/cellgemma-decoders-work/prepared/norman/both_genes_unseen --out-jsonl /home/bioarmbox/stuff/cellgemma-decoders-work/stack/generations/norman_both_genes_unseen/main.jsonl --max-tokens 8192 --temperature 0.7 --top-k 64 --top-p 0.95 --min-p 0.0 --base-seed 1000
```
- Dedicated fixed llama.cpp server on `:8120` should be stopped when idle (`kill $(cat /home/bioarmbox/stuff/cellgemma-decoders-work/stack/logs/llama_8120.pid)`); existing `:8090`/`:8091`/`:8081` services were not modified.

## 11. Independent audit and corrections summary

**Audit reference:** `reports/independent_audit_stack_validation.md` (branch `audit-stack-validation`, commit `c46ee78`, merged into `main` at `543db5a`); machine-readable summary `reports/audit_stack/audit_summary.json`. Verdict: **PASS with minor report issues**; headline numbers, CIs, M-curve, prompt/token/bundle integrity, sampler/precision evidence, and parity checks were independently reproduced to 0.0 absolute difference. No headline result changed in this revision.

Documentation corrections applied:

- **Seed formula:** documented actual seeds `base_seed(1000) + condition_index*max(100,M=16) + draw = 1000 + 100*condition_index + draw` (range 1000–1915; 160/160 cache records; `condition_index*16` matches 0/160), and corrected the stale `i*16` seed mention in `docs/protocol-and-feasibility.md`.
- **§4.1 wording:** clarified that `prior_delta` is signed (60,240 negative entries; min -0.227025) and only expression/control/baseline arrays are nonnegative.
- **§6.2 formatting:** escaped `|` in condition IDs so the GFM per-condition table renders with the intended columns.
- **Table labels:** renamed fraction columns to `WS frac`, `Duplicate frac`, and `EOS/stop frac`, added explicit percentage equivalents in §6 (41.3%/41.9%/6.8%/7.0%, duplicate 6.85%, EOS/stop 86.3%), and kept values consistent with JSON/CSV.
- **§5.2 truncation:** marked displayed head snippets with ellipses and noted that they are truncated mid-token at 120 chars in the report (300 chars in `precision_smoke_q8_vs_bf16.json`); full token lists remain intact in raw evidence.
- **Precision caveat scope:** narrowed the Q8-vs-BF16 claim to token-level divergence on the single-prompt/128-token greedy smoke (7/128 shared prefix, position match 0.555); it does not establish distributional-metric preservation or quantify score parity, and no BF16 score comparison exists on this split.
- **Missing caveats:** added custom decoder local provenance and seed-selection disclosure (seed 0 chosen; audit sensitivity across seeds 0–4: Pop 0.4445–0.4669, Pair 0.5268–0.5449, WS 3.87–7.79%; seed 0 near low end, not best); stated that the 22/160 length-capped draws are included in scores; noted `ms_paired_bundle = 0.640218` is copied from builder metadata and differs from deterministic μ-clamp `ms_paired = 0.638744`; noted stored `ub_sh = 0.696341` vs Paper UB 0.937 remains unresolved (`ub_hvf = 0.919307` is closer).
- **Stale artifacts:** removed superseded `reports/partial_condition0_m16_{summary,parity}.json` from git and removed the partial-snapshot generator/fallback references from the reporting scripts.
- **README:** updated with the stack validation report and independent audit links (plus machine-readable audit summary).

**Verification:** report regenerated from the committed JSON/CSV artifacts with no headline numeric changes; `uvx ruff check` on touched scripts and the stack prompt/sampler tests pass.

