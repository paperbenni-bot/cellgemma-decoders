# CellGemma inference-stack validation: `norman/both_genes_unseen` (N=10, slot 2 `cell` prior, M=16)

**Report generated (UTC):** 2026-12-23T13:27:16Z  
**Branch:** `stack-validation` (not merged into `main`)  
**Worktree:** `/home/bioarmbox/stuff/cellgemma-decoders-stack`  
**Shared work data:** `/home/bioarmbox/stuff/cellgemma-decoders-work/stack/`

## 1. Status summary

**Full M=16 generation is still in progress at report time.** Completed draws: 17/160 (10.6%), completed conditions: 1/10, EOS/stop rate so far: 0.882, mean tokens so far: 2303.4. Runner PID: `1256114`, log: `/home/bioarmbox/stuff/cellgemma-decoders-work/stack/logs/full_m16.log`. A background post-processing watcher scores, verifies parity, and commits/pushes the final report when all 160 cached draws are present (see §10). The stack/prompt/sampler/precision/baseline checks below are complete.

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
- Structural checks: all 10 rows `prior_mode=cell`, `prior_delta` identical across conditions (cell prior), `sampled_baselines == max(0, sampled_ctrls + prior_delta)` (max abs diff 0.0), all arrays finite/nonnegative, 16 distinct sampled control draws per condition; raw input file SHA256 hashes match prepared metadata.

### 4.2 Baselines computed on the bundle vs reproduction

| Quantity | Our bundle computation | Reproduction reference | Note |
|---|---:|---:|---|
| Prior m16 Pop | 0.335541 | 0.335541 (`recipes/RESULTS.md` 0.336) | exact parity ≤ 6.6e-15 |
| Prior m16 Pair | 0.639364 | 0.639364 (RESULTS 0.639) | exact parity |
| Prior Δ (deterministic) | 0.638739 | 0.638739 (RESULTS 0.639) | = computed MS raw |
| MS paired (bundle all control PBs) | 0.640218 | — | evaluator `ms_paired` (μ-clamp) 0.638744 |
| Split-half UB (`ub_sh`, stored by builder) | 0.696341 | 0.696341 in repro leaderboard; Paper Table A.9 UB 0.937 | different UB definitions/published reference; see caveats |
| UB_hvf (stored) | 0.919307 | 0.919307 | |

Reproduction `recipes.score_predictions.score_setting` on the frozen MeanShift predictions matches the bundle prior baselines to float precision (`parity_diffs max = 6.55e-15`); full detail in `reports/baselines_parity.json`. Paper Table A.9 reference values for this setting: CG `0.550 ± 0.025`, MS `0.492`, UB `0.937`; independent H100/BF16/vLLM reproduction: CG Pop `0.435`, Pair `0.565`, Prior Pop `0.336`, Prior Pair `0.639`, EOS `86.9%`, WS `41.8%` (official mode).

## 5. Smokes: generation/stop/decoder parse, Q8 vs BF16, precision caveat

### 5.1 Q8 llama.cpp smokes (condition 0, M=1)

- `smoke_cond0_m1_256.jsonl` (`norman|K562|CBL+PTPN12`, draw 0, seed 1000): prompt tokens 5189 (llama evaluated 5189); generated tokens `256` (token_ids `256`), finish_reason `length`, stop_type `limit`, stopping_word `None`, stopped_by_eos `False`; elapsed 21.2 s; official decode: n_up=64, n_dn=64, duplicate_frac=0.000, wrong_sign_frac=0.523.
- `smoke_cond0_m1_8192.jsonl` (`norman|K562|CBL+PTPN12`, draw 0, seed 1000): prompt tokens 5189 (llama evaluated 5189); generated tokens `3061` (token_ids `3061`), finish_reason `eos`, stop_type `eos`, stopping_word `None`, stopped_by_eos `True`; elapsed 227.2 s; official decode: n_up=339, n_dn=1181, duplicate_frac=0.101, wrong_sign_frac=0.123.
- The realistic 8192-cap smoke stopped cleanly via `<eos>` (token id 1 recorded as last generated token; content excludes it); a unit test covers `<turn|>` word-stop parsing (`stop_type=word`, `stopping_word=<turn|>`), and full-run stop-type counts are reported in `reports/generation_status.json`. `n_tokens` is `tokens_predicted` from llama.cpp (includes the terminating stop token; documented for EOS% and mean-token interpretation).

### 5.2 Q8_0 vs BF16 (Transformers) deterministic greedy comparison

Same condition 0 / draw 0 prompt (`norman|K562|CBL+PTPN12`, 5189 tokens, HF full-prompt SHA256 `d850a15fb3a3fb4e971c5a97f4091f1f0fb3205cc2e336f85009006c13ac1d62`), `max_new_tokens=128`, greedy (`top_k=1`/T-scaling → argmax for Q8; `do_sample=False` for BF16). The NVIDIA vLLM container image `ghcr.io/nvidia-ai-iot/vllm:gemma4-jetson-orin` exists locally, but the container path requires the `vllm_patch/gemma4.py` k_norm-loading patch and is slower single-stream; Transformers BF16 from the local BF16 snapshot was used for the same-checkpoint precision probe.

- Q8_0 greedy: 128 tokens in 11.8 s; head `+HBG2 -MTHFD2 +HBZ -DCTPP1 +HBG1 -MALSU1 +HBE1 -PKM +ALAS2 -DDX39A +BLVRB -FABP5 +HBA2 -ENO1 +HBA1 -PRMT1 +MYL4 -PGAM1 +`.
- BF16 (`cuda:0`, `torch.bfloat16`, load 23.4 s, 15.461 GB): greedy 128 tokens in 39.7 s; stochastic T=0.7/64 tokens 3.143 tok/s; head `+HBG2 -MTHFD2 +HBZ -DDX39A +HBG1 -SNRPD3 +HBE1 -UBE2S +HBA1 -TEX30 +HBA2 -ZNF593 +BLVRB -CTSL +MYL4 -MALSU1 +ALAS2 -BID `.
- Greedy agreement Q8 vs BF16: exact=`False`, shared prefix **7 tokens**, first divergence at token index **7**, position match **0.555**, SequenceMatcher ratio **0.344**. Both outputs start with the same erythroid/MYC-axis genes and diverge on near-ties; the Q8 vs BF16 gap is therefore non-trivial for token-level reproducibility but preserves top-gene structure on this probe.
- Full M=16 primary run uses Q8_0 llama.cpp (fast path) with fixed sampling; BF16 full evaluation would be ~3–4× slower on Transformers and is not used for the headline run. All Q8/quantization caveats are explicit in §8.

## 6. Full M=16 results

_Pending: 17/160 draws completed at report time._ Partial generation status and per-condition progress are in `reports/generation_status.json`. When all 160 draws finish, the background watcher will run the official and custom decoders on the frozen cache, write `reports/norman_both_genes_unseen_scores.json`, `..._metrics_table.csv`, `..._m_curve.csv`, `..._per_condition.csv`, and re-render this section automatically.

**Preliminary complete-condition snapshot (condition 0 `norman|K562|CBL+PTPN12`, M=16/16 draws; NOT the full N=10 result):**

| Decoder / mode | Pop Δ | Pair Δ | WS % | Dup % | EOS % | Mean tokens |
|---|---:|---:|---:|---:|---:|---:|
| official / official | 0.410 | 0.511 | 0.383 | 0.050 | 0.875 | 2343.0 |
| official / dedup | 0.419 | 0.516 | 0.389 | 0.050 | 0.875 | 2343.0 |
| custom / official | 0.427 | 0.499 | 0.047 | 0.050 | 0.875 | 2343.0 |
| custom / dedup | 0.445 | 0.515 | 0.051 | 0.050 | 0.875 | 2343.0 |

Full scoring and reproduction-scorer/M-curve parity were also validated end-to-end on this single complete condition (`work/stack/evidence/partial_condition0_parity.json`: decoder/scorer/M-curve max abs diffs = 0.0).

## 7. Official vs custom decoder comparison

Pending full generation; CLI supports `--decoder-dir /home/bioarmbox/stuff/cellgemma-decoders-work/decoder/norman_custom/<variant>` to decode the same frozen generations with any custom artifact as soon as the cache is complete.

## 8. Scorer and decoder parity validation

_Full-run scorer parity file not generated yet (smoke scoring parity passed with max diff 0.0 for decoder reconstruction, reproduction scorer and M-curve on the single-draw smoke; see `work/stack/evidence/smoke_scorer_parity.json`)._

## 9. Caveats and limitations

- **Split tier:** `norman/both_genes_unseen` is `eqm6_locked` (recovered via Eq. M.6 inversion), not paper-named exact; Google's private split/eval code was not released. Frame comparisons as independent-reproduction/stack validation, not decimal Table A.9 reproduction.
- **Precision:** headline generation is Q8_0 GGUF via llama.cpp, while paper and H100 reproduction used BF16. The greedy probe above shows exact prefix agreement of only 7/128 tokens (position match 0.555), so Q8-vs-BF16 token-level variance is a real confound; top-gene structure and distributional metrics are the meaningful comparison target.
- **Sampler:** fixed explicit chain `temperature;top_k;top_p` (HF order; T=0.7, top_k=64, top_p=0.95, min_p=0) with penalties/dry/xtc/typical/top_n_sigma disabled; old `:8090` defaults differed substantially (0/3 seeds equal, ~52% per-position token match). Seeds match reproduction formula `base_seed(1000) + condition_index*max(100,M=16) + draw`.
- **M assumption:** M=16 is the independent reproduction default; the extracted report text does not explicitly state M=16 for the 32-setting benchmark. Report M-curve for M∈{1,2,4,8,16}.
- **Decoding modes:** raw-order `official` preserves duplicates (release behavior); `dedup` removes duplicate genes by first occurrence. Both are reported with duplicate fraction and wrong-sign fraction; never mixed in one table.
- **Baselines / UB:** computed bundle Prior m16 Pop/Pair and Prior Δ match reproduction RESULTS (0.336 / 0.639 / 0.639). Computed deterministic MS raw equals Prior Δ (0.639) and differs from Paper MS 0.492; stored split-half `ub_sh` is 0.696 vs Paper UB 0.937 (different definition/evaluation granularity).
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

- Full frozen cache: `/home/bioarmbox/stuff/cellgemma-decoders-work/stack/generations/norman_both_genes_unseen/main.jsonl` (SHA256 `bb8597369951eba13a87b2676a8a0e99dc811d337ee971af5312b3b95a337a18`, 17 records, 1186882 bytes).
- Prompt manifest: `.../generations/norman_both_genes_unseen/prompt_manifest.jsonl`; preflight: `.../main.jsonl.preflight.json`.
- Smoke caches: `.../smoke_cond0_m1_256.jsonl`, `.../smoke_cond0_m1_8192.jsonl`.
- Scoring outputs: `/home/bioarmbox/stuff/cellgemma-decoders-work/stack/outputs/norman_both_genes_unseen/`.
- Raw evidence: `/home/bioarmbox/stuff/cellgemma-decoders-work/stack/evidence/`; logs: `.../stack/logs/`.
- Prepared bundle (read-only): `/home/bioarmbox/stuff/cellgemma-decoders-work/prepared/norman/both_genes_unseen/`; custom artifacts (read-only): `/home/bioarmbox/stuff/cellgemma-decoders-work/decoder/norman_custom/`.

### Job status

- Runner PID: `1256114`; log: `/home/bioarmbox/stuff/cellgemma-decoders-work/stack/logs/full_m16.log`; completed 17/160 draws (10.6%), conditions complete: 1/10.
- Resume command:
```bash
cd /home/bioarmbox/stuff/cellgemma-decoders-stack && PYTHONPATH=src /home/bioarmbox/stuff/cellgemma-decoders-work/stack/.venv/bin/python -m cellgemma_stack.runner --bundle-dir /home/bioarmbox/stuff/cellgemma-decoders-work/prepared/norman/both_genes_unseen --out-jsonl /home/bioarmbox/stuff/cellgemma-decoders-work/stack/generations/norman_both_genes_unseen/main.jsonl --max-tokens 8192 --temperature 0.7 --top-k 64 --top-p 0.95 --min-p 0.0 --base-seed 1000
```
- Dedicated fixed llama.cpp server on `:8120` should be stopped when idle (`kill $(cat /home/bioarmbox/stuff/cellgemma-decoders-work/stack/logs/llama_8120.pid)`); existing `:8090`/`:8091`/`:8081` services were not modified.

