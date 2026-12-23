# CellGemma decoder & inference-stack validation: protocol and feasibility plan

**Date:** 2026-12-23  
**Repo:** `cellgemma-decoders` (`paperbenni-bot/cellgemma-decoders`)  
**Scope:** Research and an executable, leakage-controlled plan only. No dataset download, decoder training, or long generation was started for this document.

**Sources inspected (read-only except this repo):**

- Local CellGemma assets: `/home/bioarmbox/models/cellgemma/weights/` (revision `6212145e0131d3744171739ea5232afc6aaa7c76`), `run_inference.py`, `api_server.py`, `bench_gguf.py`, `bench_vllm.py`, `outputs/*.json`.
- CellGemma Technical Report: `/home/bioarmbox/stuff/cellgemma-benchmarks/artifacts/reference/cellgemma-report.txt` and `cellgemma-report.pdf` (cited below by section/equation and text line numbers in the `.txt`).
- Independent split/eval reproduction: `/home/bioarmbox/stuff/cellgemma-reproduction` (HF `ingenix/cellgemma-reproduction`, commit `78083b1141a4c755b004719743bd5495bda8b6f6`), including `splits/`, `recipes/`, `cellgemma_benchmark/`.
- Previous audit/benchmark notes: `/home/bioarmbox/stuff/cellgemma-benchmarks/docs/benchmark-survey.md`, `/home/bioarmbox/stuff/cellgemma-benchmarks/reports/scperturbench_*`, `/home/bioarmbox/stuff/cellgemma-openproblems/reports/`, `/home/bioarmbox/models/cellgemma/README.md`.
- Local audit script added here: `scripts/audit_protocol_assets.py` (stdlib only; no dataset/model generation).

**Independent split audit run:** `PYTHONPATH=/home/bioarmbox/stuff/cellgemma-reproduction /home/bioarmbox/stuff/cellgemma-benchmarks/.venv/bin/python -m splits.audit_splits` → **PASSED (32 settings; tiers `exact=7`, `eqm6_locked=9`, `eqm6_partial=9`, `proxy=7`; 0 violations)**.

---

## 0. Bottom line and recommendation

1. **Best first dataset for both goals: Norman 2019 (K562 combinatorial CRISPRa).**  
   - Raw data is only **1.1 GB**, auto-downloadable from NCBI GEO `GSE133344` (HEAD verified 200; matrix file 1,130,430,845 bytes).  
   - It has **101 train conditions** (71 train singles + 30 train combos) and **135 held-out conditions** across 3 settings: `both_genes_seen` (N=36), `one_gene_seen` (N=89), `both_genes_unseen` (N=10).  
   - All 3 splits are recovered via Eq. M.6 linear inversion (`eqm6_locked`), not paper-named `exact`, but the manifest reconstruction has exact condition counts and high prior alignment (`r(prior, HF)=0.9653`).  
   - It exercises two decoder task regimes: `cell` (slot 2) and `additive` (slot 6), and is small enough to train and evaluate a custom decoder **without any LLM generation** on all 135 held-out ground-truth sequences.  
   - For published-number stack validation, `norman/both_genes_unseen` has only **N=10 conditions**; a full `M=16` draw run is ~15–20 h on Orin with Q8_0 llama.cpp (~23 h with BF16 vLLM at MAXN), i.e. feasible overnight. Published CG Pearson Δ is 0.550 ± 0.025; independent reproduction gives Pop Δ 0.435, Pair Δ 0.565 on H100/BF16/vLLM.
2. **Cleanest exact-split confirmation: VCC 2025 `unseen_gene` (150 official train genes / 100 official test genes).**  
   - Exact official split, official `vcc` decoder, published Pearson Δ 0.156 ± 0.016, independent reproduction Pair Δ 0.153 (Pop Δ 0.101).  
   - Data is **~33 GB** and manually gated by Arc Institute terms; too expensive for full `M=16` generation on Orin (100 conditions ≈ 6–9 days single-stream) but ideal for **decoder-only** official-vs-custom comparison and for a small `M=1`/subset stack check. Use after Norman if license/transfer is acceptable.
3. **Dong PBMC is a good backup/cytokine exact-split check** (2.6 GB; exact `unseen_cell_type` N=28; tiny `unseen_pert_cell` N=8) but Dryad download currently returns **HTTP 401** without browser/WAF/OAuth workflow; do not make it the first dependency.
4. **Do not start with SciPlex3, EmeraldBay, LINCS, TISCH2, Parse 10M, or Tahoe-100M for published-number validation.** They are either huge/manual, have large upstream-archive mismatch vs the official model (`emeraldbay` public snapshot has only ~11 train single-molecule compounds; LINCS/TISCH alignment low), or have published-vs-independent gaps (SciPlex 0.276 published vs 0.109 reproduced Pop Δ). SciPlex3 is acceptable only as a cheap **chemical decoder-only** follow-up, noting its `+1` gene-index decoder quirk.
5. **Critical before any comparison:** fix/verify (a) task slot routing (current local `run_inference.py` hardcodes slot 7/global), (b) llama.cpp `min_p=0.05` and sampler order, (c) Bifrost stripping `top_k` unless `x-bf-passthrough-extra-params: true`, (d) exact prompt/BOS wrapping per backend, (e) BF16 vs Q8_0 precision confound, (f) train-only priors vs HF `mean_delta_global.json`, and (g) use each dataset's full decoder gene vocabulary (11,923–19,860 genes), not a 5,000-HVG panel.
6. **Validation claim must be calibrated:** Google did not release the 32-split JSON or evaluation code. Even independent reproduction on H100/BF16/vLLM does not match all published numbers exactly (e.g., VCC Pair 0.153 vs published 0.156, but Pop 0.101; Dong cell type Pop 0.430 vs 0.529). Therefore validate first against **the independent reproduction on the same prepared bundle** and against **paired ablation trends**, and compare paper Table A.9 with explicit split-tier caveats. Do not promise decimal reproduction of Table A.9.

---

## 1. Audited local assets (evidence)

`python3 scripts/audit_protocol_assets.py` output:

- All 13 released decoders have `config.json` `input_dim=12`, `hidden_dims=[32,32,32]`.
- Decoder gene vocab sizes (`mean_delta_global.json` keys, uppercase):

| Decoder | n genes | Active task slots (BN running var > 1e-6) | Max abs global delta |
|---|---:|---|---:|
| `dong` | 14,985 | 0, 1, 2, 7 | 0.950 |
| `emeraldbay` | 19,860 | 0, 1, 2, 6, 7 | 0.101 |
| `hepg2` | 18,238 | 0, 1, 2, 7 | 0.850 |
| `jurkat` | 18,238 | 0, 1, 2, 7 | 0.328 |
| `k562` | 18,238 | 0, 1, 2, 7 | 0.302 |
| `l1000` | 11,923 | 0, 1, 2, 7 | 2.280 |
| `norman` | 18,149 | 0, 1, 2, 6, 7 | 0.380 |
| `parse` | 18,330 | 0, 1, 2, 7 | 0.293 |
| `rpe1` | 18,238 | 0, 1, 2, 7 | 0.848 |
| `sciplex` | 18,947 | 0, 1, 2, 7 | 0.074 |
| `tahoe` | 19,720 | 0, 1, 2, 7 | 0.203 |
| `tisch` | 18,542 | 0, 1, 2, 3, 7 | 0.685 |
| `vcc` | 18,080 | 0, 1, 2, 7 | 0.197 |

**Important inferences from the released BatchNorm statistics:**

- Task slots **4 and 5 are dead in every released decoder** (`bn0.running_var ≈ 5.6e-45`). Passing them to the official MLP causes exploding/saturated outputs (observed probe values ±1.5 to hundreds). Do not use them.
- Most decoders were trained on exactly 4 task types, each ~25% of feature rows: **0, 1, 2, 7**. `norman` and `emeraldbay` additionally trained slot 6 (`additive`) at ~6.8% and ~8.0% of rows respectively. `tisch` trained 5 slots (0,1,2,3,7) at ~19–21% each; **slot 3's prompt label is not verified** (reproduction calls it "mechanism"; it is active only in `tisch`). Reproduction's `PRIOR_SPECS` slots 0/1/2/7 are consistent with the release BN stats; slot 3 should be treated as `tisch`-specific and untested elsewhere.
- Feature 0 (`is_up`) has BN mean ~0.2–0.6 and variance ~0.24, i.e. the release code uses a **binary 0/1 indicator**, not ±1 as the report text says. Use the release/model-card implementation:

```text
features = [is_up (1.0 up else 0.0), rank (0-based within sign list),
            N_up (count), N_down (count)] + task_one_hot(8)
decoder input = concat(features, x_base[g])  # 13 dims into BatchNorm1d
```

- Report says rank `r_g ∈ {1,2,...}`; the released model-card/reproduction code passes **0-based `float(rank)`**. Use 0-based for parity.
- Decoder input scalar is **`x_base = max(0, x_ctrl + Δ̄)`**, not raw control expression. Decoder output `δ̂` is relative to `x_base`; predicted expression = `x_base + δ̂`; predicted LFC = predicted expression − `x_ctrl` (model card code; `run_inference.py`; reproduction `cellgemma_benchmark/decoder.py`).
- Local `weights/controls_sample.json` contains only two datasets: `tahoe` and `k562`, 100 control cells each. The local Stage-2 `/predict` API and `run_inference.py` therefore cannot run the full 32-setting benchmark by themselves; use prepared EvalBundles (which contain upstream-derived controls and M=16 sampled control micro-pseudobulks) or equivalent raw-data controls.

---

## 2. A. Official ExpressionDecoder training protocol

### 2.1 Architecture and forward pass

From Technical Report §M.1.3 (`cellgemma-report.txt` lines 2107–2152) and release `config.json` / model card code:

- Dataset-specific small MLP (`input_dim=12`, hidden `[32, 32, 32]`, output 1; one decoder per dataset, and per cell line for Nadig/Replogle: 13 released decoders).
- `BatchNorm1d(13)` → `Linear(13,32)+ReLU` → `Linear(32,32)+ReLU` → `Linear(32,32)+ReLU` → `Linear(32,1)`.
- Input vector per predicted gene: 12 sequence/task features + reference baseline expression `x_base,g` (13 total).
- Bounded exponential non-negativity (Eq. M.9):

```text
x_raw = MLP([features, x_base])
ctrl_safe = x_base - where(x_raw >= 0, eps, -eps), eps = 1e-6
exp_term = clamp(x_raw / ctrl_safe, max=88.0)
delta = where(x_raw > 0, x_raw, ctrl_safe * (exp(exp_term) - 1)) + eps
```

This guarantees `predicted_expression = x_base + delta ≥ 0` in expectation and bounds negative shifts.

### 2.2 Feature/target semantics

- **Sequence-level features (4):** directional indicator (`is_up`: 1.0 for `+GENE`, 0.0 for `-GENE` in release code), rank within that sign list (0-based in release code), `N_up`, `N_down` (counts in the generated/ground-truth residual sequence).
- **Task one-hot (8):** identifies which baseline-prior conditioning regime produced the sequence. Known slots from release/reproduction (`cellgemma_benchmark/specs.py` `PRIOR_SPECS`):
  - `0`: unconditioned control prediction (`Δ̄=0`; no in-prompt prior field)
  - `1`: perturbation-specific prior `Mean Perturbation prediction:` (`Δ̄_pert`)
  - `2`: cell-line/context-specific prior `Mean Cell Line prediction:` (`Δ̄_cell`)
  - `3`: active only in `tisch`; reproduction labels it `Mean Mechanism prediction:`, semantics unverified
  - `6`: additive combination prior `Mean Additive prediction:` (`Δ̄_additive`; active in `norman` and `emeraldbay` only)
  - `7`: dataset-wide global prior `Mean Global prediction:` (`Δ̄_global`)
  - `4`, `5`: never active in any released decoder (BN variance ~5.6e-45); do not use.
- **Baseline prior definitions (§M.1.1 Eqs. M.4–M.7, lines 1675–1745):**
  - `Δ̄_pert,p`: average over contexts `c` where perturbation `p` occurs of `(ȳ_{c,p} − x̄_c)`.
  - `Δ̄_cell,c`: average over perturbations `p` observed in context `c` of `(ȳ_{c,p} − x̄_c)`.
  - `Δ̄_global`: dataset-wide average shift over all observed condition pairs (this is exactly what `decoders/<name>/mean_delta_global.json` stores for training conditions).
  - `Δ̄_additive = Δ̄_pert,p1 + Δ̄_pert,p2` for combinations where both constituents were seen individually in training.
  - All priors are computed **from training partition only**.
- **Residual numerical target:** `x_base = max(0, x_ctrl + Δ̄)`, `δ_res = y_pert − x_base`. In training, `y_pert`/`x_ctrl` are normalized log1p profiles (`x_base` as above), paired via micro-pseudobulks and OT control pairing (§M.2.2 lines 2298–2381). For predicted sequence genes only, the decoder predicts `δ_res,g`; genes omitted from the sequence remain at `x_base` (`δ̂=0`).
- **Ground-truth residual response sequence (Eq. M.8, lines 1748–1765):**
  - Rank expressed genes by signed residual magnitude `|δ_res,g|`; select genes that are responsive differential genes using the dataset's DEG selection threshold (Table M.4, lines 2306–2320: Wilcoxon |score| ≥ thresholds below, or `|LFC| ≥ 2.0` for LINCS L1000).
  - Split by sign (`δ>0` → `+GENE`, `δ<0` → `-GENE`), order by `|δ|`; interleave `+g`, `-g` alternately; when one sign is exhausted, append remaining genes consecutively (unipolar tail; Eq. M.8).
  - Variable length determined by number of responsive genes; no fixed `K_target` is reported in text; Figure A.3 output target lengths extend to ~10,000 tokens, while generation is capped at 8,192.
  - Same genes form the decoder training rows: for each gene in the sequence, 4 sequence features + relevant task one-hot + `x_base,g`; regression target `δ_res,g`. Genes outside the sequence are not rows (at inference they stay at baseline).
- **Ambiguity in target sampling granularity:** §M.1.3 says the decoder is "optimized over ground-truth differential gene sequences" / "paired with their original numerical expression values"; §M.2.2 constructs residual training targets from **paired micro-pseudobulks (OT pairing)**. It is not fully explicit whether decoder rows are built per OT-paired micro-pseudobulk (consistent with 119.4M raw cells → 10.7M emitted examples in Fig. A.1) or per condition mean. Recommended implementation: build per micro-pseudobulk paired samples for training (with condition-level priors), and evaluate both per-condition mean and per-PB reconstruction on held-out conditions; document this choice and run a condition-mean ablation.

### 2.3 Training algorithm / hyperparameters

§M.1.3 lines 2164–2177 + §A.3.2 lines 4105–4122:

- Loss: asymmetric per-gene MSE with overprediction penalty (Eq. M.10):

```text
L = mean_g [ w_g * (δ̂_g - δ_g)^2 ],
w_g = α if |δ̂_g| > |δ_g| else 1.0, with α = 50.
```

- Optimizer: Adam, learning rate `1e-3`, **1 epoch**, mini-batch size **4,096 gene-level instances**.
- Separate decoder trained independently for each dataset (and each Nadig/Replogle cell line), across **all applicable baseline prior conditioning regimes** (task one-hot).
- Asymmetric vs symmetric ablation: α=50 vs α=1 improves Pearson Δ Benchmark Score 0.406→0.426 and Normalized Recovery 0.467→0.489, winning 25/32 settings (Figure A.10 / lines 4410–4425). On L1000 (978 dense landmark transcripts? Table A.9 uses 11,923 gene vocab), symmetric α=1 was slightly better on some settings.
- No official decoder-training code is published. The HF model card only provides inference code (`ExpressionDecoder`, `load_decoder`, `reconstruct`). The independent reproduction repo provides dataset builders and inference/audit scorer but no decoder trainer (confirmed by reading `cellgemma_benchmark/` and `recipes/`).

### 2.4 Decoder-only reference performance (target for custom decoder)

Figure A.4 (`cellgemma-report.txt` lines 3739–3753; PDF page 51) reports official decoder standalone reconstruction on held-out unseen perturbations, trained/evaluated directly on ground-truth residual sequences and original numerical values:

| Decoder/dataset | Official decoder R² | Pearson r |
|---|---:|---:|
| Tahoe | 0.87 | 0.93 |
| SciPlex | 0.84 | 0.92 |
| EmeraldBay | 0.43 | 0.69 |
| L1000 | 0.65 | 0.82 |
| Parse PBMC | 0.80 | 0.90 |
| Dong | 0.96 | 0.98 |
| TISCH | 0.65 | 0.81 |
| Norman | 0.93 | 0.96 |
| VCC | 0.97 | 0.99 |
| Replogle K562 | 0.92 | 0.96 |
| Replogle RPE1 | 0.92 | 0.96 |
| Nadig Jurkat | 0.92 | 0.96 |
| Nadig HepG2 | 0.87 | 0.93 |

These are the direct targets for the custom decoder's **oracle-sequence reconstruction** comparison.

### 2.5 Data/splits needed to retrain a matching decoder

- Raw training partition cells + controls for the target dataset (see Table C below), normalized/pseudobulked with Table M.4 parameters (`k`, target library depth `S`, DEG threshold) and the manifest's train/eval routing (`CellGemmaSplitRouter`).
- Existing reproduction builders already route train vs eval and compute train-only prior tables, but **discard** `train_items` after writing eval bundles. For example:
  - Chemical builders `_compute_train_prior_tables` / `_assemble_and_write_splits` in `cellgemma_benchmark/data/builders/chemical.py` compute deltas from `train_items` but only save eval EvalBundles.
  - Genetic builder `build_norman` (`.../genetic.py` lines 883–1114) accumulates `train_deltas` for 101 train conditions and uses them for cell priors, but writes only the 3 eval splits.
  - Cytokine/clinical builders likewise retain train metadata only for priors.
- Therefore a new extraction adapter is required (in `cellgemma-decoders`, or a thin wrapper that imports the reproduction package read-only) to export for training:
  - train condition metadata (pert/cell/context/donor/cohort/combination),
  - train micro-pseudobulks `x_ctrl_pb`, `y_pert_pb` (and/or condition means),
  - train prior tables `Δ̄_pert`, `Δ̄_cell`, `Δ̄_global`, `Δ̄_additive`,
  - derived ground-truth sequences and gene-level feature/target arrays for each active task slot.
- To compare against the official decoder, use the same features/sequence definition and active slots; evaluate official vs custom on held-out **eval** conditions only.

---

## 3. B. Published evaluation protocol and inference-stack validation

### 3.1 Generation, prompt, and decoding protocol

From model card `/home/bioarmbox/models/cellgemma/weights/README.md` ("Best Practices" + example), reproduction `specs.py`/`prompts.py`/`vllm_runner.py`, and Technical Report §M.1.1/§M.3:

- Prompt template (exact order; do not add system prompt/thinking):
  ```text
  <bos><|turn>user\n
  {PREAMBLE}\n\n
  {perturbation_text}\n\n
  Source: {top 1000 expressed >0 genes, descending}\n\n
  {PRIOR_LABEL}: {top 1000 genes of max(0, x_ctrl + prior_delta), descending}\n
  Target:
  <turn|>\n<|turn>model\n
  ```
  - `PREAMBLE` and prior label depend on task slot (`PRIOR_SPECS` in reproduction `specs.py` lines 211–275; exact strings).
  - Small molecules: `Drug name: ...`, `Drug SMILES: ...`, `Concentration: {dose} uM` (canonicalize SMILES; SciPlex nM→uM); genetic: `Gene activation:` or `Gene knockdown:` + `kg_sentences.json[GENE]` (STRING interactome sentence, stripped); cytokines: `Cytokine: <kg sentence>` + `Cell type:`; clinical: `Treatment:` / `Cell type:`.
  - For HF/vLLM: tokenize the full `<bos>...` string with `add_special_tokens=False`; for llama.cpp/llama-server/Bifrost: omit `<bos>` because llama.cpp adds BOS itself.
  - `Source:` and prior list are **top 1,000 strictly positive** values in descending order (ties stable/deterministic).
- Sampling in published evaluation:
  - Report §M.1.2 end (line 2061) says evaluation uses **stochastic temperature sampling T=0.7**.
  - Model card `generation_config.json` has `do_sample=true`, `top_k=64`, `top_p=0.95`, `temperature=1.0` default but Best Practices override `temperature=0.7`, `max_new_tokens=8192`.
  - Reproduction uses `T=0.7, top_k=64, top_p=0.95, max_tokens=8192, M=16` and EOS/stop = `<eos>` + `<turn|>`.
  - **M=16 caveat:** the extracted report text does not explicitly state `M=16` for the 32-setting benchmark (it explicitly says `M=10` only for the prospective GPNMB/CAR-T screen, §M.4.1 lines 2780–2800). `M=16` is the independent reproduction's default and is used for all its reported numbers. Treat M as a protocol choice to record; run the M-curve `{1,2,4,8,16}` from the same run to characterize variance.
- Token parsing/decoder:
  - Parse whitespace tokens starting with `+` or `-`; uppercase; drop genes outside decoder gene list; keep first occurrence per gene (dedup conflicts) for diagnostic `dedup`; `official` mode in reproduction preserves raw order/duplicates to expose release behavior; report both.
  - `wrong_sign_frac` = fraction of decoded genes whose MLP delta has opposite sign to the generated `+`/`-` token. Reproduction H100 results show **35.2% macro average** (`42–45%` on Norman/Parse/EmeraldBay) due to rank>50% sign inversion of released decoders.
  - SciPlex 3 official decoder has a **+1 gene-index shift**: reproduction shifts clean input vectors left by one for `sciplex3` (`shift_sciplex_input_vector`, `--no-sciplex-shift` disables); its `mean_delta_global` aligns at r=0.812 shifted vs r=0.008 unshifted (`splits/SPLITS.md` §3).
  - `run_inference.py` currently hardcodes task slot `[0]*7+[1]` (slot 7/global) and a global prior prompt; reproduction `run_cellgemma.py` routes the per-setting task slot and baseline. A custom benchmark runner must use slot routing and baseline `max(0, x_ctrl + Δ̄)`.
- Evaluation metrics (§M.3.3, lines 2638–2745):
  - Primary reported in model card: **Pearson Δ** = `corr(mean_m(pred_expr_m) - x̄_ctrl, ȳ_true - x̄_ctrl)` over all dataset genes; reproduction also reports paired-control `Pair Δ = corr(mean_m(pred_expr_m - ctrl_m), ȳ_true - x̄_ctrl)`, prompt-prior baseline `Prior m16`, Eq. M.12 mean-shift, and split-half empirical upper bound (UB).
  - Additional published metrics: Top-K DEG R² (`k=10,20,50,100`), DEG overlap@N (50/100/200/500/|S_real|), significant-gene recall, DE Spearman LFC, direction match, PR-AUC, ROC-AUC, MMD_DEG, Wasserstein-1_DEG; aggregate Benchmark Score and Normalized Recovery (Eqs. M.13–M.14).
  - Baselines: unperturbed control, mean shift (Eq. M.12), split-half replicate upper bound (§M.3.1 lines 2460–2508). Always report mean-shift and prompt-prior alongside any model number (also recommended by external audits in `benchmark-survey.md`).

### 3.2 Compute feasibility on the Orin (measured local rates)

Local measured throughput (`/home/bioarmbox/models/cellgemma/README.md` table; `outputs/*.json`; openproblems/adamson reports):

| Backend / precision | Measured throughput | Time per 8,192-token completion* | Hours per condition, M=16* |
|---|---:|---:|---:|
| Transformers BF16 | 4.1 tok/s | 33.3 min | 8.9 h |
| vLLM patched BF16 (50 W / MAXN) | 6.6 / 15.8 tok/s | 20.7 / 8.6 min | 5.5 / 2.3 h |
| llama.cpp Q6_K/Q8_0 (50 W / MAXN) | 18.3–18.4 / 23.6 tok/s | 7.4 / 5.8 min | 2.0 / 1.5 h |
| Bifrost → llama.cpp Q8_0 (measured end-to-end) | ~10.6–16.1 tok/s | 8.5–12.9 min | 2.3–3.4 h |

\*Worst case `max_new_tokens=8192`; prompt prefill (~4,100 tokens) is ~2 s at ~2,000 tok/s on Q8 and negligible compared with decode. Actual generation may stop earlier at EOS (`<turn|>`/`<eos>`); reproduction EOS rates are 29–95% depending on setting, so these are conservative upper bounds. Use `tokens/throughput` if measured mean token count differs.

Approximate single-stream generation cost by candidate setting (Q8/llama.cpp nominal 20 tok/s ≈ 6.8 min/draw; range 5.5–9 min/draw; scale linearly with M and N):

| Setting | N | Tier | M=1 | M=4 | M=16 (full reproduction default) |
|---|---:|---|---:|---:|---:|
| `norman/both_genes_unseen` | 10 | eqm6_locked | ~1.1 h | ~4.5 h | **~15–24 h** |
| `norman/both_genes_seen` | 36 | eqm6_locked | ~4 h | ~16 h | ~2.3–3.6 days |
| `norman/one_gene_seen` | 89 | eqm6_locked | ~10 h | ~40 h | ~5.7–8.9 days |
| `vcc/unseen_gene` | 100 | exact | ~11 h | ~45 h | ~6.4–10 days |
| `dong_pbmc/unseen_pert_cell` | 8 | eqm6_locked | ~0.9 h | ~3.6 h | ~12–19 h |
| `dong_pbmc/unseen_cell_type` | 28 | exact | ~3.2 h | ~13 h | ~1.8–2.8 days |
| `sciplex3/unseen_moa` | 12 | eqm6_partial | ~1.4 h | ~5.4 h | ~18–29 h |
| `nadig_replogle_k562/unseen_gene` | 84 | eqm6_partial | ~9.5 h | ~38 h | ~5.4–8.4 days |
| `tahoe/unseen_cell_line` | 1,380 | exact | ~6.5 days | ~26 days | ~100+ days |
| `parse_10m_pbmc/unseen_cell_type` | 1,680 | exact | ~8 days | ~32 days | >120 days |

**Conclusion:** Full 32-setting evaluation is infeasible on one Orin. Full `M=16` is only practical for the smallest settings (~8–12 conditions, e.g., Norman `both_genes_unseen` or Dong `unseen_pert_cell`). For larger settings use M=1 or a pre-registered subset, label it as a partial/stochastic smoke test, and do not claim it reproduces the published metric. Decoder-only reconstruction evaluation costs seconds–minutes on CPU/GPU (tiny MLP over gene-level rows) and should be the primary decoder comparison.

Disk/RAM is not a blocker on this machine (1.6 TB free, 61 GB RAM, 12 cores, Orin); network/manual access and CPU prep time are the constraints.

### 3.3 Required fixes/gates before comparing to published numbers

| Issue | Evidence in current stack | Required fix / check |
|---|---|---|
| **Precision mismatch** | Paper/official = BF16; local served model = Q8_0 GGUF (`systemd cellgemma` + `cellgemma.env`). Q8_0 is ~3–4× faster than BF16. | Primary validation should use BF16 (vLLM patched container at MAXN if possible; Transformers BF16 for tiny parity) on at least a subset; always record backend/quantization. If Q8 is used for full M=16, quantify Q8 vs BF16 gap on a few prompts same seed; do not call Q8 differences model error. |
| **min_p active** | Running llama.cpp process has no `--min-p`; llama.cpp help default `--min-p 0.05`. HF `generation_config.json` has no min_p (effectively 0). | Restart server with `--min-p 0` (and explicit `--samplers temperature;top_k;top_p`; verify accepted by this llama build) or use vLLM/HF sampler. Verify via request/logit probe. |
| **Sampler order** | llama.cpp default `penalties;dry;top_n_sigma;top_k;typ_p;top_p;min_p;xtc;temperature`; HF/vLLM applies temperature/top-k/top-p in HF order. | Pin explicit minimal sampler chain `temperature;top_k;top_p` and verify it matches HF semantics (especially T scaling vs top-p ordering); disable dry/xtc/typ_p/top_n_sigma (defaults may be disabled but explicitly set). |
| **Bifrost strips `top_k` / native params** | Prior audit (`cellgemma-openproblems/reports/bridge_constrained.md` §1): Bifrost only forwards llama.cpp-native fields with header `x-bf-passthrough-extra-params: true`. Local `bench_gguf.py`/`api_server.py` request bodies set `top_k`, `min_p`, `samplers` without that header. | Send `x-bf-passthrough-extra-params: true` on every benchmark request, or bypass Bifrost and call llama.cpp `:8090` directly. Verify `top_k=1` vs `top_k=64` changes sampling and check llama log. |
| **BOS/turn wrap** | HF/vLLM needs `<bos><|turn>user\n...<turn|>\n<|turn>model\n` tokenized `add_special_tokens=False`; llama.cpp adds BOS itself, so Bifrost/API should send without `<bos>` (see `api_server.py`, `bifrost.md`). | Add a unit/preflight assertion on token ids: exactly one BOS id (2), expected turn tags, same token count across HF tokenizer and llama tokenize for the same prompt. |
| **Task slot mismatch** | `run_inference.py` always uses `[0]*7+[1]` (slot 7 global) and global prompt; prepared settings include `pert` slot 1, `cell` slot 2, `additive` slot 6, `global` slot 7. | Use `PRIOR_SPECS[prior_mode].task_slot` matching the prompt; pass matching `x_base` per draw. Do not use slots 4/5; do not use slot 6 on decoders without active slot 6 (BN var=0). |
| **Prior leakage / choice** | Reproduction `use_hf_global_prior=True` uses released `mean_delta_global.json` for global splits; that file is computed on Google's training partition. Under proxy/partial splits, that may include test conditions. | For published-reproduction emulation: use HF global mean where required and record it. For fair custom-split/custom-decoder evaluation: use bundle's train-only `prior_delta` (`--no-hf-global-prior`), never test statistics. Record flag in metadata. |
| **Decoder dedup / quirks** | `reconstruct_expression` official mode keeps duplicates; `dedup` removes repeated genes first occurrence; SciPlex +1 index offset; wrong-sign rate ~35%. | Report both `official` and `dedup` (and optionally `signclamp`/`halfrank` diagnostics) separately; never mix modes in one table; always apply SciPlex shift for official decoder; report WS% and duplicate%. |
| **Gene panel / preprocessing** | Some external audits (`scperturbench`, OpenProblems) used 5,000 HVGs or 5,317-gene target panels; CellGemma official decoder vocab is 11,923–19,860 genes (19,881 total). | For published benchmark validation use the dataset's full official decoder gene vocabulary and Table M.4 normalization/pseudobulk parameters; do not evaluate the 32-setting protocol on a 5k HVG panel. |
| **Control sampling / M** | `test_h5ad` exports broadcast `ctrl_mean` repeated M times (Pair Δ == Pop Δ); prepared bundles store M=16 distinct sampled controls. | For stochastic benchmark validation use `prepared/` EvalBundles (disjoint control half B), not `test_h5ad` exports, or explicitly label deterministic baseline. Report M and Pop vs Pair Δ. |
| **Controls sample limitation** | `weights/controls_sample.json` has only `tahoe` and `k562` (100 cells each); `api_server.py` loads only those. | Do not use `/predict` API or `run_inference.py` for benchmark inference except smoke tests; use prepared bundles' controls or raw-data controls matching each setting. |

### 3.4 What "published-number validation" can honestly claim

The independent reproduction repo is currently the best available executable reference, but its H100/BF16/vLLM numbers already differ from the paper on many settings (see Appendix table; e.g., VCC Pop 0.101 vs paper 0.156 but Pair 0.153; Norman both_seen Pop 0.673 vs 0.740; Dong cell type Pop 0.430 vs 0.529; TISCH cross study 0.040 vs 0.283). Differences can arise from reconstructed/proxy splits, upstream data snapshots, control sampling/prior computation, M, release decoder sign inversion, and exact metric implementation. Therefore:

- **Tier 1 validation (achievable now):** run our inference stack on the same prepared bundle and same model, same seeds/sampling where possible, and match/compare to the independent reproduction's numbers within stochastic spread; verify ablations (BF16 vs Q8, sampling fix, M curve, dedup, prior) behave as expected. This validates our stack implementation.
- **Tier 2 validation (exact split):** VCC 2025 `unseen_gene` (and/or Dong exact `unseen_cell_type`) has a paper-named exact split and published Table A.9 number. Decoder-only custom comparison can be done fully; stack generation can be done on a pre-registered subset/M=1 (and full M=16 only if multi-day budget). Compare against both published and reproduction values, reporting gaps.
- **Do not claim:** exact decimal reproduction of all Table A.9 numbers, or that an `eqm6_locked`/`partial`/`proxy` split is guaranteed identical to Google's private split. Always report tier and both Pop/Pair metrics.

---

## 4. C. Dataset and split feasibility

### 4.1 Dataset acquisition, size, license, and preprocessing

Raw sizes/URLs/modes are from reproduction `cellgemma_benchmark/data/DATASETS.md`, `download.py`, and `NOTICE`; HEAD checks run 2026-12-23.

| Dataset (official decoder) | Raw size / access / license | Prep complexity (Table M.4) | Split tiers & public reconstructibility | Eval N per setting | Train scale | Est. download + prep on Orin |
|---|---|---|---|---|---|---|
| **Norman 2019** (`norman`) | **1.1 GB**, NCBI GEO `GSE133344` (matrix/barcodes/genes/identities `.gz`), auto, public GEO terms | `k=3, S=12,441`, unfiltered target sequence threshold Wilcoxon ≥4.2; simple mtx.gz; 18,149 decoder genes | **eqm6_locked** (Eq. M.6 exact recovered: 36 both-seen, 89 one-seen, 10 both-unseen; 71 seen/34 unseen genes); public data reconstructible | 36, 89, 10 | **101 train conditions** (71 singles + 30 combos); known exact from manifest/builder | ~10–30 min (1.1 GB; parallel CPU) |
| **VCC 2025** (`vcc`) | **~33 GB**, Arc Virtual Cell Atlas / VCC 2025 (Train 15 GB, Val 6.5 GB, Test 12 GB + CSVs), **manual registration/terms**, header CDN not direct | `k=3, S=52,343`, unfiltered DEG threshold Wilcoxon ≥3.7; 18,080 decoder genes; 150 train genes / 50 val / 100 test | **exact** official Train/Val/Test disjoint genes (150/50/100); public after accepting terms | 100 | 150 train genes; val 50 unused; per-gene cells thousands | ~30–90 min download + ~1–2 h CPU prep (disk ~40 GB) |
| **Dong PBMC** (`dong`) | **2.6 GB**, Dryad DOI `10.5061/dryad.4xgxd25g1` (v256940), **manual browser/WAF** (API HEAD returned **HTTP 401**), CC0; two files with pinned SHA-256 | `k=3, S=2,856`, cap N≤500/condition, Wilcoxon ≥3.0 filter; 14,985 genes; batch key `(donor,duration,cell_type)` | **exact**: `unseen_cell_type` CD4 T compartment; **eqm6_locked**: donor (H1), 2 cytokines (IL6, IFNB1+IL6), 2 pert-cell pairs; public reconstructible if Dryad files obtained | 28 (cell type), 20 (donor), 34 (pert), 8 (pert-cell) | many donor×duration×cell-type×cytokine train conditions (hundreds; exact after prep) | download 10–20 min (if access) + prep ~10–30 min |
| **SciPlex 3** (`sciplex`) | **~3 GB**, NCBI GEO `GSE139944`/`GSM4150378` auto, public GEO | `k=10, S=1,063`, unfiltered threshold Wilcoxon ≥3.7, random micro-pseudobulks; 18,947 genes; 188 compounds bundled; **official decoder +1 index shift** | **eqm6_partial**: unseen drug (11 decoder-unseen + 57 inversion), unseen MoA; **proxy**: 41 frozen pair list | 780 (drug), 12 (MoA), 164 (pert-cell) | remaining compound×cell-line×dose conditions with ≥20 cells (likely hundreds–thousands; measure after prep) | ~15–30 min download + ~15–30 min prep |
| **Nadig 2025 + Replogle 2022** (`hepg2`, `jurkat`, `k562`, `rpe1`) | **~19 GB**, GEO `GSE264667` (HepG2/Jurkat) + Zenodo `7041849` (K562/RPE1), auto; Replogle CC BY 4.0, Nadig GEO | `k=3, S=12,142`, pool across batches, QC `nd37_500 ≥ 200`, min 3 PBs, Wilcoxon ≥3.7; 18,238 genes per line | **eqm6_partial**: 298 high-confidence unseen genes + global quarantine (1,432 symbols / 1,263 Ensembl IDs); public data reconstructible | 92 (HepG2), 97 (Jurkat), 84 (K562), 215 (RPE1) | genome-scale per line; full h5ad screens; filtered train conditions hundreds–thousands; measure after prep | ~20–60 min download + ~1–4 h CPU prep (disk ~25 GB) |
| **EmeraldBay** (`emeraldbay`) | **~54 GB**, HF `tahoebio/EmeraldBay` rev `752eb8f0`, auto snapshot, CC BY 4.0; **public snapshot exposes only 11 train single small-molecule CIDs** vs Google internal build | `k=20, S=1,988` PCA-balanced, single small molecules only, unfiltered Wilcoxon ≥3.0; 19,860 genes; well-level priors, disjoint DMSO halves | **exact** unseen cell line (5 named); **eqm6_locked** unseen drug (3 CIDs) / MoA (2 CIDs); **proxy** pert-cell; upstream snapshot severely incomplete | 120 (cell line), 343 (drug), 172 (MoA), 174 (pert-cell) | ~11 train single-molecule CIDs (public); compound×cell×dose conditions | ~1–2 h download + multi-hour CPU prep (disk ~70 GB) |
| **TISCH2** (`tisch`) | **~11 GB**, TISCH2 portal 20 cohorts + GEO fallbacks (`GSE176021`, `GSE161801` raw tar); academic/research terms; auto | `k=3`, pre-normalized CP10K linear mean→log1p, cap 500, Wilcoxon ≥4.2; 18,542 genes; some portal h5 counts collapsed, GEO fallback | **exact** cross-study 9 held-out cohorts (Table A.1); **proxy** within-study 30% patient/sample holdout over 11 train cohorts; portal curation differs | 77 (cross), 91 (within) | 11 train cohorts; 20 therapy arms/cohort labels; clinical confounds | ~30 min download + 1–3 h prep |
| **LINCS L1000** (`l1000`) | **~70–110 GB**, GEO `GSE92742`+`GSE70138` or Broad CLUE LINCS2020 `.gctx`; manual terms | `k=1`, bulk Q2NORM log2, |LFC|≥2.0 filter; 11,923 genes; wafer/plate control pairing; mean_delta includes batch shift | **eqm6_partial** unseen cell line (5); **proxy** unseen drug / pert-cell; upstream CLUE vs Google GEO Phase I/II mismatch | 500 capped per split | dangerous proxy | ~several hours download + conversion/prep hours (disk >150 GB) |
| **Parse 10M PBMC** (`parse`) | **212 GB** (HEAD 227,497,986,816 bytes), Parse S3 manual, CC BY-NC 4.0 | `k=3, S=52,998`, cap N≤500, Wilcoxon ≥3.7, filtered; 18,330 genes; streaming HDF5 builder | **exact** unseen cell type (CD4 Naive/Memory/Treg) & 4 donors; **eqm6_locked** 20 cytokines; **proxy** pert-cell | 1680, 3389, 1798, 1013 | 10M cells; massive | download hours + prep many hours (disk ~250 GB) — avoid first |
| **Tahoe-100M** (`tahoe`) | **~315 GB** across 3,388 HF shards, auto streaming to ~14 GB compact archive, CC0; `plate13` excluded | `k=20, S=1,543`, plate-matched DMSO, active filter `n_deg42≥500 or l2≥5`; 19,720 genes | **exact** 5 named unseen cell lines; **eqm6_partial** drugs/MoA; **proxy** pairs; upstream plate-level archive mismatch (prior alignment r=0.87) | 1380, 3072, 88, 1177 | 100M cells → ~5.8M emitted examples (Fig. A.1), huge | streaming/prep days; disk scratch + ~14 GB; avoid first |

*Training-scale notes:* where the manifest does not give an exact train condition count (all datasets except VCC/Norman in the table), the values are expected orders of magnitude from the report (`Figure A.1`: Stage 2 perturbation corpus 119.4M raw cells → 10.7M emitted examples; `Figure A.2`: 15,905 unique perturbations = 14,853 chemical, 941 genetic guides, 77 cytokine/immune ligands, 34 clinical therapy arms) and builder rules. Each builder prints actual `train=` / `n_train_conditions` counts after download/prep; record those in run metadata before interpreting decoder capacity.

### 4.2 Published vs independent-reproduction metrics for all 32 settings

Paper values are from Table A.9 via reproduction `specs.py` (also `recipes/RESULTS.md`); independent values are H100 `vllm==0.28.0` BF16, M=16, from `recipes/RESULTS.md` (`official` decode mode unless noted). `Pop` = reproduction §M.3 population-control Pearson Δ; `Pair` = paired-control diagnostic; `WS%` = official decoder wrong-sign %. Paper numbers are Δ ± SEM (SEM omitted here; see Table A.9). All 32 settings reproduced in the table below:

| Dataset | Split | Tier | N | Paper CG (Pearson Δ) | Paper MS | Paper UB | Repro Pop Δ | Repro Pair Δ | Repro WS% |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| nadig_replogle_hepg2 | unseen_gene | eqm6_partial | 92 | 0.569 | 0.481 | 0.915 | 0.543 | 0.616 | 25.9 |
| nadig_replogle_jurkat | unseen_gene | eqm6_partial | 97 | 0.448 | 0.348 | 0.894 | 0.345 | 0.480 | 27.0 |
| nadig_replogle_k562 | unseen_gene | eqm6_partial | 84 | 0.453 | 0.337 | 0.902 | 0.366 | 0.457 | 28.1 |
| nadig_replogle_rpe1 | unseen_gene | eqm6_partial | 215 | 0.605 | 0.557 | 0.923 | 0.587 | 0.660 | 23.6 |
| norman | both_genes_seen | eqm6_locked | 36 | 0.740 | 0.529 | 0.952 | 0.673 | 0.774 | 44.4 |
| norman | both_genes_unseen | eqm6_locked | 10 | 0.550 | 0.492 | 0.937 | 0.435 | 0.565 | 41.8 |
| norman | one_gene_seen | eqm6_locked | 89 | 0.493 | 0.454 | 0.915 | 0.386 | 0.538 | 45.1 |
| vcc | unseen_gene | exact | 100 | 0.156 | 0.108 | 0.923 | 0.101 | 0.153 | 41.7 |
| dong_pbmc | unseen_cell_type | exact | 28 | 0.529 | 0.502 | 0.875 | 0.430 | 0.464 | 29.0 |
| dong_pbmc | unseen_donor | eqm6_locked | 20 | 0.582 | 0.469 | 0.866 | 0.461 | 0.499 | 30.6 |
| dong_pbmc | unseen_pert_cell | eqm6_locked | 8 | 0.558 | 0.391 | 0.823 | 0.493 | 0.519 | 34.2 |
| dong_pbmc | unseen_perturbation | eqm6_locked | 34 | 0.474 | 0.345 | 0.827 | 0.393 | 0.431 | 32.2 |
| parse_10m_pbmc | unseen_cell_type | exact | 1680 | 0.293 | 0.210 | 0.802 | 0.128 | 0.350 | 41.7 |
| parse_10m_pbmc | unseen_donor | exact | 3389 | 0.200 | 0.159 | 0.807 | 0.099 | 0.247 | 44.2 |
| parse_10m_pbmc | unseen_pert_cell | proxy | 1013 | 0.295 | 0.201 | 0.823 | 0.126 | 0.341 | 41.0 |
| parse_10m_pbmc | unseen_perturbation | eqm6_locked | 1798 | 0.156 | 0.060 | 0.808 | 0.048 | 0.121 | 43.1 |
| emeraldbay | unseen_cell_line | exact | 120 | 0.433 | 0.252 | 0.843 | 0.250 | 0.370 | 47.2 |
| emeraldbay | unseen_drug | eqm6_locked | 343 | 0.246 | 0.046 | 0.833 | 0.056 | 0.058 | 46.0 |
| emeraldbay | unseen_moa | eqm6_locked | 172 | 0.336 | 0.084 | 0.812 | 0.046 | 0.058 | 45.3 |
| emeraldbay | unseen_pert_cell | proxy | 174 | 0.483 | 0.300 | 0.816 | 0.252 | 0.329 | 47.7 |
| lincs_l1000 | unseen_cell_line | eqm6_partial | 500 | 0.146 | 0.128 | 0.588 | 0.097 | 0.110 | 26.6 |
| lincs_l1000 | unseen_drug | proxy | 500 | 0.337 | 0.146 | 0.817 | 0.083 | 0.096 | 14.7 |
| lincs_l1000 | unseen_pert_cell | proxy | 500 | 0.375 | 0.267 | 0.762 | 0.086 | 0.100 | 26.4 |
| sciplex3 | unseen_drug | eqm6_partial | 780 | 0.276 | 0.088 | 0.818 | 0.109 | 0.158 | 41.8 |
| sciplex3 | unseen_moa | eqm6_partial | 12 | 0.236 | 0.091 | 0.825 | 0.090 | 0.144 | 40.6 |
| sciplex3 | unseen_pert_cell | proxy | 164 | 0.229 | 0.082 | 0.814 | 0.101 | 0.141 | 38.4 |
| tahoe | unseen_cell_line | exact | 1380 | 0.734 | 0.594 | 0.970 | 0.599 | 0.602 | 37.0 |
| tahoe | unseen_drug | eqm6_partial | 3072 | 0.561 | 0.265 | 0.968 | 0.401 | 0.403 | 32.7 |
| tahoe | unseen_moa | eqm6_partial | 88 | 0.556 | 0.293 | 0.976 | 0.446 | 0.450 | 33.3 |
| tahoe | unseen_pert_cell | proxy | 1177 | 0.759 | 0.564 | 0.957 | 0.590 | 0.592 | 37.3 |
| tisch2 | cross_study | exact | 77 | 0.283 | 0.048 | 0.880 | 0.040 | 0.063 | 16.1 |
| tisch2 | within_study | proxy | 91 | 0.530 | 0.225 | 0.866 | 0.266 | 0.339 | 23.0 |

**Notable diagnostics:** Reproduction `dedup` mode gives Pop Δ slightly higher overall (0.298 vs 0.285 macro), but on some settings official mode vs dedup differs; `Pair Δ` macro 0.351 vs prior-pair 0.360 (official decoding trails prompt prior under paired metric on 15/32). Wrong-sign rate is ~35% macro, worst ~45–48% on Norman/EmeraldBay. These are properties of released decoders/feature rank behavior that any project using official decoders must report rather than hide.

### 4.3 Candidate tradeoff and leakage/gating analysis

**Decoder-training comparison (custom vs official on same held-out conditions):**

- **Norman** — *best first*: 1.1 GB auto, 101 train conditions, 135 held-out across 3 settings; exact manifest counts; official decoder standalone R²=0.93/r=0.96 target; two task regimes (slots 2 and 6). Caveat: `eqm6_locked` (recovered), not `exact`; public archive likely matches Google's screen, but split recovery is not verbatim paper-named. Enough training rows? 101 conditions × responsive DEGs/PBs yields ample gene-level instances for a 1.6k-parameter MLP; verify counts after feature export.
- **VCC** — *cleanest exact protocol*: official train 150/test 100 genes, no split reconstruction uncertainty; official decoder R²=.97/r=.99; exact published number; 33 GB manual license/prep is heavier. Use for decoder-only comparison first (no LLM generation) and later small generation stack check. Strong choice if license accepted.
- **Dong PBMC** — good exact cell-type holdout and 4 settings including N=8 tiny setting; 2.6 GB; official R²=.96/r=.98; Dryad WAF is current blocker.
- **Nadig/Replogle** — per-cell-line decoders (4), large screens, good official reconstruction (R² .87–.93); 19 GB auto; `eqm6_partial`; generation expensive but decoder-only features feasible if disk/daytime permits. Good secondary after Norman if a second modality/cell-line decoder is desired.
- **SciPlex3** — cheap 3 GB chemical decoder test; 188 compounds; but `eqm6_partial`/proxy, decoder +1 index shift, huge published-vs-repro gap. Use only as optional chemical decoder-only check.
- **Avoid for custom decoder first:** EmeraldBay (public snapshot incomplete), TISCH2 (clinical portal caveats/confounds), LINCS (proxy/partial, huge, poor alignment), Tahoe/Parse (315/212 GB).

**Published-number stack validation:**

- **Norman `both_genes_unseen`** — best feasible: N=10, auto data, published 0.550, independent reproduction 0.435 Pop / 0.565 Pair, full M=16 ~15–24 h on Orin; `eqm6_locked` rather than exact, so frame as "methodology/stack validation against independent reproduction + approximate paper check".
- **VCC `unseen_gene`** — only exact split with clean official train/test and nearest matching reproduction Pair Δ (0.153 vs 0.156); but 33 GB gated and 100 conditions × M=16 infeasible on one Orin (~6–10 days). Run M=1 or pre-registered 10-condition subset for stack smoke, and full decoder-only; full published-number reproduction requires multi-GPU/cluster or reduced budget.
- **Dong `unseen_cell_type`** — exact, N=28, 2.6 GB, published 0.529 vs repro Pop 0.430/Pair 0.464; full M=16 ~2–3 days; data access currently 401/manual. Backup if Dryad access solved.
- **Avoid TISCH cross-study/LINCS/SciPlex/EmeraldBay** for first published-number validation: large gaps or confounding make failures uninterpretable.

**Leakage/gating rules:**

1. **Official decoder training partition is Google's private split**, not necessarily our reconstructed manifest. Under `exact` and `eqm6_locked` tiers we have the best evidence that held-out entities were excluded; under `eqm6_partial` and especially `proxy`, official decoder may have seen held-out combinations/entities → official-vs-custom comparisons are **diagnostic only**, not fair evidence. Always stamp each result with tier.
2. **Data-availability confound is not leakage but affects interpretation:** public archives may be smaller than Google's internal training (e.g., EmeraldBay; Tahoe plate-level; LINCS CLUE vs GEO). Official decoder may have more/different training data even on a fair split. Report custom decoder training set size/conditions and compare official vs custom against within-custom ablations (α=1 vs 50, task-slot mix, ground-truth vs generated-sequence training) to validate the pipeline independently of data volume.
3. **Never use test conditions, test residuals, test pseudobulks, or test-generated sequences in custom decoder training/tuning/BN statistics.** Do not compute normalization/priors from eval; use train-only Δ̄. For `global` prior splits, use bundle train-only `prior_delta` for fair custom evaluation; if emulating HF release, note HF `mean_delta_global` was computed on Google training and could incorporate our eval entities under proxy/partial splits.
4. **Same generated token sequences for decoder comparison:** freeze one Stage-1 generation cache per test condition/draw and decode it with official and custom decoder (same slot, same baseline, same control draws); otherwise decoder differences are confounded by generation randomness. Decoder-only oracle comparison uses ground-truth sequences and needs no LLM.
5. **Do not train/evaluate custom decoders on generated Stage-1 outputs as primary protocol.** The paper trains decoders on ground-truth residual sequences; the scPerturBench pilot trained on generated outputs (with 15/20 conditions) and is a different setup. Use generated-sequence training only as an explicit ablation.
6. **Don't use shipped official decoders on new assays/panels** (model card §5; prior audit); for published 32-setting comparison only use them on their matching dataset and gene vocabulary. Don't mix in 5,000-HVG external benchmark metrics.
7. **Report baselines and diagnostics:** always include Prior m16, Prior Δ, mean-shift, UB_sh, wrong_sign_frac, duplicate_frac, EOS%, tokens, M, precision/backend, and both Pop Δ and Pair Δ. Do not select metric post hoc; pre-register primary metric (paper Pearson Δ / Pop Δ) and secondary diagnostics.

**Recommended choice:**

- **Primary (now): Norman** — `norman/both_genes_unseen` for stack validation (N=10) + all 3 Norman splits for decoder-only official-vs-custom comparison.
- **Exact-split follow-up:** **VCC 2025** `unseen_gene` (decoder-only full 150/100; stack small subset/M=1; full M=16 only if cluster budget). If VCC license is a blocker but Dong Dryad files can be fetched manually, use Dong `unseen_cell_type` instead.
- **Optional cheap chemical decoder check:** SciPlex3 `unseen_drug`/`unseen_moa` decoder-only with official +1 shift.

---

## 5. D. Concrete execution plan

### 5.1 Preconditions and the non-negotiable setup

1. **Do not modify** `/home/bioarmbox/stuff/cellgemma-reproduction` or `/home/bioarmbox/models/cellgemma`; use `PYTHONDONTWRITEBYTECODE=1` and output dirs in `cellgemma-decoders` or `/tmp/opencode/...` when importing the reproduction package read-only. (Optionally vendor/copy the Apache-2.0 reproduction code into our repo after attribution if convenient.)
2. **Model revision:** use `google/cellgemma-e4b` local snapshot revision `6212145e0131d3744171739ea5232afc6aaa7c76` (weights, tokenizer, decoders, `kg_sentences.json`, `controls_sample.json`). `controls_sample.json` only covers `tahoe`/`k562` smoke; benchmark runs require prepared EvalBundles / raw-data controls.
3. **Stack fix checklist before any scoring run:**
   - Backend/precision recorded: BF16 vLLM patched (`vllm_patch/gemma4.py` / reproduction `patch_vllm_gemma4_knorm`) if available, or Q8_0 llama.cpp with explicit quantization caveat. For BF16 on Orin, vLLM container `ghcr.io/nvidia-ai-iot/vllm:gemma4-jetson-orin` at MAXN (~15.8 tok/s) is ~2× faster than Transformers BF16 and uses exact model dtype; Q8_0 is faster (~18–24 tok/s) but quantized.
   - If using llama.cpp server: explicitly set `--min-p 0` and `--samplers temperature;top_k;top_p` (or `--sampling-seq` equivalent supported by this build), with `T=0.7, top_p=0.95, top_k=64, max_new_tokens=8192`. Do not rely on llama.cpp defaults (`min_p=0.05`; default sampler chain includes extra stages).
   - If using Bifrost: every request includes header `x-bf-passthrough-extra-params: true`; otherwise bypass Bifrost and call llama.cpp `:8090` directly. Verify `top_k` and `min_p` arrive in llama log; test `top_k=1` vs `64` changes output.
   - Prompt wrap: HF/vLLM `<bos><|turn>user\n{prompt}<turn|>\n<|turn>model\n` tokenized with `add_special_tokens=False`; llama.cpp/Bifrost omit `<bos>` because server adds BOS. Assert exact token ids (BOS id 2 occurs once; `<turn|>`/`<|turn>` present).
   - Task slot routing: set `task_slot = PRIOR_SPECS[prior_mode].task_slot` per condition/draw, not constant 7; baseline per draw `max(0, ctrl_draw + prior_delta)`. Never use slot 4/5; don't use slot 6 on datasets without active slot 6.
   - Evaluation bundle: use `prepared/<dataset>/<split>` with M=16 sampled control draws (not `test_h5ad` broadcast controls); use disjoint control half B; save raw generations and pred metadata (model revision, backend, precision, sampler params, seeds, M, prior source, dedup mode).
   - Scorer: run reproduction's `recipes/score_predictions.py` or reimplement exactly; report Pop Δ (primary), Pair Δ, Prior m16, Prior Δ, MS, UB, EOS%, tokens, WS%, duplicate%, plus `dedup`/`official` both.

### 5.2 Stage 0 — asset audit and workspace scaffold (0.5 day)

```bash
cd /home/bioarmbox/stuff/cellgemma-decoders
python3 scripts/audit_protocol_assets.py
# expect AUDIT PASSED; active slots as in §1
```

- Create `data/`, `prepared/`, `outputs/`, `cache/` in our workspace (gitignored).
- Record environment versions (`python`, `torch`, `transformers`, `vllm`/`llama.cpp` revision). `llama.cpp` local binary `/home/bioarmbox/.local/bin/llama` version `1.1.1-dev build 13004` has default `min_p=0.05`.
- Freeze split manifest hash: `sha256sum /home/bioarmbox/stuff/cellgemma-reproduction/splits/cellgemma_splits.json` (record in run metadata).

### 5.3 Stage 1 — Download & prepare Norman (0.5–1 day, mostly CPU)

Use the reproduction package read-only (set `PYTHONPATH` and `PYTHONDONTWRITEBYTECODE=1`), with outputs in our workspace:

```bash
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH=/home/bioarmbox/stuff/cellgemma-reproduction
# optional: create a local venv with deps (anndata, h5py, numpy, pandas, pyarrow, scikit-learn, scipy, safetensors, torch, pytest)
python3 -m cellgemma_benchmark.data.download --datasets norman --out-dir data/raw
# ~1.1 GB; verify files exist; optionally re-run with --verify-only
python3 -m cellgemma_benchmark.data.prepare_all \
  --raw-dir data/raw --prepared-dir prepared --datasets norman \
  --model /home/bioarmbox/models/cellgemma/weights \
  --m-samples 16
# expected 3 bundles under prepared/norman/{both_genes_seen,one_gene_seen,both_genes_unseen}
PYTHONPATH=.:/home/bioarmbox/stuff/cellgemma-reproduction python3 -m splits.verify_inversion \
  --prepared-dir prepared --datasets norman \
  --model /home/bioarmbox/models/cellgemma/weights \
  --out-json outputs/alignment_norman.json
# baseline/prior re-score sanity: expected reproduced numbers in Appendix/recipes/RESULTS.md
```

- Expected prep: matrix 1.1 GB, 18,149 decoder genes, 101 train conditions, 135 eval conditions across 3 splits; builder enforces zero leakage via `verify_no_split_leakage` and prints counts. Record actual wall time/RSS; save `source_info`.
- Optional quick baseline check: run `models.template_model --data-dir prepared --strategy mean_shift` and `cellgemma-score` on Norman; compare its MS/Pop values to `recipes/RESULTS.md` prior columns. This validates prepared bundle/scorer without LLM calls.

### 5.4 Stage 2 — Custom Norman decoder training & decoder-only comparison (1–2 days, CPU/GPU small)

**Code architecture to add in `cellgemma-decoders`** (keep lightweight, typed, tests):

```text
cellgemma-decoders/
  scripts/
    audit_protocol_assets.py           # done (this task)
    export_decoder_data.py             # Stage 2a: raw/prepared -> train/eval feature tables
    train_decoder.py                   # Stage 2b: 13->32->32->32->1 MLP trainer
    eval_decoder.py                    # Stage 2c: decoder-only oracle reconstruction
    cache_stage1.py                    # Stage 3: exact stack generation cache (backend adapter)
    compare_decoders.py                # Stage 3: official vs custom on frozen generation cache
  src/cellgemma_decoders/
    targets.py                         # condition means -> x_base, delta, signed sequence, feature rows
    priors.py                          # train-only Delta_pert/cell/global/additive & mixture per active slot
    io.py                              # EvalBundle/JSONL/parquet contracts, HF-compatible decoder save/load
    backends.py                        # vLLM HF/llama.cpp/Bifrost adapters with sampler/prompt assertions
    metrics.py                         # re-export/implement Pop/Pair/prior/MS/UB/DEG R2/WS/dup/EOS
  configs/norman_custom.yaml
  tests/test_targets.py, test_trainer_shapes.py, test_backend_contract.py
```

**Data export contract (`export_decoder_data.py`):**

- Because builders discard train items, either:
  - (recommended) minimally wrap/copy the builder logic in our adapter using the reproduction `CellGemmaSplitRouter` (read-only import) and raw Norman files to iterate all conditions; for train conditions compute and save **per-condition** and **per-micro-pseudobulk** paired control/treated log1p profiles; for eval conditions save only condition metadata + ground-truth profiles/sequences (no leakage into train).
  - The Norman builder already shows the exact route: `build_norman` loads `GSE133344_filtered_matrix.mtx.gz`, aligns genes to decoder vocabulary, uses `kshared=3, S=12,441`, `pert_labels` controls (unperturbed), maps 4 legacy symbols (`C19ORF26→CBARP`, `C3ORF72→FOXL2NB`, `ELMSAN1→MIDEAS`, `KIAA1804→MAP3K21`), and routes canon combos through `route_genetic("norman", ...)` (read `.../genetic.py` lines 699–1114 for exact details).
  - Save train/eval arrays as compressed `.npz`/parquet under `data/norman_decoder/`; include condition IDs, cell line `K562`, pert text/KG gene symbols, perturbed/control gene vectors, and train-only prior tables.
- **Prior table computation (train only):** use the same definitions as Eq. M.4–M.7: `Δ̄_pert,gene` averaged over train contexts; `Δ̄_cell,K562` average over train conditions; `Δ̄_global` average over all train conditions; `Δ̄_additive = single_gene_delta[p1] + single_gene_delta[p2]` for combos with both singles in train. For Norman active task mixture, match released BN stats approximately: slots 0,1,2,7 ~23–24% each; slot 6 additive ~7% (of gene-level rows; use train combos where available). Do not include eval conditions.
- **Ground-truth sequence construction (`targets.py`):**
  1. For each sample (condition mean and/or PB pair), for each applicable task regime: `x_base = max(0, x_ctrl + Δ̄)`; `δ = y_pert - x_base`.
  2. Select responsive genes for sequence using Table M.4 threshold (Norman Wilcoxon |score| ≥ 4.2; compute Mann–Whitney/tie-corrected z from training/eval population micro-pseudobulks; for decoder-only eval use held-out condition truth; use deterministic fallback if implementation needs; record thresholds). Note report says unfiltered condition-level QC for Norman, but DEG selection threshold 4.2 still applies.
  3. Split `δ>0`/`δ<0`, rank each by `|δ|` desc; interleave +/− alternating with unipolar tail; token strings `+GENE`/`-GENE`; compute `N_up`,`N_down`, rank index 0-based.
  4. Emit gene-level rows only for sequence genes: `features = [is_up, rank, N_up, N_down, task_one_hot8]`, `x_base_g`, target `δ_g`. Also record condition-level ground-truth target vectors for evaluation.
- **Official vs custom comparison metrics (decoder-only, no LLM):**
  - For each Norman eval split (both_genes_seen on slot 6; one/both_unseen on slot 2; also report all active slots 0,1,2,6,7 as diagnostic), evaluate:
    - Official decoder loaded from `/home/bioarmbox/models/cellgemma/weights/decoders/norman` with config/BN/weights; custom decoder trained from scratch.
    - Oracle-sequence reconstruction: condition-mean Pearson r/R² (target official Fig. A.4: r≈0.96, R²≈0.93), per-gene MAE/RMSE, overprediction ratio (`mean(|δ̂|)/mean(|δ|)` / bias), rank correlation, sign accuracy; compare per held-out condition then mean ± SEM/bootstrap CI.
    - Also evaluate both decoders on the *same* frozen generated token sequences once available from Stage 3 (no extra generation): decode both with identical features/baseline/slot; compute condition-level Pop/Pair Δ, DEG R²@20/100, wrong-sign rate, duplicate fraction. This is the full-pipeline decoder comparison.
    - Paired comparison: official − custom per condition; report mean difference with 95% bootstrap CI / paired Wilcoxon; pre-register primary metric (e.g., held-out condition-mean Pearson r / R² or Pop Δ).
  - Custom training hyperparameters to implement: 13→32→32→32→1 with BN1d, ReLU, bounded exp, asymmetric MSE α=50, Adam lr=1e-3, 1 epoch, batch size 4096 gene-level instances, fixed seeds (e.g., 3 seeds for robustness), train only on train conditions; save `config.json`, `model.safetensors`, `mean_delta_global.json` (train-only) in HF-compatible format. Baseline ablations: α=1 vs 50; slots subset; condition-mean vs per-PB training; ground-truth vs generated-sequence training (diagnostic only).
  - Gate: custom decoder should approach official within e.g. a few points of r/R² on held-out ground-truth sequences; if not, investigate target sequence/threshold/slot/baseline discrepancies before LLM stack runs.

### 5.5 Stage 3 — Inference-stack validation on `norman/both_genes_unseen` (1–3 days)

**Recommended pre-registered protocol:**

1. **Tiny backend smoke (few minutes–1 h):** run 1–2 conditions, `M=1`, `max_new_tokens=256` first to verify prompt token IDs, EOS stop, slot routing, sampler params (with fixed seed) and decode output shape; then `max_new_tokens=8192` on 1–2 conditions. Compare Q8 llama.cpp (fixed min_p/sampler) vs BF16 vLLM/Transformers on the same prompt/seed to quantify precision gap; save raw text/token counts.
2. **Full M=16 evaluation on `norman/both_genes_unseen` (N=10):**
   - Use `prepared/norman/both_genes_unseen` (10 conditions, slot 2 `cell` prior, 16 sampled control draws per condition from disjoint half B), model `google/cellgemma-e4b` local snapshot.
   - Preferred precision: BF16 vLLM patched container at MAXN if available (~23 h single-stream); acceptable fast path: llama.cpp Q8_0 with explicit fixed sampler (`--min-p 0 --samplers temperature;top_k;top_p`), ~15–24 h; record backend/precision in every prediction metadata. If budget tight, run M=4 (~4–6 h) and label as partial/non-published; do not call it published reproduction.
   - Sampling: `T=0.7`, `top_k=64`, `top_p=0.95`, `max_new_tokens=8192`, stop `<eos>`/`<turn|>`, per-draw deterministic seeds (`base_seed + i*max(100, M) + m`; for `base_seed=1000` and `M=16`, `1000 + 100*i + m`), `M=16`.
   - Decode each cached generation with:
     (a) official HF `norman` decoder, `official` mode (raw token order as release) and `dedup` mode;
     (b) custom Norman decoder, same token parse/slot/baseline; report both modes.
   - Also score baselines directly on the bundle: Prior m16 (`Prior Pop` and `Prior Pair`), Prior Δ/MS (including the caveat that `both_genes_seen` prompt prior is additive Δ_A+Δ_B, not paper cell-line MS; for `both_genes_unseen` it is cell prior), mean shift, UB_sh, UB_hvf. For `both_genes_unseen` paper MS=0.492, UB=0.937, CG=0.550; independent reproduction Pop=0.435, Pair=0.565, Prior Pop=0.336, Prior Pair=0.639, EOS=86.9%, WS=41.8%.
   - Report: Pop Δ, Pair Δ, Prior Pop/Pair, MS, UB, M-curve (1,2,4,8,16), EOS%, mean tokens, duplicate%, WS%, `dedup` Pop/Pair, paired custom-vs-official deltas with bootstrap CI. Validate against independent reproduction on same bundle (expect approximate agreement within stochastic/quantization/backend variance; quantify difference) and against paper Table A.9 with split-tier caveat.
3. **Optional full Norman settings (`both_genes_seen` N=36, `one_gene_seen` N=89):** decoder-only oracle comparison full; generated-sequence comparison reuse only if we run generation; full M=16 is days single-stream, so restrict to decoder-only or M=1 subset unless cluster GPUs available.
4. **Optional exact-split VCC follow-up (only after Stage 3):**
   - Accept Arc VCC 2025 terms; place `adata_Training.h5ad`, `adata_Validation.h5ad`, `adata_Test.h5ad`, `gene_names.csv`, `pert_*_*.csv` into `data/raw/vcc_2025/` (see `DATASETS.md` §3).
   - Prepare eval bundle `vcc/unseen_gene` with `prepare_all --datasets vcc --prepared-dir prepared --model ...` (~33 GB; verify gene counts 150/50/100 and `cell` prior alignment).
   - Export VCC train items (150 train genes) to build custom `vcc` decoder; custom vs official decoder-only on held-out 100 test genes (target Fig. A.4 R²=.97/r=.99).
   - Stack generation: pre-register a small subset (e.g., 5 test genes) or all 100 at M=1 (~10 h Q8; ~8–14 h vLLM BF16? actually 100×8.6min≈14h) and optionally M=4; compare to official/repro with partial-label caveat. Full 100×M=16 ~6–10 days; only if multi-GPU/cluster available.

### 5.6 Milestones, costs, and hardware

| Milestone | Deliverable | Estimated wall time | Compute / disk |
|---|---|---:|---|
| M0 | Asset audit, git repo scaffold, frozen manifest hash, stack config patch/check | 0.5 day | CPU; negligible |
| M1 | Norman raw + prepared bundles; split/prior alignment; baseline scoring | 0.5–1 day | CPU; ~2 GB disk |
| M2 | Norman train feature export; custom decoder trained (multi-seed); decoder-only comparison vs official on all 3 splits + Fig. A.4 targets | 1–2 days | CPU/GPU tiny; ~few GB |
| M3 | `norman/both_genes_unseen` full M=16 generation (BF16 vLLM or Q8 llama.cpp), official vs custom decode, baselines/scorer, report | 1–1.5 days (Q8 ~15–24 h; BF16 vLLM MAXN ~23 h + analysis) | Orin GPU; disk ~few GB raw+outputs |
| M4 (optional) | VCC exact split: raw download/prep, custom decoder, decoder-only comparison, M=1 subset stack check | 2–4 days | ~40–80 GB disk; Orin |
| M5 (optional) | Dong backup / SciPlex chemical decoder-only | 1–3 days | ~3–15 GB disk |

### 5.7 Risks and blockers

| Risk/blocker | Impact | Mitigation |
|---|---|---|
| Official split/eval code not released; reproduction splits reconstructed | Can't guarantee exact matching to paper Table A.9; `exact`=7 settings only, `eqm6_locked`=9; proxy/partial unsuitable for fair official-vs-custom claims | Gate claims by tier; primary Norman framed as independent-reproduction/methodology validation; exact VCC/Dong follow-up; report Pop and Pair and all baselines |
| `M=16` not explicitly stated in report text for 32-setting benchmark | Direct comparison to reproduction requires M=16; paper may have used another number | Report M-curve; use M=16 to match reproduction; document assumption; don't claim M is paper-explicit |
| Target sequence construction details under-specified (threshold implementation, truncation, per-PB vs condition mean, task mixture) | Custom decoder may not match official exactly; decoder-only r/R² lower | Implement Table M.4 thresholds and Eq. M.8; validate on ground-truth sequences vs Fig. A.4; ablations; use BN stats to match active slot mixture |
| Official decoder wrong-sign/duplicate behavior and task-slot quirks | Official decodes may underperform or appear erratic; `dedup` changes scores; dead slots explode | Always report `official` and `dedup`; verify slots via BN audit; never use slots 4/5; SciPlex shift; explain WS%/duplicates |
| Inference backend confounds: Q8 vs BF16, `min_p=0.05`, sampler order, Bifrost stripping top_k, BOS wrap | Invalid stack comparison if unfixed | Mandatory fixes in §3.3; run BF16 parity subset; log exact commands/versions; bypass Bifrost or use passthrough header; unit-test prompt tokens |
| Local API/runner limitations (`controls_sample.json` only tahoe/k562, `run_inference.py` global slot hardcode) | Can't use `/predict` or standalone runner for benchmark | Use prepared EvalBundles + custom runner; patch/replace local runner for prior slots; keep `/predict` for smoke only |
| Manual/gated data access: Dryad Dong 401, VCC license; NB: Norman/Parse/SciPlex/Nadig auto | Blocks Dong/VCC start | Primary Norman is auto; start VCC only after license; avoid relying on Dong |
| Large generation compute on Orin; full 32-settings infeasible | Cannot run all published settings locally | Restrict stack validation to Norman both_genes_unseen; decoder-only runs cheap; use multi-GPU sharding (`recipes.merge_shards`) only if available |
| Public dataset snapshots differ from Google internal (EmeraldBay subset; Tahoe/LINCS/TISCH) | Published gaps uninterpretable | Avoid those for first validation; document alignment residuals from `splits/SPLITS.md` |
| Leakage via HF global prior or using generated outputs for decoder training | Inflates custom/ official scores; invalid claims | Use train-only bundle priors for fair eval; use ground-truth decoder training; freeze same generation cache for both decoders; audit train/eval entity disjointness |
| Custom decoder underfits with only 101 Norman train conditions | Might trail official for data-size reasons | Compare against within-custom ablations; add Nadig/Replogle (19 GB) or VCC 150 train genes if more conditions; per-PB training increases instances; report data volumes |
| Stochastic variance / EOS truncation / small N (10 conditions) | Wide CIs; published ±SEM comparison noisy | Full M=16 and M-curve; paired bootstrap/Wilcoxon over conditions; report SEM; avoid overclaiming single-seed differences |

---

## Appendix A. Reproduction commands reference

All reproduction commands are from `cellgemma_benchmark/data/DATASETS.md` and `README.md`; run with `PYTHONDONTWRITEBYTECODE=1` and `PYTHONPATH=/home/bioarmbox/stuff/cellgemma-reproduction` (or a copied/vendored package in our repo) so the read-only clone stays untouched.

```bash
# List datasets/sizes/modes
python -m cellgemma_benchmark.data.download --list

# Norman auto download + prepare (first target)
python -m cellgemma_benchmark.data.download --datasets norman --out-dir data/raw
python -m cellgemma_benchmark.data.prepare_all \
  --raw-dir data/raw --prepared-dir prepared --datasets norman \
  --model /home/bioarmbox/models/cellgemma/weights --m-samples 16

# SciPlex3 optional cheap chemical decoder check
python -m cellgemma_benchmark.data.download --datasets sciplex3 --out-dir data/raw
python -m cellgemma_benchmark.data.prepare_all \
  --raw-dir data/raw --prepared-dir prepared --datasets sciplex3 \
  --model /home/bioarmbox/models/cellgemma/weights --m-samples 16

# Reference baselines/scorer (no LLM)
python -m models.template_model --data-dir prepared --output-dir outputs/mean_shift --strategy mean_shift
python -m recipes.score_predictions --data-dir prepared --pred-dir outputs/mean_shift \
  --model-name MeanShift --out-json outputs/mean_shift/leaderboard.json --out-md outputs/mean_shift/leaderboard.md

# Official reproduction runner (after stack fixes; subsetting supported)
python -m recipes.reproduce_cellgemma \
  --data-dir prepared --output-dir outputs/norman_both_unseen \
  --model /home/bioarmbox/models/cellgemma/weights \
  --settings norman/both_genes_unseen --m-samples 16 --max-tokens 8192 \
  --temperature 0.7 --top-k 64 --top-p 0.95 --base-seed 1000 --primary-mode official
```

Manual/gated download details (VCC, Dong, etc.) are in `cellgemma_benchmark/data/DATASETS.md` and `download.py` instructions; do not attempt until milestone M4.

## Appendix B. Exact paper/report references used

- `cellgemma-report.txt`: §M.1.1 prompt/priors/sequences lines 1607–1815; Table M.1–M.3 lines 1955–2100; §M.1.2 architecture/training/T=0.7 lines 1818–2065; §M.1.3 ExpressionDecoder lines 2107–2185; §M.2.2 preprocessing/OT/DE lines 2298–2381; §M.2.3 splits/harmonization lines 2381–2456; §M.3 evaluation/baselines/models/metrics lines 2460–2745; Table M.4 lines 2306–2320; §A.3.2 decoder ablations lines 4077–4122; Figure A.1/A.2 lines 3392–3530; Figure A.3 lines 3546–3592; Figure A.4 lines 3739–3753; Table A.9 lines 5056+.
- Model card: `/home/bioarmbox/models/cellgemma/weights/README.md` (Best Practices, Getting Started code, data/preprocessing).
- Reproduction: `splits/SPLITS.md`, `splits/cellgemma_splits.json`, `cellgemma_benchmark/specs.py`, `prompts.py`, `decoder.py`, `metrics.py`, `preprocessing.py`, `vllm_runner.py`, `data/DATASETS.md`, `recipes/RESULTS.md`, `recipes/run_cellgemma.py`, `recipes/score_predictions.py`.
- Local configs/evidence: `/home/bioarmbox/models/cellgemma/run_inference.py` (global slot 7), `api_server.py` (only `controls_sample` datasets/controls, no passthrough header), `gguf/`, `outputs/`, `~/.config/cellgemma.env`, `/home/bioarmbox/models/serve-model.sh` (no min-p/samplers flags), `/home/bioarmbox/bioarmbox/docs/bifrost.md` (BOS note), `cellgemma-openproblems/reports/bridge_constrained.md` (Bifrost passthrough header), `cellgemma-benchmarks/docs/benchmark-survey.md` (external benchmark/leakage context).
