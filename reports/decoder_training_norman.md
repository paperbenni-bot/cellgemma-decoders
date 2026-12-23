# Custom CellGemma `ExpressionDecoder` training and decoder-only oracle comparison on Norman 2019

**Date:** 2026-12-23  
**Repo:** `cellgemma-decoders` (`paperbenni-bot/cellgemma-decoders`)  
**Workstream:** custom `ExpressionDecoder` training + decoder-only oracle validation on Norman 2019 (GEO `GSE133344`), using the independently reconstructed CellGemma split manifest (`cellgemma-reproduction`, commit `78083b1141a4c755b004719743bd5495bda8b6f6`).  
**Machine-readable results:** [`reports/results/`](results/) · **Figures:** [`reports/figures/`](figures/)

---

## 0. Bottom line

1. **Prepared Norman data + split/prior alignment verified.** Downloaded the four GEO `GSE133344` files (1.13 GB matrix, sha256 `7af10888…`), built the three official EvalBundles (`both_genes_seen` N=36, `one_gene_seen` N=89, `both_genes_unseen` N=10; 18,149 decoder genes, M=16 sampled control pseudobulks) in 145 s, and wrote `/home/bioarmbox/stuff/cellgemma-decoders-work/prepared/norman/READY`. `splits.verify_inversion` reproduces the published reproduction alignment exactly (cell prior vs HF global `r=0.9653`, `rel_L2=0.2623`; additive prior vs HF global `r=0.9255`, `rel_L2=0.8462`). Mean-shift bundle/scorer parity with `recipes/RESULTS.md` holds at 3-decimal precision: `mean_shift_leaderboard.json` gives MeanShift Pop Δ (`ms_raw`) **0.8383 ± 0.0099 / 0.5421 ± 0.0241 / 0.6387 ± 0.0227** (both seen / one seen / both unseen); deterministic Prior Δ (`prior_pop`/`cg_pop`) is 0.8383 / 0.5421 / 0.6387, while Prior m16 Pop/Pair are distinct (0.6931/0.8415, 0.2694/0.5420, 0.3355/0.6394).
2. **Exact leakage-free ground-truth extraction implemented.** Reproduced `build_norman` preprocessing bit-exactly through read-only imports: 101 train conditions (71 singles + 30 combos; 51,330 cells; 17,078 micro-pseudobulks), 135 eval conditions (48,260 cells; 16,044 PBs), 3,951 control PBs split into disjoint train/prior half A (1,975) and eval half B (1,976). Export verification against the prepared bundles: **0.0** max abs difference for treated/control means, ≤7.5e-8 for train-only priors. Train/eval condition, gene, pseudobulk and control pools are disjoint; `leakage_audit.json` passes all checks. **Protocol caveats:** extraction inherits the reproduction builder's deterministic random-permutation micro-pseudobulking (paper §M.2.2 describes PCA-balanced k-means grouping), DE uses all 1,975/1,976 control-half PBs uncapped at `|z|≥4.2`, and the `eqm6_locked` split is reconstructed rather than Google's private partition.
3. **Official protocol and decoder audited.** Released `norman` decoder: config `input_dim=12, hidden_dims=[32,32,32]`, but 13 BatchNorm/Linear inputs (`[12 features, x_base]`); state-dict contains duplicate shared-BN aliases `bn0.*` and `mlp.0.*` (2,619 unique trainable parameters; 2,699 state-dict elements); active task slots from BN variance are **0, 1, 2, 6, 7** (`running_mean` = 23.61%, 23.25%, 23.00%, 6.81%, 23.33%; slots 3/4/5 dead at ~5.6e-45 variance); `bn0.num_batches_tracked=9459` ⇒ ≈38.74M gene-level rows at batch 4,096 (with row-weighted mean sequence length `mean(N_up)+mean(N_down)=882.8`), and the slot fractions imply balanced per-(condition, slot) sampling rather than natural PB-count weighting; these BN running means are EMA estimates (`momentum=0.1`), not exact population statistics.
4. **Official-decoder oracle sanity gate passed.** On all 135 held-out ground-truth condition-level sequences with split-appropriate priors, the released decoder gives full-vocabulary `r=0.9956`, `R²=0.9910`, sequence-only `r=0.9888`, `R²=0.9754`, and top-100-|Δ| gene `r=0.9642`, `R²=0.9149` — the last definition matches report Fig. A.4's Norman target (`r=0.96`, `R²=0.93`) most closely; full-vocab and sequence-only exceed it. Here `R²` is coefficient of determination (COD, `1−SSE/SST`), not squared Pearson; top-100-|Δ| is a post-hoc diagnostic subset choice and Fig. A.4's exact scatter subset/definition is unpublished. Its oracle wrong-sign fraction is 47.7% (sign accuracy 52.3%), reproducing the documented release rank>50% sign-inversion quirk (41.8–45.1% on generated sequences in the independent reproduction); the `halfrank` diagnostic raises sign accuracy to 80.7%. Feature/rank/task conventions match the release; no mismatch blocks training.
5. **Custom decoders trained to the official recipe (5 seeds).** Primary per-micro-pseudobulk OT-paired dataset: **40,236,900 gene-level rows**, 65,100 sequences, 9,824 batches, 2,619 trainable parameters, Adam lr=1e-3, 1 epoch, batch 4,096, asymmetric MSE α=50 (Eq. M.10), bounded exponential output (Eq. M.9). Training ran on the Orin GPU in 129–141 s per seed (final weighted loss 0.02244 ± 0.00028 across 5 seeds). Task-slot row mixture **23.26% each for 0/1/2/7 and 6.96% slot 6**, matching the released BN stats (~23–24% each, ~6.8% slot 6); total row budget 40.24M is within 4% of the released `9459×4096≈38.74M` rows. All five seeds and ablations are saved as HF-compatible `config.json` + `model.safetensors` + train-only `mean_delta_global.json`. **Caveat:** the custom slab feature distribution is not identical to the released BN stats (`N_down` 479.7 vs 428.7, `x_base` 1.016 vs 0.894, `is_up` 0.485 vs 0.538; several variances differ by 10–20%), and those BN means are EMA running statistics, not exact population statistics; the row-budget match is a heuristic reconstruction.
6. **Decoder-only oracle comparison (official vs primary custom, 5 seeds, with `x_base` baseline; reconstructed `eqm6_locked` split).** Custom primary (α=50 per-PB) **strongly outperforms the official decoder on residual-sequence fidelity** on every split: residual Pearson `r_res` 0.935/0.898/0.935 vs official 0.666/0.714/0.766 (mean difference official−custom −0.27/−0.18/−0.17, 95% bootstrap CIs exclude 0), sign accuracy 94.0–95.1% vs 51.3–52.8% (official−custom ≈ −0.42 to −0.43), residual rank correlation 0.991–0.998 vs 0.555–0.662. On **continuous expression reconstruction (expression values, Fig. A.4 convention)** the two decoders are very close relative to each other: full-vocabulary `r` 0.993–0.996, `R²` 0.986–0.991; sequence-gene `R²` 0.959/0.968/0.980 (custom) vs 0.975/0.975/0.980 (official). **The no-op `x_base` baseline alone beats both decoders on `both_genes_seen`** (`R²_seq` 0.9910 vs official 0.9747/custom 0.9586; `RMSE_seq` 0.0930 vs 0.1640/0.2012; `R²_full` 0.9936 vs 0.9897/0.9855) and slightly beats the primary custom on `one_gene_seen` `R²_seq` (0.9686 vs 0.9675; official 0.9752), while on `both_genes_unseen` both decoders exceed baseline (`R²_seq` 0.9799/0.9802 vs 0.9703). Relative to each other, official is slightly but significantly better than custom on `both_genes_seen` (ΔR²_seq +0.016 [0.011, 0.021]) and `one_gene_seen` (+0.008 [0.0003, 0.017]); `both_genes_unseen` (N=10) is a statistical tie (−0.0003 [−0.005, 0.003]). The small custom expression deficit relative to official is a **magnitude-calibration/overprediction effect** of per-PB training targets (`overpred_ratio` 3.80/2.01/1.58 vs official 2.28/1.11/0.94), not a sign/ranking failure; a single-seed 150-epoch condition-mean diagnostic is reported below on the reconstructed `eqm6_locked` split, but that is not a like-for-like 1-epoch comparison and does not prove the gap is eliminated.
7. **Ablations confirm the pipeline.**
   - **Symmetric α=1 vs asymmetric α=50 (5 seeds each):** α=50 improves sequence-gene expression `R²` by +0.0315/+0.0440/+0.0291 (all three splits, CIs exclude 0), lowers sequence RMSE by 0.071–0.087, and lowers overprediction ratio by 0.64–1.05; α=1 has slightly higher residual Pearson/sign accuracy (~0.01–0.02), and α=50 final losses are ~2.6× lower weighted objective. Direction matches report Fig. A.10 (asymmetric loss improves reconstruction).
   - **Condition-mean vs per-PB (1 epoch, 5 seeds):** condition-mean sequences yield only 205,854 rows (51 batches) and slot 1 collapses to an identically zero residual (single context K562; Eq. M.4); 1-epoch training is badly underfit (loss 0.026–0.129 across seeds, wild seed variance). A **single-seed** 150-epoch condition-mean-target diagnostic (same condition-mean data for 150 epochs = 7,650 steps, 1 seed; compared against the official decoder's 1-epoch recipe) numerically reports `R²_seq` 0.996/0.986/0.986, `r_res` 0.928/0.879/0.941, `r_delta_full` 0.857/0.693/0.767, sign accuracy 95.1/88.6/90.6%, overprediction ratio 0.69/0.51/0.37, RMSE_seq 0.057/0.103/0.117 (vs official 0.164/0.150/0.145); these exceed official on the reported metrics on all three splits. However, this is a **150-epoch-vs-official-1-epoch single-seed diagnostic**, not a like-for-like protocol comparison or proof that the primary gap is "eliminated": its overprediction ratio is <1 on all three splits (0.69/0.51/0.37; 0.51/0.37 on `one_gene_seen`/`both_genes_unseen`), reflecting shrinkage/underprediction, while official's ratios (1.11/0.94) are closer to 1.0 on those two splits. It supports target-granularity/training-budget sensitivity only (all comparisons on the reconstructed `eqm6_locked` split).
   - **Zero-residual policy (literal drop vs zero→up; 3 seeds drop):** expression and residual metrics are nearly unchanged (a50−drop `R²_seq` +0.001 to +0.005); drop yields even higher sign accuracy (~99% vs 94–95%) but shifts the slot-0 row share to 20.8% (vs BN 23.6%). Primary zero→up was retained because it matches the released BN task mixture and row budget; the literal Eq. M.8 drop variant is reported as a sensitivity check.
8. **All artifacts are reproducible and committed as lightweight reports/results; large data, model weights, and work dirs stay outside git** under `/home/bioarmbox/stuff/cellgemma-decoders-work/{raw,prepared,decoder,decoder_outputs}`.

---

## 1. Environment, provenance, and commands

### 1.1 Versions and hardware

- Repo code at commit recorded in `reports/results/environment_versions.json` (plus this report commit); `uv 0.14.0`, Python 3.12.3, aarch64 Linux (Jetson Orin, 12 cores, 61 GB RAM, Orin CUDA GPU with 65.8 GB unified memory reported by torch).
- Packages (`uv sync --extra dev`, `.venv`): `torch 2.16.0+cu132`, `numpy 2.5.5`, `scipy 1.18.1`, `pandas 3.1.2`, `pyarrow 27.0.0`, `scikit-learn 1.10.0`, `anndata 0.13.5`, `h5py 3.16.0`, `safetensors 0.8.0`, `pytest 9.2.0`, `ruff 0.17.8`, `matplotlib 3.11.2`.
- Read-only inputs (never modified; `PYTHONDONTWRITEBYTECODE=1` used):
  - `/home/bioarmbox/stuff/cellgemma-reproduction` at commit `78083b1141a4c755b004719743bd5495bda8b6f6`, split manifest `splits/cellgemma_splits.json` sha256 `e6a45297e6322fc3649ea655ded5b42349213e2f43cc7da3d1257ac87a5b0244`.
  - `/home/bioarmbox/models/cellgemma/weights` (local `google/cellgemma-e4b` snapshot; protocol doc records revision `6212145e0131d3744171739ea5232afc6aaa7c76`), official Norman decoder `decoders/norman/{config.json,model.safetensors,mean_delta_global.json}`.
- No pip/conda; no LLM generation performed; no files written to the reproduction repo or model snapshot.

### 1.2 Raw data provenance

Downloaded with `cellgemma_benchmark.data.download --datasets norman` into `../cellgemma-decoders-work/raw/norman_2019/` (272.7 s):

| File | Bytes | SHA-256 |
|---|---:|---|
| `GSE133344_filtered_matrix.mtx.gz` | 1,130,430,845 | `7af10888c29be7e5be0466af100dfd6c5f1bc87f6d7cbfcb48270248d3639120` |
| `GSE133344_filtered_barcodes.tsv.gz` | 429,928 | `49529cff274aada5757e0b5ce320133437282398a22af14afc314e16eecade66` |
| `GSE133344_filtered_genes.tsv.gz` | 264,791 | `0dcba3cf4f3095b3fc1fa31b402c562bca7eea8d7d9ffd753e7b446dc37b9e3d` |
| `GSE133344_filtered_cell_identities.csv.gz` | 1,956,905 | `daf30337e7f6f07096d57e0d81db784bef00c87bd1fc927f018792c2f7af81e4` |

Raw matrix has 33,694 genes; alignment to the 18,149-gene official `norman` decoder vocabulary (after the four legacy HGNC aliases `C19ORF26→CBARP`, `C3ORF72→FOXL2NB`, `ELMSAN1→MIDEAS`, `KIAA1804→MAP3K21`) maps 17,170 genes (979 decoder genes are unmeasured/zero, as in the prepared bundles). 111,668 barcodes, 111,445 cells with labels (237 unique labels: 101 train conditions, 135 eval conditions, 1 unperturbed control label; 11,855 control cells). Per-condition/per-PB counts exactly match the reproduction builder: train 101 conditions / 51,330 cells / 17,078 PBs; eval 48,260 cells / 16,044 PBs (4,414 + 10,961 + 669); control pool 3,951 PBs split 1,975 (half A, train) / 1,976 (half B, eval).

### 1.3 Commands (reproducible; full list in README)

```bash
cd /home/bioarmbox/stuff/cellgemma-decoders
uv sync --extra dev
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m pytest tests -q     # 12 passed
uvx ruff check src tests scripts                                  # clean

export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=/home/bioarmbox/stuff/cellgemma-reproduction
WORK=/home/bioarmbox/stuff/cellgemma-decoders-work

# Stage 1 — data prep / alignment / baseline parity (exact commands in README)
.venv/bin/python -m cellgemma_benchmark.data.download --datasets norman --out-dir $WORK/raw
.venv/bin/python -m cellgemma_benchmark.data.prepare_all --raw-dir $WORK/raw \
  --prepared-dir $WORK/prepared --datasets norman \
  --model /home/bioarmbox/models/cellgemma/weights --m-samples 16
.venv/bin/python -m splits.verify_inversion --prepared-dir $WORK/prepared --datasets norman \
  --model /home/bioarmbox/models/cellgemma/weights --out-json $WORK/decoder_outputs/alignment_norman.json
.venv/bin/python -m models.template_model --data-dir $WORK/prepared \
  --output-dir $WORK/decoder_outputs/mean_shift --strategy mean_shift
.venv/bin/python -m recipes.score_predictions --data-dir $WORK/prepared \
  --pred-dir $WORK/decoder_outputs/mean_shift --model-name MeanShift \
  --out-json $WORK/decoder_outputs/mean_shift/leaderboard.json \
  --out-md $WORK/decoder_outputs/mean_shift/leaderboard.md

# Stage 2 — exact ground-truth export + tie-corrected Wilcoxon DE
.venv/bin/python -m cellgemma_decoders.extract_norman --raw-dir $WORK/raw \
  --out-dir $WORK/prepared/norman_decoder --prepared-dir $WORK/prepared \
  --model /home/bioarmbox/models/cellgemma/weights
.venv/bin/python -m cellgemma_decoders.de --work-dir $WORK/prepared/norman_decoder --workers 8

# Stage 3 — sanity gate + audits
.venv/bin/python scripts/sanity_gate_official_decoder.py --prepared-dir $WORK/prepared \
  --work-dir $WORK/prepared/norman_decoder --out-json $WORK/decoder_outputs/sanity_gate_norman.json
.venv/bin/python scripts/build_audit_artifacts.py --repo . --work-dir $WORK \
  --out-dir $WORK/decoder_outputs/audit

# Stage 4 — training slabs (primary / ablation) + multi-seed training
.venv/bin/python -m cellgemma_decoders.training_data --work-dir $WORK/prepared/norman_decoder \
  --out-dir $WORK/decoder/norman_train_data/per_pb_cap150_ot_zeroup \
  --mode per_pb --sample-cap 150 --pairing-method ot --zero-policy up
.venv/bin/python -m cellgemma_decoders.training_data --work-dir $WORK/prepared/norman_decoder \
  --out-dir $WORK/decoder/norman_train_data/per_pb_cap150_ot_zerodrop \
  --mode per_pb --sample-cap 150 --pairing-method ot --zero-policy drop
.venv/bin/python -m cellgemma_decoders.training_data --work-dir $WORK/prepared/norman_decoder \
  --out-dir $WORK/decoder/norman_train_data/condition_mean \
  --mode condition_mean --zero-policy drop
# (variants × seeds; see §5 and reports/results/training_runs.csv)

# Stage 5 — consolidated oracle evaluation + aggregation
.venv/bin/python scripts/run_final_evaluation.py --prepared-dir $WORK/prepared \
  --work-dir $WORK/prepared/norman_decoder --decoder-root $WORK/decoder/norman_custom \
  --out-dir $WORK/decoder_outputs/final_eval --device cuda
.venv/bin/python scripts/aggregate_final_results.py \
  --eval-dir $WORK/decoder_outputs/final_eval --decoder-root $WORK/decoder/norman_custom \
  --work-dir $WORK --out-dir $WORK/decoder_outputs/final_eval
.venv/bin/python scripts/collect_report_artifacts.py --repo . --work-dir $WORK
```

A subtle fraction of the exact artifacts are stored by hash in `reports/results/environment_versions.json` and `decoder_artifacts_manifest.json`; the extraction `metadata.json` records all exported file hashes.

---

## 2. Prepared bundles, split/prior alignment, and baseline parity

`prepare_all --datasets norman --m-samples 16` took **145.2 s** (builder reported 138.7 s), producing the three EvalBundles under `prepared/norman/{both_genes_seen,one_gene_seen,both_genes_unseen}/` (metadata, genes, conditions, arrays) and the `prepared/norman/READY` marker (timestamp + split/count/prior-slot summary + manifest sha) for the stack workstream.

| Split | N conditions | cells/condition (pert) | PBs/condition (pert) | prior mode / task slot | prior vs HF global `r` | Cosine | Rel. L2 |
|---|---:|---:|---:|---|---:|---:|---:|
| `both_genes_seen` | 36 | 89–1,219 (sum 13,281) | 29–406 (sum 4,414) | `additive`, slot **6** | 0.9255 | 0.9258 | 0.8462 |
| `one_gene_seen` | 89 | 59–1,201 (sum 32,961) | 19–400 (sum 10,961) | `cell`, slot **2** | 0.9653 | 0.9654 | 0.2623 |
| `both_genes_unseen` | 10 | 59–335 (sum 2,018) | 19–111 (sum 669) | `cell`, slot **2** | 0.9653 | 0.9654 | 0.2623 |

- Control half B: 1,976 control PBs = 5,928 cells; M=16 sampled control draws per condition.
- `verify_inversion` values reproduce `splits/SPLITS.md` for `norman` exactly.
- **MeanShift baseline/scorer parity** (`recipes/RESULTS.md` reproduction columns for Norman; exact values in `mean_shift_leaderboard.json`): MeanShift Pop Δ (`ms_raw`) = **0.8383 ± 0.0099 / 0.5421 ± 0.0241 / 0.6387 ± 0.0227** (both seen / one seen / both unseen), matching the deterministic Prior Δ (`prior_pop`/`cg_pop`) 0.8383 / 0.5421 / 0.6387 at 3-decimal reproduction precision; Prior m16 Pop/Pair are distinct: **0.6931/0.8415, 0.2694/0.5420, 0.3355/0.6394**. UB_sh = 0.794 / 0.692 / 0.696; UB_hvf = 0.947 / 0.916 / 0.919; direct CoD@20 = 0.948 / 0.752 / 0.872. This confirms bundle/scorer parity with `recipes/RESULTS.md` without any LLM calls.

---

## 3. Ground-truth extraction, priors, and leakage controls

### 3.1 Exact builder reproduction

`cellgemma_decoders.extract_norman` imports the reproduction builder read-only (`_load_norman_matrix`, `_micro_pseudobulks_compact`, `_scatter_to_vocab`, `stable_seed`, `disjoint_control_split`, `CellGemmaSplitRouter`) and applies the exact `build_norman` path:

- `k=3`, target sum `S=12,441`, log1p, deterministic per-condition **random-permutation micro-pseudobulking** seeds `stable_seed("norman", split_name, canon, base=20261201)` (`split_name="train"` for train; `"norman/<split>"` for eval). This inherits the reproduction builder (`_micro_pseudobulks_compact` uses `rng.permutation`) and matches it bit-exactly, but differs from paper §M.2.2's PCA-balanced k-means variance-preserving grouping; internal comparisons are fair, while absolute comparison to Google preprocessing/Fig. A.4 may differ.
- Control pool seed `stable_seed("norman","pb_ctrl",base=20261201)`; disjoint split seed `stable_seed("norman","dj_ctrl",base=20261201)` into half A (train priors/baseline, 1,975 PBs) and half B (eval baseline/controls, 1,976 PBs).
- Train-only priors per Eq. M.4–M.7, computed relative to train control half A:
  - `Δ̄_pert,p` for each of the 101 train conditions = condition mean minus train control mean A.
  - `Δ̄_cell` (Eq. M.5) = average over all 101 train conditions. Since Norman is a single cell-line context (K562), `Δ̄_global` (Eq. M.6) is **numerically identical** to `Δ̄_cell`.
  - `Δ̄_additive` (Eq. M.7) for each of the 30 train combos = sum of the two constituent train-single deltas (all 30 combos have both constituents among the 71 train singles); additive priors for the 36 `both_genes_seen` eval combos use train singles only.
- Verification against prepared EvalBundles: max abs diff **0.0** for treated/control means in all 3 splits, **≤7.5e-8** for priors; recomputation from exported train PB arrays gives ≤7.8e-6 (cell) / ≤1.8e-5 (additive) float32-accumulation differences. All raw/prepared/export hashes are recorded in `metadata.json` and `environment_versions.json`.

Written artifacts under `prepared/norman_decoder/` (2.6 GB): `train_pbs.f32` (17,078×18,149), `eval_pbs.f32` (16,044×18,149), `control_pbs_all.f32` (3,951×18,149), `train_conditions.parquet`, `eval_conditions.parquet`, `control_split.npz`, `priors.npz` (`delta_cell`, `delta_global`, 71 single `delta_pert_singles`, 101 `delta_pert_train_all`, 30 `delta_additive_train`), `prior_names.json`, `genes.json`, `metadata.json`. Eval profiles are kept strictly separate and read only by evaluation code.

### 3.2 Differential-expression selection (Table M.4)

Reproduction builders do not export sequence targets or an explicit DEG implementation. We implemented the Table M.4 Norman threshold with the same reproduction tie-corrected Mann–Whitney U statistic used in its bundle builder (`_fast_wilcoxon_abs_z`, verified vectorized): for each condition, two-sided Wilcoxon rank-sum `|z| ≥ 4.2` across all 18,149 genes comparing that condition's treated micro-pseudobulks against the **entire control-half pool** (train conditions vs all 1,975 half-A PBs; eval conditions vs all 1,976 half-B PBs), uncapped. The reproduction's own top-20 stack statistic caps controls at 500 and the paper does not specify the exact DE control pool/pairing, so this is an explicit protocol choice. Chosen genes per condition: train mean 617.7 / median 508 / range 26–2,191; eval mean 665.4 / median 609 / range 3–2,099. All eval condition-level DE-mask residuals are non-zero; sequences have 666 genes on average (594.7–760.8 by split) with unique genes (`duplicate_frac=0`).

### 3.3 Leakage audit (machine-readable `leakage_audit.json`)

- `train_conditions ∩ eval_conditions = ∅` (101 vs 135; split counts 36/89/10).
- Train genes ∩ 34 unseen genes = ∅; no eval condition/gene/pseudobulk used to compute training priors.
- Control half A (1,975) ∩ half B (1,976) = ∅; all training pairing control indices index `ctrl_pbs_all[half_a_idx]` only (1,975-position pool; verified).
- `de_train.npz` and `de_eval.npz` disjoint condition sets; training dataset builder (`training_data.py`) only reads `train_conditions.parquet`, `de_train.npz`, `priors.npz`, `control_split.npz`, train PB arrays and half-A pairings. Eval ground truth and masks are read only by `evaluate.py` / the sanity gate.
- Custom decoder BN statistics/weights are updated only on training slab rows; no eval data used for selection, early stopping, or normalization (1 epoch, fixed recipe, no holdout selection).

---

## 4. Official decoder audit, task-slot routing, and oracle sanity gate

### 4.1 Released `norman` decoder (`official_norman_decoder_audit.json`)

- `config.json`: `{"input_dim": 12, "hidden_dims": [32, 32, 32]}`; `ExpressionDecoder` concatenates scalar `x_base` after the 12 features so `BatchNorm1d(13)` and the first `Linear(13→32)` are used; 3× `[Linear+ReLU]` + `Linear(32→1)`; bounded exponential output (Eq. M.9, `eps=1e-6`, `max_exp_arg=88`).
- State-dict has 18 keys because the shared BN appears as both `bn0.*` and `mlp.0.*` (duplicate aliases, identical tensors). Unique trainable parameters: **2,619**; state-dict elements including duplicate alias and 2× running-stat buffers: **2,699**. Our save/load layout matches all keys exactly (tested).
- BN statistics: `num_batches_tracked=9459` ⇒ ≈38.74M gene-level rows at batch 4,096. Feature running means [13]: `is_up=0.5379`, `rank=231.719`, `N_up=454.066`, `N_down=428.689`, task slots 0..7 = `[0.23605, 0.23250, 0.23004, 0, 0, 0, 0.06807, 0.23335]`, `x_base=0.893608`; vars ≈ `[0.2486, 40328, 53622, 80583, 0.1803, 0.1785, 0.1771, ~0, ~0, ~0, 0.0634, 0.1789, 1.0105]`. These are BatchNorm EMA running statistics (`momentum=0.1`), not exact population statistics.
- **Active slots: 0, 1, 2, 6, 7**; slots 3/4/5 BN variance underflowed to ~5.6e-45 (dead in all 13 released decoders).
- Per-split routing: `both_genes_seen` → **slot 6 additive** (`Mean Additive prediction`, oracle baseline uses Δ̄_additive); `one_gene_seen` and `both_genes_unseen` → **slot 2 cell** (`Mean Cell Line prediction`, Δ̄_cell). For single-context Norman, slot 7 global Δ̄_global equals Δ̄_cell numerically, but slot is distinct in the feature one-hot. Slot 1 perturbation-specific prior is active in training but **no held-out Norman split defines it** (Norman has one cell-line context; every eval condition has unseen perturbation/combination, so Δ̄_pert is unavailable without leakage); diagnostic slot evaluation therefore covers slots 0/2/6/7, with slot 6 defined only for `both_genes_seen` (both constituents train singles). Slot 0 (zero prior) and slot 7/2/6 evaluated as diagnostics.

### 4.2 Official oracle sanity gate vs report Fig. A.4 (`sanity_gate_norman.json`)

Official decoder, split-appropriate routing, 135 held-out conditions, `evaluate.py` definitions (no generated tokens, ground-truth condition-level residual sequences):

| Split | N | `r` full-vocab | `R²` full-vocab | `r` seq-only | `R²` seq-only | top-100 `r` | top-100 `R²` | residual `r_res` | sign acc | wrong sign |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `both_genes_seen` | 36 | 0.9949 | 0.9897 | 0.9878 | 0.9747 | 0.9663 | 0.9256 | 0.6661 | 0.5133 | 0.4867 |
| `one_gene_seen` | 89 | 0.9958 | 0.9916 | 0.9890 | 0.9752 | 0.9632 | 0.9096 | 0.7143 | 0.5279 | 0.4721 |
| `both_genes_unseen` | 10 | 0.9955 | 0.9908 | 0.9910 | 0.9799 | 0.9657 | 0.9236 | 0.7663 | 0.5161 | 0.4839 |
| **All** | **135** | **0.9956** | **0.9910** | **0.9888** | **0.9754** | **0.9642** | **0.9149** | **0.7053** | **0.5231** | **0.4769** |
| *Fig. A.4 target* | — | — | — | — | — | *0.96* | *0.93* | — | — | — |

- **Definition matching:** all `R²` values in this report are coefficient of determination (COD, `1−SSE/SST`) across condition-level means, not squared Pearson (`r_full²`/`r_seq²` are separately available where stored). Full-vocabulary expression correlation is dominated by unperturbed baseline genes (`r>0.995`, `R²>0.99`, exceeding Fig. A.4). Sequence-gene-only also exceeds the target (`r≈0.989`, `R²≈0.975`). The **top-100 |true Δ| gene subset** reproduces the target (`r=0.964`, `R²=0.915` vs `0.96/0.93`), indicating Fig. A.4's plotted scatter is DEG/dense-gene weighted rather than full-transcriptome; this top-100-|Δ| subset is a post-hoc diagnostic choice, not necessarily Fig. A.4's exact (unpublished) subset. A committed exploratory per-pseudobulk reconstruction diagnostic (`per_pb_reconstruction_diagnostic.json`, `both_genes_unseen`, 10 conditions/669 PBs) compares the official decoder's condition-level reconstruction (`x_base + δ̂`, condition-mean baseline) against individual held-out micro-pseudobulk profiles: per-condition mean full-vocabulary `r=0.931`, `R²(COD)=0.867` (sequence genes `r=0.957`, `R²=0.913`; baseline-only full-vocabulary `r=0.930`, `R²=0.865`). Earlier uncommitted scratch numbers (`r≈0.935`, `R²≈0.874`) are superseded by this reproducible diagnostic; this is exploratory and not the primary condition-level definition.
- **Convention sensitivity** (`one_gene_seen`, 89 conditions, residual `r` / sign accuracy / RMSE): base (binary `is_up`, 0-based rank) `0.714 / 52.8% / 0.150`; 1-based rank `0.692 / 52.1% / 0.151`; `is_up ±1` `0.841 / 64.2% / 0.121`; rank×0.5 `0.857 / 80.7% / 0.155`; task slot 7 `0.719 / 52.7% / 0.155`; slot 0 `0.754 / 53.8% / 0.155`; bounded-exp output clamped ≥0 (stored key `no_bounded_exponential`; post-hoc clamp diagnostic only, not raw MLP without Eq. M.9) `0.605 / 21.7% / 0.148`.
- Base conventions reproduce the **documented release behavior**: oracle wrong-sign ≈47.7% (the independent reproduction measured 41.8–45.1% wrong-sign on generated sequences for Norman) and the `halfrank` diagnostic raises sign accuracy to 80.7%, exactly the released rank>50% sign-inversion pathology. This validates our feature ordering, 0-based rank, binary `is_up`, task one-hot, and `x_base` concat against the release; no protocol mismatch was found. **Sanity gate: PASSED** (full/seq exceed target; top-100 matches target; release quirk reproduced; wrapper/forward parity with reproduction `decoder.py` verified by `tests/test_official_parity.py`).

---

## 5. Custom `ExpressionDecoder` training

### 5.1 Ground-truth training slabs and regime mixture

Primary mode (`per_pb`, 40,236,900 rows): for every training condition and applicable slot (slots 0,1,2,7 for all 101 conditions; slot 6 for the 30 train combos with both constituents train singles), deterministic **150 sampled paired micro-pseudobulks per (condition, slot)**:

- Treated PBs sampled from the condition's PBs without replacement when ≥150 (with replacement to 150 when fewer; 51/101 conditions and 25/30 combos have <150 natural PBs).
- Control PBs sampled uniformly from train half A (1,975 pool, without replacement for 150), then Sinkhorn/OT pairing with the treated PBs per §M.2.2: PCA-50 on stacked profiles, squared-Euclidean cost, `ε=0.05·mean(C)`, log-domain Sinkhorn (200 iters), deterministic bijective `linear_sum_assignment`, seeds hashed per condition. Pairing cache: `prepared/norman_decoder/train_pairing_ot_cap150.npz`, 150 treated/control pairs for all 101 conditions.
- For each pair and slot: `x_base=max(0, x_ctrl,pb + Δ̄_slot)`, `δ=y_pert,pb−x_base`; genes restricted to the condition's DE mask; sign split δ≥0 up / δ<0 down (see zero policy below), ranked by |δ| descending within sign; rows emit features `[is_up, 0-based rank, N_up, N_down, one-hot(8)]`, scalar `x_base`, target `δ`.

The included official BN statistics constrain the training budget (not explicitly stated in the report): 9,459 batches × 4,096 ≈ 38.74M gene-level rows, row-weighted mean sequence length `454.07+428.69=882.8`, and slot means ~23.6/23.25/23.0/6.81/23.3%. The ~6.8% slot-6 share cannot arise from natural PB counts under our extraction (combos have fewer PBs; natural weighting yields only ~4.2% slot 6 and 47.03M rows), but matches balanced per-(condition, slot) sequence counts: 30 combos / (4×101 + 30) = 6.91%. We therefore adopt deterministic balanced sampling per condition-slot and calibrate its per-slot cap to 150 paired PBs so the total row budget approximates the released one: **65,100 sequences** (15,150 each for slots 0/1/2/7; 4,500 slot 6), **40,236,900 rows** (+3.9% vs 38.74M), row fractions **23.26% each base slot, 6.96% slot 6**, and row-weighted mean sequence length `452.0+479.7=931.7` (vs official 882.8, +5.5%). The exact official per-condition budget is unpublished and recorded as a limitation.

**Feature-distribution comparison with released BN means (13 dims: feature means / vars):**

| Stats | Official BN | Primary per-PB cap150 zero→up (40.24M rows) | Condition-mean ablation (205,854 rows) | Zero-drop ablation (37.93M rows) |
|---|---|---|---|---|
| slot fractions 0/1/2/6/7 | 23.61 / 23.25 / 23.00 / **6.81** / 23.33% | **23.26 / 23.26 / 23.26 / 6.96 / 23.26%** | 30.31 / 0 / 30.31 / 9.07 / 30.31% | 20.85 / 24.01 / 24.08 / **6.98** / 24.08% |
| `is_up` | 0.538 | 0.485 | 0.511 | 0.454 |
| `rank` mean / var | 231.7 / 40,328 | 236.7 / 42,045 | 243.4 / 46,881 | 221.9 / 36,752 |
| `N_up` mean / var | 454.1 / 53,622 | 452.0 / 64,620 | 454.1 / 52,168 | 392.0 / 41,735 |
| `N_down` mean / var | 428.7 / 80,583 | 479.7 / 72,175 | 474.2 / 101,091 | 479.7 / 71,564 |
| `x_base` mean / var | 0.894 / 1.011 | 1.016 / 1.156 | 1.013 / 1.105 | 1.078 / 1.159 |
| train target mean | — | +0.0030 | +0.0063 | +0.0032 |
| target abs mean | — | 0.283 | 0.125 | 0.300 |

Slot fractions and the total row budget match the released BN statistics closely, but the custom slab feature distribution is **not identical** to the released BN stats: `N_down` 479.7 vs 428.7, `x_base` 1.016 vs 0.894, `is_up` 0.485 vs 0.538, and several variances differ by 10–20%. The released BN means are EMA estimates (`momentum=0.1`) of the official training distribution, not exact population statistics, and the 150-per-slot balanced budget is a heuristic reconstruction of unpublished official sampling. Per-PB training targets have ~2.3× larger mean residual magnitude than condition-mean targets (0.283 vs 0.125), foreshadowing the calibration finding below.

**Zero-residual policy ambiguity:** for sparse paired PBs, exact `δ=0` occurs frequently (mostly slot 0 with zero paired profiles). Eq. M.8 literally assigns +/− only to non-zero shifts; the official implementation is unpublished. Primary uses `δ≥0→up` (includes zeros in the up tail, matching the 23–24% base-slot mixture and up-fraction direction); a literal `drop` ablation (3 seeds, 37.93M rows) is reported; eval condition-mean residuals have **zero** exact-zero genes (0/89,830), so the convention affects training only.

**Condition-mean ablation:** one sequence per condition-slot built from condition means in float64 (205,854 rows; slots 0/2/7 = 62,392 rows each, slot 6 = 18,678, **slot 1 = 0**). For single-context K562, Eq. M.4's train perturbation-specific prior is each train condition's own delta, so `x_base=max(0,x_ctrl+Δ̄_pert)=max(0,ȳ)=ȳ` and residual is identically zero for slot 1 — demonstrating why per-PB residual targets are required for the 1-epoch official recipe to cover slot 1.

### 5.2 Architecture, optimizer, and artifacts

- Exact architecture: `BatchNorm1d(13)` → `Linear(13,32)+ReLU` → `Linear(32,32)+ReLU` → `Linear(32,32)+ReLU` → `Linear(32,1)` with bounded exponential non-negativity (Eq. M.9, `eps=1e-6`, clamp `max_exp_arg=88`). Unique trainable parameters 2,619 / state-dict 2,699 (identical key set to official).
- Asymmetric MSE Eq. M.10: `L = mean_g w_g(δ̂_g−δ_g)²`, `w=α` if `|δ̂|>|δ|` else 1. Primary α=50; ablation α=1.
- Adam lr=1e-3, 1 epoch, minibatch 4,096 gene-level instances, no test data for selection/BN, deterministic seeding per run.
- Training on Orin CUDA GPU; primary 40,236,900 rows → 9,824 batches/epoch (final partial batch handled; excludes only singleton), 2.0–2.4 min/seed. Each run saves HF-compatible `config.json`, `model.safetensors` (keys identical to official), train-only `mean_delta_global.json` (= exported train-only Δ̄_global over 18,149 genes), `decoder_metadata.json`, `run_summary.json`, and `loss_curve.csv`.

| Variant | Data directory | Rows | Steps | Seeds | Final logged loss (mean ± SD)† | Wall (s, mean) |
|---|---|---:|---:|---:|---:|---:|
| **Primary α=50 per-PB** (`asym_a50`) | `decoder/norman_train_data/per_pb_cap150_ot_zeroup` | 40,236,900 | 9,824 | 0–4 | 0.02244 ± 0.00028 | 136.0 |
| **Symmetric α=1 per-PB** (`asym_a1`) | same | 40,236,900 | 9,824 | 0–4 | 0.00871 ± 0.00009 (symmetric objective) | 136.6 |
| Condition-mean 1 epoch (`condmean_a50`) | `.../condition_mean` | 205,854 | 51 | 0–4 | 0.0576 ± 0.0420 | 10.7 |
| Condition-mean 150 epoch diagnostic (`condmean_a50_150ep`) | same | 205,854 | 7,650 | 0 | 0.00993 | 95.9 |
| Zero-policy drop α=50 (`zerodrop_a50`) | `.../per_pb_cap150_ot_zerodrop` | 37,934,650 | 9,262 | 0–2 | 0.02330 ± 0.00039 | 124.7 |

†For the 150-epoch run (`condmean_a50_150ep`), the stored `loss_final_epoch` (0.00993) is the **cumulative average weighted loss across all 150 epochs** (in `train.py`, `epoch_losses[-1]` divides the running `total_loss_sum` by cumulative `total_instances`), not the loss of epoch 150 alone; 1-epoch runs are unaffected.

Artifacts live at `../cellgemma-decoders-work/decoder/norman_custom/{asym_a50,asym_a1,condmean_a50,condmean_a50_150ep,zerodrop_a50}/...`; every artifact file is SHA-256 listed in `reports/results/decoder_artifacts_manifest.json`. Loss curves are in `reports/results/loss_curves_all_runs.csv` and `reports/figures/loss_curves_norman.png`. Seed variability of primary metrics is small (e.g., primary `R²_seq` seed SD 0.0012 / 0.0038 / 0.0022; `r_res` seed SD 0.006–0.010; sign accuracy seed SD 0.017–0.028).

---

## 6. Decoder-only oracle comparison

All decoders were evaluated on the **identical** extracted ground-truth condition-level sequences, identical responsive-gene masks, identical `x_base`/baselines (`prepared/norman` bundle train-only priors, split-appropriate slot), and identical features (verified parity between our forward pass and reproduction `decoder.py`). `duplicate_frac=0` for all oracle sequences, so `official` and `dedup` decode modes coincide; no duplicate handling difference exists on unique oracle sequences. The no-op `x_base` baseline (prediction = `x_base`, zero predicted residual; no decoder) is included alongside both decoders in every expression-reconstruction table; its summary is in `reports/results/x_base_baseline_metrics.json` and per-condition baseline columns (`r_base_*`, `r2_base_*`) are in `per_condition_primary_seed_averaged.csv`. Per-condition metrics are in `reports/results/per_condition_primary_seed_averaged.csv` and all per-seed metrics are in the work-directory parquet; summary values below are seed-averaged across custom seeds with mean ± SEM and bootstrap 95% CI across held-out conditions.

### 6.1 Primary comparison — official vs custom α=50 per-PB (5 seeds) and `x_base` baseline, split-appropriate routing

**Expression reconstruction (full vocabulary and sequence genes):**

| Split | Decoder | `r_full` | `R²_full` | `r_seq` | `R²_seq` | RMSE seq | MAE seq | bias seq | overpred ratio |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `both_genes_seen` (N=36) | **`x_base` baseline (no decoder)** | **0.9968** | **0.9936** | **0.9957** | **0.9910** | **0.0930** | **0.0657** | −0.0033 | 0 |
| | official | 0.9949 | 0.9897 | 0.9878 | 0.9747 | 0.1640 | 0.1093 | +0.0011 | 2.28 |
| | custom a50 | 0.9930 ± 0.0004 | 0.9855 ± 0.0009 | 0.9814 ± 0.0014 | 0.9586 ± 0.0033 | 0.2012 ± 0.0081 | 0.1484 ± 0.0064 | +0.0339 ± 0.0058 | 3.80 |
| `one_gene_seen` (N=89) | **`x_base` baseline (no decoder)** | 0.9955 | 0.9907 | 0.9860 | 0.9686 | 0.1623 | 0.1186 | −0.0070 | 0 |
| | official | 0.9958 | 0.9916 | 0.9890 | **0.9752** | **0.1501** | **0.1101** | −0.0138 | 1.11 |
| | custom a50 | 0.9954 ± 0.0003 | 0.9907 ± 0.0005 | 0.9868 ± 0.0010 | 0.9675 ± 0.0038 | 0.1590 ± 0.0039 | 0.1158 ± 0.0029 | +0.0326 ± 0.0040 | 2.01 |
| `both_genes_unseen` (N=10) | `x_base` baseline (no decoder) | 0.9948 | 0.9891 | 0.9867 | 0.9703 | 0.1731 | 0.1337 | +0.0105 | 0 |
| | official | 0.9955 | 0.9908 | 0.9910 | 0.9799 | 0.1454 | 0.1115 | +0.0105 | 0.94 |
| | custom a50 | 0.9956 ± 0.0004 | 0.9907 ± 0.0008 | 0.9915 ± 0.0014 | **0.9802 ± 0.0024** | **0.1431 ± 0.0073** | **0.1109 ± 0.0056** | +0.0477 ± 0.0084 | 1.58 |

**Residual-sequence fidelity (signed residual `δ̂` vs target `δ` on oracle sequence genes):**

| Split | Decoder | `r_res` | `r_delta_full` | `R²_delta_full` | sign acc | wrong-sign frac | rank corr res | rank corr delta | duplicate frac |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `both_genes_seen` | official | 0.6661 | 0.7370 | 0.1534 | 0.5133 | 0.4867 | 0.5546 | 0.4693 | 0 |
| | custom a50 | **0.9348 ± 0.0057** | 0.6807 ± 0.0290 | −0.153 ± 0.100 | **0.9400** | **0.0600** | **0.9954** | 0.4561 | 0 |
| `one_gene_seen` | official | 0.7143 | 0.6254 | 0.0977 | 0.5279 | 0.4721 | 0.6405 | 0.3196 | 0 |
| | custom a50 | **0.8977 ± 0.0084** | **0.6968 ± 0.0237** | −0.014 ± 0.069 | **0.9510** | **0.0490** | **0.9912** | **0.3556** | 0 |
| `both_genes_unseen` | official | 0.7663 | 0.6859 | 0.4167 | 0.5161 | 0.4839 | 0.6624 | 0.3582 | 0 |
| | custom a50 | **0.9346 ± 0.0081** | **0.7456 ± 0.0272** | 0.3997 ± 0.037 | **0.9467** | **0.0533** | **0.9982** | **0.3926** | 0 |

(Residual COD `R²_res` is numerically negative/unstable because residuals have zero mean and predictions have small positive bias; we report `r_res`, RMSE/MAE/bias and overprediction instead as the meaningful residual fidelity measures. The no-op `x_base` baseline is not a residual predictor (`δ̂=0`), so residual metrics are undefined for it; its expression metrics are in the table above.)

**Absolute metric means with bootstrap 95% CIs across held-out conditions** (seed-averaged custom; full SEM/CIs for every metric are in `reports/results/oracle_metrics_primary.{csv,json}`):

| Split | Decoder | `r_full` | `R²_full` | `R²_seq` | `r_res` | MAE seq | RMSE seq | bias seq | overpred ratio | sign acc | rank corr res |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `both_genes_seen` | **`x_base` baseline (no decoder)** | **0.997 [0.996,0.997]** | **0.994 [0.992,0.995]** | **0.991 [0.988,0.993]** | — | **0.066 [0.057,0.076]** | **0.093 [0.081,0.106]** | −0.003 [−0.009,0.002] | 0 | — | — |
| | official | 0.995 [0.994,0.995] | 0.990 [0.989,0.991] | 0.975 [0.972,0.977] | 0.666 [0.653,0.679] | 0.109 [0.105,0.114] | 0.164 [0.159,0.169] | 0.001 [−0.006,0.008] | 2.283 [1.987,2.593] | 0.513 [0.501,0.527] | 0.555 [0.543,0.566] |
| | custom a50 | 0.993 [0.992,0.994] | 0.985 [0.984,0.987] | 0.959 [0.952,0.965] | 0.935 [0.924,0.945] | 0.148 [0.135,0.160] | 0.201 [0.184,0.216] | 0.034 [0.023,0.045] | 3.797 [3.308,4.288] | 0.940 [0.934,0.946] | 0.995 [0.994,0.997] |
| `one_gene_seen` | **`x_base` baseline (no decoder)** | 0.995 [0.995,0.996] | 0.991 [0.989,0.992] | 0.969 [0.962,0.974] | — | 0.119 [0.108,0.130] | 0.162 [0.150,0.176] | −0.007 [−0.017,0.002] | 0 | — | — |
| | official | 0.996 [0.995,0.996] | 0.992 [0.991,0.992] | 0.975 [0.971,0.979] | 0.714 [0.661,0.754] | 0.110 [0.103,0.117] | 0.150 [0.142,0.159] | −0.014 [−0.021,−0.007] | 1.106 [1.002,1.219] | 0.528 [0.498,0.557] | 0.640 [0.589,0.687] |
| | custom a50 | 0.995 [0.995,0.996] | 0.991 [0.990,0.992] | 0.967 [0.959,0.974] | 0.898 [0.880,0.913] | 0.116 [0.110,0.121] | 0.159 [0.151,0.167] | 0.033 [0.025,0.041] | 2.007 [1.813,2.249] | 0.951 [0.946,0.956] | 0.991 [0.982,0.997] |
| `both_genes_unseen` | **`x_base` baseline (no decoder)** | 0.995 [0.993,0.996] | 0.989 [0.986,0.992] | 0.970 [0.962,0.978] | — | 0.134 [0.117,0.151] | 0.173 [0.156,0.188] | 0.011 [−0.020,0.037] | 0 | — | — |
| | official | 0.996 [0.995,0.996] | 0.991 [0.989,0.992] | 0.980 [0.976,0.984] | 0.766 [0.740,0.793] | 0.112 [0.102,0.122] | 0.145 [0.135,0.156] | 0.010 [−0.013,0.031] | 0.938 [0.755,1.115] | 0.516 [0.441,0.566] | 0.662 [0.526,0.747] |
| | custom a50 | 0.996 [0.995,0.996] | 0.991 [0.989,0.992] | 0.980 [0.976,0.985] | 0.935 [0.919,0.949] | 0.111 [0.099,0.120] | 0.143 [0.128,0.155] | 0.048 [0.032,0.062] | 1.581 [1.420,1.773] | 0.947 [0.929,0.960] | 0.998 [0.997,0.999] |

**Paired official − custom differences** (condition-paired, seed-averaged custom, bootstrap 95% CI; `a>b` counts conditions official > custom):

| Split | Metric | official − custom | 95% CI | official > custom / custom > official |
|---|---|---:|---|---:|
| `both_genes_seen` | `R²_seq` | **+0.0161** | [+0.0110, +0.0210] | 30 / 6 |
| | `r_res` | −0.2687 | [−0.2848, −0.2538] | 0 / 36 |
| | `r_delta_full` | +0.0563 | [+0.0206, +0.0968] | 24 / 12 |
| | `sign_acc` | −0.4267 | [−0.4391, −0.4142] | 0 / 36 |
| | `overpred_ratio` | −1.5141 | [−1.7295, −1.2883] | 0 / 36 |
| | `rank_corr_res` | −0.4407 | [−0.4520, −0.4293] | 0 / 36 |
| `one_gene_seen` | `R²_seq` | **+0.0077** | [+0.0003, +0.0168] | 61 / 28 |
| | `r_res` | −0.1835 | [−0.2358, −0.1447] | 3 / 86 |
| | `r_delta_full` | −0.0714 | [−0.0803, −0.0626] | 4 / 85 |
| | `sign_acc` | −0.4231 | [−0.4496, −0.3969] | 0 / 89 |
| | `overpred_ratio` | −0.9007 | [−1.1439, −0.7169] | 0 / 89 |
| | `rank_corr_res` | −0.3507 | [−0.3982, −0.3096] | 0 / 89 |
| `both_genes_unseen` | `R²_seq` | −0.0003 | [−0.0049, +0.0034] | 5 / 5 (tie) |
| | `r_res` | −0.1683 | [−0.1974, −0.1379] | 0 / 10 |
| | `r_delta_full` | −0.0598 | [−0.0760, −0.0390] | 1 / 9 |
| | `sign_acc` | −0.4305 | [−0.4931, −0.3848] | 0 / 10 |
| | `overpred_ratio` | −0.6431 | [−0.7923, −0.5214] | 0 / 10 |
| | `rank_corr_res` | −0.3358 | [−0.4716, −0.2521] | 0 / 10 |

**Interpretation.** The custom decoder has learned the ground-truth residual sequences far more faithfully than the released decoder: residual correlation +0.17 to +0.27 higher, rank correlation ~0.99 vs 0.55–0.66, sign accuracy ~94–95% vs 51–53%, and only ~5–6% wrong-sign vs official ~47–49%. Continuous expression reconstruction is dominated by the strong empirical prior baseline: the no-op `x_base` baseline alone has `R²_seq` 0.9910/0.9686/0.9703 and `RMSE_seq` 0.0930/0.1623/0.1731 (both seen/one seen/both unseen), compressing decoder differences into a narrow high-accuracy band. Relative to each other, official is marginally better than custom on `both_genes_seen` and `one_gene_seen` sequence-gene `R²` (by 1.6 and 0.8 percentage points) and tied on `both_genes_unseen`; **however, on `both_genes_seen` both decoders are worse than the no-op baseline** (`R²_seq` 0.9747/0.9586 vs 0.9910; `RMSE_seq` 0.1640/0.2012 vs 0.0930; `R²_full` 0.9897/0.9855 vs 0.9936), and the primary custom is slightly below baseline on `one_gene_seen` `R²_seq` (0.9675 vs 0.9686; official 0.9752 is above baseline). On `both_genes_unseen` both decoders improve over baseline (`R²_seq` 0.9799/0.9802 vs 0.9703). Custom's residual predictions are over-large relative to condition-mean eval targets (`overpred_ratio` 1.6–3.8 vs 0.9–2.3), producing positive bias and larger RMSE on the additive slot-6 split; official's flatter, partly sign-inverted predictions happen to yield slightly better baseline-dominated expression R² there. These are honest, paired results; no single primary metric was cherry-picked: both the published expression-reconstruction criterion (Fig. A.4 definition) and residual fidelity are reported, together with the `x_base` baseline.

### 6.2 Ablations / diagnostics (seed-averaged; key metrics)

| Variant (seeds) | Split | `r2_full` | `r2_seq` | `r_res` | `r_delta_full` | sign acc | overpred |
|---|---|---:|---:|---:|---:|---:|---:|
| **`x_base` baseline (no decoder)** | both seen / one seen / both unseen | 0.9936 / 0.9907 / 0.9891 | **0.9910** / 0.9686 / 0.9703 | — | — | — | 0 |
| official | same | 0.9897 / 0.9916 / 0.9908 | 0.9747 / 0.9752 / 0.9799 | 0.666 / 0.714 / 0.766 | 0.737 / 0.625 / 0.686 | 0.513 / 0.528 / 0.516 | 2.28 / 1.11 / 0.94 |
| **α=50 per-PB** (5) | same | 0.9855 / 0.9907 / 0.9907 | 0.9586 / 0.9675 / 0.9802 | 0.935 / 0.898 / 0.935 | 0.681 / 0.697 / 0.746 | 0.940 / 0.951 / 0.947 | 3.80 / 2.01 / 1.58 |
| α=1 per-PB (5) | same | 0.9781 / 0.9836 / 0.9857 | 0.9271 / 0.9234 / 0.9511 | 0.946 / 0.916 / 0.949 | 0.603 / 0.702 / 0.735 | 0.959 / 0.972 / 0.968 | 4.84 / 3.05 / 2.22 |
| cond-mean 1 ep (5) | same | 0.9940 / 0.9919 / 0.9903 | 0.9927 / 0.9743 / 0.9764 | 0.690 / 0.684 / 0.732 | 0.845 / 0.602 / 0.693 | 0.903 / 0.903 / 0.904 | 0.30 / 0.24 / 0.18 |
| cond-mean 150 ep diag (1) | same | 0.9948 / 0.9943 / 0.9922 | **0.9960 / 0.9855 / 0.9862** | 0.928 / 0.879 / 0.941 | 0.857 / 0.693 / 0.767 | 0.951 / 0.886 / 0.906 | 0.69 / 0.51 / 0.37 |
| zero-drop α=50 (3) | same | 0.9855 / 0.9899 / 0.9903 | 0.9572 / 0.9624 / 0.9774 | 0.938 / 0.903 / 0.939 | 0.676 / 0.699 / 0.744 | 0.990 / 0.992 / 0.991 | 4.02 / 2.21 / 1.69 |

- **α=50 vs α=1 paired (a50 − a1, 135 conditions):** `R²_seq` +0.0396 [0.0332, 0.0475] (a50 wins 132/135), `r2_full` +0.0070 [0.0059, 0.0082], `RMSE_seq` −0.0828 [−0.0879, −0.0778], `overpred_ratio` −1.0145 [−1.1557, −0.8886], `r_delta_full` +0.0179 [0.0086, 0.0274]; residual `r_res` −0.0160 [−0.0192, −0.0125] and sign accuracy −0.0203 [−0.0249, −0.0161] slightly favor α=1. This reproduces the direction of the paper's asymmetric-loss ablation (reconstruction improves, overprediction shrinks) with small seed variance.
- **Condition-mean vs per-PB:** 1-epoch condition-mean has only 51 updates, underfits (tiny residuals; overprediction ratio 0.18–0.30, i.e. ratio<1 = **underprediction/shrinkage**), and has large across-seed variance (loss 0.026–0.129; sign accuracy SD 0.13–0.15). With the same 1-epoch row budget it is not a viable replacement for per-PB data volume. A **single-seed** 150-epoch condition-mean-target diagnostic (7,650 steps on the same 205,854-row condition-mean slab, vs the official 1-epoch per-PB recipe) numerically reports `R²_seq` +0.021/+0.010/+0.006 over official, `r_res` +0.262/+0.165/+0.175, `r_delta_full` +0.120/+0.068/+0.081, `RMSE_seq` 0.057/0.103/0.117, and `overpred_ratio` 0.69/0.51/0.37 (<1 on all splits, reflecting shrinkage/underprediction; official ratios 1.11/0.94 are closer to 1.0 on `one_gene_seen`/`both_genes_unseen`). This is a target-granularity/training-budget **diagnostic**, not a like-for-like comparison or proof that the primary per-PB gap is "eliminated"; its `R²_seq`/`RMSE_seq` improvements over baseline and official are real but conditional on the condition-mean target and longer optimization. The normal 1-epoch condition-mean row counts also expose the slot-1 zero-residual degeneracy (Eq. M.4) in single-context Norman.
- **Zero-residual policy:** literal drop (3 seeds) gives nearly identical expression metrics to primary up (a50 − drop `R²_seq` +0.0014/+0.0051/+0.0028 with tight CIs), slightly lower `r_res`, slightly lower overprediction, and markedly higher sign accuracy 99% vs 94–95%; drop row mixture slot 0 = 20.85% vs released BN 23.6%, whereas up matches BN mixture. Primary retained zero→up for BN mixture fidelity; drop is a documented sensitivity and is the literal Eq. M.8 sign split.

### 6.3 Active-slot diagnostic evaluation

Per-split appropriate routing is in §6.1. The task also requested evaluating each active task slot; slots **0, 2, 6, 7** are evaluable on held-out Norman ground truth (slot 1 is not defined without leakage; slots 3/4/5 are dead in all decoders). Seed-averaged custom a50 vs official:

| Split | Slot | official `R²_seq` / `r_res` / sign / overpred | custom a50 `R²_seq` / `r_res` / sign / overpred |
|---|---:|---|---|
| `both_genes_seen` | 0 (zero) | 0.970 / 0.760 / 0.601 / 0.93 | 0.974 / 0.889 / 0.857 / 1.34 |
| | 2 (cell) | 0.974 / 0.759 / 0.580 / 1.18 | 0.975 / 0.907 / 0.959 / 1.81 |
| | **6 (additive, routed)** | **0.975 / 0.666 / 0.513 / 2.28** | **0.959 / 0.935 / 0.940 / 3.80** |
| | 7 (global) | 0.975 / 0.768 / 0.581 / 1.20 | 0.974 / 0.904 / 0.935 / 1.81 |
| `one_gene_seen` | 0 | 0.968 / 0.699 / 0.536 / 0.86 | 0.972 / 0.881 / 0.824 / 1.28 |
| | **2 (cell, routed)** | **0.975 / 0.714 / 0.528 / 1.11** | **0.967 / 0.898 / 0.951 / 2.01** |
| | 7 | 0.974 / 0.719 / 0.527 / 1.17 | 0.968 / 0.897 / 0.928 / 2.00 |
| `both_genes_unseen` | 0 | 0.971 / 0.754 / 0.534 / 0.77 | 0.982 / 0.917 / 0.812 / 1.11 |
| | **2 (cell, routed)** | **0.980 / 0.766 / 0.516 / 0.94** | **0.980 / 0.935 / 0.947 / 1.58** |
| | 7 | 0.977 / 0.756 / 0.501 / 1.00 | 0.980 / 0.933 / 0.927 / 1.59 |

Across every slot and split the custom decoder is substantially better on residual correlation/sign/rank; expression `R²_seq` is within ±0.01 except the additive slot-6 split where official is ~0.016 higher due to custom magnitude overprediction. For reference, the split-appropriate no-op `x_base` baseline `R²_seq` values are 0.991/0.969/0.970 (Table §6.1: above both decoders on `both_genes_seen` and slightly above primary custom on `one_gene_seen`). Slot 2 and 7 give nearly identical results (as expected: same numeric train-only prior, different one-hot).

---

## 7. Comparison with published Fig. A.4

| Decoder / definition | `r` | `R²` | Notes |
|---|---:|---:|---|
| Published report Fig. A.4, Norman | **0.96** | **0.93** | standalone decoder on held-out condition-level ground-truth sequences paired with original numerical values; exact scatter subset/definition not published |
| Official released decoder, our oracle sequences — full vocabulary (18,149 genes) | 0.9956 | 0.9910 | exceeds target; baseline-dominated |
| Official released decoder — oracle sequence genes only | 0.9888 | 0.9754 | exceeds target |
| Official released decoder — top-100 \|Δ\| genes | **0.9642** | **0.9149** | closest match to published target |
| **No-op `x_base` baseline — sequence genes (mean per split)** | 0.9957 / 0.9860 / 0.9867 | **0.9910** / 0.9686 / 0.9703 | baseline-only; beats both decoders on `both_genes_seen` (official 0.9747 / custom 0.9586) and primary custom on `one_gene_seen` (0.9686 vs 0.9675; official 0.9752) |
| No-op `x_base` baseline — full vocab (mean per split) | 0.9968 / 0.9955 / 0.9948 | 0.9936 / 0.9907 / 0.9891 | baseline-only; beats both decoders on `both_genes_seen` (`R²_full` 0.9936 vs 0.9897/0.9855) |
| Custom a50 primary — sequence genes (mean per split) | 0.9814 / 0.9868 / 0.9915 | 0.9586 / 0.9675 / 0.9802 | both seen / one seen / both unseen |
| Custom a50 primary — full vocab (mean) | 0.9930 / 0.9954 / 0.9956 | 0.9855 / 0.9907 / 0.9907 | |
| Custom cond-mean 150-epoch diagnostic — sequence genes | 0.9981 / 0.9936 / 0.9939 | 0.9960 / 0.9855 / 0.9862 | **single-seed, 150-epoch-vs-official-1-epoch diagnostic only**; overprediction ratio <1 = shrinkage/underprediction; not proof the gap is eliminated |

All `R²` entries in this table are COD (`1−SSE/SST`), not squared Pearson.

On our extracted held-out sequences, the released official decoder already exceeds the published Fig. A.4 numbers under full/sequence-only definitions and matches under the top-100-|Δ| subset (a post-hoc diagnostic subset choice; Fig. A.4's exact scatter definition is unpublished). **The no-op `x_base` baseline alone gives `R²_seq` 0.9910/0.9686/0.9703 and `R²_full` 0.9936/0.9907/0.9891 (both seen/one seen/both unseen): on `both_genes_seen` both decoders are worse than baseline in expression COD (official `R²_seq` 0.9747 / custom 0.9586; official `R²_full` 0.9897 / custom 0.9855), and on `one_gene_seen` the primary custom is slightly below baseline (`R²_seq` 0.9675 vs 0.9686; official 0.9752 is above baseline).** Relative to each other, official is slightly better than custom on condition-level expression R² while custom strongly improves residual fidelity; on `both_genes_unseen` both decoders exceed baseline (`R²_seq` 0.9799/0.9802 vs 0.9703). The single-seed 150-epoch condition-mean diagnostic numerically exceeds official on every reported definition/metric but is diagnostic only (150× epoch budget vs official 1 epoch; overprediction ratio <1 reflects shrinkage/underprediction, not proof of gap elimination). All comparisons are against the independently reconstructed `eqm6_locked` Norman split (36/89/10), not Google's private split; exact decimal reproduction of Fig. A.4 is not claimed.

---

## 8. Limitations, ambiguities, and deviations

**Explicit protocol deviations/assumptions vs paper or released pipeline:**

| Area | Paper / released pipeline | This workstream |
|---|---|---|
| Micro-pseudobulking | Paper §M.2.2 describes PCA-balanced k-means variance-preserving micro-pseudobulking | Extraction inherits the reproduction builder's `_micro_pseudobulks_compact` deterministic **random-permutation** grouping (bit-exact to the reproduction builder; internal comparisons fair, absolute comparison to Google preprocessing/Fig. A.4 may differ) |
| DE control pool | Paper does not specify exact control pool/pairing; reproduction's own top-20 stack statistic caps controls at 500 | Condition compared against **all** control-half PBs, uncapped: 1,975 train half-A / 1,976 eval half-B, tie-corrected Wilcoxon `abs(z) ≥ 4.2` |
| Custom slab feature distribution vs released BN stats | Released BN running means are EMA (`momentum=0.1`) estimates, not exact population statistics (`N_down` 428.7, `x_base` 0.894, `is_up` 0.538) | Primary per-PB cap150 zero→up: `N_down` 479.7, `x_base` 1.016, `is_up` 0.485; several variances differ 10–20%; row/slot mixture is a heuristic reconstruction of unpublished official sampling |
| Split | Google's private train/eval split is unpublished | Reconstructed `eqm6_locked` split via Eq. M.6 inversion from public `GSE133344` (manifest hash `e6a45297…`); all headline comparisons are conditional on this reconstruction |

1. **Split provenance (`eqm6_locked`):** official train/eval split is reconstructed by Eq. M.6 inversion from public `GSE133344`; manifest counts and priors align strongly (`r=0.9653` cell prior; `r=0.9255` additive), but it may not be bit-identical to Google's private partition (reproduction documented). All headline comparisons, including the `x_base` baseline and slot diagnostics, are on this reconstructed split.
2. **DEG threshold implementation:** builders do not export sequence targets/DEG code. We implemented Table M.4 `|Wilcoxon z| ≥ 4.2` with tie-corrected Mann–Whitney U on micro-pseudobulks vs **all 1,975 train / 1,976 eval control-half PBs, uncapped** (the reproduction's own top-20 stack statistic caps controls at 500); alternative implementations (single cells, capped 500 PBs, effect-size filters, or different DEG selection) would slightly change sequence lengths and feature statistics.
3. **Target granularity & per-PB vs condition-mean:** report text leaves ambiguous whether decoder rows come from condition-mean sequences or per-micro-pseudobulk paired targets. We chose per-PB as primary based on §M.2.2 OT pairing ("single-cell residual training targets") and released BN `num_batches_tracked`/row-count evidence; we report condition-mean 1-epoch training and a **single-seed 150-epoch-vs-official-1-epoch matched-optimization diagnostic** (diagnostic only, not proof the gap is "eliminated"; its overprediction ratio <1 on all splits means shrinkage/underprediction). Primary per-PB training targets have ~2.3× larger residual scale than condition-mean eval targets, producing overprediction and the small expression-R² deficit on `both_genes_seen`; per-PB conditioned on denser baselines or gradient accumulation could mitigate this but was not adopted because it would deviate from §M.2.2 pairing.
4. **Sample balancing/cap:** balanced per-(condition,slot) sampling is inferred from released BN slot fractions (natural PB-count weighting gives slot 6 ≈4.2%, not the released ~6.8%), and a 150-per-slot deterministic cap was calibrated so total rows approximate released BN rows (40.24M vs 38.74M), including with-replacement upsampling for the 51/101 conditions (25/30 combos) with fewer than 150 PBs. Official exact sampling/balancing/cap is unpublished; alternative caps/budgets may shift absolute metrics slightly. The resulting custom slab feature distribution differs from released BN stats (`N_down` 479.7 vs 428.7, `x_base` 1.016 vs 0.894, `is_up` 0.485 vs 0.538; variances 10–20%), and BN means are EMA running statistics (`momentum=0.1`), not exact population statistics; the slot/row-budget match is a heuristic reconstruction, not verified official sampling.
5. **OT pairing implementation choices:** PCA-50 on stacked perturbed+sampled control profiles (rather than control pool only), Sinkhorn `ε=0.05·mean(C)` in log domain, deterministic assignment; report describes PCA-50/Sinkhorn but not the fitting set or iteration count. Pairing affects per-PB target variance but not leakage; our pairing seeds/caches are reproducible.
6. **Zero-residual policy:** Eq. M.8 leaves exact zero residuals undefined; primary assigns zeros to the up tail to preserve all responsive genes and match BN slot mixture, while the literal drop ablation (3 seeds) is reported and gives comparable expression/residual metrics with higher sign accuracy but 20.9% slot-0 rows. Eval condition-level residuals contain zero exact zeros, so evaluation is unaffected.
7. **Slot availability:** slot 1 (perturbation-specific prior) is active in official training but cannot be evaluated on held-out Norman conditions without constructing a condition-specific prior from eval residuals (leakage); slot 6 additive prior is defined only for `both_genes_seen` among eval splits; slot 7 global numerically equals slot 2 cell on single-context Norman (only one-hot differs). Slot 0/2/7 diagnostics and slot 6 `both_genes_seen` are reported; slots 3/4/5 excluded as dead in every released decoder.
8. **Oracle evaluation definition:** primary comparison is condition-level ground-truth sequences (bundle treated/control means, train-only priors); all `R²` values are COD (`1−SSE/SST`), not squared Pearson. Full-vocabulary/sequence-only/top-100 definitions differ in how baseline-dominated genes weight correlation; we report all and highlight top-100-|Δ| as a post-hoc diagnostic closest to published Fig. A.4 (exact unpublished subset unknown). Per-PB reconstruction evaluation is exploratory and committed as `reports/results/per_pb_reconstruction_diagnostic.json` (earlier `r≈0.935`/`R²≈0.874` scratch numbers were uncommitted and are superseded).
9. **Official decoder known quirks:** released decoder has rank>50% sign inversion (wrong-sign 47–49% on our oracle sequences), which is faithfully preserved rather than "fixed" in the official baseline; `dedup` equals `official` on unique oracle sequences. Comparisons to generated-sequence stack runs (other workstream) should report both dedup modes separately.
10. **No generated-sequence training or LLM generation in this workstream:** primary custom decoders train only on ground-truth residual sequences; generated-sequence comparisons belong to the stack workstream, using frozen Stage-1 outputs.
11. **Compute/statistics:** N=10 for `both_genes_unseen` makes CIs wide and tests underpowered; bootstrap CIs resample conditions (5,000 draws) and are reported alongside SEM and paired win counts. Small seed-to-seed variance of primary metrics is documented; official decoder is a single fixed checkpoint.
12. **Reference code attribution:** preprocessing/statistics and scoring utilities are imported read-only from the Apache-2.0 `cellgemma-reproduction` package; no code from it was copied into git except descriptions/imports. The model card/docs were used for protocol definitions.

---

## 9. Artifact index

Work directory (`/home/bioarmbox/stuff/cellgemma-decoders-work/`):

- `raw/norman_2019/` — four GEO files (hash table §1.2).
- `prepared/norman/{both_genes_seen,one_gene_seen,both_genes_unseen}/` + `READY` — EvalBundles for the stack workstream.
- `prepared/norman_decoder/` — exact ground-truth export (`train_pbs.f32`, `eval_pbs.f32`, `control_pbs_all.f32`, condition parquet, priors, DE stats `de_train.npz` / `de_eval.npz`, pairing caches `train_pairing_ot_cap150.npz`, `metadata.json`).
- `decoder/norman_train_data/{per_pb_cap150_ot_zeroup,per_pb_cap150_ot_zerodrop,condition_mean}/` — training slabs (`features.npy`, `x_base.npy`, `target.npy`, `slot.npy`, metadata, per-condition-slot row counts).
- `decoder/norman_custom/` — all 19 custom decoder run directories (HF-compatible layouts + metadata + loss curves), paths/hashes in `reports/results/decoder_artifacts_manifest.json`.
- `decoder_outputs/` — raw alignment, sanity gate, audits, baseline scoring, final evaluation per-condition metrics (`final_eval/per_condition_metrics.parquet/.csv`, `evaluation_summary.json`), logs.

Committed lightweight artifacts:

- `reports/decoder_training_norman.md` (this report)
- `reports/results/`: `prepared_norman_metadata.json`, `alignment_norman.json`, `mean_shift_leaderboard.{json,md}`, `sanity_gate_norman.json`, `leakage_audit.json`, `environment_versions.json`, `official_norman_decoder_audit.json`, `dataset_metadata_*.json`, `oracle_metrics_primary.{csv,json}`, `x_base_baseline_metrics.json`, `per_pb_reconstruction_diagnostic.json`, `paired_diff_official_minus_custom.{csv,json}`, `ablation_a50_vs_a1.{csv,json}`, `ablation_a50_vs_a1_complete.json`, `condition_mean_vs_per_pb.json`, `slot_diagnostics.{csv,json}`, `training_runs.{csv,json}`, `loss_curves_all_runs.csv`, `per_condition_primary_seed_averaged.csv`, `decoder_artifacts_manifest.json`.
- `reports/figures/`: `loss_curves_norman.png`, `oracle_comparison_norman.png`.
- Code/tests: `src/cellgemma_decoders/`, `scripts/`, `tests/` (12 tests pass, ruff clean).

Large data, `.parquet` per-condition work files, model weights, `.venv`, and work directories are intentionally excluded by `.gitignore` and live only in the shared work directory.
