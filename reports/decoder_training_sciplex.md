# Custom CellGemma `ExpressionDecoder` training and decoder-only oracle comparison on SciPlex 3

**Date:** 2026-12-23  
**Repo:** `cellgemma-decoders`, branch `sciplex-decoder` (worktree `/home/bioarmbox/stuff/cellgemma-decoders-sciplex`)  
**Workstream:** chemical follow-up mirroring the Norman validation: SciPlex 3 (NCBI GEO `GSE139944` / `GSM4150378`), official `sciplex` ExpressionDecoder with documented `+1` gene-index shift, using the independently reconstructed CellGemma split manifest (`cellgemma-reproduction`, commit `78083b1141a4c755b004719743bd5495bda8b6f6`).  
**Independent audit:** `reports/independent_audit_sciplex.md` on branch `audit-sciplex-decoder`, commit `fc99b74` (machine summary `reports/audit_sciplex/independent_audit_summary.json`). Verdict: credible, leakage-clean, reproducible; no high/critical integrity, leakage, shift, artifact or fabrication defect. Corrections applied in this revision are summarized in §10 and `reports/results/sciplex_audit_corrections.json`.

**Machine-readable results:** [`reports/results/`](results/) (prefix `sciplex_` / `alignment_sciplex` / `sanity_gate_sciplex`) · **Figures:** [`reports/figures/`](figures/)

---

## 0. Bottom line

1. **Data prep, split/prior alignment, and leakage controls verified.** Downloaded the four GEO `GSM4150378` files (3.18 GB) in 451 s; built the three official EvalBundles (`unseen_drug` N=780, `unseen_moa` N=12, `unseen_pert_cell` N=164; 18,947 clean decoder genes, M=16 sampled control pseudobulks) in 1,328 s (builder loader 383 s, train=1,286 / eval counts exact). `splits.verify_inversion` gives cell-prior vs released HF `mean_delta_global` **r=0.8118** (cosine 0.8115, rel_L2 0.7724; shifted coordinated alignment), matching `splits/SPLITS.md` (~0.812); unshifted r=0.0083. MeanShift/scorer **reproduction-column parity** matches `recipes/RESULTS.md` SciPlex columns (n, Prior Δ / `ms_raw`, bundle Prior m16 Pop/Pair, and `cg_pop` = `ms_paired` only): Prior Δ (`ms_raw`) 0.15604 / 0.12682 / 0.10900 vs 0.156 / 0.128 / 0.109; bundle Prior m16 Pop 0.0708 / 0.0454 / 0.0691 vs 0.071 / 0.047 / 0.069; Prior m16 Pair 0.1588 / 0.1253 / 0.1169 vs 0.159 / 0.127 / 0.117. It does **not** assert Paper MS/CG/UB parity; `ub_hvf` 0.8174 / 0.7797 / 0.8215 differs from Paper UB 0.818 / 0.825 / 0.814 (e.g. `unseen_moa` −0.045).
2. **Exact ground-truth extraction and leakage audit.** Reproduced `build_sciplex3` read-only (`k=10`, `S=1,063`, random micro-pseudobulks, disjoint per-cell-line vehicle halves). Exported **1,286 train conditions** (412,702 cells; 40,702 treated PBs), **956 eval conditions** (329,448 cells; 32,505 PBs: 780/26,027 drug, 12/331 MoA, 164/6,147 pert-cell), **1,756 vehicle control PBs** (A549 585, K562 393, MCF7 778; half A 877 train / half B 879 eval), and train-only priors (3 cell lines, 121 compound keys, global; 18,947 genes). Verification against prepared bundles is **bit-exact (max abs diff 0.0)** for true means, control means, prior deltas, sampled control draws and baselines in all 3 splits. Train/eval condition, `(cell line, drug)` pair, `(cell line, drug, dose)` triple, cell-index and control-half intersections are all 0 (individual dose values overlap broadly; only triples are disjoint); priors use train half A only.
3. **DE mask implemented consistently with Table M.4 and reproduction builder stats; caveat documented.** Two-sided tie-corrected Wilcoxon `|z| ≥ 3.7` on micro-pseudobulks vs matched control half (train A / eval B): train selected genes mean 203 / median 38 / max 4,666; eval mean 171 / median 49 / max 4,329. Our `|z|` ranking matches prepared-bundle `top20_deg_idx` **sets 780/780, 12/12, 164/164** (exact order 779/780, 12/12, 164/164), validating the statistic against the reproduction builder. Row-weighted feature distribution in our per-PB slab (4 slots) approximates the released BN stats (slot fractions exact to ≤0.0015; `x_base` mean 0.157 vs 0.148), but our sequences are shorter/lighter-tailed (`N_up+N_down` row-weighted 1,625.5 vs released 2,179.4; `is_up` 0.500 vs 0.578; `rank` 419.9 vs 584.4). The exact Google DE implementation/training split is unpublished; our micro-pseudobulks use the reproduction builder's random-permutation mode (paper §M.2.2 describes PCA-balanced k-means), and DE compares treated PBs against the full control-half pool (train half A / eval half B). Mismatch is documented, not hidden.
4. **Official `+1` shift audited and sanity gate passed with caveats.** Released `sciplex` decoder: config `input_dim=12, hidden_dims=[32,32,32]`, 18 state-dict keys (duplicate `bn0.*` / `mlp.0.*` alias), 2,619 unique trainable parameters (2,699 state-dict elements), active BN slots **0, 1, 2, 7** (no slot 6), `num_batches_tracked=6828`. Its released BN running statistics are momentum-0.1 EMA (not exact population moments), and 6,828 batches implies ≈27.97M rows only under batch 4,096, 1 epoch and no gradient accumulation. `mean_delta_global.json` aligns with **shifted** clean vectors (r=0.8118) vs unshifted (r≈0.008); official evaluation therefore applies the documented coordinated shift (`token slot j → clean gene j+1`, clean gene 0 omitted, no wraparound), while extracted data/custom training stay in clean order. On held-out ground truth with split-appropriate slots (cell/slot 2 for `unseen_drug`/`unseen_moa`; pert/slot 1 for `unseen_pert_cell`), the released decoder gives overall full-vocab `r=0.9843`, `R²=0.9689`; sequence-only `r=0.9542`, `R²=0.6478`; top-100-|Δ| `r=0.9578`, `R²=0.9059` vs Fig. A.4 target **r=0.92 / R²=0.84** (r²=0.846). Full/top-100 definitions meet or exceed the target; sequence-only COD R² is below both the target and the no-decoder `x_base` baseline point estimate on `unseen_drug`/`unseen_pert_cell` (see §4.3/§6.1). Shifted vs unshifted decoder-only metrics differ by at most 1.45×10⁻⁶ (`sign_acc`) / 1.22×10⁻⁶ (`R²_seq`) / 1.05×10⁻⁶ (top-100 `R²`), not exact invariance: the shift omits clean gene 0 (`TSPAN6`), which is DE in 2/956 eval conditions (`sciplex3|A549|AT9283|10`, `sciplex3|K562|Dasatinib|0.1`; max per-condition `R²_seq` difference 0.00119). Shift remains essential for prior alignment and full-pipeline token mapping. Official oracle sign accuracy is only **27.7%** (wrong-sign 72.3%), following the documented released rank>50% sign-inversion quirk (`rank_half` convention raises it to 45.4%; slot-7 one-hot convention sensitivity to 54.7%).
5. **Custom decoders trained to the official recipe (5 seeds + ablations).** Primary per-micro-pseudobulk OT-paired data: **27,664,198 gene-level rows**, 136,316 sequences, 6,754 batches (batch 4,096), 2,619 trainable parameters, Adam lr=1e-3, 1 epoch, asymmetric MSE α=50, bounded exponential output. Per-slot caps 26/26/27/27 fill to cap with treated replacement (696/1,286 = 54.1% conditions; median 26/min 2/max 86 PBs; after caps 32,386/136,316 = 23.76% sequence slots duplicate a treated PB index), yielding slot row fractions **24.53% / 24.53% / 25.47% / 25.47%** (official BN 24.56 / 24.53 / 25.57 / 25.33; row budget 98.9% of 27,967,488 only under batch 4,096, 1 epoch, no accumulation; released BN stats are momentum-0.1 EMA). Primary slab uses `zero_policy="up"`: **3,323,586 / 27,664,198 rows (12.01%) have exact-zero target, all labeled `is_up=1` with target 0** (slot 0: 2,075,686 / 6,785,558 = 30.59% zeros; slot 1 6.11%, slot 2 4.10%, slot 7 7.72%), with zero rows at the tail of the up list inflating row-weighted `N_up` (632→797) and `is_up` (0.432→0.500) and diluting `target_abs_mean` (0.114→0.100). Drop policy retains **24,340,612 rows** and slot-0 share **19.35%** (not ~21%). Evaluation uses `zero_policy="drop"` with only **5 / 163,086 eval DE-mask gene rows = 0.0031%** zero deltas (all `unseen_pert_cell`), so train-up vs eval-drop is a stated mismatch. All 5 α=50 seeds (final loss 0.00970 ± 0.00057, ~82 s train/seed on CPU), 5 α=1 seeds (loss 0.00354 ± 0.00004; symmetric objective), 3 zero-drop α=50 ablation seeds (24,340,612 rows, 5,943 steps; loss 0.01092 ± 0.00079, ~88 s train/seed; results §6.2), and 5 condition-mean 1-epoch diagnostic seeds (1,043,932 rows; loss 0.01386 ± 0.00951, ~4 s train/seed) saved as HF-compatible `config.json` + `model.safetensors` (keys identical to official) + train-only `mean_delta_global.json`.
6. **Decoder-only oracle comparison (official vs primary custom α=50, seed-averaged over 5 seeds).** Official shifted-protocol vs custom clean-protocol on all 3 held-out splits:
   - **Residual fidelity:** custom α=50 `r_res` **0.9469 / 0.9537 / 0.8609** vs official **0.4955 / 0.4804 / 0.3577** (official−custom −0.451 / −0.473 / −0.503, 95% bootstrap CIs exclude 0); sign accuracy **84.0 / 82.7 / 67.9%** vs **28.2 / 20.0 / 25.6%**; residual Spearman **0.972 / 0.967 / 0.816** vs **0.222 / −0.021 / 0.127**.
   - **Continuous expression reconstruction and baselines:** custom α=50 improves full-vocab `R²` (0.9713 / 0.9756 / 0.9736 vs 0.9685 / 0.9746 / 0.9704; paired diffs exclude 0), sequence-gene `R²` (0.7817 / 0.9613 / 0.7906 vs 0.6434 / 0.8704 / 0.6525; all CIs exclude 0), top-100 `R²` (0.9234 / 0.9244 / 0.9346 vs 0.9035 / 0.9134 / 0.9166), and sequence RMSE (0.0406 / 0.0398 / 0.0396 vs 0.0660 / 0.0664 / 0.0632); overprediction ratio is closer to 1 (0.83 / 0.68 / 0.67 vs 0.30 / 0.19 / 0.34). No-decoder baselines on the same held-out sequences/masks: `x_base` only `R²_full` 0.9614 / 0.9729 / 0.9636, `R²_seq` 0.6576 / 0.8671 / 0.6934, top-100 `R²` 0.8316 / 0.8918 / 0.8530, RMSE seq 0.0852 / 0.0782 / 0.0772. Official beats `x_base` significantly on full-vocab and top-100 R² (paired CIs positive all splits), but official sequence COD trails `x_base` point-wise on `unseen_drug` (0.6434<0.6576) and `unseen_pert_cell` (0.6525<0.6934), with paired CIs spanning 0 (MoA 0.8704 vs 0.8671 also spans 0). Split-mean-profile baseline is weak (`R²_full` 0.7587 / 0.7619 / 0.7587); the transductive split-mean-delta-on-control baseline has `R²_seq` 0.6720 / 0.8847 / 0.7022 (beats official all splits) and `R²_full` 0.9780 on `unseen_moa`, slightly beating both official (0.9746) and custom (0.9756) (N=12, one drug; in-sample transductive oracle-style baseline, caveat). Custom α=50 beats `x_base` significantly on all three expression metrics and all splits (paired CIs exclude 0; `R²_seq` +0.1241 / +0.0942 / +0.0972; `R²_full` +0.0098 / +0.0027 / +0.0100; top-100 `R²` +0.0918 / +0.0326 / +0.0817). Official is not uniformly better than custom on every paired metric: signed `bias_full` official−custom is negative with CI excluding 0 on all splits (−0.000122 / −0.000037 / −0.000042; both biases tiny, absolute bias mixed) and `frac_overpred` is lower for official because it systematically under-scales (0.028 / 0.004 / 0.088 vs 0.298 / 0.256 / 0.197); these are not evidence of better reconstruction or calibration.
   - **Ablations:** α=1 reduces overprediction penalty and yields much larger prediction magnitudes (overpred ratio 3.04 / 3.11 / 2.29), catastrophic negative COD R² on small-variance conditions (R²_seq −7.06 / 0.70 / −0.01), but slightly higher residual correlation/sign accuracy; α=50 improves full-vocab R², top-100 R², RMSE and overprediction ratio, reproducing the direction of the report's asymmetric-loss ablation (Fig. A.10). The zero-drop α=50 ablation (3 seeds; §6.2) shows the training zero policy materially matters: sign accuracy rises to 99.7 / 100.0 / 98.2% and overprediction ratio becomes 1.30 / 1.18 / 1.06, while residual r is 0.932 / 0.935 / 0.928, `R²_full`/top-100 R² are essentially unchanged, and sequence COD collapses on `unseen_drug` to 0.0535 (seed means −0.068 / 0.150 / 0.079; primary up 0.7817; drop−up −0.728 [−1.307, −0.301]) while MoA 0.9618 (CI spans 0 vs up) and pert-cell 0.8010 (CI spans 0) stay similar; RMSE seq is slightly worse overall (+0.0026 [+0.0022, +0.0031]). Evaluation drop footprint is negligible (0.0031%), so this is training-policy sensitivity; zero→up remains primary for calibrated magnitude/stable COD, with its zero-inflation distortion documented. Condition-mean 1-epoch diagnostic is surprisingly competitive on condition-mean evaluation targets (`r_res` 0.929 / 0.947 / 0.918, sign 87.6–89.8%, overpred 0.36–0.49) because its training target granularity matches evaluation; primary per-PB remains the protocol-faithful §M.2.2 choice. Multi-seed variance is notable (e.g., α=50 sign-accuracy seed SD 0.13/0.15 on unseen_drug/unseen_pert_cell), so seed-averaged means + per-seed differences are reported.
7. **Split-tier, effective-unit and pairing caveats.** `unseen_drug` and `unseen_moa` are **`eqm6_partial`** (partially constrained via decoder vocab + Eq. M.6 inversion) and `unseen_pert_cell` is **`proxy`** (deterministic entity-disjoint local holdout). Effective perturbation units are much smaller than condition counts: `unseen_drug` N=780 = 65 drugs × 3 cell lines × 4 doses; `unseen_moa` N=12 = **one compound (Lapatinib, one MoA) × 3 cell lines × 4 doses** (not 12 independent MoAs); `unseen_pert_cell` N=164 = 41 cell–drug pairs × 4 doses. The condition-level bootstrap ignores this clustering; a cluster-aware bootstrap sensitivity (65 drug clusters / 1 degenerate MoA cluster / 41 pair clusters) is included in `reports/results/sciplex_cluster_bootstrap_sensitivity.{csv,json}` and preserves the key directions (with the single-cluster `unseen_moa` explicitly non-informative). The released decoder was trained on Google's private partition and may have seen some entities/conditions; official-vs-custom differences are diagnostic on shared held-out data, not a definitive fairness claim. Chemical conditions are compound × dose × cell line (A549/K562/MCF7); no LLM generation was run.
8. **All artifacts are reproducible.** Large data/artifacts are outside git under `/home/bioarmbox/stuff/cellgemma-decoders-work/sciplex/{raw,prepared,decoder,outputs}`; lightweight reports/results and figures are committed under `reports/` (including baselines, zero-drop ablation, cluster-bootstrap sensitivity, and audit-correction summary).

---

## 1. Environment, provenance, and commands

### 1.1 Versions and hardware

- `uv 0.14.0`, Python 3.12.3, aarch64 Linux (Jetson Orin; 12 cores, 61 GB unified memory); CPU-only decoder training/evaluation in this workstream (no GPU contention with the concurrent llama.cpp generation).
- Packages (`uv sync --extra dev`, `.venv`): `torch 2.16.0`, `numpy 2.5.5`, `scipy 1.18.1`, `pandas 3.1.2`, `pyarrow 27.0.0`, `scikit-learn 1.10.0`, `anndata 0.13.5`, `h5py 3.16.0`, `safetensors 0.8.0`, `pytest 9.2.0`, `ruff 0.17.8`, `matplotlib 3.11.2`. Details in `reports/results/sciplex_environment_versions.json`.
- Read-only inputs (never modified; `PYTHONDONTWRITEBYTECODE=1` used): `/home/bioarmbox/stuff/cellgemma-reproduction` commit `78083b1141a4c755b004719743bd5495bda8b6f6`, split manifest sha256 `e6a45297e6322fc3649ea655ded5b42349213e2f43cc7da3d1257ac87a5b0244`; `/home/bioarmbox/models/cellgemma/weights` (local `google/cellgemma-e4b` snapshot incl. `decoders/sciplex/`).
- No `pip`/conda, no LLM inference/generation; no edits to `main`, other worktrees, reproduction repo, or model snapshot.

### 1.2 Raw data provenance

Downloaded with `cellgemma_benchmark.data.download --datasets sciplex3` into `../cellgemma-decoders-work/sciplex/raw/sciplex3/` (**451 s**, 3.18 GB):

| File | Bytes | SHA-256 |
|---|---:|---|
| `GSM4150378_sciPlex3_A549_MCF7_K562_screen_UMI.count.matrix.gz` | 3,096,224,606 | `7d632716aa6ed0fc1780996003d0abc440ff78340609bceaaa4c8ade9345d00a` |
| `GSM4150378_sciPlex3_pData.txt.gz` | 84,673,357 | `860ba5c21846e2cfe97c39c805895982ef9db4b108cdf8b841a4a91be65024c2` |
| `GSM4150378_sciPlex3_A549_MCF7_K562_screen_cell.annotations.txt.gz` | 2,770,264 | `5db11591747a49f07ceb90a070971d60816591911f1022171adba7d8d032f379` |
| `GSM4150378_sciPlex3_A549_MCF7_K562_screen_gene.annotations.txt.gz` | 806,168 | `fbe43028cfb75dc5ebf383cbbbb100da6b51e7be8e2e74f6354f7c59b9fda7c2` |

Raw GEO files map 18,947/18,947 official decoder genes. Filtered to A549/K562/MCF7: 762,795 cells; 17,578 vehicle cells; 745,184 treated cells in 2,254 groups with ≥20 cells (2,242 routed: 1,286 train + 956 eval; 12 routed `excluded`).

### 1.3 Commands (reproducible; also see README)

```bash
cd /home/bioarmbox/stuff/cellgemma-decoders-sciplex
uv sync --extra dev
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH=/home/bioarmbox/stuff/cellgemma-reproduction
SW=/home/bioarmbox/stuff/cellgemma-decoders-work/sciplex
MODEL=/home/bioarmbox/models/cellgemma/weights

# Stage 1: download / prepare / alignment / baseline parity
.venv/bin/python -m cellgemma_benchmark.data.download --datasets sciplex3 --out-dir $SW/raw
.venv/bin/python -m cellgemma_benchmark.data.prepare_all --raw-dir $SW/raw \
  --prepared-dir $SW/prepared --datasets sciplex3 --model $MODEL --m-samples 16
.venv/bin/python -m splits.verify_inversion --prepared-dir $SW/prepared --datasets sciplex3 \
  --model $MODEL --out-json $SW/outputs/alignment_sciplex.json
.venv/bin/python -m models.template_model --data-dir $SW/prepared \
  --output-dir $SW/outputs/mean_shift --strategy mean_shift
.venv/bin/python -m recipes.score_predictions --data-dir $SW/prepared \
  --pred-dir $SW/outputs/mean_shift --model-name MeanShift \
  --out-json $SW/outputs/mean_shift/leaderboard.json \
  --out-md $SW/outputs/mean_shift/leaderboard.md
.venv/bin/python scripts/check_sciplex_baseline_parity.py \
  --leaderboard $SW/outputs/mean_shift/leaderboard.json \
  --out-json $SW/outputs/baseline_parity_sciplex.json

# Stage 2: ground-truth extraction / verification / DE masks
.venv/bin/python -m cellgemma_decoders.extract_sciplex --raw-dir $SW/raw/sciplex3 \
  --out-dir $SW/prepared/sciplex_decoder --prepared-dir $SW/prepared --model $MODEL
.venv/bin/python scripts/verify_sciplex_export.py --prepared-dir $SW/prepared \
  --work-dir $SW/prepared/sciplex_decoder --out-json $SW/outputs/verification_sciplex.json
.venv/bin/python -m cellgemma_decoders.de_sciplex --work-dir $SW/prepared/sciplex_decoder --workers 8

# Stage 3: official decoder sanity gate / audits
.venv/bin/python scripts/sanity_gate_official_sciplex.py --prepared-dir $SW/prepared \
  --work-dir $SW/prepared/sciplex_decoder --out-json $SW/outputs/sanity_gate_sciplex.json
.venv/bin/python scripts/build_sciplex_audit_artifacts.py --repo . --work-dir $SW \
  --out-dir $SW/outputs/audit

# Stage 4: training slabs + seeds (primary + ablations)
.venv/bin/python -m cellgemma_decoders.training_data_sciplex --work-dir $SW/prepared/sciplex_decoder \
  --out-dir $SW/decoder/sciplex_train_data/per_pb_ot_cap26_27_up \
  --mode per_pb --sample-cap 27 --sample-caps "0:26,1:26,2:27,7:27" --pairing-method ot --zero-policy up
.venv/bin/python -m cellgemma_decoders.training_data_sciplex --work-dir $SW/prepared/sciplex_decoder \
  --out-dir $SW/decoder/sciplex_train_data/condition_mean_up --mode condition_mean --zero-policy up
# zero-drop ablation slab (same OT pairing cache/caps; 24,340,612 rows)
.venv/bin/python -m cellgemma_decoders.training_data_sciplex --work-dir $SW/prepared/sciplex_decoder \
  --out-dir $SW/decoder/sciplex_train_data/per_pb_ot_cap26_27_drop --mode per_pb \
  --sample-cap 27 --sample-caps "0:26,1:26,2:27,7:27" --pairing-method ot \
  --pairing-cache $SW/prepared/sciplex_decoder/train_pairing_ot_cap27.npz --zero-policy drop
# seeds 0-4: asym_a50_per_pb (alpha=50), asym_a1_per_pb (alpha=1), condmean_a50 (alpha=50)
# seeds 0-2: zerodrop_a50_per_pb on per_pb_ot_cap26_27_drop (alpha=50)

# Stage 5: consolidated oracle evaluation + baselines + aggregation + report artifacts
.venv/bin/python scripts/run_final_evaluation_sciplex.py --prepared-dir $SW/prepared \
  --work-dir $SW/prepared/sciplex_decoder --decoder-root $SW/decoder/sciplex_custom \
  --out-dir $SW/outputs/final_eval --device cpu --include-slot-diagnostics
.venv/bin/python scripts/evaluate_sciplex_baselines.py --prepared-dir $SW/prepared \
  --work-dir $SW/prepared/sciplex_decoder --out-dir $SW/outputs/final_eval
.venv/bin/python scripts/aggregate_sciplex_results.py --eval-dir $SW/outputs/final_eval \
  --decoder-root $SW/decoder/sciplex_custom --work-dir $SW --out-dir $SW/outputs/final_eval
.venv/bin/python scripts/cluster_bootstrap_sciplex.py \
  --eval-primary $SW/outputs/final_eval/per_condition_metrics_primary.parquet \
  --baselines-per-condition $SW/outputs/final_eval/baselines_per_condition.parquet \
  --out-csv $SW/outputs/final_eval/cluster_bootstrap_sensitivity.csv \
  --out-json $SW/outputs/final_eval/cluster_bootstrap_sensitivity.json
.venv/bin/python scripts/collect_sciplex_report_artifacts.py --repo . --work-dir $SW
.venv/bin/python scripts/summarize_sciplex_results.py --results-dir reports/results \
  --out-json $SW/outputs/report_summary.json
cp $SW/outputs/report_summary.json reports/results/sciplex_report_summary.json
```

---

## 2. Prepared bundles, split/prior alignment, and baseline parity

`prepare_all --datasets sciplex3 --m-samples 16` took **1,328 s** (builder loader 383 s), producing `prepared/sciplex3/{unseen_drug,unseen_moa,unseen_pert_cell}/` with exact counts:

| Split | Tier | N conditions | cells (pert) | PBs (pert) | prior mode / task slot | prior vs HF global shifted `r` | eval mean vs HF `r` | cosine / rel L2 |
|---|---|---:|---:|---:|---|---:|---:|---|
| `unseen_drug` | `eqm6_partial` | 780 | 263,851 | 26,027 | cell / slot 2 | 0.8118 | 0.7511 | 0.8115 / 0.7724 |
| `unseen_moa` | `eqm6_partial` | 12 | 3,360 | 331 | cell / slot 2 | 0.8118 | 0.1871 | 0.8115 / 0.7724 |
| `unseen_pert_cell` | `proxy` | 164 | 62,237 | 6,147 | pert / slot 1 | 0.7686 | 0.6592 | 0.7684 / 0.8085 |

(Unshifted `r(prior, HF global)` = 0.0083 for `unseen_drug`/`unseen_moa`, 0.0046 for `unseen_pert_cell`.) `verify_inversion` output in `reports/results/alignment_sciplex.json`. **Reproduction-column** baseline/scorer parity is **passed** in `reports/results/sciplex_baseline_parity.json` (checks only n, prior columns, and `cg_pop`=`ms_paired` within tolerance 0.004; it does not assert Paper MS/CG/UB parity, and `ub_hvf` on `unseen_moa` is 0.7797 vs Paper UB 0.825, −0.045):

| Split | n | `ms_raw` / Prior Δ (expected) | bundle Prior Pop (expected) | bundle Prior Pair (expected) | `ub_hvf` / Paper UB |
|---|---:|---|---|---|---|
| `unseen_drug` | 780 | 0.15604 (0.156) | 0.0708 (0.071) | 0.1588 (0.159) | 0.8174 / 0.818 |
| `unseen_moa` | 12 | 0.12682 (0.128) | 0.0454 (0.047) | 0.1253 (0.127) | 0.7797 / 0.825 |
| `unseen_pert_cell` | 164 | 0.10900 (0.109) | 0.0691 (0.069) | 0.1169 (0.117) | 0.8215 / 0.814 |

---

## 3. Ground-truth extraction, DE masks, and leakage audit

### 3.1 Exact builder reproduction

`extract_sciplex` imports the reproduction builder read-only (`_load_sciplex3_from_geo`, `_compute_train_prior_tables`, `_select_prior_delta`, `make_micro_pseudobulks`, `disjoint_control_split`, `CellGemmaSplitRouter`) and reproduces `build_sciplex3` (`k=10`, `S=1,063`, random micro-pseudobulks, mouse/compound filtering, nM→uM dose normalization, per-cell-line disjoint vehicle halves, compound metadata from the router manifest). This matches the reproduction builder exactly but differs from the paper's described PCA-space balanced k-means micro-pseudobulking; the exact Google preprocessing is unpublished. Exported under `prepared/sciplex_decoder/` (5.4 GB):

- `train_pbs.f32` (40,702 × 18,947), `eval_pbs.f32` (32,505 × 18,947), `control_pbs_all.f32` (1,756 × 18,947; A549 585, K562 393, MCF7 778; halves A 877 / B 879).
- `train_conditions.parquet` (1,286 conditions: 412,702 cells; 424 A549 / 436 K562 / 426 MCF7; 121 unique compounds/dose×cell-line conditions), `eval_conditions.parquet` (956 conditions: 329,448 cells; 780 cell-prior cell-line conditions + 164 pert-prior; 3 split sets).
- `priors.npz` (`delta_cell` 3×18,947, `delta_pert` 121×18,947 keyed by `prior_pert_key`, `delta_global` 18,947), `prior_names.json`, `control_split.npz`, `genes.json` (clean unshifted uppercase vocabulary, 18,947 genes), `metadata.json` (hashes, counts, verification, leakage).

Verification against prepared bundles (`reports/results/sciplex_verification.json`): **max abs diff 0.0** for `true_treated_mean`, `true_ctrl_mean`, `prior_delta`, `sampled_ctrls` and `sampled_baselines` in all three splits (M=16); condition counts, PB counts, dose, and perturbation text match. Wall time 441 s (PB generation 68 s; most of remaining time raw matrix loading/hashing).

### 3.2 DE selection (Table M.4) and row-weighted scale check

Table M.4 threshold: **Wilcoxon |z| ≥ 3.7**, two-sided tie-corrected asymptotic Mann–Whitney U on the condition's treated micro-pseudobulks vs the matched per-cell-line control half (train: half A; eval: half B), using the reproduction builder's `_fast_wilcoxon_abs_z` statistic; `de_sciplex` took 285 s with 8 workers. DE compares against the full per-cell-line control-half pool (not a capped/matched Google implementation); exact Google DE is unpublished. Selected-gene counts: train min 3 / median 38 / mean 202.94 / max 4,666; eval min 4 / median 49 / mean 170.59 / max 4,329 (unseen_drug mean 166.3/median 49; unseen_moa mean 49.0; unseen_pert_cell mean 199.9). The reduced masks are strongly right-skewed; row-weighted sequence lengths are what the released decoder BN tracks. Our per-PB training slab (described §5) has row-weighted feature means vs released `sciplex` BN (released BN stats are momentum-0.1 EMA, not exact population moments; row budget / `num_batches_tracked` inference assumes batch 4,096, 1 epoch, no accumulation):

| Feature | Our train slab (27.66M rows) | Released sciplex BN |
|---|---:|---:|
| `is_up` | 0.4998 | 0.5782 |
| `rank` mean (var) | 419.9 (264,476) | 584.4 (474,322) |
| `N_up` mean (var) | 797.0 (542,787) | 1,134.8 (915,434) |
| `N_down` mean (var) | 828.6 (658,962) | 1,044.6 (1,171,970) |
| slots 0 / 1 / 2 / 7 row fractions | 24.53 / 24.53 / 25.47 / 25.47% | 24.56 / 24.53 / 25.57 / 25.33% |
| `x_base` mean (var) | 0.1569 (0.0868) | 0.1482 (0.0623) |
| target mean / abs mean | +0.0083 / 0.1001 | — |

The exact Google DE/pseudobulk implementation and its private training conditions are unpublished; our statistic is validated against the reproduction builder (top-20 set match 780/780, 12/12, 164/164; exact order 779/780, 12/12, 164/164), and the residual BN mismatch is documented rather than forced. Table A.2's “Unfiltered (Bypassed)” is implemented as no condition-level activity filtering; builder rule ≥2 PBs/≥20 cells is kept.

### 3.3 Leakage audit (`reports/results/sciplex_leakage_audit.json`)

- Train/eval condition IDs disjoint (1,286 vs 956); `(cell line, drug)` and `(cell line, drug, dose)` overlaps **0**; route-level `verify_no_split_leakage` violations 0.
- Treated cell-index masks disjoint: train 412,702 cells / eval 329,448 cells; vehicle controls 17,578 cells disjoint; control halves A/B disjoint.
- Priors computed exclusively from train conditions vs train control half A; eval half B used only for evaluation and DE. Pairing cache `train_pairing_ot_cap27.npz` (1,286 conditions; control indices) audited: **all control indices lie in train half A** (per cell line); all condition IDs exist in train. 696/1,286 (54.1%) train conditions have <27 PBs (median 26, min 2, max 86; 624 have <26) and are filled to cap 27 with treated replacement; after per-slot caps 26/26/27/27, 32,386/136,316 (23.76%) sequence slots repeat a treated PB index (control indices remain distinct). The row-budget/slot-mixture match is therefore a heuristic, not a verified Google sampling protocol.
- `de_train`/`de_eval` condition-ID order matches train/eval tables; no eval condition in train.
- All eval bundles and extracted arrays are read-only during custom training; training slab builder reads only train files + train half-A pairing cache.

---

## 4. Official decoder audit and oracle sanity gate

### 4.1 Released `sciplex` decoder contract (+1 shift)

`config.json`: `{"input_dim": 12, "hidden_dims": [32, 32, 32]}`; our `ExpressionDecoder` state-dict key set equals official **18 keys** (`bn0.*` and `mlp.0.*` duplicate shared BatchNorm aliases; 2,619 unique trainable params; 2,699 state-dict elements). The released `mean_delta_global.json` has 18,947 keys; its values align to **shifted** clean expression vectors: `shift(v)[j] = v[j+1]` for `j=0..G-2`, `shift(v)[G-1]=0` (no wraparound). `verify_inversion` gives r=0.8118 shifted vs 0.0083 unshifted; we verified this directly in `mean_delta_global` and reproduction `shift_sciplex_input_vector` / `reconstruct_expression(sciplex_shift=True)`. For oracle evaluation we apply the coordinated shift to the official decoder (model token slot `j` ↔ clean gene `j+1`; clean gene 0 omitted; predictions mapped back to clean indices); custom decoders train/evaluate in clean order (no shift). Because the MLP has no gene-specific parameters, shifted vs unshifted oracle metrics are nearly equal, but not mathematically invariant: they differ by at most **1.45×10⁻⁶** (`sign_acc`) / **1.22×10⁻⁶** (`R²_seq`) / **1.05×10⁻⁶** (top-100 `R²`), because the shifted protocol omits clean gene 0 (`TSPAN6`), which is selected as DE in 2/956 eval conditions (`sciplex3|A549|AT9283|10`, `sciplex3|K562|Dasatinib|0.1`; max per-condition `R²_seq` difference 0.00119). Shift remains essential for the released prior and generated-token mapping (full pipeline). The released BN running statistics are momentum-0.1 EMA, not exact population moments; `num_batches_tracked=6828` implies ≈27.97M rows only under batch 4,096, 1 epoch and no gradient accumulation.

### 4.2 Sanity gate vs report Fig. A.4 (`r=0.92`, `R²=0.84`; in Fig. A.4 R² ≈ Pearson r²)

`scripts/sanity_gate_official_sciplex.py` on all 956 held-out conditions with split-appropriate slots, condition-level ground truth and Table M.4 mask:

| Split | N | `r` full | `R²` full | `r` seq | `R²` seq | top-100 `r` | top-100 `R²` | `r_res` | sign acc | overpred | RMSE seq |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `unseen_drug` | 780 | 0.9841 | 0.9685 | 0.9547 | 0.6434 | 0.9569 | 0.9035 | 0.4955 | 0.2825 | 0.2974 | 0.0660 |
| `unseen_moa` | 12 | 0.9873 | 0.9746 | 0.9763 | 0.8704 | 0.9646 | 0.9134 | 0.4804 | 0.1998 | 0.1925 | 0.0664 |
| `unseen_pert_cell` | 164 | 0.9852 | 0.9704 | 0.9500 | 0.6525 | 0.9614 | 0.9166 | 0.3577 | 0.2555 | 0.3441 | 0.0632 |
| **All** | **956** | **0.9843** | **0.9689** | **0.9542** | **0.6478** | **0.9578** | **0.9059** | **0.4716** | **0.2768** | **0.3041** | **0.0656** |
| *Fig. A.4 SciPlex target* | — | — | — | — | — | *0.92* | *0.84* | — | — | — | — |

Unshifted official protocol differs from shifted by at most 1.45×10⁻⁶ (`sign_acc`) / 1.22×10⁻⁶ (`R²_seq`) (clean gene 0 omitted in 2 conditions; see §4.1). Convention sensitivity (overall `r_res` / sign acc): base shifted 0.4716 / 0.2768; 1-based rank 0.4081 / 0.2617; `is_up ±1` −0.2276 / 0.2047; rank×0.5 0.5746 / 0.4544; slot-0 one-hot 0.8129 / 0.4030; slot-7 one-hot 0.8946 / 0.5466. Official oracle wrong-sign 72.3% follows the documented released rank>50% sign-inversion quirk. **Sanity gate verdict: target met on full-vocabulary/top-100 only, with caveats** — full-vocabulary and top-100-|Δ| definitions meet/exceed Fig. A.4 target r and R² (top-100 r 0.958, R² 0.906; full r 0.984, R² 0.969); sequence-only `r=0.954` exceeds r target but COD `R²=0.648` is below both 0.84 target and the no-decoder `x_base` baseline point estimate on `unseen_drug`/`unseen_pert_cell` (paired CIs span 0; §4.3); released sign pathology is faithfully preserved; exact Google scatter/sequence construction is unpublished and our BN feature distribution differs as tabulated above. No mismatch blocks custom training on the same extracted data, but exact Fig. A.4 replication is not claimed.

### 4.3 No-decoder baselines (same held-out sequences/masks)

`scripts/evaluate_sciplex_baselines.py` evaluates four no-decoder baselines on the identical condition-level ground truth, Table M.4 mask, split-appropriate slots and `zero_policy="drop"` (`reports/results/sciplex_baselines_metrics.{csv,json}`, rows also in `sciplex_oracle_metrics_primary.*`):

| Split | Baseline | `R²_full` | `R²_seq` | top-100 `R²` | RMSE seq |
|---|---|---:|---:|---:|---:|
| `unseen_drug` | `x_base` only | 0.9614 | 0.6576 | 0.8316 | 0.0852 |
| `unseen_moa` | `x_base` only | 0.9729 | 0.8671 | 0.8918 | 0.0782 |
| `unseen_pert_cell` | `x_base` only | 0.9636 | 0.6934 | 0.8530 | 0.0772 |
| `unseen_drug` | split-mean profile | 0.7587 | 0.5445 | 0.4377 | 0.1553 |
| `unseen_moa` | split-mean profile | 0.7619 | 0.7853 | 0.4594 | 0.1454 |
| `unseen_pert_cell` | split-mean profile | 0.7587 | 0.5867 | 0.4412 | 0.1429 |
| `unseen_drug` | split-mean delta on ctrl | 0.9622 | 0.6720 | 0.8282 | 0.0890 |
| `unseen_moa` | split-mean delta on ctrl | 0.9780 | 0.8847 | 0.9173 | 0.0734 |
| `unseen_pert_cell` | split-mean delta on ctrl | 0.9673 | 0.7022 | 0.8480 | 0.0773 |
| `unseen_drug` | `ctrl_only` | 0.9606 | 0.6474 | 0.8190 | 0.0929 |
| `unseen_moa` | `ctrl_only` | 0.9745 | 0.8459 | 0.8883 | 0.0869 |
| `unseen_pert_cell` | `ctrl_only` | 0.9658 | 0.6700 | 0.8385 | 0.0839 |

`x_base` uses the train-only prior (`max(0, true_ctrl_mean + prior_delta)`); `split_mean_profile` and `split_mean_delta_on_ctrl = max(0, true_ctrl_mean + split mean(true_treated − true_ctrl))` are in-sample/transductive oracle-style split baselines; `ctrl_only` is the condition's true control profile. Paired comparisons vs `x_base` (`reports/results/sciplex_baseline_paired_diff_vs_xbase.{csv,json}`, variant−baseline, 5,000 bootstrap resamples) show: **official** beats `x_base` on `R²_full` (drug/MoA/pert +0.0070 [+0.0056,+0.0086] / +0.0017 [+0.0001,+0.0049] / +0.0068 [+0.0035,+0.0110]) and top-100 `R²` (+0.0719 / +0.0216 / +0.0637, CIs positive), but official sequence COD trails `x_base` point-wise on `unseen_drug` (−0.0142 [−0.0433,+0.0105]) and `unseen_pert_cell` (−0.0408 [−0.1036,+0.0045]), with all three `R²_seq` CIs spanning 0 (MoA +0.0032 [−0.0421,+0.0398]). **Custom α=50** beats `x_base` significantly on all three expression metrics and all splits (`R²_seq` +0.1241 [+0.0364,+0.2015] / +0.0942 [+0.0366,+0.1640] / +0.0972 [+0.0328,+0.1517]; `R²_full` +0.0098 [+0.0080,+0.0120] / +0.0027 [+0.0005,+0.0068] / +0.0100 [+0.0057,+0.0154]; top-100 `R²` +0.0918 [+0.0781,+0.1065] / +0.0326 [+0.0066,+0.0762] / +0.0817 [+0.0529,+0.1162]; RMSE seq −0.0447 / −0.0383 / −0.0376; CIs exclude 0). Condition-mean `cm1` also beats `x_base` significantly on all three R² metrics/splits. The transductive split-mean-delta baseline exceeds official `R²_seq` on all 3 splits (0.672 vs 0.643; 0.885 vs 0.870; 0.702 vs 0.653) and slightly exceeds both decoders on `unseen_moa` full `R²` (0.9780; N=12, single drug; transductive caveat). Cluster-aware bootstrap sensitivity (drug/pair clustering; `sciplex_cluster_bootstrap_sensitivity.*`) preserves these signs (MoA single cluster is degenerate).

---

## 5. Custom `ExpressionDecoder` training

### 5.1 Primary training slab and ablation slab

Primary per-PB OT-paired (`§M.2.2`) slab: for each of the 1,286 training conditions, deterministic OT pairing (`PCA-50` Gram-matrix embedding, squared Euclidean cost, `ε=0.05·mean(C)`, log-domain Sinkhorn 200 iters, linear sum assignment) between treated micro-pseudobulks and controls sampled from train half A of the same cell line; cap max 27 pairs per condition (fill with treated replacement when fewer PBs: 696/1,286 = 54.1% conditions, median 26 PBs, min 2, max 86; 32,386/136,316 = 23.76% sequence slots duplicate a treated PB index after caps), then per-slot caps **0:26, 1:26, 2:27, 7:27** (calibrated to released BN slot mixture and row budget; documented above; heuristic, not verified Google sampling). Residuals `δ = y_pert,pb − max(0, x_ctrl,pb + Δ̄_slot)`; DE mask Table M.4.

**Zero→up policy distortion:** primary slab uses `zero_policy="up"` (δ≥0 assigned up, including exact zeros; Eq. M.8 leaves zeros undefined). In the primary slab **3,323,586 / 27,664,198 rows (12.01%) have exact-zero target and `is_up=1` with target 0**; slot 0 is **2,075,686 / 6,785,558 = 30.59% exact zeros** (slot 1 6.11%, slot 2 4.10%, slot 7 7.72%). Those zeros are placed at the tail of the up-ranked list (tie-break gene index), increasing row-weighted `N_up` mean from 632.1 (drop) to 797.0 (up), shifting `is_up` fraction from 0.432 to 0.500 and rank mean from 384.4 to 419.9, diluting `target_abs_mean` from 0.1137 to 0.1001 and lowering `x_base_mean` from 0.1783 to 0.1569. Under `zero_policy="drop"` the slab retains **24,340,612 rows** and slot-0 share **19.35%** (slot fractions 19.35 / 26.17 / 27.76 / 26.72% — not the earlier ~21% vs 25% estimate). Evaluation defaults to `zero_policy="drop"` (only **5 / 163,086 eval DE-mask gene rows = 0.0031%** exact-zero deltas, all in `unseen_pert_cell`), so the primary train-up vs eval-drop policy mismatch is stated explicitly. A **zero-drop α=50 ablation** was built with the same OT pairing cache/caps (24,340,612 rows, 5,943 steps) and trained for 3 seeds on CPU; results are in §6.2 and `sciplex_ablation_zerodrop_vs_zeroup.*`.

Condition-mean diagnostic: one sequence per condition-slot from float64 condition means vs train control half A mean; 1,043,932 rows (slot row fractions 0.25 each). It is **not** a slot-1 collapse: all 121 train prior perturbation keys cover 4–12 conditions (median 12), and only 18/1,043,932 rows have exact-zero targets (17 in slot 1, 1 in slot 7).

| Variant | Data dir | Rows | Steps | Seeds | Final loss (mean ± SD) | Train wall (s, mean) | Total wall/run (s) |
|---|---|---:|---:|---:|---|---:|---:|
| **Primary α=50 per-PB** (`asym_a50`) | `per_pb_ot_cap26_27_up` | 27,664,198 | 6,754 | 0–4 | 0.009703 ± 0.000568 | 81.8 | 94.0 |
| Symmetric α=1 per-PB (`asym_a1`) | same | 27,664,198 | 6,754 | 0–4 | 0.003543 ± 0.000041 (symmetric objective) | 81.3 | 93.3 |
| Zero-drop α=50 per-PB ablation (`zerodrop_a50`) | `per_pb_ot_cap26_27_drop` | 24,340,612 | 5,943 | 0–2 | 0.010917 ± 0.000787 | 87.7 | 98.6 |
| Condition-mean 1 epoch (`condmean_a50`) | `condition_mean_up` | 1,043,932 | 255 | 0–4 | 0.01386 ± 0.00951 | 3.6 | 13.7 |

- Architecture exact: `BatchNorm1d(13) → 3×[Linear(32)+ReLU] → Linear(32,1)` + bounded exponential (Eq. M.9); 2,619 trainable params; HF-compatible artifacts (`config.json`, `model.safetensors` keys identical to official, train-only `mean_delta_global.json`, `decoder_metadata.json`, `run_summary.json`, `loss_curve.csv`) under `decoder/sciplex_custom/{asym_a50,asym_a1,zerodrop_a50,condmean_a50}/...`.
- Recipe: asymmetric MSE Eq. M.10 α=50 primary; Adam lr=1e-3; 1 epoch; batch 4,096 gene-level rows; CPU; fixed seeds; no eval data used for selection/normalization/early stopping.
- Feature distribution comparison to official BN is in §3.2 (slot fractions match closely; row-weighted N/rank lower and x_base slightly higher due to DE mask/sequence length mismatch); released BN stats are momentum-0.1 EMA and row-budget inference assumes batch 4,096 / 1 epoch / no accumulation.

---

## 6. Decoder-only oracle comparison (all held-out splits)

All decoders evaluated on the identical held-out condition-level ground truth, Table M.4 mask, train-only bundle priors/baselines, and split-appropriate slots; official uses coordinated `+1` shift, custom uses clean coordinates. Evaluation uses `zero_policy="drop"` (train slab uses `zero_policy="up"`; see §5.1), and only 5/163,086 eval DE-mask gene rows are exact-zero (~0.0031%). Metrics are per-condition means ± SEM and bootstrap 95% CIs across held-out conditions (5,000 resamples); primary/α=1/condition-mean custom values are seed-averaged across 5 seeds, zero-drop ablation across 3 seeds, and official is one fixed checkpoint (per-seed metrics and paired per-seed diffs are in `reports/results/sciplex_*` JSON/CSV). `R²` is COD (`1 − SSE/SST`); `overpred_ratio = mean|δ̂| / mean|δ|`. Condition-level CIs treat conditions as independent; see §0.7/§8.7 for effective-unit/cluster caveats and `sciplex_cluster_bootstrap_sensitivity.*`.

### 6.1 Primary comparison — official vs custom α=50 per-PB (5 seeds)

| Split | Decoder | `r_full` | `R²_full` | `r_seq` | `R²_seq` | top-100 `r` | top-100 `R²` | `r_res` | `r_delta_full` | sign acc | overpred | RMSE seq |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `unseen_drug` (780) | official | 0.9841 | 0.9685 | 0.9547 | 0.6434 | 0.9569 | 0.9035 | 0.4955 | 0.2581 | 0.2825 | 0.297 | 0.0660 |
| | custom a50 | **0.9856** | **0.9713** | **0.9833** | **0.7817** | **0.9662** | **0.9234** | **0.9469** | **0.3149** | **0.8403** | **0.831** | **0.0406** |
| `unseen_moa` (12) | official | 0.9873 | 0.9746 | 0.9763 | 0.8704 | 0.9646 | 0.9134 | 0.4804 | 0.1795 | 0.1998 | 0.193 | 0.0664 |
| | custom a50 | **0.9878** | **0.9756** | **0.9938** | **0.9613** | **0.9695** | **0.9244** | **0.9537** | **0.2198** | **0.8267** | **0.683** | **0.0398** |
| `unseen_pert_cell` (164) | official | 0.9852 | 0.9704 | 0.9500 | 0.6525 | 0.9614 | 0.9166 | 0.3577 | 0.2132 | 0.2555 | 0.344 | 0.0632 |
| | custom a50 | **0.9869** | **0.9736** | **0.9768** | **0.7906** | **0.9704** | **0.9346** | **0.8609** | **0.2814** | **0.6787** | **0.672** | **0.0396** |

**No-decoder baseline rows (same held-out sequences/masks; see §4.3):**

| Split | Baseline | `R²_full` | `R²_seq` | top-100 `R²` | RMSE seq |
|---|---|---:|---:|---:|---:|
| `unseen_drug` | `x_base` only | 0.9614 | 0.6576 | 0.8316 | 0.0852 |
| `unseen_moa` | `x_base` only | 0.9729 | 0.8671 | 0.8918 | 0.0782 |
| `unseen_pert_cell` | `x_base` only | 0.9636 | 0.6934 | 0.8530 | 0.0772 |
| `unseen_drug` | split-mean profile | 0.7587 | 0.5445 | 0.4377 | 0.1553 |
| `unseen_moa` | split-mean profile | 0.7619 | 0.7853 | 0.4594 | 0.1454 |
| `unseen_pert_cell` | split-mean profile | 0.7587 | 0.5867 | 0.4412 | 0.1429 |
| `unseen_drug` | split-mean delta on ctrl | 0.9622 | 0.6720 | 0.8282 | 0.0890 |
| `unseen_moa` | split-mean delta on ctrl | 0.9780 | 0.8847 | 0.9173 | 0.0734 |
| `unseen_pert_cell` | split-mean delta on ctrl | 0.9673 | 0.7022 | 0.8480 | 0.0773 |
| `unseen_drug` | `ctrl_only` | 0.9606 | 0.6474 | 0.8190 | 0.0929 |
| `unseen_moa` | `ctrl_only` | 0.9745 | 0.8459 | 0.8883 | 0.0869 |
| `unseen_pert_cell` | `ctrl_only` | 0.9658 | 0.6700 | 0.8385 | 0.0839 |

Official full/top-100 R² significantly beats `x_base` (paired CIs positive all splits), but official `R²_seq` trails `x_base` point-wise on `unseen_drug` and `unseen_pert_cell` with paired CIs spanning 0; custom α=50 beats `x_base` significantly on all three expression metrics and all splits (detailed paired values in §4.3 and `sciplex_baseline_paired_diff_vs_xbase.*`). Split-mean baselines are in-sample/transductive oracle-style and are reported as reference floors, not deployable baselines; the `unseen_moa` N=12 single-drug caveat applies.

Bootstrap 95% CIs / SEMs for every cell are in `reports/results/sciplex_oracle_metrics_primary.{csv,json}`; representative values:
- a50 `r_res`: 0.9469 ± 0.0015 [0.9440, 0.9496] / 0.9537 ± 0.0061 [0.9416, 0.9646] / 0.8609 ± 0.0158 [0.8299, 0.8903].
- a50 `R²_seq`: 0.7817 ± 0.0500 [0.6755, 0.8699] / 0.9613 ± 0.0161 [0.9271, 0.9863] / 0.7906 ± 0.0524 [0.6778, 0.8817].
- official `r_res`: 0.4955 ± 0.0198 / 0.4804 ± 0.1424 / 0.3577 ± 0.0450.
- official `sign_acc`: 0.2825 ± 0.0062 / 0.1998 ± 0.0420 / 0.2555 ± 0.0139.

**Paired official − custom a50 differences (seed-averaged custom per condition, bootstrap 95% CI, official>custom / custom>official counts):**

| Split | Metric | official − custom a50 [95% CI] | win counts |
|---|---|---:|---:|
| `unseen_drug` | `R²_seq` | −0.1383 [−0.2318, −0.0457] | 71 / 709 |
| | `r_res` | −0.4514 [−0.4914, −0.4130] | 38 / 742 |
| | `r_delta_full` | −0.0568 [−0.0616, −0.0522] | 45 / 735 |
| | `sign_acc` | −0.5578 [−0.5686, −0.5467] | 0 / 780 |
| | `overpred_ratio` | −0.5336 [−0.5603, −0.5090] | 1 / 779 |
| | `RMSE_seq` | +0.0255 [+0.0242, +0.0267] | 711 / 69 (official higher) |
| | `R²_full` | −0.0028 [−0.0034, −0.0023] | 71 / 709 |
| | top-100 `R²` | −0.0200 [−0.0234, −0.0167] | 100 / 640 |
| `unseen_moa` | `R²_seq` | −0.0909 [−0.1949, −0.0226] | 0 / 12 |
| | `r_res` | −0.4733 [−0.7660, −0.2510] | 0 / 12 |
| | `r_delta_full` | −0.0403 [−0.0666, −0.0194] | 0 / 12 |
| | `sign_acc` | −0.6270 [−0.6956, −0.5559] | 0 / 12 |
| | `overpred_ratio` | −0.4901 [−0.7039, −0.3531] | 0 / 12 |
| | `RMSE_seq` | +0.0266 [+0.0178, +0.0348] | 12 / 0 |
| | `R²_full` | −0.0010 [−0.0019, −0.0003] | 0 / 12 |
| | top-100 `R²` | −0.0110 [−0.0193, −0.0039] | 2 / 10 |
| `unseen_pert_cell` | `R²_seq` | −0.1381 [−0.2438, −0.0482] | 6 / 158 |
| | `r_res` | −0.5032 [−0.5751, −0.4339] | 2 / 162 |
| | `r_delta_full` | −0.0682 [−0.0785, −0.0586] | 0 / 164 |
| | `sign_acc` | −0.4232 [−0.4355, −0.4109] | 0 / 164 |
| | `overpred_ratio` | −0.3275 [−0.3594, −0.2982] | 0 / 164 |
| | `RMSE_seq` | +0.0237 [+0.0215, +0.0259] | 158 / 6 |
| | `R²_full` | −0.0032 [−0.0045, −0.0021] | 6 / 158 |
| | top-100 `R²` | −0.0180 [−0.0261, −0.0118] | 10 / 144 |

Full metric set / per-seed diffs: `reports/results/sciplex_paired_diff_official_minus_custom.{csv,json}`; CIs above match the committed CSV. On these extracted sequences, custom α=50 dominates official on residual fidelity, sign accuracy, RMSE/MAE, residual rank correlation, residual/sequence signed bias (official `bias_seq`/`bias_res` are more negative), and continuous-expression metrics; higher RMSE/MAE or wrong-sign counts for official are worse. For those metrics, every paired bootstrap difference in the favorable direction excludes 0. Two exceptions to a blanket “no significant official advantage”: signed `bias_full` official−custom is negative with CI excluding 0 on all splits (means −0.000122 [−0.000142, −0.000105] / −0.000037 / −0.000042; both signed biases are tiny ~10⁻⁴ and absolute bias is mixed), and `frac_overpred` is lower for official (0.028 / 0.004 / 0.088 vs α=50 0.298 / 0.256 / 0.197; CIs exclude 0) because official systematically under-scales (overprediction ratios 0.19–0.30), not because it is better calibrated. `n_seq_genes` differs on `unseen_drug` by −0.0026 (CI touches 0) only because the shifted official protocol omits clean gene 0 in 2 conditions (§4.1).

### 6.2 Ablations: α=1 vs α=50; condition-mean diagnostic

Absolute metrics (seed-averaged):

| Split | Decoder | `R²_full` | `R²_seq` | `r_res` | `r_delta_full` | sign acc | overpred | RMSE seq |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `unseen_drug` | official | 0.9685 | 0.6434 | 0.4955 | 0.2581 | 0.2825 | 0.297 | 0.0660 |
| | α=50 | 0.9713 | 0.7817 | 0.9469 | 0.3149 | 0.8403 | 0.831 | 0.0406 |
| | α=1 | 0.9685 | −7.057 | 0.9526 | 0.3683 | 0.9625 | 3.041 | 0.0847 |
| | condmean 1 ep | 0.9686 | 0.8095 | 0.9286 | 0.2817 | 0.8943 | 0.491 | 0.0521 |
| `unseen_moa` | official | 0.9746 | 0.8704 | 0.4804 | 0.1795 | 0.1998 | 0.193 | 0.0664 |
| | α=50 | 0.9756 | 0.9613 | 0.9537 | 0.2198 | 0.8267 | 0.683 | 0.0398 |
| | α=1 | 0.9747 | 0.6959 | 0.9600 | 0.2665 | 0.9911 | 3.113 | 0.0800 |
| | condmean 1 ep | 0.9746 | 0.9293 | 0.9469 | 0.2049 | 0.8760 | 0.473 | 0.0479 |
| `unseen_pert_cell` | official | 0.9704 | 0.6525 | 0.3577 | 0.2132 | 0.2555 | 0.344 | 0.0632 |
| | α=50 | 0.9736 | 0.7906 | 0.8609 | 0.2814 | 0.6787 | 0.672 | 0.0396 |
| | α=1 | 0.9721 | −0.0053 | 0.9492 | 0.3368 | 0.9376 | 2.289 | 0.0601 |
| | condmean 1 ep | 0.9697 | 0.8048 | 0.9178 | 0.2190 | 0.8977 | 0.361 | 0.0549 |

**α=50 − α=1 paired differences (seed-averaged custom; 95% CI; a50>a1 / a1>a50):** all splits combined (956 conditions): `R²_full` +0.0025 [+0.0021, +0.0029] (799/157); `R²_seq` +6.535 [+3.34, +10.7] (799/157; dominated by α=1 negative-COD outliers); top-100 `R²` +0.0177 [+0.0141, +0.0213] (650/233); `r_res` −0.0199 [−0.0256, −0.0149] (α=1 slightly better, 298/658); `sign_acc` −0.1462 [−0.154, −0.139] (α=1 higher, 34/922); `overpred_ratio` −2.111 [−2.25, −1.98] (α=50 lower, 0/956); `RMSE_seq` −0.0401 [−0.0426, −0.0376] (α=50 lower, 163/793). Per split: `R²_seq` a50−a1 +7.839 / +0.265 / +0.796; `overpred` −2.21 / −2.43 / −1.62; `RMSE_seq` −0.044 / −0.040 / −0.021; `R²_full` +0.00275 / +0.00093 / +0.00152, all CIs exclude 0. α=1's larger residual correlation/sign comes at the cost of severe over-scaling and unstable COD `R²` (negative R² when predictions exceed target variance); asymmetric α=50 reproduces the intended direction of the paper's Fig. A.10 ablation (reconstruction/overprediction improvement).

**Zero-drop α=50 ablation (3 seeds; drop slab vs primary zero→up α=50):**

| Split | Decoder | `R²_full` | `R²_seq` | `r_res` | sign acc | overpred | RMSE seq |
|---|---|---:|---:|---:|---:|---:|---:|
| `unseen_drug` | α=50, zero→up (primary) | 0.9713 | 0.7817 | 0.9469 | 0.8403 | 0.831 | 0.0406 |
| | α=50, zero-drop (3 seeds) | 0.9713 | 0.0535 | 0.9317 | 0.9966 | 1.304 | 0.0438 |
| `unseen_moa` | α=50, zero→up (primary) | 0.9756 | 0.9613 | 0.9537 | 0.8267 | 0.683 | 0.0398 |
| | α=50, zero-drop (3 seeds) | 0.9757 | 0.9618 | 0.9350 | 1.0000 | 1.176 | 0.0416 |
| `unseen_pert_cell` | α=50, zero→up (primary) | 0.9736 | 0.7906 | 0.8609 | 0.6787 | 0.672 | 0.0396 |
| | α=50, zero-drop (3 seeds) | 0.9735 | 0.8010 | 0.9279 | 0.9817 | 1.056 | 0.0392 |

Paired drop − up differences (drop 3-seed vs up 5-seed seed-averaged per condition; 95% CI; drop>up / up>drop) are in `sciplex_ablation_zerodrop_vs_zeroup.*`; all splits combined (956 conditions): `R²_full` −0.00005 [−0.00013, +0.00003] (428/528); `R²_seq` −0.592 [−1.061, −0.243] (428/528; driven by unstable `unseen_drug` COD, per-seed means −0.068 / 0.150 / 0.079, SD 0.111); top-100 `R²` +0.00007 [−0.0006, +0.0006]; `r_res` −0.0011 [−0.0065, +0.0048]; `sign_acc` +0.1817 [+0.1743, +0.1895] (drop higher, 956/0); `overpred_ratio` +0.4583 [+0.4174, +0.5011] (drop higher, 918/38); `RMSE_seq` +0.0026 [+0.0022, +0.0031] (drop higher = worse, 537/419). Per split: `unseen_drug` `R²_seq` −0.728 [−1.307, −0.301], `r_res` −0.0152 [−0.0184, −0.0122], sign +0.1563 [+0.1517, +0.1610], overpred +0.4734 [+0.4270, +0.5244], RMSE +0.0033 [+0.0028, +0.0038]; `unseen_moa` `R²_seq` +0.0006 [−0.0040, +0.0054], `r_res` −0.0187 [−0.0406, +0.0033], sign +0.1733 [+0.1493, +0.1967], overpred +0.4928 [+0.2405, +0.8363], RMSE +0.0017 [−0.0012, +0.0054]; `unseen_pert_cell` `R²_seq` +0.0104 [−0.0657, +0.0766], `r_res` +0.0670 [+0.0415, +0.0935], sign +0.3031 [+0.2705, +0.3360], overpred +0.3840 [+0.3133, +0.4591], RMSE −0.0003 [−0.0012, +0.0005]. Evaluation uses drop on both sides (only 0.0031% eval zero rows), so this is a training-policy sensitivity: removing the 12% zero→up rows yields near-perfect sign recovery but under-calibrated magnitude (overprediction >1) and unstable drug COD; primary zero→up remains chosen for calibrated magnitudes/COD, with its 12% zero-labeled-up distortion and train/eval policy mismatch explicitly documented.

**Condition-mean vs per-PB:** 1-epoch condition-mean (1.04M rows, 255 steps) is surprisingly strong on condition-mean eval targets (residual r 0.92–0.95, sign **87.6–89.8%** — drug 89.4%, MoA 87.6%, pert-cell 89.8% — overpred 0.36–0.49, reflecting shrinkage rather than better calibration) because target granularity matches evaluation; paired official − condmean diffs: `R²_seq` −0.166 / −0.059 / −0.152, `r_res` −0.433 / −0.467 / −0.560, `sign_acc` −0.612 / −0.676 / −0.642, `RMSE_seq` +0.0139 / +0.0186 / +0.0084, while official is slightly better on top-100 expression on drug/pert (+0.0073, +0.0111) and `R²_full` is within 0.001. Per-PB α=50 retains protocol fidelity to §M.2.2 and generally has better residual r/delta correlation and sequence RMSE than condition-mean on drug/MoA, while condition-mean gives higher sign accuracy and lower overprediction; the difference is target-granularity/scale, as in Norman.

### 6.3 Active-slot diagnostics

Evaluated all active slots {0,1,2,7} on every split where the prior is defined (slot 1 is undefined for unseen compounds in `unseen_drug`/`unseen_moa`, defined for `unseen_pert_cell`; slot 2/7/0 defined everywhere). Full table in `reports/results/sciplex_slot_diagnostics.{csv,json}`; these diagnostics use each slot's own prior (`slot 0` zero, `slot 1` pert, `slot 2` cell, `slot 7` global `delta_global`). Representative (seed-averaged): on the routed slots, official vs custom α=50: `unseen_drug` slot 2 `R²_seq` 0.643 vs 0.782, `r_res` 0.495 vs 0.947, sign 0.282 vs 0.840; `unseen_pert_cell` slot 1 `R²_seq` 0.653 vs 0.791, `r_res` 0.358 vs 0.861, sign 0.255 vs 0.679; `unseen_moa` slot 2 `R²_seq` 0.870 vs 0.961, `r_res` 0.480 vs 0.954. Diagnostic slot 7 **with the slot-specific global prior** (`delta_global`; not the routed prior) is notably better for the official decoder than slots 1/2: per-split `r_res` 0.894 / 0.903 / 0.883, sign 0.545 / 0.531 / 0.540. A separate sanity-gate convention that forces the slot-7 one-hot while keeping the routed prior/delta target gives overall `r_res`/sign 0.8946/0.5466 and per-split `r_res` 0.898 / 0.914 / 0.876, sign 0.547 / 0.534 / 0.547 (`sanity_gate_sciplex.json`). These are diagnostics of a released-checkpoint branch quirk, not a protocol choice; primary results use the documented split-appropriate slots.

### 6.4 Seed variability

Seed spread is larger than in Norman, especially for per-PB α=50 sign/magnitude and α=1 COD. Representative seed-mean SD across 5 seeds (α=50): unseen_drug `R²_seq` 0.100, `r_res` 0.010, sign 0.133, overpred 0.135; unseen_moa `R²_seq` 0.014, `r_res` 0.012, sign 0.166, overpred 0.152; unseen_pert_cell `R²_seq` 0.071, `r_res` 0.105, sign 0.150, overpred 0.127. Zero-drop ablation seed SD (3 seeds): `R²_seq` 0.111 / 0.006 / 0.068, `r_res` 0.013 / 0.019 / 0.005, sign 0.004 / 0.000 / 0.010, overpred 0.022 / 0.017 / 0.130. α=1 seed SD for `R²_seq` is 3.77 (drug) / 0.17 (MoA) / 0.71 (pert); condition-mean seed SD for `R²_seq` 0.032 / 0.007 / 0.021. All per-seed metrics and diffs are retained in the JSON outputs; official is a single fixed checkpoint. This variability is a limitation for one-epoch tiny-MLP training on short SciPlex sequences and is reported rather than hidden.

---

## 7. Comparison with published Fig. A.4

| Definition / decoder | r | R² (COD; r² in parentheses) | Notes |
|---|---:|---:|---|
| Fig. A.4 target, SciPlex | 0.92 | 0.84 (r²=0.846) | standalone official decoder on held-out ground truth |
| Released official, shifted — full vocabulary (18,947) | 0.9843 | 0.9689 (0.969) | exceeds target; baseline/control-dominated |
| Released official — sequence genes (Table M.4 mask) | 0.9542 | 0.6478 (0.910) | r exceeds target; COD below, r² above |
| Released official — top-100 |Δ| genes | 0.9578 | 0.9059 (0.917) | closest expression-scatter definition, exceeds target |
| Custom α=50 primary — sequence genes (per-split drug / MoA / pert-cell) | 0.9833 / 0.9938 / 0.9768 | 0.7817 (0.9668) / 0.9613 (0.9876) / 0.7906 (0.9541) | per-split values, not a mean; r printed here is sequence `r`, not `r_res` (0.947/0.954/0.861) |
| Custom α=50 primary — full vocabulary | 0.9856 / 0.9878 / 0.9869 | 0.9713 (0.9713) / 0.9756 (0.9757) / 0.9736 (0.9739) | drug / MoA / pert-cell |
| Custom condition-mean 1 epoch — sequence genes | 0.9696 / 0.9869 / 0.9675 | 0.8095 (0.9401) / 0.9293 (0.9740) / 0.8048 (0.9360) | drug / MoA / pert-cell |

No-decoder baselines for reference (same sequences/masks; full table §4.3): `x_base` only sequence COD `R²_seq` = 0.6576 / 0.8671 / 0.6934 (full `R²` 0.9614 / 0.9729 / 0.9636; top-100 `R²` 0.8316 / 0.8918 / 0.8530; RMSE seq 0.0852 / 0.0782 / 0.0772); split-mean profile `R²_full` 0.7587 / 0.7619 / 0.7587; transductive split-mean-delta-on-control `R²_seq` 0.6720 / 0.8847 / 0.7022 (beats official all splits) and `R²_full` 0.9780 on `unseen_moa` slightly above both decoders (N=12 single drug caveat). The released official decoder exceeds the Fig. A.4 target under full-vocab and top-100 definitions and matches/exceeds it under sequence-only `r`; the target's exact scatter/subset definition is unpublished and our extracted sequences have a different length distribution from Google's released BN stats (§3.2), so exact decimal reproduction is not claimed. Custom decoders trained on ground-truth residual sequences improve residual fidelity and sign accuracy substantially over the released decoder. Official full-vocab and top-100 `R²` are high but baseline-dominated and only modestly above `x_base` (paired CIs positive); official sequence COD actually trails `x_base` point-wise on `unseen_drug` and `unseen_pert_cell` (paired CIs span 0). Custom α=50 improves `R²_full`, top-100 `R²`, and sequence `R²` on all three splits with paired CIs excluding zero, and significantly beats `x_base` on all three expression metrics/splits; the transductive split-mean-delta baseline still exceeds official sequence COD on all splits.

---

## 8. Limitations, ambiguities, and deviations

1. **Split tiers and effective units:** `unseen_drug`/`unseen_moa` are `eqm6_partial` and `unseen_pert_cell` is `proxy`; the released decoder was trained on Google's private partition and may have seen some held-out drugs/MoAs/pairs/doses. Comparisons are diagnostic on shared held-out conditions, not definitive fairness claims. Public-archive condition counts/curation may differ from Google's internal build. Effective units: `unseen_drug` N=780 = 65 drugs × 3 cell lines × 4 doses; `unseen_moa` N=12 = **one compound (Lapatinib, one MoA) × 3 cell lines × 4 doses**, not 12 independent MoAs; `unseen_pert_cell` N=164 = 41 (cell line, drug) pairs × 4 doses. Condition-level bootstrap treats correlated doses/cell lines as independent (pseudoreplication); the cluster-aware sensitivity resamples drugs/pairs (`sciplex_cluster_bootstrap_sensitivity.*`) and confirms key directions (MoA has one cluster and is degenerate/non-informative).
2. **DE mask / sequence-length mismatch and preprocessing:** Table M.4 Wilcoxon ≥3.7 on our micro-PBs matches the reproduction builder's top-20 statistic exactly and is the documented threshold, but our extracted condition sequence lengths are shorter/heavier-tailed than implied by released `sciplex` BN stats (row-weighted length 1,625 vs 2,179; `is_up` 0.500 vs 0.578; `rank` 420 vs 584; `x_base` 0.157 vs 0.148). Micro-pseudobulking matches the reproduction builder's random-permutation mode, whereas paper §M.2.2 describes PCA-space balanced k-means; DE compares treated PBs against the full control-half pool (train A / eval B). The exact Google DE/pseudobulk/sequence construction and training condition set are unpublished. Single-cell/BH-FDR alternatives were not adopted as primary; a literal zero-drop α=50 training ablation is reported in §6.2 (primary zero→up preserves all DE genes and matches released slot fractions).
3. **Official +1 gene-index shift:** verified aligned to `mean_delta_global` (shifted r=0.8118 vs unshifted 0.0083) and reproduced `shift_sciplex_input_vector` / `reconstruct_expression(sciplex_shift=True)` semantics. Decoder-only oracle metrics shifted vs unshifted differ by at most 1.45×10⁻⁶ (`sign_acc`) / 1.22×10⁻⁶ (`R²_seq`) / 1.05×10⁻⁶ (top-100 `R²`), not exact invariance: the shifted protocol omits clean gene 0 (`TSPAN6`), which is DE in 2/956 eval conditions (`sciplex3|A549|AT9283|10`, `sciplex3|K562|Dasatinib|0.1`; max per-condition `R²_seq` diff 0.00119). Shift remains essential for the released prior/prompt and token→gene mapping in full generation evaluation. Custom data/training/eval use clean gene order; no shift leaks into priors or training.
4. **Zero-residual policy and zero-drop ablation:** Eq. M.8 does not specify exact δ=0. Primary training uses zero→up: 3,323,586 / 27,664,198 rows (12.01%) have exact-zero target and `is_up=1` (target 0), with slot 0 at 30.59% exact zeros (2,075,686 / 6,785,558); zeros sit at the tail of the up ranking and inflate `N_up` / `is_up` (row-weighted `N_up` 632→797, `is_up` 0.432→0.500, rank 384→420; target abs mean 0.114→0.100). Dropping zeros retains 24,340,612 rows and slot-0 share 19.35% (not ~21% vs 25%). Evaluation defaults to `zero_policy="drop"` (only 5 / 163,086 eval DE-mask gene rows = 0.0031% zero deltas, all `unseen_pert_cell`), so train-up vs eval-drop is a real but small-eval-footprint mismatch; the 3-seed zero-drop α=50 ablation results are in §6.2. Exact Google zero handling remains unpublished.
5. **Per-PB vs condition-mean, pairing and row budget:** Primary uses per-PB OT-paired training per §M.2.2; per-slot caps 26/26/27/27 were calibrated to released BN slot fractions and `num_batches_tracked` row budget (27.66M vs 27.97M, −1.1%; row budget depends on batch 4,096, 1 epoch, no accumulation; released BN stats are momentum-0.1 EMA). 696/1,286 (54.1%) train conditions have <27 PBs (median 26, min 2, max 86; 624 <26) and use treated replacement; 32,386/136,316 (23.76%) sequence slots duplicate a treated PB index after caps. Official exact per-condition balancing/caps and OT implementation details are unpublished; our pairing uses Gram-matrix PCA-50 (equivalent pairwise distances to sklearn PCA, robust/fast), Sinkhorn ε=0.05·mean(C), linear sum assignment. Condition-mean 1-epoch diagnostic is reported (not a slot-1 collapse: 121 pert keys cover 4–12 conditions, only 18/1,043,932 exact-zero targets, 17 in slot 1); no matched-budget 150-epoch diagnostic was run (CPU/time budget).
6. **Ablation α=1:** symmetric loss produces severe overprediction and negative COD R² on low-variance conditions; some scalar metrics (R²_seq, RMSE) have extreme seed/condition tails. We report both absolute and paired metrics; residual Pearson/sign slightly favor α=1 while calibration/R²/RMSE strongly favor α=50, consistent with asymmetric-loss intent.
7. **Seed variability and statistics:** 5 seeds for primary/α=1/condition-mean, 3 seeds for zero-drop ablation; custom evaluation is seed-averaged; official is a single fixed checkpoint. Bootstrap CIs resample held-out conditions as if independent (not clusters or seeds); seed-mean SDs, per-seed paired diffs and cluster-bootstrap sensitivity are reported. `unseen_moa` N=12 (one drug) yields wide CIs; all claims are conditional on the reconstructed manifest.
8. **Training/eval setup:** CPU-only training/evaluation; no LLM generation in this workstream; `R²` reported as coefficient of determination (COD) and top-100 matches Fig. A.4 target convention (its “R²” ≈ r² in the report). Sequence-only COD is sensitive to overprediction and is reported alongside residual correlation/sign/RMSE.
9. **Reference code and baseline-parity scope:** preprocessing/statistics/scoring utilities are imported read-only from Apache-2.0 `cellgemma-reproduction`; no files removed/modified there or in model snapshot. MeanShift baseline parity checks reproduction `RESULTS.md` columns only (n, prior columns, `cg_pop`=`ms_paired`), not Paper MS/CG/UB metrics (`ub_hvf` on `unseen_moa` is 0.7797 vs Paper 0.825, −0.045).

---

## 9. Artifact index

Work directory (`/home/bioarmbox/stuff/cellgemma-decoders-work/sciplex/`):

- `raw/sciplex3/` — four GEO files (hash table §1.2).
- `prepared/sciplex3/{unseen_drug,unseen_moa,unseen_pert_cell}/` — prepared EvalBundles (M=16).
- `prepared/sciplex_decoder/` — exact ground-truth export (`genes.json`, `train_pbs.f32`, `eval_pbs.f32`, `control_pbs_all.f32`, condition parquets, `control_split.npz`, `priors.npz`, `prior_names.json`, `de_train.npz`, `de_eval.npz`, `de_summary.json`, `train_pairing_ot_cap27.npz`, `metadata.json`).
- `decoder/sciplex_train_data/{per_pb_ot_cap26_27_up,per_pb_ot_cap26_27_drop,condition_mean_up}/` — training slabs (`features.npy`, `x_base.npy`, `target.npy`, `slot.npy`, metadata).
- `decoder/sciplex_custom/{asym_a50,asym_a1,zerodrop_a50,condmean_a50}/...` — 18 HF-compatible custom decoder run dirs (5+5+3+5) + metadata/loss curves; hashes in `reports/results/sciplex_decoder_artifacts_manifest.json`.
- `outputs/` — download/prepare/extraction/DE/training logs, `alignment_sciplex.json`, `verification_sciplex.json`, `baseline_parity_sciplex.json`, `sanity_gate_sciplex.json`, `mean_shift/`, `final_eval/` (per-condition metrics, summaries, baselines, zero-drop ablation, cluster-bootstrap sensitivity), `audit/`.

Committed lightweight artifacts:

- `reports/decoder_training_sciplex.md` (this report), `reports/figures/{loss_curves_sciplex,oracle_comparison_sciplex}.png`; independent audit reference `reports/independent_audit_sciplex.md` (branch `audit-sciplex-decoder`, commit `fc99b74`), machine summary `reports/audit_sciplex/independent_audit_summary.json` on that branch.
- `reports/results/sciplex_*` (and `alignment_sciplex.json`, `sanity_gate_sciplex.json`, `official_sciplex_decoder_audit.json`, `prepared_sciplex_*`, `sciplex_de_summary.json`, `sciplex_verification.json`, `sciplex_baseline_parity.json`, `sciplex_baselines_metrics.*`, `sciplex_baseline_paired_diff_vs_xbase.*`, `sciplex_cluster_bootstrap_sensitivity.*`, `sciplex_oracle_metrics_primary.*`, `sciplex_paired_diff_official_minus_custom.*`, `sciplex_ablation_a50_vs_a1.*`, `sciplex_ablation_zerodrop_vs_zeroup.*`, `sciplex_slot_diagnostics.*`, `sciplex_training_runs.*`, `sciplex_decoder_artifacts_manifest.json`, `sciplex_loss_curves_all_runs.csv`, `sciplex_per_condition_primary_seed_averaged.csv`, `sciplex_mean_shift_leaderboard.*`, `sciplex_environment_versions.json`, `sciplex_leakage_audit.json`, `sciplex_report_summary.json`, `sciplex_audit_corrections.json`).
- Code/tests: `src/cellgemma_decoders/{extract_sciplex,de_sciplex,training_data_sciplex,evaluate_sciplex}.py`, `scripts/*sciplex*`, `scripts/evaluate_sciplex_baselines.py`, `scripts/cluster_bootstrap_sciplex.py`, `tests/test_sciplex_protocol.py`; `uvx ruff check src scripts tests` clean; `pytest tests -q` 16 passed.

Large data, raw files, prepared arrays, model weights, `.venv`, and work directories are excluded by `.gitignore` and live only in the shared work directory.

---

## 10. Independent audit and corrections summary

**Audit reference:** `reports/independent_audit_sciplex.md` on branch `audit-sciplex-decoder`, commit `fc99b74`; machine-readable summary `reports/audit_sciplex/independent_audit_summary.json`. Verdict: credible, leakage-clean, reproducible decoder-only validation on reconstructed splits with documented protocol deviations; no high/critical integrity/leakage/shift/artifact/fabrication defect. Machine-readable correction log: `reports/results/sciplex_audit_corrections.json`.

Corrections applied (audit finding IDs F1–F7):

- **F1 Baselines (Medium):** added `x_base`-only, split-mean-profile, transductive split-mean-delta-on-control and `ctrl_only` rows per split to §4.3/§6.1/§7 and results (`sciplex_baselines_metrics.*`, `sciplex_baseline_paired_diff_vs_xbase.*`, plus rows in `sciplex_oracle_metrics_primary.*`). Qualified claims: official full/top-100 R² beats `x_base` significantly, but official sequence COD trails `x_base` point-wise on `unseen_drug`/`unseen_pert_cell` with paired CIs spanning 0; custom α=50 beats `x_base` significantly on all three expression metrics/splits; the transductive split-mean-delta baseline has higher sequence COD than official on all splits and slightly higher `R²_full` on `unseen_moa` (N=12, one drug, in-sample caveat).
- **F2 Zero→up distortion + zero-drop ablation (Medium):** documented the exact 3,323,586/27,664,198 (12.01%) exact-zero rows labeled `is_up=1`, slot-0 30.59% zeros and feature/rank/target impact; corrected drop-policy row count 24,340,612 and slot-0 share 19.35% (not ~21%); stated train `up` vs eval `drop` mismatch with only 5/163,086 (0.0031%) eval DE-mask zero rows. Added a zero-drop α=50 ablation slab + 3-seed CPU training and results (§6.2, `sciplex_ablation_zerodrop_vs_zeroup.*`).
- **F3 Effective units / pseudoreplication (Medium):** documented `unseen_moa` N=12 = one compound (Lapatinib, one MoA) × 3 cell lines × 4 doses, `unseen_pert_cell` N=164 = 41 cell–drug pairs × 4 doses, `unseen_drug` = 65 drugs × 3 lines × 4 doses; condition bootstrap ignores clustering; added drug/pair cluster-bootstrap sensitivity (`sciplex_cluster_bootstrap_sensitivity.*`; MoA single cluster degenerate).
- **F4 Pairing replacement/dup (Low):** documented 696/1,286 (54.1%) train conditions using treated replacement to cap 27 (median 26, min 2, max 86) and 32,386/136,316 (23.76%) duplicate treated sequence slots after 26/26/27/27 caps.
- **F5 Numeric/wording/interpretation errors (Low):** fixed §7 custom α=50 drug sequence `r` to 0.9833 (0.946 is `r_res`), per-split labels and r² values; fixed condition-mean sign range to 87.6–89.8%; realigned all paired-table CIs to the committed CSV; corrected “dose intersections 0” to `(cell line, drug, dose)` triples; relabeled §6.3 slot-7 numbers as slot-7+global-prior diagnostics and noted the same-prior sanity convention values; stated exact shifted/unshifted max differences 1.45×10⁻⁶ (`sign_acc`) / 1.22×10⁻⁶ (`R²_seq`) driven by TSPAN6 DE in 2/956 conditions (max per-condition `R²_seq` diff 0.00119), not general invariance; narrowed the official-advantage statement (`bias_full` tiny signed exception and lower `frac_overpred` due to under-scaling); removed references to uncommitted scratch probes.
- **F6 Caveats/provenance (Low):** added BN momentum-0.1 EMA, batch-4096/1-epoch/no-accumulation row-budget, random micro-pseudobulking vs paper PCA-balanced k-means, full control-half DE-pool, and reproduction-column-only baseline-parity caveats (`ub_hvf` MoA 0.7797 vs Paper 0.825); refreshed `sciplex_environment_versions.json` `repo_commit` from pre-SciPlex `b91129e` to the SciPlex base `19ad31c` and added audit reference; added this corrections summary.
- **F7 Stale code comment (Low):** corrected the condition-mean slot-1 collapse comment in `training_data_sciplex.py`; no result change (all 121 train perturbation keys cover 4–12 conditions; condition-mean has only 18/1,043,932 exact-zero targets, 17 in slot 1).

**Verification:** report/JSON/CSV artifacts regenerated consistently; `uvx ruff check src scripts tests` and `pytest tests -q` pass (see final run); independent-audit baseline numbers recomputed in `scripts/evaluate_sciplex_baselines.py` match to displayed rounding, and the cluster-bootstrap sensitivity preserves the headline directions.
