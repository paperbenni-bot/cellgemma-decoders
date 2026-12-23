# Independent audit of SciPlex 3 decoder validation workstream

**Audit date:** 2026-12-23  
**Independent audit worktree/branch:** `/home/bioarmbox/stuff/cellgemma-decoders-audit-sciplex` · `audit-sciplex-decoder` (base `sciplex-decoder` commit `19ad31c`)  
**Audited report:** [`reports/decoder_training_sciplex.md`](decoder_training_sciplex.md) · branch `sciplex-decoder` @ `19ad31c`  
**Audit script:** [`scripts/independent_audit_sciplex.py`](scripts/independent_audit_sciplex.py) (does **not** import `cellgemma_decoders` or the reproduction evaluation helpers)  
**Machine-readable compact summary:** [`reports/audit_sciplex/independent_audit_summary.json`](audit_sciplex/independent_audit_summary.json)  
**Full audit output (work scratch, not committed):** `/home/bioarmbox/stuff/cellgemma-decoders-work/audit_sciplex/independent_audit_sciplex.json`  
**Read-only inputs:** shared work `/home/bioarmbox/stuff/cellgemma-decoders-work/sciplex/`, reproduction `/home/bioarmbox/stuff/cellgemma-reproduction` commit `78083b1141a4c755b004719743bd5495bda8b6f6`, model snapshot `/home/bioarmbox/models/cellgemma/weights`. No GPU jobs or shared-data writes were performed.

---

## 0. Verdict

**Credible, leakage-clean, reproducible decoder-only validation on the reconstructed SciPlex 3 splits, with documented protocol deviations — but the report needs corrections before its claims are fully accurate, and it is not an exact reproduction of Google's private preprocessing or of Fig. A.4.**

- **No high/critical finding:** no train/eval leakage, split contamination, hidden eval data in training/priors/DE, off-by-one shift corruption, artifact/checkpoint mismatch, or fabricated headline metric was found.
- **Independent recomputation confirms the core results.** All reported summary metrics reproduce to ≤2.2×10⁻⁵ (mean abs diff) except sign-accuracy/rank-tie boundary metrics from my pure-NumPy float64 forward vs torch float32 (worst `sign_acc` difference 1.19×10⁻³ on condition-mean `unseen_moa`; official sanity-gate max diff 4.6×10⁻⁵ for `sign_acc`, ≤1.9×10⁻⁶ for all other metrics). All 15 custom runs / 90 manifest files match their committed SHA-256 hashes; extracted priors and bundle arrays match my recomputation **bit-exactly (0.0)**; independent train/eval cells are disjoint; custom training slabs recompute **0.0** on 24 blocks; official decoder layout/aliases/shift alignment and all seed checkpoints are genuine and distinct.
- **Main corrections needed (details §5):**
  1. **(Medium)** Expression-reconstruction tables omit the `x_base` and split-mean baselines. The no-op `x_base` baseline beats the official decoder on sequence-gene COD `R²` point estimates on 2/3 splits (`0.6576` vs `0.6434` on `unseen_drug`; `0.6934` vs `0.6525` on `unseen_pert_cell`; paired CIs span 0), and a transductive split-mean-delta baseline beats official sequence `R²` on all 3 splits and beats both models on `unseen_moa` full-vocabulary `R²` (`0.9780` vs official `0.9746`, custom `0.9756`). Custom α=50 still beats `x_base` significantly on all three expression metrics and all splits.
  2. **(Medium)** The zero→up training policy has a much larger footprint than stated: **3,323,586 / 27,664,198 rows (12.01%) have exact-zero target and `is_up=1`**; slot 0 is **30.59%** exact-zero targets. Dropping zeros reduces row count to 24,340,612 and slot-0 share to **19.35%** (not “~21% vs 25%”). Evaluation defaults to `zero_policy="drop"` (only 5 zero-delta rows in 163,086 eval DE-mask genes — quantitatively negligible, but a training/eval policy mismatch to state).
  3. **(Medium)** Effective-unit caveats are understated: `unseen_moa` N=12 is **one compound (Lapatinib, one MoA class) × 3 cell lines × 4 doses**, not 12 independent MoAs; `unseen_pert_cell` N=164 is 41 cell–drug pairs × 4 doses; condition-level bootstrap treats correlated doses/lines as independent. The manifest tier labels (`eqm6_partial`/`eqm6_partial`/`proxy`) are accurate.
  4. **(Low)** Pairing upsampling is substantial: 696/1,286 (54.1%) train conditions have <27 PBs (median 26, min 2) and use treated replacement; **23.76%** of sequence slots repeat a treated PB index after slot caps 26/26/27/27.
  5. **(Low)** Several report typos/overstatements: §7 custom α=50 `unseen_drug` sequence `r` printed **0.946** instead of **0.9833** (0.946 is `r_res`; label says “mean across splits” for per-split values); condition-mean sign quoted 89–90% but actual 87.6–89.8%; paired-table CIs differ from committed CSV at the 3rd–4th decimal; “dose intersections” should be `(cell line, drug, dose)` triples; §6.3 slot-7 numbers are global-prior slot diagnostics, not “keeping same prior”; shifted/unshifted max difference is 1.45×10⁻⁶ (not <1×10⁻⁶) and only near-equal because TSPAN6 is DE in 2/956 conditions; “no metric shows significant official advantage” ignores tiny signed `bias_full` and under-scaling `frac_overpred`; two scratch probes have no committed artifacts.

**Recommendation:** Accept the workstream as valid reproducible decoder-only evidence after the report corrections in §5. Do not claim exact Fig. A.4 / Google-protocol replication or fair split-independent official-vs-custom superiority; emphasize reconstructed split tiers, effective N, baselines, and zero/pairing/BN deviations.

---

## 1. Methodology

The audit used independent code paths:

1. **Pure-NumPy evaluation implementation** (`scripts/independent_audit_sciplex.py`):
   - Loads `genes.json`, conditions, `priors.npz`, `control_split.npz`, `de_{train,eval}.npz`, `.f32` PB memmaps and EvalBundle `arrays.npz` directly.
   - Implements Eq. M.9 bounded exponential forward from raw safetensors keys (float64 numpy; checks against torch up to sign/rank boundary rounding), independent Eq. M.8 interleaved sequence/feature builder, target `x_base = max(0, x_ctrl + Δ̄)`, and all metrics (COD `R²`, Pearson `r`, top-100, residual metrics, overprediction, sign accuracy, Spearman).
   - Recomputes train-only priors from train PBs + half-A controls, eval means from `eval_pbs.f32`, drawn controls/baselines from half-B pool with independent RNG reconstruction, and compares to bundles (`max abs diff 0.0` for all fields/splits).
2. **Independent leakage/raw metadata checks:** parses GEO raw `.gz` metadata (`pData`, cell/gene annotations), verifies bytes + SHA-256, cell/vehicle/group counts, cell-index disjointness and extracted-ID coverage; reconstructs raw condition group keys (12 excluded groups = Temsirolimus ×3 lines ×4 doses). **Raw UMI matrix (3.1 GB gz) was not re-streamed** to regenerate pseudobulks, to keep computation CPU-light; exported PB→bundle→slab block recomputation is bit-exact and the extraction code matches the reproduction builder.
3. **Independent DE check:** counts vs `de_summary.json`; scipy `rankdata` tie-corrected Mann–Whitney spot checks on 2 train + 3 eval conditions (all 18,947 genes), 100% mask agreement, max |Δz| ≤9.5×10⁻⁷.
4. **Slab/block recomputation:** full slab accounting, zero/sign/one-hot/discrete checks, chunked metadata means/vars, plus 12 per-PB blocks and 12 condition-mean blocks recomputed from exported PBs/pairings/priors/masks: `max_abs_feature_diff = max_abs_xbase_diff = max_abs_target_diff = 0.0`.
5. **Artifact/shift checks:** official HF decoder layout, aliases, BN stats/active slots, `num_batches_tracked`, gene key order/normalization; alignment against `mean_delta_global.json` under unshifted/left-shift/right-shift; reproduction `reconstruct_expression(..., sciplex_shift=True)` spot test on `sciplex3|A549|AT9283|10` (2,223 tokens; reproduction residual vs direct shifted-feature forward `5.77×10⁻⁸`; residual outside mapped clean indices `0.0`; clean gene0 residual forced to `0.0` while clean target gene0 `0.00812`). All 15 custom decoders / 90 files hashed and checked.
6. **Independent comparison/aggregation:** seed-averaged per-condition means, paired bootstrap differences, ablations and baseline pairings; compared to committed `reports/results/sciplex_*`.

---

## 2. Leakage, split integrity, and data verification

**Verdict: PASS — no leakage or split contamination found.**

| Check | Independent result |
|---|---|
| Raw GEO files | All 4 sizes + SHA-256 match metadata (`7d632716…`, `860ba5c2…`, `5db11591…`, `fbe43028…`); 3.18 GB |
| Raw metadata counts | `pData` 799,317 rows; A549/K562/MCF7 valid **762,795** cells; vehicle **17,578**; treated **745,217**; 2,254 groups ≥20 cells (**745,184** cells), 2 groups <20 (33 cells) |
| Routed/excluded | 1,286 train + 956 eval conditions = 2,242 routed; 12 excluded groups (Temsirolimus ×3 lines ×4 doses; 3,034 cells); 0 extracted IDs missing from raw grouping; 0 cell-count mismatches across 2,242 groups |
| Raw cell disjointness | train/eval raw cell-index overlap **0** (412,702 / 329,448 cells); treated vs vehicle overlap **0** |
| Condition/pair/dose leakage | train∩eval condition IDs 0; `(cell line,drug)` overlap 0; `(cell line,drug,dose)` overlap 0; per-split overlaps all 0 |
| Drug/MoA holdouts | `unseen_drug`: 65 compounds, 0 drug/CID/parent keys in train; `unseen_moa`: 1 compound/Lapatinib, 0 MoA overlap; `unseen_pert_cell`: 0 cell–drug pair overlap, 37 compounds shared with train as expected |
| Control halves | 1,756 PBs (A549 585, K562 393, MCF7 778); halves A/B 877/879 disjoint, exact partition 0..1755; per-line A/B disjoint; stored control means match recompute ≤1.2×10⁻⁶ |
| Priors | Recomputed from train PBs + half-A only: **max abs diff 0.0** for `delta_cell`, `delta_pert`, `delta_global`; 121 pert keys (4–12 conditions each, 0 single-condition); prior modes 780 cell/12 cell/164 pert; unseen pert keys train count 0; 0 missing eval pert keys; 0 eval cell lines outside priors; no eval condition in priors |
| Extraction ↔ bundle parity | All 3 splits: **max abs diff 0.0** for `true_treated_mean`, `true_ctrl_mean`, `prior_delta`, `sampled_ctrls`, `sampled_baselines`; genes/order/metadata task slots/tiers match |
| Top-20 DEG parity | Set match 780/780, 12/12, 164/164; exact order 779/780, 12/12, 164/164 (one tie-order difference), reproduced independently |
| DE masks | Independent re-rank/stat spot: mask agreement 100% on 5 conditions, max |Δz| 4.8–9.5×10⁻⁷; counts match report (train mean 202.94, median 38, max 4,666; eval mean 170.59, median 49, max 4,329) |
| Pairing cache | 1,286 all-train conditions × 27; all bounds/lengths valid; all control indices in train half A; no eval condition; 696/1,286 treated replacement; 23.76% duplicate treated sequence slots after 26/26/27/27 caps |
| Training slabs | Per-PB 27,664,198 rows, 6,754 steps, 136,316 sequences, slot counts 6,785,558/6,785,558/7,046,541/7,046,541; all 1,286 condition rows train, 0 eval; 12 blocks recompute 0.0; full stats match metadata; condition-mean 1,043,932 rows, 255 steps, all train, 12 blocks 0.0 |
| Zero policy | Per-PB exact-zero target rows **3,323,586 (12.014%)**; slot0 2,075,686/6,785,558 (30.59%), slot1 6.11%, slot2 4.10%, slot7 7.72%; all tagged `is_up=1`, target 0. Condition-mean only 18/1,043,932 zeros |
| Eval zero residuals | Clean oracle sequence construction with drop policy: 5 exact-zero delta rows among 163,086 eval DE-mask genes (all `unseen_pert_cell`); max eval sequence length 4,328 |

Artifact checks:

- Official `sciplex` config `{"input_dim":12,"hidden_dims":[32,32,32]}`; 18 state-dict keys; `bn0.*` == `mlp.0.*` aliases equal; **2,619 unique trainable params / 2,699 state-dict elements**; `num_batches_tracked=6828` (≈27.97M at batch 4096); active BN slots **0,1,2,7** (dead 3,4,5,6); official keys uppercase-normalize to extracted 18,947-gene vocabulary with no collisions (raw keys mixed case for some TCR symbols).
- Shift: `shift_left(v)[j]=v[j+1]` aligns with `mean_delta_global.json` at **r=0.8118** (cosine 0.8115, rel-L2 0.7724) vs unshifted **0.0083**, shifted-right 0.0268; train global shifted-left r=0.8113; `unseen_pert_cell` bundle prior shifted-left r=0.7686 vs unshifted 0.0046. Evaluation eval-mean vs HF shifted r=0.7511/0.1871/0.6592 match `alignment_sciplex.json`.
- Custom artifacts: 15 runs, 90 files, **all SHA-256/byte sizes match manifest**; configs equal official; keys equal official; all `mean_delta_global.json` equal train-only `delta_global` (**max diff 0.0**); all 5 seeds per variant have unique model hashes and distinct parameters (pairwise param L2 ranges: a50 12.27–13.29; a1 12.94–13.83; cm1 8.55–8.85); losses/wall times/steps/rows match report.

---

## 3. Protocol fidelity, shift semantics, and deviations

**Confirmed correct implementation choices:**

- Features: binary `is_up` 1/0, 0-based rank within sign list, `N_up`/`N_down`, 8-dim task one-hot at active slots 0/1/2/7 (no slot 6), scalar `x_base = max(0, x_ctrl + Δ̄)`; 13 BatchNorm inputs → 3×32 ReLU MLP → linear 1; bounded exponential Eq. M.9 (eps 1e-6, max arg 88); asymmetric MSE Eq. M.10 α=50 (`w=50` when `|pred|>|target|`), Adam lr 1e-3, 1 epoch, batch 4096.
- Sequence: Eq. M.8 alternating +/− interleave with unipolar tail; condition-level Table M.4 Wilcoxon `|z| ≥ 3.7` responsive-genes mask; target `δ = y_pert − x_base`; priors Eq. M.4–M.7 train-only (cell/pert/global; additive not active on SciPlex); split-appropriate slot routing (cell/slot2 for `unseen_drug`/`unseen_moa`, pert/slot1 for `unseen_pert_cell`).
- Official shift protocol: `token slot j → clean gene j+1`, clean gene 0 omitted, no wrap; mapped back to clean indices; reproduction `reconstruct_expression(..., sciplex_shift=True)` spot check matches direct shifted-feature forward to 5.8×10⁻⁸. Custom decoders train/evaluate in clean order; no shifted targets/features/priors in custom training or evaluation.
- All evaluation sequence features/x_base/targets derived from bundle arrays match my independent recomputation from extracted PBs/priors to **0.0**.

**Deviations/assumptions to flag (see findings):**

1. **Random micro-pseudobulking vs paper's PCA-balanced k-means:** extraction matches reproduction `make_micro_pseudobulks(..., mode="random")`; paper §M.2.2 describes balanced k-means clustering in PCA space. Internal parity is exact; absolute Google protocol mismatch remains.
2. **DE pool/stat:** Table M.4 threshold `>=3.7` and tie-corrected Wilcoxon match builder top-20 exactly; DE compares treated condition PBs against all control-half PBs (train A / eval B), not necessarily Google's capped/matched implementation. Single-cell/BH-FDR alternatives were not primary.
3. **Zero-residual policy:** training slab uses `zero_policy="up"`, labeling all exact-zero residuals as up (12.01% of all rows; 30.59% of slot0). Evaluation sequences default to `zero_policy="drop"` (only 5 zero-delta rows in eval masks, negligible metric effect). No zero-drop trained ablation was run.
4. **Pairing/caps:** deterministic OT pairing (PCA-50 Gram embedding, squared Euclidean cost, ε=0.05·mean(C), 200 Sinkhorn iters, linear sum assignment) is sound; 696/1,286 conditions use treated replacement to reach 27 pairs; per-slot caps 26/26/27/27 yield matched slot fractions but 23.76% of sequence slots reuse a treated PB index. Official exact sampling/cap protocol unpublished.
5. **BN/row-budget inference:** released BN stats are momentum-0.1 EMA, not exact population moments; `num_batches_tracked=6828` implies ≈27.97M rows only under batch 4096, 1 epoch, no accumulation. Report’s feature comparison should carry this EMA caveat.
6. **Shifted/unshifted invariance:** any pure gene-agnostic MLP gives identical features for shared genes, but shifted protocol **drops clean gene 0** while unshifted/custom include it. TSPAN6 is DE in 2/956 eval conditions (`sciplex3|A549|AT9283|10`, `sciplex3|K562|Dasatinib|0.1`), so shifted vs unshifted differs by up to 1.2×10⁻⁶ overall (`sign_acc` 1.45×10⁻⁶) and per-condition max `r2_seq` 0.00119/sign 0.00170; not a general invariance guarantee. Shift remains essential for prior alignment and full-pipeline prompt/token mapping.
7. **`condition_mean` diagnostic:** 1,043,932 rows / 255 steps / 5 seeds; not a slot-1 collapse (all 121 pert keys cover 4–12 conditions; only 18 exact-zero targets); target granularity matches condition-level evaluation, but it is an exploratory diagnostic against the per-PB §M.2.2 protocol and overpred ratios <1 represent strong shrinkage/underprediction, not uniformly better calibration.
8. **Split tiers/units:** `unseen_drug`/`unseen_moa` `eqm6_partial`, `unseen_pert_cell` `proxy` are stated accurately; but `unseen_moa` is a single drug/MoA class across doses/lines, and condition bootstrap ignores within-drug/pair correlation.

---

## 4. Independent recomputation vs reported results

### 4.1 Official decoder oracle sanity gate (shifted, appropriate slots; 956 conditions)

Independent pure-NumPy values (overall 956; reports match to ≤4.6×10⁻⁵ for sign, ≤1.9×10⁻⁶ otherwise):

| Split | N | `r_full` | `R²_full` | `r_seq` | `R²_seq` | top-100 `r` | top-100 `R²` | `r_res` | sign acc | overpred | RMSE seq |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `unseen_drug` | 780 | 0.9841 | 0.9685 | 0.9547 | 0.6434 | 0.9569 | 0.9035 | 0.4955 | 0.2824 | 0.2974 | 0.0660 |
| `unseen_moa` | 12 | 0.9873 | 0.9746 | 0.9763 | 0.8704 | 0.9646 | 0.9134 | 0.4804 | 0.1998 | 0.1925 | 0.0664 |
| `unseen_pert_cell` | 164 | 0.9852 | 0.9704 | 0.9500 | 0.6525 | 0.9614 | 0.9166 | 0.3577 | 0.2555 | 0.3441 | 0.0632 |
| **All** | **956** | **0.9843** | **0.9689** | **0.9542** | **0.6478** | **0.9578** | **0.9059** | **0.4716** | **0.2768** | **0.3041** | **0.0656** |
| *Fig. A.4 target* | — | — | — | — | — | *0.92* | *0.84* | — | — | — | — |

- Unshifted/clean overall differs by max 1.45×10⁻⁶ (`sign_acc` 0.276785 vs 0.276786; `r2_seq` +1.22×10⁻⁶; `r2_top100` +1.05×10⁻⁶); this is due only to dropping clean gene 0 in 2 conditions, not exact invariance.
- Convention sensitivity independently reproduces sanity JSON: rank_half `r_res=0.5746`, sign `0.4544`; slot-0 one-hot `0.8129/0.4030`; slot-7 one-hot `0.8946/0.5466`; 1-based rank `0.4081/0.2617`; is_up ±1 `−0.2276/0.2047`.
- **Verdict nuance:** full-vocab and top-100 definitions exceed target `r=0.92/R²=0.84`; sequence-only `R²_seq=0.648` is below target 0.84 and below the no-op `x_base` baseline point estimate on 2/3 splits. The report already caveats sequence COD/unpublished Fig. A.4 definition; headline “PASSED with caveats” should be worded as “target met on full/top100 only; sequence-gene COD fails target and baseline.”

### 4.2 Baselines — decisive check (independently computed)

`x_base` = condition-specific `max(0, true_ctrl_mean + train-only prior_delta)` with no decoder. `split_mean_profile` predicts every condition by the split mean true treated profile; `split_mean_delta_on_ctrl` uses `max(0, ctrl + split-mean true delta)` (transductive oracle-style split baseline); `ctrl_only` predicts true `ctrl_mean`.

| Baseline / split | `R²_full` | `R²_seq` | `R²_top100` | RMSE seq |
|---|---:|---:|---:|---:|
| **`x_base` only** — `unseen_drug` | **0.9614** | **0.6576** | **0.8316** | 0.0852 |
| `x_base` only — `unseen_moa` | 0.9729 | 0.8671 | 0.8918 | 0.0782 |
| `x_base` only — `unseen_pert_cell` | 0.9636 | 0.6934 | 0.8530 | 0.0772 |
| split-mean profile — `unseen_drug` | 0.7587 | 0.5445 | 0.4377 | 0.1553 |
| split-mean profile — `unseen_moa` | 0.7619 | 0.7853 | 0.4594 | 0.1454 |
| split-mean profile — `unseen_pert_cell` | 0.7587 | 0.5867 | 0.4412 | 0.1429 |
| split-mean delta on ctrl — `unseen_drug` | 0.9622 | 0.6720 | 0.8282 | 0.0890 |
| split-mean delta on ctrl — `unseen_moa` | **0.9780** | 0.8847 | 0.9173 | 0.0734 |
| split-mean delta on ctrl — `unseen_pert_cell` | 0.9673 | 0.7022 | 0.8480 | 0.0773 |
| ctrl only — `unseen_drug / moa / pert` | 0.9606 / 0.9745 / 0.9658 | 0.6474 / 0.8459 / 0.6700 | 0.8190 / 0.8883 / 0.8385 | 0.0929 / 0.0869 / 0.0839 |

Comparison with models (independent seed-averaged a50):

| Split | Model | `R²_full` | `R²_seq` | `R²_top100` | RMSE seq |
|---|---|---:|---:|---:|---:|
| `unseen_drug` | official | 0.9685 | 0.6434 | 0.9035 | 0.0660 |
| | custom a50 | 0.9713 | 0.7817 | 0.9234 | 0.0406 |
| `unseen_moa` | official | 0.9746 | 0.8704 | 0.9134 | 0.0664 |
| | custom a50 | 0.9756 | 0.9613 | 0.9244 | 0.0398 |
| `unseen_pert_cell` | official | 0.9704 | 0.6525 | 0.9166 | 0.0632 |
| | custom a50 | 0.9736 | 0.7906 | 0.9346 | 0.0396 |

- **Custom a50 beats `x_base` significantly on all expression metrics and splits:** paired a50−x_base `R²_full` +0.00984 [+0.00802,+0.01196] / +0.00274 [+0.00049,+0.00677] / +0.01002 [+0.00564,+0.01544]; `R²_seq` +0.12406 [+0.03766,+0.19890] / +0.09416 [+0.03686,+0.16229] / +0.09723 [+0.03343,+0.15109]; `R²_top100` +0.09184 [+0.07795,+0.10663] / +0.03261 [+0.00677,+0.07585] / +0.08167 [+0.05290,+0.11586]; RMSE seq −0.0447/−0.0383/−0.0376 (all CIs exclude 0).
- **Official beats `x_base` significantly on full/top100** (paired CIs positive all splits) but **not on sequence `R²` point-wise for drug/pert** (paired official−x_base `R²_seq` −0.0142 [−0.0427,+0.0104] / +0.0032 [−0.0416,+0.0391] / −0.0408 [−0.1048,+0.0050], all span 0); split-mean-delta oracle baseline exceeds official `R²_seq` on all 3 splits (0.672 vs 0.643; 0.885 vs 0.870; 0.702 vs 0.653) and exceeds both models on `unseen_moa` full `R²` (0.9780; N=12 single drug).
- **Interpretation:** unlike Norman, full-vocab/top-100 official COD is not baseline-dominated (official improves over `x_base` by 0.2–0.7 pp full and 2–7 pp top100; custom further by 0.2–1.0 pp full and 2–3 pp top100), but absolute improvements over `x_base` on full-vocab are small and baseline-based; sequence COD official actually trails `x_base` point estimates. Custom α=50 is the only decoder that improves every expression metric over both `x_base` and official in all splits. Condition-mean cm1 also beats `x_base` significantly on all three `R²` metrics (paired CIs positive; values 0.9686/0.8095/0.8885; 0.9746/0.9293/0.9131; 0.9697/0.8048/0.8963), though with ratio <1 shrinkage.

### 4.3 Primary/ablation metrics and reporting accuracy

Independent overall/all-split summary (seed-averaged where 5 seeds; full values in committed summary JSON):

| Variant | `R²_full` (drug/MoA/pert) | `R²_seq` | `r_res` | sign acc | overpred ratio | RMSE seq |
|---|---|---|---|---|---:|---:|
| official | 0.9685 / 0.9746 / 0.9704 | 0.6434 / 0.8704 / 0.6525 | 0.4955 / 0.4804 / 0.3577 | 0.2824 / 0.1998 / 0.2555 | 0.297 / 0.193 / 0.344 | 0.0660 / 0.0664 / 0.0632 |
| custom a50 | 0.9713 / 0.9756 / 0.9736 | 0.7817 / 0.9613 / 0.7906 | 0.9469 / 0.9537 / 0.8609 | 0.8403 / 0.8267 / 0.6788 | 0.831 / 0.683 / 0.672 | 0.0406 / 0.0398 / 0.0396 |
| custom a1 | 0.9685 / 0.9747 / 0.9721 | −7.057 / 0.6959 / −0.0053 | 0.9526 / 0.9600 / 0.9492 | 0.9625 / 0.9911 / 0.9376 | 3.041 / 3.112 / 2.289 | 0.0847 / 0.0800 / 0.0601 |
| condmean cm1 | 0.9686 / 0.9746 / 0.9697 | 0.8095 / 0.9293 / 0.8048 | 0.9286 / 0.9469 / 0.9178 | 0.8946 / 0.8772 / 0.8983 | 0.491 / 0.473 / 0.361 | 0.0521 / 0.0479 / 0.0549 |

- Independent means match committed `sciplex_oracle_metrics_primary.csv`: **max abs diff 2.2×10⁻⁵ excluding sign/rank metrics**; worst sign/rank diffs ≤1.19×10⁻³ (cm1 MoA sign 0.87718 vs reported 0.87599) due float64 vs torch float32 sign boundary; all point conclusions unchanged. Paired point means match committed paired diffs (small CIs differences are 2000-vs-5000 bootstrap / sign-boundary noise).
- **Official−custom a50 paired:** all reported favorable differences reproduce; e.g. `R²_seq` −0.1383 [−0.2318,−0.0457] / −0.0909 [−0.1949,−0.0226] / −0.1381 [−0.2438,−0.0482]; `r_res` −0.4514 [−0.4914,−0.4130] / −0.4733 [−0.7660,−0.2510] / −0.5032 [−0.5751,−0.4339]; `sign_acc` −0.5579 / −0.6270 / −0.4232; RMSE seq +0.0255/+0.0266/+0.0237 (CI exclude 0). Claim “all paired diffs exclude 0 in favor of custom” holds for the headline/full-vocab/sequence/top100/residual/sign/RMSE/overpred metrics; **not literally for all metrics**: `bias_full` official−custom is negative with CI excluding 0 on all splits (official signed mean bias closer to 0 by ~0.00004–0.00012; both tiny), and `frac_overpred` is lower for official because it under-scales; residual `bias_seq/bias_res` and every continuous expression metric still favor custom.
- **Ablation α=50−α=1** independently matches: overall `R²_full` +0.0025 [+0.0021,+0.0029] (799/157), `R²_seq` +6.535 [+3.34,+10.65] (799/157; driven by α=1 negative COD), top100 `R²` +0.0177 [+0.0141,+0.0213] (650/233), `r_res` −0.0199 [−0.0256,−0.0149] (α=1 slightly better, 298/658), `sign_acc` −0.1462 [−0.1544,−0.1385] (α=1 higher), `overpred_ratio` −2.111 [−2.25,−1.98], `RMSE_seq` −0.0401 [−0.0426,−0.0376]. Per split values match report.
- **Seed variability:** 5 seeds per custom variant are real (all model hashes/parameters distinct); seed-mean SDs match report (`a50 R²_seq` SD 0.100/0.014/0.071; `r_res` 0.010/0.012/0.105; sign 0.133/0.166/0.150; `α1 R²_seq` 3.77/0.17/0.71; cm1 `R²_seq` 0.032/0.007/0.021).
- **Condition-mean diagnostic:** independently reproduced; sign range is 87.6–89.8% (not 89–90%; MoA 87.7%); overpred ratio 0.36–0.49 means shrinkage, not better calibration. It beats `x_base` significantly on all R² metrics but is a single target-granularity diagnostic, not a like-for-like official-protocol comparison.
- **Slot diagnostics:** independent slot-specific-prior diagnostics match committed slot CSV (official slot7 `r_res` 0.894/0.903/0.883, sign 0.545/0.531/0.540; appropriate routed values match); these are slot7+global-prior, not “keeping same prior”. Sanity convention one-hot-only slot7 differs slightly (0.898/0.914/0.876; sign .547/.534/.547).
- **Artifacts:** all 15 runs ×6 files match committed manifest; official + custom layouts exact; train loss/std/wall means match report; no duplicate seeds/checkpoints.

---

## 5. Findings, discrepancies, and required corrections

| ID | Severity | Finding | Evidence | Required correction |
|---|---|---|---|---|
| **F1** | **Medium** | Main expression-reconstruction tables omit `x_base`/split-mean baselines; official sequence COD is below `x_base` point estimate on 2/3 splits. | Independent baseline table §4.2: `x_base` `R²_seq` 0.6576/0.8671/0.6934 vs official 0.6434/0.8704/0.6525; `R²_full` 0.9614/0.9729/0.9636 vs official 0.9685/0.9746/0.9704; custom a50 0.7817/0.9613/0.7906 seq, 0.9713/0.9756/0.9736 full. Split-mean-delta baseline `R²_seq` 0.6720/0.8847/0.7022 beats official all splits; full MoA 0.9780 beats both. Paired custom−x_base CIs positive all splits; official−x_base seq CIs span 0. | Add `x_base` and split-mean baselines to §0/§6/§7; state official full/top100 beat `x_base` but sequence COD trails it point-wise on drug/pert; custom beats `x_base` significantly all 3 metrics/splits; note MoA transductive baseline caveat. Keep relative official-vs-custom conclusions. |
| **F2** | **Medium** | Zero→up training slab distortion understated; train/eval zero-policy mismatch unmentioned. | 3,323,586/27,664,198 (12.01%) exact-zero targets labeled up (`is_up=1`, target 0); slot0 30.59% zeros; drop policy would retain 24,340,612 rows and slot0 share 19.35% (not ~21%); eval uses drop with only 5/163,086 zero delta rows (0.0031%), no drop-trained ablation. | Report exact zero counts/fractions, rank/target impact, correct 19.35%; state train `up` vs eval `drop` and negligible eval zero count; note drop-policy training sensitivity unmeasured or run ablation. |
| **F3** | **Medium** | Effective split units/pseudoreplication understated. | `unseen_moa` N=12 = 1 compound (Lapatinib, 1 MoA) × 3 lines × 4 doses; `unseen_pert_cell` 164 = 41 pairs × 4 doses; `unseen_drug` 780 = 65 drugs ×12 conditions; condition bootstrap treats correlated conditions independent. Tiers are correctly labeled. | Add effective-unit/clustering caveat; do not describe MoA as 12 independent MoAs; consider cluster bootstrap/drug-pair summaries; retain tier caveat. |
| **F4** | **Low** | Pairing replacement/duplication not quantified. | 696/1,286 (54.1%) conditions have <27 PBs (median 26, min 2, max 86; 624<26), sampled with treated replacement; 32,386/136,316 (23.76%) treated-sequence slots duplicate a treated PB index after 26/26/27/27 caps; controls distinct; pairing cache clean. | Add replacement/duplication rates and sensitivity caveat; row-budget/slot match is heuristic. |
| **F5** | **Low** | Numeric/wording/interpretation errors in report. | §7 r=0.946 should be 0.9833 for custom a50 drug sequence (0.946 is `r_res`); “mean across splits” mislabeled; custom rows omit r². Condition-mean sign actual 87.6–89.8% not 89–90%. Paired table CIs differ from CSV at 3rd–4th decimal (e.g. drug `R²_seq` low −0.2320 vs −0.2318; `r_res` low −0.4910 vs −0.4914; sign low −0.5690 vs −0.5686). §0 “dose intersections 0” → `(cell_line,drug,dose)` triples only. §6.3 slot7 numbers are slot7+global prior, not one-hot keeping same prior (same-prior values 0.898/0.914/0.876, sign .547/.534/.547; sanity convention slot7 overall .8946/.5466). Shifted/unshifted max diff 1.45×10⁻⁶ (`sign_acc`) /1.22×10⁻⁶ (`r2_seq`), because TSPAN6 DE in 2/956 conditions; shifted omits clean gene0 (2 rows; max per-condition `r2_seq` diff .00119); not mathematically invariant. §6.1 “no metric significant official advantage” too broad: signed `bias_full` official−custom is negative with CI excluding 0 all splits (~1e-4), and `frac_overpred` is lower for under-scaling official. MLP depth-threshold probe and single-cell Wilcoxon ~30–50 DEG claims lack committed artifacts. | Fix typo/labels/ranges/CI rounding; clarify triple disjointness; label slot7 diagnostics correctly; qualify shift invariance and paired dominance/bias statements; remove or commit artifacts for scratch probes. |
| **F6** | **Low** | Protocol/provenance caveats not explicit. | BN running stats are EMA (momentum 0.1), not population moments; row budget 27.97M only under batch 4096/1 epoch/no accumulation; random micro-pseudobulking vs paper balanced k-means; DE uses full control-half pools; exact Google DE unpublished. `environment_versions.json` records `repo_commit b91129e` (pre-SciPlex) not `19ad31c`; baseline parity check only asserts reproduction columns/ms_raw/bundle prior tolerance .004 and cg_pop=ms_paired, not Paper MS/CG/UB (`ub_hvf` differs by −0.045 from Paper UB on `unseen_moa`: 0.7797 vs 0.825, though shown). | Add EMA/row-budget, random-vs-kmeans, full-control-DE caveats; refresh environment commit; label baseline parity as reproduction-column parity only. |
| **F7** | **Low** | Stale code comment on condition-mean slot-1 collapse. | `training_data_sciplex.py` comment says single-condition compounds make slot-1 residual zero; all 121 train pert keys cover 4–12 conditions, condition-mean has only 18 exact-zero targets (slot1 17) / 1,043,932 rows; slab block recompute exact 0.0. | Remove/correct comment; no result change. |

No high/critical findings. No leakage, data corruption, checkpoint duplication, or fabricated number was found. Headline claims **not** requiring numeric reversal: custom α=50 improves residual fidelity/sign/RMSE and continuous expression metrics over official on all three splits with paired CIs excluding 0; custom beats `x_base` on all three expression metrics; α=50 vs α=1 ablation direction/significance holds; seed variation is genuine; official sanity gate reproduces and `+1` shift is handled correctly.

---

## 6. Residual risks and recommended actions

1. **Correct the report per F1–F7** before citing it as a clean validation: add baselines, correct §7 typo and zero-policy counts, disclose effective units, qualify slot7 shift/diagnostics and paired-bias claims.
2. **Treat this as reconstructed-split decoder-only validation, not exact Google protocol:** random micro-pseudobulking, full-control-half DE, unpublished Google caps/OT/DE/private partition, EMA BN comparison, and no raw UMI-matrix bitwise re-extraction in this audit (CPU-light scope) remain.
3. **Optional high-value follow-ups:** train a zero-drop α=50 ablation to quantify F2; cluster-bootstrap/aggregate by drug/pair particularly for `unseen_moa` (N=1 drug) and `unseen_pert_cell` (41 pairs); add a small `M=1` or coupled-generation check only if GPU availability returns (not part of this workstream, no GPU used here).
4. **Artifact provenance:** regenerate `environment_versions.json` after committing `19ad31c` so `repo_commit` is current; add a committed tiny test or script for SciPlex shifted-vs-reproduction reconstruction (existing tests cover layout and sequence shift helper, not full shifted `reconstruct_expression` parity).

---

## 7. Reproduce this audit

```bash
PY=/home/bioarmbox/stuff/cellgemma-decoders-sciplex/.venv/bin/python
cd /home/bioarmbox/stuff/cellgemma-decoders-audit-sciplex
PYTHONDONTWRITEBYTECODE=1 $PY scripts/independent_audit_sciplex.py \
  --out-json /home/bioarmbox/stuff/cellgemma-decoders-work/audit_sciplex/independent_audit_sciplex.json
```

The audit script takes ~4 minutes CPU-only (lighter if `--skip-prior-pass`), writes the full independent results JSON; the committed compact summary is `reports/audit_sciplex/independent_audit_summary.json`. `pytest tests -q` (`16 passed`) and `ruff check src scripts tests` (clean) were verified in this worktree; the audit script itself passes ruff.
