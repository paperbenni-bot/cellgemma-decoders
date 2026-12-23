# Independent audit of Norman custom `ExpressionDecoder` validation workstream

**Audit date:** 2026-12-23  
**Audited worktree/branch:** `/home/bioarmbox/stuff/cellgemma-decoders-audit` · `audit-decoder-training` @ `b91129e`  
**Audit scripts added (uncommitted until the audit commit):**
- `scripts/audit_independent_eval.py` — independent pure-NumPy decoder forward pass, feature/sequence builder, metric implementation, artifact/seed/BN checks, paired bootstrap aggregation (does **not** import `cellgemma_decoders` or the reproduction package).
- `scripts/audit_training_slab.py` — independent slab accounting, block-wise recomputation against exported PBs/priors/pairings, streaming full-slab statistics, zero-policy checks.
- `scripts/audit_raw_and_de.py` — raw GEO file hash/count checks, raw-pseudobulk recomputation, extraction↔bundle parity, independent scipy `rankdata` Wilcoxon spot checks.
- Machine-readable summary of independent results: [`reports/audit_decoder_training/independent_audit_summary.json`](audit_decoder_training/independent_audit_summary.json).

**Work/scratch outputs:** `/home/bioarmbox/stuff/cellgemma-decoders-work/audit/` (read-only shared data was not modified; only `work/audit/` and a scratch CPU retrain under `work/audit/` were written).

---

## 0. Verdict

**Credible and reproducible as a leakage-controlled, decoder-only validation on the independently reconstructed `eqm6_locked` Norman split, with documented assumptions — but it is not an exact reproduction of Google's private preprocessing or of Fig. A.4.**

- **No leakage, split contamination, evaluation bug, checkpoint-format bug, or fabricated headline number was found.** Every headline number in the report was independently reproduced (official sanity gate to ≤2.8e-6; custom/ablation metrics to ≤1e-4; paired-difference means essentially exact), and all 19 decoder artifacts / 114 files match the committed manifest hashes.
- **Main corrections are reporting/interpretation issues and protocol caveats**, not broken computation:
  1. **(Medium)** The main expression-reconstruction table omits the `x_base` prior baseline, which **beats both decoders on `both_genes_seen`** (e.g. `R²_seq` baseline 0.9910 vs official 0.9747 and custom 0.9586; `R²_full` baseline 0.9936 vs 0.9897/0.9855; `RMSE_seq` baseline 0.093 vs 0.164/0.201). "Official slightly better than custom" is true relatively, but both models degrade expression COD relative to the no-op baseline on that split.
  2. **(Medium)** The condition-mean 150-epoch diagnostic is numerically reproducible, but is a **single-seed, 150-epoch, condition-mean-target diagnostic** against a 1-epoch official recipe; its `overpred_ratio` < 1 on 2/3 splits means underprediction/shrinkage rather than unambiguously "better". "Beats official on every metric" / "gap eliminated" needs softer, explicit qualification.
  3. **(Medium/Low)** Protocol caveats should be made more prominent: the extraction inherits the reproduction builder's **random micro-pseudobulking**, whereas paper §M.2.2 describes PCA-balanced k-means grouping; DE masks use **all 1,975/1,976 control-half PBs** (no matched cap) at `|z| ≥ 4.2`; the custom slab feature distribution differs from released BN statistics in several features (`N_down` 479.7 vs 428.7, `x_base` 1.016 vs 0.894, `is_up` 0.485 vs 0.538); and the split tier is `eqm6_locked` (documented).
  4. **(Low)** Report discrepancies: §2 detailed MeanShift numbers do not match `mean_shift_leaderboard.json` (0.5424/0.6394 vs actual 0.5421/0.6387; sems 0.0242/0.0232 vs 0.0241/0.0227); the `no_bounded_exponential` sensitivity variant is mislabeled (it clamps the bounded-exp output rather than bypassing Eq. M.9); the exploratory per-PB `r≈0.935/R²≈0.874` sentence has no committed script/artifact; `overprediction 0.18–0.30` for condition-mean-1ep should read *underprediction/overprediction ratio*; Fig. A.4 "match" relies on a post-hoc top-100-|Δ| subset and COD rather than squared Pearson.

**Recommendation:** Accept the workstream as valid decoder-only evidence after the report corrections in §5 below. Do not claim exact paper-protocol reproduction, and include the prior baseline in any expression-reconstruction claim. The `eqm6_locked` split provenance and the unpublished official sampling/DE details remain residual risks.

---

## 1. Methodology

The audit used independent code paths wherever practical:

1. **Raw / extraction / DE**
   - Verified SHA-256 and byte sizes of all four raw GEO `GSE133344` files against `environment_versions.json`.
   - Read raw labels/barcodes/identities and independently reproduced the raw cell counts and per-condition counts.
   - Used the read-only reproduction builders (`_load_norman_matrix`, `_micro_pseudobulks_compact`, `disjoint_control_split`) to regenerate all 3,951 control micro-pseudobulks and sampled train/eval condition pseudobulks from raw counts, plus one manual pseudobulk loop, and compared **bitwise** to the exported `.f32` arrays.
   - Recomputed Wilcoxon `|z|` independently with `scipy.stats.rankdata` (tie-corrected Mann–Whitney two-sided) for 6 conditions spanning train and all 3 eval splits, and compared against `de_train.npz` / `de_eval.npz`.
   - Recomputed all condition means/priors from exported `.f32` arrays and compared to both `prepared/norman_decoder` and `prepared/norman/*` EvalBundles.

2. **Training slabs and artifacts**
   - Streamed the full 40.2M-row primary slab (plus zero-drop and condition-mean slabs) to verify metadata means/vars/slot counts.
   - Independently recomputed 18 sampled `(condition, slot)` blocks directly from exported PBs, half-A pairings and priors, and compared features/`x_base`/targets exactly.
   - Checked all 19 decoder directories: `config.json`, safetensors keys/shapes/aliases, trainable/state-dict element counts, `mean_delta_global.json`, hyperparameters, `num_batches_tracked`, BN running stats vs slab metadata, loss/run-summary consistency, SHA-256 hashes and pairwise weight distances across seeds.
   - Confirmed all 114 manifest file hashes against disk; checked custom checkpoints load into the reproduction `ExpressionDecoder` class with zero forward difference.

3. **Independent evaluation**
   - Implemented a pure-NumPy decoder forward (BN eval with eps 1e-5, 3×32 ReLU MLP, bounded exponential Eq. M.9) from raw safetensors keys and verified it matches the reproduction `ExpressionDecoder` to `7.6e-7` (official) and `2.8e-7` (custom seed 0).
   - Independently rebuilt condition means, train-only priors, `x_base = max(0, x_ctrl + Δ̄)`, δ targets, DE masks, Eq. M.8 interleaved sequences (+ unipolar tail), 12-dim features and all metrics from primary arrays, then evaluated the official decoder and all 19 custom checkpoints on all 135 held-out conditions and diagnostic slots.
   - Recomputed paired differences and bootstrap CIs (2,000 resamples vs report 5,000) and compared to `reports/results/`.

---

## 2. Leakage, split integrity, and extraction (claim a)

**Verdict: confirmed within the reconstructed split.** No train/eval condition, cell, pseudobulk, gene, control, prior, DE-mask or evaluation leakage was found.

Independent checks (details in `independent_audit_summary.json`):

| Check | Independent result |
|---|---|
| Raw GEO files | All 4 byte sizes + SHA-256 match `environment_versions.json`; 33,694 genes, 111,668 barcodes, 111,445 labeled cells; 11,855 control cells; 236 non-control condition labels (101 train + 135 eval) |
| Condition disjointness | Train ∩ eval conditions = ∅; 101 train (71 singles, 30 combos), 135 eval (36/89/10), exactly matching the manifest (`evaluation` labels canonicalized by sorting `+` constituents) |
| Cell/PB counts | train 51,330 cells / 17,078 PBs; eval 48,260 cells / 16,044 PBs (4,414 + 10,961 + 669); every condition `n_pb = floor(n_cells/3)` and per-condition raw counts match exactly |
| Raw→exported PBs | All 3,951 control PBs recomputed from raw **bitwise equal** (`max_abs_diff=0.0`); 6 sampled condition PB blocks (train + 3 eval splits) recomputed from raw **bitwise equal** (`0.0`); manual pseudobulk loop `0.0` |
| Control split | Half A 1,975 / half B 1,976, disjoint, union = 0..3950; raw permutation exactly reproduces stored indices and `ctrl_mean_a`/`b` **bitwise** |
| Pairing cache | 101 conditions × 150 pairs; control indices are valid unique positions into the half-A pool (max 1,974 < 1,975); treated indices all < condition `n_pb`; 51 conditions have <150 PBs and are upsampled with replacement (3,982 repeated treated slots), exactly as documented |
| Priors | `delta_cell`, `delta_global` (= identical), 71 single priors, 101 train priors, 30 additive priors all reproducible from train PBs + half A only; no eval condition in `prior_names`; recomputed-from-export max diffs 7.8e-6 (cell) / 9.6e-6 (singles) / 1.8e-5 (additive) |
| Extraction ↔ bundle parity | `both_genes_seen`: treated/ctrl means max diff **0.0**, priors **0.0**; `one_gene_seen` & `both_genes_unseen`: means/ctrl **0.0**, priors **7.45e-8**; `sampled_ctrls` present with M=16; bundle genes = 18,149 extracted/official vocab |
| Unseen genes | 34 unseen single genes disjoint from train genes; `both_genes_unseen` genes all outside train singles; eval combo genes not in train singles are exactly the unseen set |
| DE masks | 6-condition scipy independent recomputation: mask agreement **100%**, max `|Δz|` 1.5e-6 (float32 storage rounding), selected gene counts equal; train/eval DE condition sets disjoint; DE counts match reported ranges (train mean 617.74, eval mean 665.41) |
| Training slab isolation | All 101 `condition_slot_rows.pert_id` are train conditions; slot-6 conditions are exactly the 30 train combos whose constituents are train singles; no eval conditions in slab; 18 recomputed blocks match slab features/`x_base`/targets to **0.0** (condition-mean target diff ≤2.4e-7) |
| Priors vs HF global | Independently confirmed `r=0.9652685`, cosine 0.9654265, rel-L2 0.262260 for cell prior vs HF `mean_delta_global.json`; additive mean prior r=0.9255, rel-L2 0.8462 |
| Split tier | Manifest hash `e6a45297…` matches; `norman_2019` considered tier **`eqm6_locked`** (all counts match); report states this caveat in §8.1 |

**Residual risk:** `eqm6_locked` is a reconstruction, not Google's private split; official decoder training could have seen a slightly different partition. No way to verify without Google's split. Report is honest about this.

---

## 3. Protocol fidelity (claims b, c, e)

**Confirmed correct implementation choices (verified by code inspection + independent recomputation):**
- Features: `is_up` binary 0/1, 0-based rank within sign, `N_up`/`N_down`, 8-dim task one-hot; features match across training slab, independent builder and released/reproduction code convention.
- Sequence construction: Eq. M.8 interleave + unipolar tail; responsive genes from condition-level DE mask; unique genes (`duplicate_frac=0`); no exact-zero residual in any eval sequence or any of 89,830 eval mask genes.
- Target/baseline: `x_base = max(0, x_ctrl + Δ̄)`, `δ = y_pert − x_base`; priors Eq. M.4–M.7 train-only; single-context implies `Δ̄_cell = Δ̄_global` bitwise; additive for all 30 train combos and 36 `both_genes_seen` eval combos from train singles only.
- Slot routing: `both_genes_seen` → slot 6 additive; `one_gene_seen` / `both_genes_unseen` → slot 2 cell; diagnostic slots 0/2/6/7; slot 1 unavailable at eval; slots 3/4/5 dead in release BN.
- Decoder: exact `BatchNorm1d(13) → Linear(13,32)+ReLU → Linear(32,32)+ReLU → Linear(32,32)+ReLU → Linear(32,1)`, bounded exponential Eq. M.9 (`eps=1e-6`, `max_exp_arg=88`), asymmetric MSE α=50 (`w=50` if `|pred|>|target|` else 1), Adam lr=1e-3, 1 epoch, batch 4,096, no early stopping/selection.
- Artifacts: 18 keys identical to released `norman` decoder, duplicate `bn0.*` / `mlp.0.*` alias copies equal, 2,619 unique trainable params / 2,699 state-dict elements; all 19 custom checkpoints load in reproduction class and match NumPy forward to <1e-6; `mean_delta_global.json` equals train-only `delta_global` exactly (max diff 0.0); configs/hashes/loss curves/run summaries consistent.
- Training data/BN evidence: primary slab 40,236,900 rows (150 per condition-slot; 65,100 sequences); 9,824 batches; custom BN `num_batches_tracked`=9,824; primary BN slot running means ≈0.230–0.235 (vs data 0.2326) and slot 6 ≈0.070 (vs 0.0696); zero-drop slab 37,934,650 rows/9,262 steps; condition-mean slab 205,854 rows, slot 1 has 0 rows and max slot-1 residual 2.2e-16 (confirms exact Eq. M.4 collapse); cm1 BN steps 51; cm150 steps 7,650.
- Zero-policy: primary `δ≥0→up` includes 2,302,250 exact-zero target rows (5.72% of slab), all with `is_up=1`; drop slab has zero exact-zero targets and matches reported stats exactly.
- Seeds: all model hashes distinct; pairwise parameter L2 distances 13.3–14.3 (a50), 15.9–17.0 (a1), 8.2–8.5 (cm1); per-seed metric seed SDs nonzero and match report (e.g. a50 `R²_seq` SD 0.00123/0.00376/0.00218, `r_res` SD 0.0057/0.0096/0.0069, sign SD 0.0168–0.0279).
- Artifact manifest: 19 decoder directories, 114 files, all listed bytes and SHA-256 match disk.

**Protocol assumptions/deviations to flag (see §5):**
1. Paper §M.2.2 describes variance-preserving **balanced k-means PCA micro-pseudobulking**; reproduction `build_norman` and extraction use **random-permutation** micro-pseudobulking (`_micro_pseudobulks_compact`). Extraction matches `build_norman` bit-exactly (confirmed), but `build_norman` itself is not identical to that paper sentence. Internal comparisons are fair; absolute comparison to Google's decoder/Fig. A.4 may differ.
2. DE uses all control-half PBs (1,975/1,976) vs condition PBs, `|z|≥4.2`; reproduction's own top-20 stack statistic caps controls at 500; paper does not specify exact control pool/pairing for DE. Report notes sensitivity qualitatively; should state explicitly.
3. Custom slab feature distribution vs released BN stats is close in slot fractions/row count (+3.9%) but not in every feature: `is_up` 0.485 vs 0.538, `N_down` 479.7 vs 428.7, `x_base` 1.016 vs 0.894, and feature variances differ 10–20%. Slot fractions equal by construction (150 sequences/condition-slot × all DE genes); BN inference is from EMA running stats (`momentum=0.1`), not exact population stats. This is a reconstructed budget, not a verified official sampling rule.
4. BatchNorm `num_batches_tracked=9459` → 38.74M rows is a reasonable inference but depends on batch size 4096, 1 epoch and no accumulation; exact official schedule is unpublished (report says so).
5. Paper text says directional sign ±1 and 1-based rank while released code/BN use binary 0/1 and 0-based rank; both sides consistently use the release convention (correctly documented in the protocol doc/report).

---

## 4. Independent recomputation vs reported results (claims b–e)

### 4.1 Official decoder oracle sanity gate (135 held-out conditions, appropriate routing)

Independent pure-NumPy evaluation (no `cellgemma_decoders` import) gave:

| Split | N | `r_full` | `R²_full` | `r_seq` | `R²_seq` | top-100 `r` | top-100 `R²` | `r_res` | sign acc | wrong sign |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `both_genes_seen` | 36 | 0.9949 | 0.9897 | 0.9878 | 0.9747 | 0.9663 | 0.9256 | 0.6661 | 0.5133 | 0.4867 |
| `one_gene_seen` | 89 | 0.9958 | 0.9916 | 0.9890 | 0.9752 | 0.9632 | 0.9096 | 0.7143 | 0.5279 | 0.4721 |
| `both_genes_unseen` | 10 | 0.9955 | 0.9908 | 0.9910 | 0.9799 | 0.9657 | 0.9236 | 0.7663 | 0.5161 | 0.4839 |
| **All** | **135** | **0.9956** | **0.9910** | **0.9888** | **0.9754** | **0.9642** | **0.9149** | **0.7053** | **0.5231** | **0.4769** |

Max absolute difference vs `sanity_gate_norman.json`: 2.8e-6 (`r_res`), all other metrics ≤1.4e-6. Independent `halfrank` diagnostic: `r_res=0.8568`, `sign_acc=0.8074` (matches 0.8568/0.8074). Reported target `r=0.96/R²=0.93` matches the figure OCR (`R²=0.93`, `r=0.96`). **All sanity-gate numbers are confirmed.**

### 4.2 Custom vs official vs ablations (independent, seed-averaged per-condition means)

All independent summary values match `oracle_metrics_primary.csv` within **7.3e-5** (rounding/float32 accumulation; official matches sanity gate to 3e-6). Key independent values (both seen / one seen / both unseen):

| Variant | `R²_full` | `R²_seq` | `r_res` | `r_delta_full` | sign acc | overpred ratio | `RMSE_seq` |
|---|---|---|---|---|---|---|---|
| **`x_base` baseline (no decoder)** | **0.9936 / 0.9907 / 0.9891** | **0.9910 / 0.9686 / 0.9703** | — | — | — | 0 | **0.0930 / 0.1623 / 0.1731** |
| official | 0.9897 / 0.9916 / 0.9908 | 0.9747 / 0.9752 / 0.9799 | 0.6661 / 0.7143 / 0.7663 | 0.7370 / 0.6254 / 0.6858 | 0.5133 / 0.5279 / 0.5161 | 2.28 / 1.11 / 0.94 | 0.1640 / 0.1501 / 0.1454 |
| **a50 per-PB (5 seeds)** | 0.9855 / 0.9907 / 0.9907 | 0.9586 / 0.9675 / 0.9802 | **0.9348 / 0.8977 / 0.9346** | 0.6807 / 0.6968 / 0.7456 | **0.9400 / 0.9510 / 0.9467** | 3.80 / 2.01 / 1.58 | 0.2012 / 0.1590 / 0.1431 |
| a1 per-PB (5) | 0.9781 / 0.9836 / 0.9857 | 0.9271 / 0.9234 / 0.9511 | 0.9455 / 0.9160 / 0.9490 | 0.6028 / 0.7022 / 0.7354 | 0.9585 / 0.9718 / 0.9681 | 4.84 / 3.05 / 2.22 | 0.2722 / 0.2464 / 0.2277 |
| cm1 condition-mean (5 seeds) | 0.9940 / 0.9919 / 0.9903 | 0.9927 / 0.9743 / 0.9764 | 0.6898 / 0.6843 / 0.7315 | 0.8453 / 0.6024 / 0.6928 | 0.9031 / 0.9033 / 0.9044 | 0.297 / 0.242 / 0.182 | 0.0823 / 0.1445 / 0.1542 |
| cm150 condition-mean 150ep (1) | 0.9948 / 0.9943 / 0.9922 | 0.9960 / 0.9855 / 0.9862 | 0.9284 / 0.8789 / 0.9410 | 0.8573 / 0.6928 / 0.7667 | 0.9515 / 0.8855 / 0.9055 | 0.694 / 0.513 / 0.375 | 0.0567 / 0.1028 / 0.1172 |
| zero-drop a50 (3) | 0.9855 / 0.9899 / 0.9903 | 0.9572 / 0.9624 / 0.9774 | 0.9382 / 0.9032 / 0.9393 | 0.6763 / 0.6992 / 0.7443 | 0.9902 / 0.9919 / 0.9909 | 4.02 / 2.21 / 1.69 | 0.2085 / 0.1699 / 0.1541 |

- **Official vs a50 paired (independent means):** `R²_seq` official−custom +0.0161 [0.0110, 0.0208] (30/36 official wins), +0.0077 [0.0008, 0.0171] (61/89), −0.0003 [−0.0048, 0.0034] (5/10 tie); `r_res` −0.2687 / −0.1835 / −0.1684; `sign_acc` −0.4268 / −0.4231 / −0.4305. Matches reported means (differences ≤0.0002; CIs agree within bootstrap MC noise).
- **a50 vs a1 paired (independent):** `R²_seq` +0.0315 / +0.0440 / +0.0292; `r_res` −0.0107 / −0.0183 / −0.0144; sign acc −0.0185 / −0.0208 / −0.0214; overpred ratio −1.040 / −1.046 / −0.642. Direction and magnitudes match the reported ablation.
- **Slot diagnostics:** all independent official/a50 slot means match `slot_diagnostics.csv` to ≤5.2e-5 across 0/2/6/7.
- **Seed variation and reproducibility:** all hashes unique; fresh CPU retrain of cm1 seed0 gave loss 0.0480 vs saved 0.0479 (device/RNG-order difference only), confirming trainer/data consistency. Saved cm150 checkpoint independently reproduces all diagnostic numbers; 150-epoch retraining was not repeated (compute), but metadata/BN step count/loss curve/data are consistent.

### 4.3 Condition-mean diagnostic reproduction

- Reproduced: cm150 `R²_seq=0.9960/0.9855/0.9862`, `r_res=0.9284/0.8789/0.9410`, `sign=0.9515/0.8855/0.9055`, `RMSE_seq=0.0567/0.1028/0.1172`, `overpred_ratio=0.694/0.513/0.375`; numerically these do beat official on the reported metrics. Slot-1 zero-residual collapse verified (`max residual=2.2e-16`; 0 rows).
- **But:** single seed; 150 epochs / 7,650 updates on 205,854 condition-mean rows vs official 1 epoch / ~38.7M per-PB rows; zero policy `drop` vs primary `up` (though drop ablation shows tiny expression differences); `overpred_ratio < 1` on two splits means underprediction/shrinkage (official is closer to 1.0 on both `one_gene_seen` and `both_genes_unseen`). It supports target-granularity/training-budget sensitivity, not a unique causal proof that the official protocol is wrong or that the gap is fully "eliminated."

---

## 5. Findings, discrepancies, and severity

| ID | Severity | Finding | Evidence | Required correction |
|---|---|---|---|---|
| **F1** | **Medium** | Main comparison omits no-op `x_base` baseline, which beats both decoders on `both_genes_seen` and beats primary custom on `one_gene_seen` `R²_seq`. Headline "official slightly better" understates that both decoders degrade expression reconstruction vs baseline on the main split. | Independent baseline: `R²_seq` 0.9910/0.9686/0.9703, `RMSE_seq` 0.0930/0.1623/0.1731 vs official 0.9747/0.9752/0.9799, 0.1640/0.1501/0.1454 and a50 0.9586/0.9675/0.9802, 0.2012/0.1590/0.1431. Baseline values also exist in `per_condition_primary_seed_averaged.csv` (`r2_base_seq`, `r2_base_full`). | Add `x_base` baseline rows to §0/§6/§7 expression tables; state explicitly where official/custom improve or degrade vs baseline; temper "custom trails official slightly" with baseline context. |
| **F2** | **Medium** | Condition-mean 150ep diagnostic overclaimed: single seed, 150 epochs, condition-mean targets; `overpred_ratio` <1 is shrinkage/underprediction; "beats official on every metric"/"gap eliminated" is not a like-for-like protocol comparison. Also not flagged as single-seed in bottom-line item 7. | Independent cm150 numbers above; checkpoint metadata `epochs=150`, `steps=7650`, 1 run; `overpred_ratio` 0.69/0.51/0.37 vs official 2.28/1.11/0.94 (closer to 1.0 official on two splits); report §0 item 7/§6.2/§7. | Label single-seed explicitly in headline; call it a target-granularity/training-budget diagnostic, not "eliminates" the gap; avoid treating lower `overpred_ratio` as universally better; report that cm150's `R²_seq`/`RMSE_seq` improvements are real (and exceed baseline) but conditional on condition-mean training. |
| **F3** | **Medium/Low** | Several protocol deviations/assumptions should be more explicit in the report: (a) random micro-pseudobulking vs paper §M.2.2 PCA-balanced k-means; (b) DE mask uses all 1,975/1,976 control-half PBs vs matched/capped reference; (c) custom slab feature distribution differs from released BN (N_down 479.7 vs 428.7, x_base 1.016 vs 0.894, is_up 0.485 vs 0.538); (d) BN running stats are EMA, not exact population stats; (e) `eqm6_locked` reconstructed split. | Reproduction `_micro_pseudobulks_compact` uses `rng.permutation`; paper lines 2326–2338 describe balanced k-means; independent raw checks; table §5.1; `official_norman_decoder_audit.json`. | Add an explicit "protocol deviations vs paper" paragraph/table; state that slot/row-budget matching is a heuristic reconstruction, not verified official sampling; retain `eqm6_locked` caveat in every headline comparison. |
| **F4** | **Low** | Official sanity-gate "match" to Fig. A.4 depends on a post-hoc top-100-|true Δ| subset; full-vocab and sequence-only exceed the target. R² used is COD `1−SSE/SST`, not squared Pearson (`r²` available separately). The `no_bounded_exponential` sensitivity variant is mislabeled: it clamps the bounded-exp output to ≥0 rather than removing Eq. M.9's activation. | Independent full/seq/top-100 metrics; `sanity_gate_official_decoder.py` lines 156–159; sanity JSON. | State the definition explicitly (`R²=COD`), note top-100 is one diagnostic choice and Fig. A.4's exact subset is unpublished; relabel the variant as "bounded-exp output clamped ≥0" or implement true raw-MLP behavior. |
| **F5** | **Low** | §2 MeanShift detailed numbers do not match `mean_shift_leaderboard.json`: report `0.8383 ± 0.0099 / 0.5424 ± 0.0242 / 0.6394 ± 0.0232`; JSON `ms_raw = 0.83827 ± 0.00987 / 0.54212 ± 0.02414 / 0.63874 ± 0.02270`. The number 0.6394 is the Prior Pair value; "MeanShift Pop Δ" (deterministic clamped-baseline corr) is distinct from Prior m16 Pop (0.6931/0.2694/0.3355) and Prior Pair (0.8415/0.5420/0.6394). | Independent recompute from bundles: `corr(prior,true_Δ)=0.83827/0.54212/0.63874`; `prior_pop_m16=0.69307/0.26944/0.33554`; `prior_paired=0.84149/0.54201/0.63936`. | Replace prose values with exact JSON/independent values and label deterministic Prior Δ vs Prior m16 Pop/Pair separately; parity conclusion still holds at 3-decimal reproduction precision. |
| **F6** | **Low** | Exploratory per-pseudobulk reconstruction claim (`r≈0.935`, `R²≈0.874` on `both_genes_unseen`) has no committed script or result artifact; definition ("condition-mean baseline") is ambiguous and not independently reproducible from the repo. | Search of scripts/results finds no computing code; report §4.2 line 181. | Add a small script/table or remove the sentence / mark as unverified scratch observation. |
| **F7** | **Low** | Terminology/auxiliary inaccuracies: (a) §6.2 "1-epoch condition-mean ... near-zero/tiny residuals; overprediction 0.18–0.30" — ratio 0.18–0.30 is severe *underprediction/shrinkage*; (b) `loss_final_epoch` for the 150-epoch run is cumulative average across all epochs, not final-epoch loss; (c) natural PB-weighting estimate stated 44.4M rows, independent calculation gives 47.03M (4.20% slot-6 share itself confirmed); (d) `uvx ty check` fails on pre-existing `[tool.ty] src = ["src",...]` TOML schema error (not a scientific issue). | `protocol/train.py`; our recompute; `pyproject.toml`. | Fix wording; call the cm150 metric "cumulative mean loss over 150 epochs"; either correct 44.4M or remove the aux estimate; fix `pyproject.toml` ty config if ty is expected to run. |

**No high/critical findings.** No fabricated metrics, no checkpoint duplication, no hidden test-set use, and no evaluator miscomputation were found.

---

## 6. Claim-by-claim audit summary

| Claim | Verdict | Independent evidence |
|---|---|---|
| (a) exact leakage-free extraction: 101 train / 17,078 PBs, 135 eval / 16,044 PBs; disjoint control halves 1,975/1,976; train-only priors match prepared bundles; `eqm6_locked` stated | **Confirmed** | Raw hashes/counts exact; raw PB recomputation bitwise equal; extraction↔bundle means 0.0, priors ≤7.45e-8; priors/DE/pairing/slab checks all clean; manifest tier `eqm6_locked` accurately stated |
| (b) official decoder oracle gate: full 0.9956/0.9910, seq 0.9888/0.9754, top-100 0.9642/0.9149, wrong-sign 47.7% | **Confirmed** | Independent NumPy forward + rebuilt sequences: matches sanity JSON to ≤2.8e-6; halfrank sign 80.7% confirmed; conventions match release code. Caveat F4 on target interpretation |
| (c) custom per-PB a50 vs official: r_res 0.935/0.898/0.935 vs 0.666/0.714/0.766; R²_seq 0.959/0.968/0.980 vs 0.975/0.975/0.980; recipe 40.24M rows / 9,824 steps / 5 seeds; real seed variation | **Confirmed numerically; interpretation corrected by F1/F3** | Independent metrics match reported ≤7.3e-5; paired diffs/CIs match; all 19 artifacts/layouts/hashes verified; BN step counts and stats confirm training on claimed slabs; moderate overprediction/target-granularity caveats hold |
| (d) condition-mean 150ep diagnostic beats official on all metrics; explains granularity/scale gap | **Confirmed numerically, qualification required (F2)** | Independent cm150 metrics match; single seed and 150 epochs vs 1 epoch; overpred ratio <1 = shrinkage; only diagnostic, not primary protocol |
| (e) ablations α=50 vs α=1, zero-policy drop, 1-epoch condition-mean/slot-1 collapse | **Confirmed** | Independent a50−a1 paired differences, drop metrics, cm1 metrics all match reported; slot-1 residual collapse exact 2.2e-16; zero-count/zero-up slab accounting exact |

---

## 7. Residual risks and recommended actions

1. **Add the `x_base` baseline to all expression-reconstruction tables/headlines** and reword claims so readers see that on `both_genes_seen` both decoders lower expression COD relative to using the baseline prior alone; the primary value of the custom decoder is residual fidelity (and its condition-mean diagnostic is the only variant that clearly improves expression COD over baseline across all three splits).
2. **Downgrade/qualify the condition-mean diagnostic** to an exploratory single-seed sensitivity analysis; explicitly note 150× epoch budget, condition-mean target definition, and overprediction-ratio <1 meaning; do not use "eliminated" without that context.
3. **Document all protocol differences from the paper/official pipeline** (random vs PCA-balanced micro-pseudobulking; all-control-pool DE; unpublished exact sampling/OT; feature-distribution mismatch vs BN; `eqm6_locked` recovered split; BN EMA inference). This keeps the work honest as "leakage-controlled reconstruction validation", not exact Google reproduction.
4. **Fix minor report errors** (F4–F7) and add the missing per-PB exploratory computation artifact if that number is retained.
5. **Optional high-value follow-up:** run the same extraction/decoder audit on an **exact** split (VCC `unseen_gene` or Dong `unseen_cell_type` if accessible) to remove the `eqm6_locked` caveat; and evaluate the official decoder on truly matched official-protocol sequences if Google's preprocessing code becomes available.

Given these corrections, the pipeline, protocol implementation, and reported decoder-only results are **credible and reproducible within their stated scope**.

---

## Appendix: reproduce the independent audit

From the `audit-decoder-training` worktree, with the shared work directory present:

```bash
PY=${PY:-/home/bioarmbox/stuff/cellgemma-decoders/.venv/bin/python}
WORK=/home/bioarmbox/stuff/cellgemma-decoders-work
$PY scripts/audit_independent_eval.py \
  --out-json $WORK/audit/independent_eval.json \
  --out-metrics-csv $WORK/audit/independent_metrics_all.csv
$PY scripts/audit_training_slab.py --out-json $WORK/audit/training_slab_audit.json
$PY scripts/audit_raw_and_de.py --out-json $WORK/audit/raw_de_audit.json
```

`reports/audit_decoder_training/independent_audit_summary.json` contains a compact machine-readable
copy of the independent checks and metrics (the full per-condition independent evaluation is in
`$WORK/audit/independent_metrics_all.csv`). Use `PYTHONDONTWRITEBYTECODE=1` when importing the
read-only reproduction package; no files were written to `/home/bioarmbox/stuff/cellgemma-reproduction`,
`/home/bioarmbox/models/cellgemma`, `main`, or the other worktrees.
