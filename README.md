# cellgemma-decoders

Custom CellGemma `ExpressionDecoder` training, official-decoder oracle comparison, and inference-stack validation against published / independently reproduced benchmarks.

## Primary documents

- **Protocol & feasibility plan:** [`docs/protocol-and-feasibility.md`](docs/protocol-and-feasibility.md)
  - Official decoder training/eval protocol (architecture, features, task slots, targets, asymmetric loss), inference-stack fixes (BF16 vs Q8, llama.cpp `min_p`/sampler order, Bifrost `top_k` passthrough, task-slot routing), 32-setting published vs reproduction metrics, dataset feasibility table, and a staged execution plan.
- **Norman 2019 decoder training & oracle comparison report:** [`reports/decoder_training_norman.md`](reports/decoder_training_norman.md)
  - Prepared Norman bundles & split/prior alignment, exact ground-truth micro-pseudobulk extraction, train-only priors, leakage audit, official decoder sanity gate vs report Fig. A.4, 5-seed custom decoder training (asymmetric α=50, ablations α=1 / condition-mean / zero-policy), and decoder-only oracle reconstruction comparison on all 3 Norman splits + active-slot diagnostics.
  - Machine-readable results: [`reports/results/`](reports/results/); figures: [`reports/figures/`](reports/figures/).
- **SciPlex 3 chemical decoder training & oracle comparison report:** [`reports/decoder_training_sciplex.md`](reports/decoder_training_sciplex.md)
  - Chemical follow-up mirroring the Norman validation: 4 GEO files (3.0 GB), prepared EvalBundles for `unseen_drug`/`unseen_moa`/`unseen_pert_cell`, exact ground-truth extraction (1,286 train conditions, 956 eval conditions, train-only per-compound/cell-line/global priors), official `+1` gene-index shift audit, released `sciplex` decoder sanity gate vs Fig. A.4 (r=0.92 / R²=0.84), custom per-PB OT-paired decoders (α=50 5 seeds + α=1 ablation + zero-drop ablation), and official-vs-custom oracle reconstruction with split-tier/baseline caveats; independent audit in [`reports/independent_audit_sciplex.md`](reports/independent_audit_sciplex.md).
- **Inference-stack validation (`norman/both_genes_unseen`, N=10, slot 2 `cell` prior, M=16):** [`reports/stack_validation_norman.md`](reports/stack_validation_norman.md)
  - Dedicated fixed llama.cpp sampler chain (`T=0.7, top_k=64, top_p=0.95, min_p=0, samplers=temperature;top_k;top_p`), Bifrost passthrough test, 160/160 exact prompt/tokenizer parity, Q8-vs-BF16 probe, baseline/scorer parity, full M=16 generation cache, official/custom decoder scores, and M-curve. Code lives in `src/cellgemma_stack/` with tests in `tests/` and `requirements/stack-validation.txt`; raw generations stay under `/home/bioarmbox/stuff/cellgemma-decoders-work/stack/`.
  - Independent audit: [`reports/independent_audit_stack_validation.md`](reports/independent_audit_stack_validation.md) (branch `audit-stack-validation` commit `c46ee78`, merged at `543db5a`; verdict PASS with minor report issues; machine summary [`reports/audit_stack/audit_summary.json`](reports/audit_stack/audit_summary.json)); documentation corrections are summarized in §11 of the validation report.

## Repository layout

```text
src/cellgemma_decoders/
  protocol.py          ExpressionDecoder (official-compatible keys), bounded-exp (Eq. M.9),
                       asymmetric MSE (Eq. M.10), residual sequence + feature row construction (Eq. M.8)
  extract_norman.py    Exact read-only adapter reproducing build_norman: exports train/eval micro-pseudobulks,
                       train-only priors (Eq. M.4-M.7), verification against prepared EvalBundles
  extract_sciplex.py   Exact adapter reproducing build_sciplex3 (k=10, S=1063, 3 cell-line controls,
                       train-only compound/cell-line/global priors, +1 shift kept out of data)
  de.py                Tie-corrected Wilcoxon |z| per condition (Table M.4 threshold 4.2)
  de_sciplex.py        SciPlex Wilcoxon DE masks (Table M.4 threshold 3.7) by cell-line control half
  training_data_sciplex.py  SciPlex training slabs (per-PB OT pairs or condition-mean; slots 0/1/2/7)
  evaluate_sciplex.py  SciPlex oracle eval: official +1-shift protocol vs custom clean protocol
  pairing.py           Deterministic PB sampling + Sinkhorn/linear-sum-assignment OT control pairing (§M.2.2)
  training_data.py     Gene-level training slabs: per-PB primary + condition-mean ablation
  train.py             Official-recipe trainer: Adam lr=1e-3, 1 epoch, batch 4096, HF artifact layout
  evaluate.py          Oracle sequence decoding, full-vocab/sequence metrics, bootstrap CIs, paired diffs
scripts/
  audit_protocol_assets.py        Asset/slot/manifest audit (stdlib only)
  sanity_gate_official_decoder.py Official norman decoder sanity gate vs report Fig. A.4 + convention checks
  build_audit_artifacts.py        Leakage audit, environment/provenance, official decoder audit
  run_final_evaluation.py         Consolidated multi-decoder oracle evaluation
  aggregate_final_results.py      Report-ready CSV/JSON summaries, paired CIs, training manifest
  collect_report_artifacts.py     Copy lightweight metadata/results/figures into reports/
  sanity_gate_official_sciplex.py Official sciplex decoder sanity gate (+1 shift) & convention audit
  verify_sciplex_export.py        Verify extracted SciPlex data against prepared EvalBundles
  run_final_evaluation_sciplex.py SciPlex multi-decoder oracle evaluation
  aggregate_sciplex_results.py    SciPlex report-ready CSV/JSON summaries, CIs, manifest
  build_sciplex_audit_artifacts.py SciPlex leakage audit, environment/provenance, official decoder audit
  check_sciplex_baseline_parity.py Compare MeanShift leaderboard to recipes/RESULTS.md columns
  collect_sciplex_report_artifacts.py Copy lightweight SciPlex artifacts/figures into reports/
tests/
  test_protocol.py, test_training_data.py, test_evaluate.py, test_official_parity.py, test_sciplex_protocol.py
```

Non-git working data lives under `/home/bioarmbox/stuff/cellgemma-decoders-work/`:
`raw/`, `prepared/`, `decoder/`, `decoder_outputs/` (owned by this workstream);
`prepared/norman/READY` marks completed eval bundles for the stack workstream.

## Reproduce

```bash
cd /home/bioarmbox/stuff/cellgemma-decoders
uv sync --extra dev

# Tests + lint
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m pytest tests -q
uvx ruff check src tests scripts

# Asset/slot audit
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python scripts/audit_protocol_assets.py

# 1) Download + prepare eval bundles (using reproduction package read-only)
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH=/home/bioarmbox/stuff/cellgemma-reproduction
WORK=/home/bioarmbox/stuff/cellgemma-decoders-work
.venv/bin/python -m cellgemma_benchmark.data.download --datasets norman --out-dir $WORK/raw
.venv/bin/python -m cellgemma_benchmark.data.prepare_all \
  --raw-dir $WORK/raw --prepared-dir $WORK/prepared --datasets norman \
  --model /home/bioarmbox/models/cellgemma/weights --m-samples 16
.venv/bin/python -m splits.verify_inversion --prepared-dir $WORK/prepared --datasets norman \
  --model /home/bioarmbox/models/cellgemma/weights --out-json $WORK/decoder_outputs/alignment_norman.json

# 2) Ground-truth decoder extraction + DE statistics
.venv/bin/python -m cellgemma_decoders.extract_norman \
  --raw-dir $WORK/raw --out-dir $WORK/prepared/norman_decoder \
  --prepared-dir $WORK/prepared --model /home/bioarmbox/models/cellgemma/weights
.venv/bin/python -m cellgemma_decoders.de --work-dir $WORK/prepared/norman_decoder --workers 8

# 3) Official decoder sanity gate + audits
.venv/bin/python scripts/sanity_gate_official_decoder.py \
  --prepared-dir $WORK/prepared --work-dir $WORK/prepared/norman_decoder \
  --out-json $WORK/decoder_outputs/sanity_gate_norman.json
.venv/bin/python scripts/build_audit_artifacts.py --repo . --work-dir $WORK --out-dir $WORK/decoder_outputs/audit

# 4) Build training slabs + train seeds (example primary)
.venv/bin/python -m cellgemma_decoders.training_data \
  --work-dir $WORK/prepared/norman_decoder \
  --out-dir $WORK/decoder/norman_train_data/per_pb_cap150_ot_zeroup \
  --mode per_pb --sample-cap 150 --pairing-method ot --zero-policy up
.venv/bin/python -m cellgemma_decoders.train \
  --data-dir $WORK/decoder/norman_train_data/per_pb_cap150_ot_zeroup \
  --work-dir $WORK/prepared/norman_decoder \
  --out-dir $WORK/decoder/norman_custom/asym_a50/per_pb_cap150_ot_zeroup_seed0 \
  --variant asym_a50_per_pb_cap150_ot_zeroup --seed 0 --alpha 50

# 5) Consolidated oracle evaluation + aggregation
.venv/bin/python scripts/run_final_evaluation.py \
  --prepared-dir $WORK/prepared --work-dir $WORK/prepared/norman_decoder \
  --decoder-root $WORK/decoder/norman_custom --out-dir $WORK/decoder_outputs/final_eval
.venv/bin/python scripts/aggregate_final_results.py \
  --eval-dir $WORK/decoder_outputs/final_eval --decoder-root $WORK/decoder/norman_custom \
  --work-dir $WORK --out-dir $WORK/decoder_outputs/final_eval
.venv/bin/python scripts/collect_report_artifacts.py --repo . --work-dir $WORK
```

## SciPlex 3 chemical decoder validation (separate work dir)

The SciPlex 3 follow-up mirrors the Norman validation under
`/home/bioarmbox/stuff/cellgemma-decoders-work/sciplex/` (raw, prepared,
decoder, outputs) and is documented in
[`reports/decoder_training_sciplex.md`](reports/decoder_training_sciplex.md):

```bash
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH=/home/bioarmbox/stuff/cellgemma-reproduction
SW=/home/bioarmbox/stuff/cellgemma-decoders-work/sciplex
MODEL=/home/bioarmbox/models/cellgemma/weights

# 1) Download + prepare eval bundles + split/prior alignment + baseline parity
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

# 2) Ground-truth extraction + DE masks (Table M.4 Wilcoxon |z| >= 3.7)
.venv/bin/python -m cellgemma_decoders.extract_sciplex --raw-dir $SW/raw/sciplex3 \
  --out-dir $SW/prepared/sciplex_decoder --prepared-dir $SW/prepared --model $MODEL
.venv/bin/python scripts/verify_sciplex_export.py --prepared-dir $SW/prepared \
  --work-dir $SW/prepared/sciplex_decoder --out-json $SW/outputs/verification_sciplex.json
.venv/bin/python -m cellgemma_decoders.de_sciplex \
  --work-dir $SW/prepared/sciplex_decoder --workers 8

# 3) Official +1-shift decoder sanity gate / audits
.venv/bin/python scripts/sanity_gate_official_sciplex.py --prepared-dir $SW/prepared \
  --work-dir $SW/prepared/sciplex_decoder --out-json $SW/outputs/sanity_gate_sciplex.json
.venv/bin/python scripts/build_sciplex_audit_artifacts.py --repo . --work-dir $SW \
  --out-dir $SW/outputs/audit

# 4) Training slabs + custom decoder runs (per-PB OT cap 26/26/27/27; zero->up primary, zero-drop ablation; alpha=50/1)
.venv/bin/python -m cellgemma_decoders.training_data_sciplex \
  --work-dir $SW/prepared/sciplex_decoder \
  --out-dir $SW/decoder/sciplex_train_data/per_pb_ot_cap26_27_up \
  --mode per_pb --sample-cap 27 --sample-caps "0:26,1:26,2:27,7:27" \
  --pairing-method ot --zero-policy up
.venv/bin/python -m cellgemma_decoders.training_data_sciplex \
  --work-dir $SW/prepared/sciplex_decoder \
  --out-dir $SW/decoder/sciplex_train_data/per_pb_ot_cap26_27_drop \
  --mode per_pb --sample-cap 27 --sample-caps "0:26,1:26,2:27,7:27" \
  --pairing-method ot --pairing-cache $SW/prepared/sciplex_decoder/train_pairing_ot_cap27.npz \
  --zero-policy drop
.venv/bin/python -m cellgemma_decoders.train \
  --data-dir $SW/decoder/sciplex_train_data/per_pb_ot_cap26_27_up \
  --work-dir $SW/prepared/sciplex_decoder \
  --out-dir $SW/decoder/sciplex_custom/asym_a50/per_pb_ot_cap26_27_up_seed0 \
  --variant asym_a50_per_pb --dataset sciplex3 --seed 0 --alpha 50 --device cpu
# zero-drop ablation: seeds 0-2, variant zerodrop_a50_per_pb, data-dir per_pb_ot_cap26_27_drop

# 5) Consolidated oracle evaluation + baselines + aggregation + report artifacts
.venv/bin/python scripts/run_final_evaluation_sciplex.py --prepared-dir $SW/prepared \
  --work-dir $SW/prepared/sciplex_decoder --decoder-root $SW/decoder/sciplex_custom \
  --out-dir $SW/outputs/final_eval --include-slot-diagnostics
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

The SciPlex report has been corrected in response to the independent audit
(`reports/independent_audit_sciplex.md`, branch `audit-sciplex-decoder` commit
`fc99b74`): no-decoder baselines, zero-drop α=50 ablation, effective-unit /
cluster-bootstrap caveats, pairing duplication rates, numeric/CI fixes, and
protocol/provenance clarifications are included in
`reports/decoder_training_sciplex.md` §10 and
`reports/results/sciplex_audit_corrections.json`.

## Notes

- The independent reproduction package (`/home/bioarmbox/stuff/cellgemma-reproduction`, Apache-2.0) is imported read-only for exact `build_norman` preprocessing, EvalBundles, scoring, and Wilcoxon statistic parity; nothing in that repository or `/home/bioarmbox/models/cellgemma` is modified.
- All custom decoder artifacts are stored outside git under
  `$WORK/decoder/norman_custom/<variant>/<run>/` with `config.json`, `model.safetensors`,
  `mean_delta_global.json` (train-only), `decoder_metadata.json`, `run_summary.json`, and `loss_curve.csv`.
- The decoder-training workstreams perform no LLM generation; decoder-only oracle evaluation uses ground-truth held-out serialized residual sequences. LLM generation is used only in the separate inference-stack validation (`src/cellgemma_stack/`) for `norman/both_genes_unseen`.
