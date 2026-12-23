# cellgemma-decoders

Custom CellGemma `ExpressionDecoder` training, official-decoder oracle comparison, and inference-stack validation against published / independently reproduced benchmarks.

## Primary documents

- **Protocol & feasibility plan:** [`docs/protocol-and-feasibility.md`](docs/protocol-and-feasibility.md)
  - Official decoder training/eval protocol (architecture, features, task slots, targets, asymmetric loss), inference-stack fixes (BF16 vs Q8, llama.cpp `min_p`/sampler order, Bifrost `top_k` passthrough, task-slot routing), 32-setting published vs reproduction metrics, dataset feasibility table, and a staged execution plan.
- **Norman 2019 decoder training & oracle comparison report:** [`reports/decoder_training_norman.md`](reports/decoder_training_norman.md)
  - Prepared Norman bundles & split/prior alignment, exact ground-truth micro-pseudobulk extraction, train-only priors, leakage audit, official decoder sanity gate vs report Fig. A.4, 5-seed custom decoder training (asymmetric α=50, ablations α=1 / condition-mean / zero-policy), and decoder-only oracle reconstruction comparison on all 3 Norman splits + active-slot diagnostics.
  - Machine-readable results: [`reports/results/`](reports/results/); figures: [`reports/figures/`](reports/figures/).

## Repository layout

```text
src/cellgemma_decoders/
  protocol.py          ExpressionDecoder (official-compatible keys), bounded-exp (Eq. M.9),
                       asymmetric MSE (Eq. M.10), residual sequence + feature row construction (Eq. M.8)
  extract_norman.py    Exact read-only adapter reproducing build_norman: exports train/eval micro-pseudobulks,
                       train-only priors (Eq. M.4-M.7), verification against prepared EvalBundles
  de.py                Tie-corrected Wilcoxon |z| per condition (Table M.4 threshold 4.2)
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
tests/
  test_protocol.py, test_training_data.py, test_evaluate.py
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

## Notes

- The independent reproduction package (`/home/bioarmbox/stuff/cellgemma-reproduction`, Apache-2.0) is imported read-only for exact `build_norman` preprocessing, EvalBundles, scoring, and Wilcoxon statistic parity; nothing in that repository or `/home/bioarmbox/models/cellgemma` is modified.
- All custom decoder artifacts are stored outside git under
  `$WORK/decoder/norman_custom/<variant>/<run>/` with `config.json`, `model.safetensors`,
  `mean_delta_global.json` (train-only), `decoder_metadata.json`, `run_summary.json`, and `loss_curve.csv`.
- No LLM generation is performed in this workstream; decoder-only oracle evaluation uses ground-truth held-out serialized residual sequences.
