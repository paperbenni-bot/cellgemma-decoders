# cellgemma-decoders

Custom CellGemma `ExpressionDecoder` training, official-decoder comparison, and inference-stack validation against published / independently reproduced benchmarks.

- **Protocol & feasibility plan (primary reference):** [`docs/protocol-and-feasibility.md`](docs/protocol-and-feasibility.md)
  - Official decoder training/eval protocol (architecture, features, task slots, targets, asymmetric loss), inference-stack fixes (BF16 vs Q8, llama.cpp `min_p`/sampler order, Bifrost `top_k` passthrough, task-slot routing), 32-setting published vs reproduction metrics, dataset feasibility table, and a staged execution plan.
  - Recommended first target: **Norman 2019** (1.1 GB auto-download; decoder-only custom-vs-official comparison on all 3 splits; `norman/both_genes_unseen` N=10 for feasible full `M=16` stack validation), with **VCC 2025** as the clean exact-split follow-up.
- **Asset audit (stdlib only, no downloads/generation):**
  ```bash
  python3 scripts/audit_protocol_assets.py
  ```
  Checks all 13 released decoder configs/weights, infers active task one-hot slots from BatchNorm statistics, and runs structural checks on the frozen 32-setting split manifest.
- **Inference-stack validation (`norman/both_genes_unseen`, N=10, slot 2 `cell` prior, M=16):** [`reports/stack_validation_norman.md`](reports/stack_validation_norman.md)
  - Reports dedicated fixed llama.cpp server command/version and sampler verification (`T=0.7, top_k=64, top_p=0.95, min_p=0, samplers=temperature;top_k;top_p`), Bifrost `x-bf-passthrough-extra-params` test, exact prompt/tokenizer contract vs `cellgemma-reproduction`, Q8-vs-BF16 probe, baseline/scorer parity, resumable frozen generation cache, and official/custom M=16 scores with M-curve.
  - Code lives in `src/cellgemma_stack/` with tests in `tests/`; environment: `requirements/stack-validation.txt` (uv venv). Example commands:
    ```bash
    export PYTHONPATH=src PYTHONDONTWRITEBYTECODE=1
    .venv/bin/python -m cellgemma_stack.runner --bundle-dir <prepared/norman/both_genes_unseen> --out-jsonl <cache.jsonl>
    .venv/bin/python -m cellgemma_stack.scoring --bundle-dir <prepared/norman/both_genes_unseen> --generations <cache.jsonl> --output-dir <scores> [--decoder-dir <custom>]
    ```
  - Raw generations and work evidence stay outside git under `/home/bioarmbox/stuff/cellgemma-decoders-work/stack/`; committed machine-readable summaries and CSVs are under `reports/`.
