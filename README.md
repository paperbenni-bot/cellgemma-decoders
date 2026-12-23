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
