#!/usr/bin/env python3
"""Run consolidated decoder-only oracle evaluation for SciPlex 3 custom decoders."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True


def discover_decoders(decoder_root: Path) -> dict[str, str]:
    mapping: dict[str, str] = {"official": "official"}
    for meta_path in sorted(Path(decoder_root).rglob("decoder_metadata.json")):
        meta = json.loads(meta_path.read_text())
        variant = str(meta.get("variant", ""))
        seed = int(meta.get("seed", 0))
        if variant.startswith("asym_a50"):
            tag = "a50"
        elif variant.startswith("asym_a1"):
            tag = "a1"
        elif "150ep" in variant:
            tag = "cm150"
        elif variant.startswith("condmean_a50"):
            tag = "cm1"
        elif variant.startswith("zerodrop_a50"):
            tag = "drop"
        elif variant.startswith("zero_up_a50"):
            tag = "up"
        else:
            tag = variant or meta_path.parent.name
        mapping[f"{tag}_s{seed}"] = str(meta_path.parent)
    return mapping


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--prepared-dir", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--decoder-root", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--official-model-dir", type=str, default="/home/bioarmbox/models/cellgemma/weights")
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--n-boot", type=int, default=5000)
    parser.add_argument("--zero-policy", type=str, default="drop")
    parser.add_argument("--include-slot-diagnostics", action="store_true")
    args = parser.parse_args()

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from cellgemma_decoders.evaluate_sciplex import evaluate_sciplex_suite

    decoders = discover_decoders(args.decoder_root)
    print(f"evaluating {len(decoders)} decoders: {sorted(decoders)} on {args.device}", flush=True)
    result = evaluate_sciplex_suite(
        prepared_dir=args.prepared_dir,
        work_dir=args.work_dir,
        decoders=decoders,
        official_model_dir=args.official_model_dir,
        out_dir=args.out_dir,
        device=args.device,
        n_boot=args.n_boot,
        zero_policy=args.zero_policy,
        include_slot_diagnostics=args.include_slot_diagnostics,
    )
    print(
        json.dumps(
            {
                "decoders": sorted(decoders),
                "n_summary_groups": len(result["summaries"]),
                "n_slot_diag_groups": len(result["slot_diagnostic_summaries"]),
                "wall_seconds": result["wall_seconds"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
