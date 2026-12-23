#!/usr/bin/env python3
"""Verify exported SciPlex ground truth against prepared EvalBundles and update metadata."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--prepared-dir", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--out-json", type=Path, default=None)
    parser.add_argument("--m-samples", type=int, default=None)
    args = parser.parse_args()

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from cellgemma_decoders.extract_sciplex import DEFAULT_SEED, verify_sciplex_export

    verification = verify_sciplex_export(
        args.work_dir, args.prepared_dir, seed=DEFAULT_SEED, m_samples=args.m_samples, raise_on_fail=True
    )
    meta_path = args.work_dir / "metadata.json"
    if meta_path.exists():
        meta = json.loads(meta_path.read_text())
        meta["verification_against_prepared_bundles"] = verification
        meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(verification, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(verification, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
