#!/usr/bin/env python3
"""Compare SciPlex MeanShift baseline leaderboard against reproduction RESULTS.md columns."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True

EXPECTED = {
    "unseen_drug": {
        "n": 780,
        "prior_delta_ms_raw": 0.156,
        "prior_pop_bundle": 0.071,
        "prior_pair_bundle": 0.159,
        "paper_ms": 0.088,
        "paper_cg": 0.276,
        "paper_ub": 0.818,
    },
    "unseen_moa": {
        "n": 12,
        "prior_delta_ms_raw": 0.128,
        "prior_pop_bundle": 0.047,
        "prior_pair_bundle": 0.127,
        "paper_ms": 0.091,
        "paper_cg": 0.236,
        "paper_ub": 0.825,
    },
    "unseen_pert_cell": {
        "n": 164,
        "prior_delta_ms_raw": 0.109,
        "prior_pop_bundle": 0.069,
        "prior_pair_bundle": 0.117,
        "paper_ms": 0.082,
        "paper_cg": 0.229,
        "paper_ub": 0.814,
    },
}


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--leaderboard", type=Path, required=True)
    parser.add_argument("--out-json", type=Path, required=True)
    parser.add_argument("--tol", type=float, default=0.004)
    args = parser.parse_args()
    rows = json.loads(args.leaderboard.read_text())
    by_split = {str(r["split"]): r for r in rows if str(r.get("dataset")) == "sciplex3"}
    out = {
        "leaderboard": str(args.leaderboard),
        "tolerance": args.tol,
        "scope": (
            "Parity check covers reproduction RESULTS.md SciPlex columns "
            "(prior delta / bundle prior pop+pair / n) and cg_pop vs ms_paired only. "
            "It does NOT assert parity with Paper MS/CG/UB metrics; ub_hvf is "
            "displayed for reference and differs from Paper UB (e.g. unseen_moa "
            "0.7797 vs 0.825, -0.045) due to reconstructed split/implementation."
        ),
        "paper_metric_parity_checked": False,
        "splits": {},
        "passed": True,
    }
    for split, exp in EXPECTED.items():
        if split not in by_split:
            raise RuntimeError(f"Missing split {split} in leaderboard")
        r = by_split[split]
        obs = {
            "n": int(r.get("n", r.get("n_expected", 0))),
            "ms_raw": float(r.get("ms_raw")),
            "cg_pop": float(r.get("cg_pop")),
            "prior_pop_deterministic": float(r.get("prior_pop")),
            "prior_paired_deterministic": float(r.get("prior_paired")),
            "bundle_prior_pop": float(r.get("bundle_prior_pop")),
            "bundle_prior_paired": float(r.get("bundle_prior_paired")),
            "bundle_ms_raw": float(r.get("bundle_ms_raw")),
            "ms_paired": float(r.get("ms_paired")),
            "ub_sh": float(r.get("ub_sh")),
            "ub_hvf": float(r.get("ub_hvf")),
            "paper_ms": float(r.get("paper_ms")),
            "paper_cg": float(r.get("paper_cg")),
            "paper_ub": float(r.get("paper_ub")),
        }
        diffs = {
            "prior_delta_ms_raw_diff": abs(obs["ms_raw"] - exp["prior_delta_ms_raw"]),
            "prior_pop_bundle_diff": abs(obs["bundle_prior_pop"] - exp["prior_pop_bundle"]),
            "prior_pair_bundle_diff": abs(obs["bundle_prior_paired"] - exp["prior_pair_bundle"]),
            "cg_pop_vs_ms_paired_diff": abs(obs["cg_pop"] - obs["ms_paired"]),
            "n_match": obs["n"] == exp["n"],
        }
        checks = {
            "n": diffs["n_match"],
            "prior_delta_ms_raw": diffs["prior_delta_ms_raw_diff"] <= args.tol,
            "prior_pop_bundle": diffs["prior_pop_bundle_diff"] <= args.tol,
            "prior_pair_bundle": diffs["prior_pair_bundle_diff"] <= args.tol,
            "cg_pop_consistent_with_ms_paired": diffs["cg_pop_vs_ms_paired_diff"] <= 1e-4,
        }
        passed = all(checks.values())
        out["passed"] = out["passed"] and passed
        out["splits"][split] = {
            "expected_reproduction_results_md": exp,
            "observed_mean_shift_leaderboard": obs,
            "diffs": diffs,
            "checks": checks,
            "passed": passed,
            "ub_vs_paper_ub": {
                "ub_hvf_minus_paper_ub": obs["ub_hvf"] - exp["paper_ub"],
                "ub_sh_minus_paper_ub": obs["ub_sh"] - exp["paper_ub"],
            },
        }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2))
    return 0 if out["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
