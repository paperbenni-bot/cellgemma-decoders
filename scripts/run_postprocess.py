#!/usr/bin/env python3
"""Wait for completion of the full M=16 cache, then score, verify, report, and optionally commit."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from pathlib import Path
from typing import Any

DEFAULT_WORKTREE = Path("/home/bioarmbox/stuff/cellgemma-decoders-stack")
DEFAULT_WORK = Path("/home/bioarmbox/stuff/cellgemma-decoders-work")
DEFAULT_CUSTOM_ROOT = DEFAULT_WORK / "decoder" / "norman_custom"
DEFAULT_CUSTOM_FALLBACK = (
    DEFAULT_CUSTOM_ROOT / "asym_a50" / "per_pb_cap150_ot_zeroup_seed0"
)


def _log(path: Path, msg: str) -> None:
    line = f"[{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}] {msg}"
    print(line, flush=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def count_records(path: Path) -> int:
    if not path.exists():
        return 0
    keys: set[tuple[str, int]] = set()
    with path.open("rb") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except (json.JSONDecodeError, TypeError):
                continue
            keys.add((str(rec.get("condition_id")), int(rec.get("draw_index", -1))))
    return len(keys)


def pid_alive(pid: int) -> bool:
    return Path(f"/proc/{pid}").exists()


def pick_custom_decoder(explicit: Path | None) -> Path:
    if explicit is not None:
        return explicit
    for name in ("SELECTED", "PRIMARY", "READY"):
        p = DEFAULT_CUSTOM_ROOT / name
        if p.exists():
            txt = p.read_text(encoding="utf-8", errors="ignore").strip()
            if txt:
                try:
                    payload = json.loads(txt)
                    for key in ("decoder_dir", "path", "selected", "primary"):
                        if isinstance(payload, dict) and isinstance(
                            payload.get(key), str
                        ):
                            cand = Path(payload[key])
                            if not cand.is_absolute():
                                cand = DEFAULT_CUSTOM_ROOT / cand
                            if (cand / "model.safetensors").exists():
                                return cand
                except json.JSONDecodeError:
                    cand = Path(txt.splitlines()[0].strip())
                    if not cand.is_absolute():
                        cand = DEFAULT_CUSTOM_ROOT / cand
                    if (cand / "model.safetensors").exists():
                        return cand
    candidates = (
        ()
        if not DEFAULT_CUSTOM_ROOT.exists()
        else tuple(p.parent for p in DEFAULT_CUSTOM_ROOT.rglob("model.safetensors"))
    )
    if candidates:
        # Prefer the protocol-matching asymmetric alpha=50 per-PB decoder; seed 0 first.
        preferred = sorted(
            candidates,
            key=lambda p: (
                0 if "asym_a50" in str(p) else 1,
                0 if "seed0" in str(p) else 1,
                0 if "per_pb" in str(p) else 1,
                str(p),
            ),
        )
        return preferred[0]
    return DEFAULT_CUSTOM_FALLBACK


def run_step(
    log_path: Path,
    name: str,
    cmd: list[str],
    *,
    cwd: Path,
    env: dict[str, str],
) -> tuple[bool, int]:
    _log(log_path, f"START {name}: {' '.join(cmd)}")
    t0 = time.time()
    proc = subprocess.run(
        cmd, cwd=str(cwd), env=env, capture_output=True, text=True, check=False
    )
    elapsed = time.time() - t0
    tail = "\n".join((proc.stdout + "\n" + proc.stderr).splitlines()[-40:])
    _log(log_path, f"END {name} rc={proc.returncode} elapsed={elapsed:.1f}s\n{tail}")
    return proc.returncode == 0, proc.returncode


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--worktree", type=Path, default=DEFAULT_WORKTREE)
    p.add_argument("--work-dir", type=Path, default=DEFAULT_WORK)
    p.add_argument("--poll-sec", type=float, default=60.0)
    p.add_argument("--expected-records", type=int, default=160)
    p.add_argument("--custom-decoder-dir", type=Path, default=None)
    p.add_argument("--skip-wait", action="store_true")
    p.add_argument("--commit-push", action="store_true")
    p.add_argument("--skip-parity", action="store_true")
    args = p.parse_args(argv)
    work = args.work_dir
    worktree = args.worktree
    gen_path = (
        work / "stack" / "generations" / "norman_both_genes_unseen" / "main.jsonl"
    )
    bundle_dir = work / "prepared" / "norman" / "both_genes_unseen"
    scoring_dir = work / "stack" / "outputs" / "norman_both_genes_unseen"
    evidence_dir = work / "stack" / "evidence"
    reports_dir = worktree / "reports"
    log_path = work / "stack" / "logs" / "postprocess.log"
    status_path = work / "stack" / "outputs" / "postprocess_status.json"
    venv_python = work / "stack" / ".venv" / "bin" / "python"
    env = dict(os.environ)
    env["PYTHONPATH"] = f"{worktree / 'src'}:{env.get('PYTHONPATH', '')}".rstrip(":")
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["CELLGEMMA_REPRO_DIR"] = "/home/bioarmbox/stuff/cellgemma-reproduction"
    runner_pid_path = work / "stack" / "logs" / "full_m16.pid"

    if not args.skip_wait:
        _log(log_path, f"watching {gen_path}; expected {args.expected_records} records")
        while True:
            n = count_records(gen_path)
            done = n >= args.expected_records
            if done:
                pid = None
                if runner_pid_path.exists():
                    try:
                        pid = int(runner_pid_path.read_text(encoding="utf-8").strip())
                    except ValueError:
                        pid = None
                if pid is not None and pid_alive(pid):
                    _log(
                        log_path,
                        f"{n} records present; waiting for runner pid {pid} to exit",
                    )
                else:
                    _log(log_path, f"all {n} records present; starting postprocessing")
                    break
            time.sleep(max(args.poll_sec, 10.0))

    custom_dir = pick_custom_decoder(args.custom_decoder_dir)
    status: dict[str, Any] = {
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "generation_records": count_records(gen_path),
        "custom_decoder_dir": str(custom_dir),
        "steps": {},
    }
    status_path.parent.mkdir(parents=True, exist_ok=True)
    status_path.write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")

    def update_status(name: str, ok: bool, rc: int) -> None:
        status["steps"][name] = {
            "ok": ok,
            "returncode": rc,
            "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        status["generation_records"] = count_records(gen_path)
        status_path.write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")

    # 1. Scoring (official + custom decoder on identical frozen generations)
    score_cmd = [
        str(venv_python),
        "-m",
        "cellgemma_stack.scoring",
        "--bundle-dir",
        str(bundle_dir),
        "--generations",
        str(gen_path),
        "--output-dir",
        str(scoring_dir),
        "--decoder-dir",
        str(custom_dir),
        "--decoder-name",
        "norman",
        "--model-dir",
        "/home/bioarmbox/models/cellgemma/weights",
        "--modes",
        "official",
        "dedup",
        "--n-boot",
        "10000",
        "--bootstrap-seed",
        "20261223",
    ]
    ok, rc = run_step(log_path, "scoring", score_cmd, cwd=worktree, env=env)
    update_status("scoring", ok, rc)
    if not ok:
        # fallback: official-only scoring so results are still produced
        score_cmd_fallback = [c for c in score_cmd]
        idx = score_cmd_fallback.index("--decoder-dir")
        del score_cmd_fallback[idx : idx + 2]
        score_cmd_fallback.append("--no-custom")
        ok2, rc2 = run_step(
            log_path, "scoring_official_only", score_cmd_fallback, cwd=worktree, env=env
        )
        update_status("scoring_official_only", ok2, rc2)

    # 2. Reproduction scorer parity verification
    if not args.skip_parity:
        parity_cmd = [
            str(venv_python),
            str(worktree / "scripts" / "verify_scorer_parity.py"),
            "--bundle-dir",
            str(bundle_dir),
            "--scoring-dir",
            str(scoring_dir),
            "--generations",
            str(gen_path),
            "--out",
            str(evidence_dir / "scorer_parity.json"),
        ]
        ok, rc = run_step(
            log_path, "verify_scorer_parity", parity_cmd, cwd=worktree, env=env
        )
        update_status("verify_scorer_parity", ok, rc)

    # 3. Reproduction leaderboard via upstream scorer CLI for each saved predictions dir
    repro_script = (
        "import sys; sys.path.insert(0, '/home/bioarmbox/stuff/cellgemma-reproduction'); "
        "from recipes.score_predictions import main; import argparse; "
        "sys.argv = ['score_predictions'] + sys.argv[1:]; raise SystemExit(main())"
    )
    for decoder_label in ("official", "custom"):
        for mode in ("official", "dedup"):
            pred_root = scoring_dir / "predictions" / decoder_label / mode
            if not (
                pred_root / "norman" / "both_genes_unseen" / "predictions.npz"
            ).exists():
                continue
            cmd = [
                str(venv_python),
                "-c",
                repro_script,
                "--prepared-dir",
                str(bundle_dir.parent.parent),
                "--pred-dir",
                str(pred_root),
                "--model-name",
                f"CellGemma-Q8-{decoder_label}-{mode}",
                "--out-json",
                str(
                    work
                    / "stack"
                    / "outputs"
                    / f"repro_leaderboard_{decoder_label}_{mode}.json"
                ),
                "--out-md",
                str(
                    work
                    / "stack"
                    / "outputs"
                    / f"repro_leaderboard_{decoder_label}_{mode}.md"
                ),
            ]
            ok, rc = run_step(
                log_path,
                f"repro_score_{decoder_label}_{mode}",
                cmd,
                cwd=worktree,
                env=env,
            )
            update_status(f"repro_score_{decoder_label}_{mode}", ok, rc)

    # 4. Collect reports + render markdown
    build_cmd = [
        str(venv_python),
        str(worktree / "scripts" / "build_reports.py"),
        "--reports-dir",
        str(reports_dir),
        "--custom-decoder-dir",
        str(custom_dir),
    ]
    ok, rc = run_step(log_path, "build_reports", build_cmd, cwd=worktree, env=env)
    update_status("build_reports", ok, rc)
    render_cmd = [
        str(venv_python),
        str(worktree / "scripts" / "render_report.py"),
        "--reports-dir",
        str(reports_dir),
    ]
    ok, rc = run_step(log_path, "render_report", render_cmd, cwd=worktree, env=env)
    update_status("render_report", ok, rc)

    # 5. Optional commit/push
    if args.commit_push:
        git_cmd = [
            "bash",
            "-lc",
            (
                "git add reports && if ! git diff --cached --quiet; then "
                "git commit -q -m 'Add full M=16 Norman stack-validation results and report' && "
                "git push origin stack-validation; fi"
            ),
        ]
        ok, rc = run_step(log_path, "git_commit_push", git_cmd, cwd=worktree, env=env)
        update_status("git_commit_push", ok, rc)
    status["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    status_path.write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")
    _log(log_path, f"postprocessing finished: {json.dumps(status['steps'])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
