"""M2 多世界长期运行：单 GPU 默认串行，每世界独立进程、seed、目录与 checkpoint。"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--worlds", type=int, required=True)
    ap.add_argument("--steps", type=int, required=True)
    ap.add_argument("--base-seed", type=int, default=0)
    ap.add_argument("--calibration", default="results/calibration.json")
    ap.add_argument("--grid", type=int, default=None)
    ap.add_argument("--ninit", type=int, default=None)
    ap.add_argument("--nmax", type=int, default=None)
    ap.add_argument("--log-every", type=int, default=1000)
    ap.add_argument("--checkpoint-every", type=int, default=10000)
    ap.add_argument("--log-segment-steps", type=int, default=100000)
    ap.add_argument("--keep-checkpoints", type=int, default=3)
    ap.add_argument("--max-restarts", type=int, default=3)
    args = ap.parse_args()
    if args.worlds < 1:
        raise SystemExit("--worlds 必须 >= 1")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for i in range(args.worlds):
        run_dir = out / f"world_{i:03d}"
        cmd = [
            sys.executable, os.path.join(ROOT, "tools", "gpu_longrun.py"),
            "--run-dir", str(run_dir), "--steps", str(args.steps),
            "--seed", str(args.base_seed + i), "--calibration", args.calibration,
            "--log-every", str(args.log_every), "--checkpoint-every", str(args.checkpoint_every),
            "--log-segment-steps", str(args.log_segment_steps),
            "--keep-checkpoints", str(args.keep_checkpoints),
            "--supervise", "--max-restarts", str(args.max_restarts),
        ]
        for flag, value in (("--grid", args.grid), ("--ninit", args.ninit), ("--nmax", args.nmax)):
            if value is not None:
                cmd.extend([flag, str(value)])
        rc = subprocess.run(cmd, cwd=ROOT).returncode
        status_path = run_dir / "status.json"
        status = json.loads(status_path.read_text(encoding="utf-8")) if status_path.exists() else {"state": "missing"}
        rows.append({"world": i, "seed": args.base_seed + i, "returncode": rc, "status": status})
        if rc != 0:
            break
    summary = {"worlds_requested": args.worlds, "steps": args.steps, "base_seed": args.base_seed, "rows": rows}
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    if len(rows) != args.worlds or any(r["returncode"] != 0 for r in rows):
        raise SystemExit(1)


if __name__ == "__main__":
    main()

