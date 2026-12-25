"""M2 单世界长期运行 CLI；可选进程级 supervisor 自动重启 crash。"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from alife.config import Config  # noqa: E402
from alife.gpu.longrun import LongRunSettings, run_long_world  # noqa: E402


def _load_base(calibration: str | None, config: str | None) -> dict:
    if config:
        with open(config, encoding="utf-8-sig") as fh:
            raw = json.load(fh)
        return dict(raw.get("config", raw))
    if calibration:
        with open(calibration, encoding="utf-8-sig") as fh:
            raw = json.load(fh)
        if not raw.get("chosen"):
            raise SystemExit(f"{calibration} 没有 chosen 配置")
        return dict(raw["chosen"])
    return {}


def _cfg_from_args(args: argparse.Namespace) -> Config:
    over = _load_base(args.calibration, args.config)
    for attr, key in (("grid", "grid"), ("ninit", "n_init"), ("nmax", "n_max")):
        val = getattr(args, attr)
        if val is not None:
            over[key] = int(val)
    over["seed"] = int(args.seed)
    return Config(**over)


def _status_terminal(run_dir: str, target: int) -> bool:
    p = Path(run_dir) / "status.json"
    if not p.exists():
        return False
    try:
        s = json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return False
    if s.get("state") == "extinct":
        return True
    return s.get("state") == "completed" and int(s.get("step", -1)) >= int(target)


def worker(args: argparse.Namespace) -> int:
    cfg = _cfg_from_args(args)
    settings = LongRunSettings(
        target_steps=int(args.steps),
        log_every=int(args.log_every),
        checkpoint_every=int(args.checkpoint_every),
        log_segment_steps=int(args.log_segment_steps),
        keep_checkpoints=int(args.keep_checkpoints),
        resume=not args.no_resume,
    )
    result = run_long_world(cfg, args.run_dir, settings)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


def supervise(args: argparse.Namespace) -> int:
    # 真正的 GPU driver/process crash 必须由新进程恢复；父进程不初始化 Taichi。
    attempts = 0
    while True:
        if _status_terminal(args.run_dir, args.steps):
            return 0
        cmd = [sys.executable, os.path.abspath(__file__)] + [x for x in sys.argv[1:] if x != "--supervise"]
        cmd.append("--worker")
        proc = subprocess.run(cmd, cwd=ROOT)
        if proc.returncode == 0:
            return 0
        attempts += 1
        if attempts > int(args.max_restarts):
            return int(proc.returncode or 1)
        print(f"[supervisor] worker exit={proc.returncode}; restart {attempts}/{args.max_restarts}", file=sys.stderr)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--steps", type=int, required=True, help="绝对目标步数；恢复后继续到这个 step")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--calibration", default="results/calibration.json")
    ap.add_argument("--config", default=None)
    ap.add_argument("--grid", type=int, default=None)
    ap.add_argument("--ninit", type=int, default=None)
    ap.add_argument("--nmax", type=int, default=None)
    ap.add_argument("--log-every", type=int, default=1000)
    ap.add_argument("--checkpoint-every", type=int, default=10000)
    ap.add_argument("--log-segment-steps", type=int, default=100000)
    ap.add_argument("--keep-checkpoints", type=int, default=3)
    ap.add_argument("--no-resume", action="store_true")
    ap.add_argument("--supervise", action="store_true", help="父进程监工；worker crash 后从 latest checkpoint 重启")
    ap.add_argument("--max-restarts", type=int, default=3)
    ap.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args.supervise and not args.worker:
        raise SystemExit(supervise(args))
    raise SystemExit(worker(args))


if __name__ == "__main__":
    main()
