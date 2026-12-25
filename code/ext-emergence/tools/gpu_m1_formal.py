"""M1 正式运行入口：GPU Stage1 3×8000 + 四组消融。

默认不重跑 CPU；CPU 黄金结果直接读取 results/stage1 / results/ablation。
"""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from alife.gpu.experiment_gpu import ablation_gpu, experiment_gpu  # noqa: E402


def load_overrides(path: str) -> dict:
    with open(path, encoding="utf-8") as fh:
        data = json.load(fh)
    chosen = data.get("chosen")
    if not chosen:
        raise SystemExit(f"{path} 没有 chosen 配置")
    return dict(chosen)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("stage1", "ablate", "all"), nargs="?", default="all")
    ap.add_argument("--steps", type=int, default=8000)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--calibration", default="results/calibration.json")
    ap.add_argument("--stage1-out", default="results/gpu_stage1")
    ap.add_argument("--ablation-out", default="results/gpu_ablation")
    args = ap.parse_args()
    over = load_overrides(args.calibration)
    if args.mode in ("stage1", "all"):
        experiment_gpu(over, args.seeds, args.stage1_out, steps=args.steps)
    if args.mode in ("ablate", "all"):
        ablation_gpu(over, args.seeds, args.ablation_out, steps=args.steps)


if __name__ == "__main__":
    main()
