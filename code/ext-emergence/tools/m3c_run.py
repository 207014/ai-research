"""运行 M3C 预注册 screen / validation。"""
from __future__ import annotations

import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from alife.gpu.m3c import screen_all, validate_viable  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("screen")
    p.add_argument("--out", default="results/m3c/screen")
    p.add_argument("--calibration", default="results/calibration.json")

    p = sub.add_parser("validate")
    p.add_argument("--screen", default="results/m3c/screen/summary.json")
    p.add_argument("--out", default="results/m3c/validation")
    p.add_argument("--calibration", default="results/calibration.json")

    args = ap.parse_args()
    if args.cmd == "screen":
        result = screen_all(args.out, args.calibration)
    else:
        result = validate_viable(args.screen, args.out, args.calibration)
    print(json.dumps({k: v for k, v in result.items() if k not in {"rows", "by_regime"}}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
