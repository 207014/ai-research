"""Fresh-process worker for exactly one frozen M5 scale world."""
from __future__ import annotations

import argparse
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from alife.gpu.m5_scale import build_config, dump_json, run_regime  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cost", type=float, required=True)
    ap.add_argument("--mutation", type=float, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--steps", type=int, required=True)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--artifact-dir", required=True)
    args = ap.parse_args()

    cfg = build_config(args.cost, args.mutation, args.seed, steps=args.steps)
    row = run_regime(
        cfg,
        args.steps,
        cost_multiplier=args.cost,
        mutation_multiplier=args.mutation,
        artifact_dir=args.artifact_dir,
    )
    dump_json(row, args.out_json)


if __name__ == "__main__":
    main()
