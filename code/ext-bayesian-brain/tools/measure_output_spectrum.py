"""Measure how much of the dense output head a low rank actually needs."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from brain3.factorized_head import rank_for_energy  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", default=None)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=False,
                       mmap=True)
    weight = state["model"]["lm_head.weight"]
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    weight = weight.float().to(device)
    result = {
        "schema": "brain3-output-spectrum/v1",
        "shape": list(weight.shape),
        "device": str(device),
        "rank_for_energy": rank_for_energy(weight),
        "energy_at_ranks": {},
    }
    gram = weight.T @ weight
    values = torch.linalg.eigvalsh(gram).clamp_min(0.0).flip(0)
    total = values.sum().clamp_min(1e-12)
    for rank in (256, 512, 1024, 2048, 3072):
        result["energy_at_ranks"][str(rank)] = round(
            float(values[:rank].sum() / total), 6)
    print(json.dumps(result, indent=2))
    if args.output:
        Path(args.output).write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
