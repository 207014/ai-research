"""Localize where the Chinese clean-ruler regression came from, by gate ablation.

The frozen clean-ruler reading at step 936,089 is CE 6.9244, against 6.8472 at
step 338,254 -- 0.0772 nats worse on byte-identical text.  The vocabulary
expansion was measured and accounts for only 0.005 of that (see
`vocab_cost_probe.py`), so 93% of it is somewhere in the model body.

Everything the body added since step 338,254 arrived through gates: the internal
cognitive F was born at growth gate 0, address repair has its own gate, and
FullExposure set the cognitive gate to 1.0 in one step.  This tool closes one gate
at a time on the same frozen blocks and reports what each subsystem is currently
contributing.  A subsystem that is injecting damage shows up as a large
improvement when it is switched off.

Read-only: it loads the one current checkpoint, changes no weights, and writes
one JSON file.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
EVAL_DIR = ROOT / "eval" / "chinese_clean"
DEFAULT_CHECKPOINT = ROOT / "checkpoints" / "brain3.pt"


def exp_safe(value: float) -> float:
    return math.exp(value) if value < 700 else float("inf")


def measure(model, blocks, device, chunk: int) -> tuple[float, int]:
    from brain3.train_block import _to_device

    total_nll = 0.0
    total_targets = 0
    with torch.no_grad():
        for index in range(len(blocks)):
            x = _to_device(blocks[index: index + 1], device)
            states = model.encode_causal_sequence(x)
            features = states[:, :-1, :].reshape(-1, states.shape[-1])
            targets = x[:, 1:].reshape(-1)
            for start in range(0, targets.shape[0], chunk):
                stop = min(start + chunk, targets.shape[0])
                logits = model.lm_head(features[start:stop]).float()
                log_probs = torch.log_softmax(logits, dim=-1)
                picked = log_probs.gather(1, targets[start:stop, None]).squeeze(1)
                total_nll += float(-picked.sum())
                total_targets += int(targets[start:stop].shape[0])
                del logits, log_probs
    return total_nll, total_targets


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default=str(DEFAULT_CHECKPOINT))
    parser.add_argument(
        "--output", default=str(ROOT / "experiments" / "pretraining" / "gate_ablation.json")
    )
    parser.add_argument("--chunk", type=int, default=1024)
    args = parser.parse_args()

    manifest = json.loads((EVAL_DIR / "manifest.json").read_text(encoding="utf-8"))
    blocks = np.load(EVAL_DIR / "blocks.npy", mmap_mode="r", allow_pickle=False)

    from brain3.block_lm import BlockLMConfig, Brain3BlockLM

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False, mmap=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = Brain3BlockLM(BlockLMConfig(**checkpoint["config"])).to(device)
    model.load_state_dict(checkpoint["model"], strict=True)
    model.eval()

    saved = {
        name: float(getattr(model.config, name))
        for name in ("growth_gate", "cognitive_growth_gate", "address_repair_gate")
    }
    cases: list[tuple[str, dict[str, float]]] = [
        ("as_saved", dict(saved)),
        ("cognitive_gate_0", {**saved, "cognitive_growth_gate": 0.0}),
        ("address_gate_0", {**saved, "address_repair_gate": 0.0}),
        ("growth_gate_0", {**saved, "growth_gate": 0.0}),
        (
            "all_gates_0",
            {**saved, "cognitive_growth_gate": 0.0, "address_repair_gate": 0.0, "growth_gate": 0.0},
        ),
    ]

    results = {}
    baseline_ce = None
    for label, gates in cases:
        for name, value in gates.items():
            setattr(model.config, name, value)
        nll, count = measure(model, blocks, device, args.chunk)
        ce = nll / count
        if baseline_ce is None:
            baseline_ce = ce
        results[label] = {
            "gates": {name: float(getattr(model.config, name)) for name in saved},
            "ce": ce,
            "ppl": exp_safe(ce),
            "ce_change_vs_as_saved": ce - baseline_ce,
            "ppl_ratio_vs_as_saved": exp_safe(ce - baseline_ce),
        }
        print(f"{label:20s} ce={ce:.6f} ppl={exp_safe(ce):.2f} delta={ce - baseline_ce:+.6f}")

    for name, value in saved.items():
        setattr(model.config, name, value)

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema": "brain3-gate-ablation",
        "checkpoint": str(args.checkpoint),
        "checkpoint_step": int(checkpoint["global_step"]),
        "eval_blocks_sha256": manifest["blocks_sha256"],
        "device": str(device),
        "saved_gates": saved,
        "cases": results,
        "note": (
            "Zeroing a gate measures what that subsystem currently contributes. "
            "An improvement when switched off means it is injecting damage now, "
            "not that it should be removed: its job may still be necessary."
        ),
    }
    output.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
