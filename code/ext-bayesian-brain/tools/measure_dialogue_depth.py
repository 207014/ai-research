"""Measure the dialogue masked CE at depth-0 versus one cognitive tick.

This is a historical, read-only measurement for comparing a dialogue-stage
depth-0 readout with a tick-1 readout.  It does not define current training
admission or the live stop contract; those are in
`docs/UNIFIED_TRAINING_PLAN.md` and the current architecture document.

Read-only: loads the checkpoint, never writes it, never trains.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch


def supervised_anchors(labels: torch.Tensor) -> list[int]:
    """Positions t whose next token is supervised (labels[t+1] != -100)."""
    if labels.ndim != 2 or labels.shape[1] < 2:
        raise ValueError("labels must be [batch, time>=2]")
    row = labels[0]
    return [index for index in range(row.shape[0] - 1) if int(row[index + 1]) != -100]


def iter_windows(dataset: dict) -> list[dict]:
    windows: list[dict] = []
    for items in dataset["groups"].values():
        windows.extend(items)
    return windows


def measure(checkpoint_path: Path, data_path: Path, tokenizer_path: Path,
            *, limit: int | None = None) -> dict:
    from tokenizers import Tokenizer

    from brain3.block_lm import Brain3BlockLM, BlockLMConfig
    from brain3.dialogue_training import build_dataset
    from brain3.train_block import dense_lm_streamed_eval_nll

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False, mmap=True)
    config = BlockLMConfig(**checkpoint["config"])
    model = Brain3BlockLM(config)
    model.load_state_dict(checkpoint["model"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device).eval()
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    windows = iter_windows(build_dataset(tokenizer, data_path))
    if limit is not None:
        windows = windows[:limit]
    depth0_sum = 0.0
    tick1_sum = 0.0
    depth0_count = 0
    tick1_count = 0
    with torch.no_grad():
        for item in windows:
            tokens = torch.tensor([item["ids"]], dtype=torch.long, device=device)
            labels = torch.tensor([item["labels"]], dtype=torch.long, device=device)
            nll, count = dense_lm_streamed_eval_nll(model, tokens, labels=labels)
            depth0_sum += nll
            depth0_count += count
            anchors = supervised_anchors(labels)
            if not anchors:
                continue
            output = model.reasoning_logits(tokens, anchors=anchors, ticks=1)
            logits = output["logits"].reshape(-1, config.vocab_size)
            targets = tokens[:, 1:][:, anchors].reshape(-1)
            tick1_sum += float(torch.nn.functional.cross_entropy(
                logits.float(), targets, reduction="sum").detach().cpu())
            tick1_count += int(targets.numel())
    depth0 = depth0_sum / max(1, depth0_count)
    tick1 = tick1_sum / max(1, tick1_count)
    return {
        "schema": "brain3-dialogue-depth-measurement/v1",
        "checkpoint": str(checkpoint_path),
        "data": str(data_path),
        "windows": len(windows),
        "supervised_tokens": depth0_count,
        "depth0_masked_ce": depth0,
        "tick1_masked_ce": tick1,
        "tick1_minus_depth0_ce": tick1 - depth0,
        "add_tick1_supervision": bool(tick1 - depth0 > 0.05),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()
    print(json.dumps(measure(args.checkpoint, args.data, args.tokenizer,
                             limit=args.limit), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
