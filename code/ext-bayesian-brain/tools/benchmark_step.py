"""Measure one training step's speed/memory with optional activation checkpointing
and torch.compile, so batching decisions are made on numbers, not guesses.

Run on the training box (it loads the one checkpoint onto CUDA):
  python -B tools/benchmark_step.py --checkpoint checkpoints/brain3.pt \
      --variants plain,checkpoint,compile --batches 1,2,4 --steps 5
"""
from __future__ import annotations

import argparse
import gc
import json
import time
from dataclasses import asdict
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

ROOT = Path(__file__).resolve().parents[1]
import sys
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from brain3.block_lm import BlockLMConfig, Brain3BlockLM  # noqa: E402


def load_model(path: Path) -> Brain3BlockLM:
    state = torch.load(str(path), map_location="cpu", weights_only=False, mmap=True)
    config = BlockLMConfig(**state["config"])
    with torch.device("meta"):
        model = Brain3BlockLM(config)
    model.load_state_dict(state["model"], strict=True, assign=True)
    # Non-persistent buffers are not in the checkpoint; materialise them instead
    # of trying to copy a meta tensor with .to().
    for name, buffer in list(model.named_buffers()):
        if buffer.is_meta:
            module = model.get_submodule(name.rsplit(".", 1)[0]) if "." in name else model
            module._buffers[name.rsplit(".", 1)[-1]] = torch.zeros(
                buffer.shape, dtype=buffer.dtype, device="cuda")
    del state
    return model.to("cuda")


def timed_step(model, tokens, *, variant: str) -> float:
    if variant == "compile_encode":
        compiled = getattr(model, "_compiled_encode", None)
        if compiled is None:
            compiled = torch.compile(model.encode_causal_sequence)
            model._compiled_encode = compiled
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    if variant == "compile_encode":
        states = model._compiled_encode(tokens)
    elif variant == "checkpoint":
        features = checkpoint(model.encoder.forward_sequence, tokens,
                              use_reentrant=False)
        states = model._pre_features(features)
    else:
        states = model.encode_causal_sequence(tokens)
    logits = model.lm_head(states[:, :-1].reshape(-1, states.shape[-1]))
    loss = F.cross_entropy(logits, tokens[:, 1:].reshape(-1))
    loss.backward()
    model.zero_grad(set_to_none=True)
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / 1000.0


def measure(model, *, blocks: int, block: int, variant: str, steps: int) -> dict:
    torch.manual_seed(0)
    tokens = torch.randint(1, model.config.vocab_size - 1, (blocks, block),
                           device="cuda")
    try:
        for _ in range(1):
            timed_step(model, tokens, variant=variant)
        torch.cuda.reset_peak_memory_stats()
        times = [timed_step(model, tokens, variant=variant) for _ in range(steps)]
        peak = torch.cuda.max_memory_allocated() / 1024 ** 3
        seconds = sum(times) / len(times)
        return {"ok": True, "batch": blocks, "variant": variant,
                "step_seconds": round(seconds, 4),
                "tokens_per_second": round(blocks * block / seconds, 1),
                "peak_gpu_gib": round(peak, 2)}
    except torch.cuda.OutOfMemoryError:
        gc.collect(); torch.cuda.empty_cache()
        return {"ok": False, "batch": blocks, "variant": variant,
                "error": "out_of_memory"}
    except Exception as exc:  # benchmark must report, not crash the box
        gc.collect(); torch.cuda.empty_cache()
        return {"ok": False, "batch": blocks, "variant": variant,
                "error": f"{type(exc).__name__}: {exc}"[:200]}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--variants", default="plain,checkpoint,compile")
    parser.add_argument("--batches", default="1,2,4")
    parser.add_argument("--block", type=int, default=4096)
    parser.add_argument("--steps", type=int, default=5)
    parser.add_argument("--output", default=None)
    args = parser.parse_args()
    model = load_model(Path(args.checkpoint))
    model.train()
    results = []
    for variant in args.variants.split(","):
        for blocks in [int(item) for item in args.batches.split(",")]:
            row = measure(model, blocks=blocks, block=args.block,
                          variant=variant.strip(), steps=args.steps)
            results.append(row)
            print(json.dumps(row), flush=True)
    payload = {"schema": "brain3-step-benchmark/v1", "results": results}
    if args.output:
        Path(args.output).write_text(json.dumps(payload, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
