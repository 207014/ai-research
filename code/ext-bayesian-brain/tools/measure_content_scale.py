"""Measure the real content-encoder magnitude to calibrate A12's hard cap.

A hard content_radius below the checkpoint's actual activation scale would stop
every real update.  This diagnostic runs the encoder only (no cognitive step,
no optimizer) over representative event rows and prints the percentile/max of
content norms, then the caller can set an explicit absolute bound above the
measured scale.  It does not change model weights.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from brain3.block_lm import Brain3BlockLM, BlockLMConfig
from brain3.continuous import Brain3Runtime
from brain3.learning_stages import LearningStage
from brain3.reasoning_training import memory_event_stream


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--memory-rows", type=Path, required=True)
    parser.add_argument("--rows", type=int, default=40)
    parser.add_argument("--cognitive", action="store_true")
    args = parser.parse_args()
    state = torch.load(args.checkpoint, map_location="cpu",
                       weights_only=False, mmap=True)
    model = Brain3BlockLM(BlockLMConfig(**state["config"])).eval()
    model.load_state_dict(state["model"])
    del state
    from tokenizers import Tokenizer
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    runtime = Brain3Runtime(model, tokenizer, None,
                            learning_stage=LearningStage.DIALOGUE_POSTTRAINING,
                            sensory_trained=False, ticks=2, max_new_tokens=8)
    norms: list[float] = []
    cognitive: list[dict] = []
    rows = 0
    with args.memory_rows.open(encoding="utf-8") as handle:
        for line in handle:
            if rows >= args.rows:
                break
            row = json.loads(line)
            events = memory_event_stream(row)
            runtime.reset_thought()
            ids: list[int] = []
            for event in events:
                if event.role == "assistant":
                    ids.extend(tokenizer.encode(event.content).ids)
                    continue
                ids.extend(runtime._dialogue_event_ids(
                    event.role, event.content,
                    session_id=event.session_id,
                    observed_time=event.observed_time))
            if len(ids) < 2:
                continue
            with torch.no_grad():
                content = model.encode_causal_sequence(
                    torch.tensor([ids], dtype=torch.long))
            norms.extend(float(item) for item in content[0].norm(dim=-1))
            rows += 1
            if args.cognitive and rows == 1:
                thought = model.begin_thought(torch.tensor([ids], dtype=torch.long))
                model.config.content_radius = 1e9
                model.config.state_radius = 1e9
                model.config.drive_radius = 1e9
                for _ in range(3):
                    step = model.cognitive_step(thought)
                    cognitive.append({
                        "drive": float(step["drive_norm"]),
                        "content": float(step["content_norm"]),
                        "state": float(step["state_norm"]),
                    })
    tensor = torch.tensor(norms)
    report = {
        "rows": rows,
        "positions": len(norms),
        "content_norm_max": float(tensor.max()),
        "content_norm_p99": float(tensor.quantile(0.99)),
        "content_norm_p95": float(tensor.quantile(0.95)),
        "content_norm_mean": float(tensor.mean()),
        "existing_content_radius": 64.0,
        "cognitive_steps": cognitive,
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
