"""Cheap same-position PPL proxy used only to accept/reject an output-head migration."""
from __future__ import annotations

import argparse, json, sys
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from brain3.block_lm import BlockLMConfig, Brain3BlockLM  # noqa: E402


def load_model(path: Path):
    state = torch.load(str(path), map_location="cpu", weights_only=False, mmap=True)
    model = Brain3BlockLM(BlockLMConfig(**state["config"]))
    model.load_state_dict(state["model"], strict=True, assign=False)
    model = model.float().cuda().eval()
    return model


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--blocks", type=int, default=4)
    parser.add_argument("--output", default=None)
    args = parser.parse_args()
    plan = json.loads((ROOT / "experiments/pretraining/plan.json").read_text(encoding="utf-8"))
    val = np.load(Path(plan["corpus"]) / "val_blocks.npy", mmap_mode="r")
    tokens = torch.from_numpy(np.asarray(val[: args.blocks], dtype=np.int64)).cuda()
    model = load_model(Path(args.checkpoint))
    total, count = 0.0, 0
    with torch.no_grad():
        for row in tokens:
            states = model.encode_causal_sequence(row.unsqueeze(0))
            logits = model.lm_head(states[0, :-1].float())
            total += float(F.cross_entropy(logits, row[1:]).item()) * (row.numel() - 1)
            count += int(row.numel() - 1)
    result = {"checkpoint": str(args.checkpoint), "blocks": int(args.blocks),
              "tokens": count, "ce": total / count, "ppl": float(np.exp(total / count))}
    print(json.dumps(result, indent=2))
    if args.output:
        Path(args.output).write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
