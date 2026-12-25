"""Measure what the 128k vocabulary expansion costs on text that never uses it.

The vocabulary grew from 32k to 128k by appending pieces.  Those extra 96k rows
were born at zero and have to be learned, and every prediction now normalizes
over 128k logits instead of 32k.  On the frozen Chinese-clean novels the
tokenization is unchanged (131,072 old-vocab tokens versus 130,917 new-vocab
tokens for the same text), so the clean-ruler CE comparison across the migration
is valid and the regression is the model's, not the ruler's.

This probe answers the narrower question the ruler cannot: on text that provably
never contains a piece from the appended range, how much probability mass and how
much cross-entropy does the model still spend on those rows?  A large answer means
the expansion is a live, ongoing tax rather than a one-time migration cost.

Read-only.  It loads the one current checkpoint and writes one JSON file.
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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default=str(DEFAULT_CHECKPOINT))
    parser.add_argument(
        "--output", default=str(ROOT / "experiments" / "pretraining" / "vocab_cost_probe.json")
    )
    parser.add_argument("--split", type=int, default=32000,
                        help="ids below this are the original vocabulary")
    parser.add_argument("--chunk", type=int, default=1024)
    args = parser.parse_args()

    manifest = json.loads((EVAL_DIR / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("model_vocabulary_superset_proof", {}).get("block_vocab_size") != args.split:
        raise RuntimeError("--split does not match the frozen block vocabulary")
    blocks = np.load(EVAL_DIR / "blocks.npy", mmap_mode="r", allow_pickle=False)

    from brain3.block_lm import BlockLMConfig, Brain3BlockLM
    from brain3.train_block import _to_device

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False, mmap=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = Brain3BlockLM(BlockLMConfig(**checkpoint["config"])).to(device)
    model.load_state_dict(checkpoint["model"], strict=True)
    model.eval()
    split = int(args.split)
    if model.config.vocab_size <= split:
        raise RuntimeError("model vocabulary is not larger than the original split")

    total_nll = 0.0
    total_masked_nll = 0.0
    total_targets = 0
    appended_mass = 0.0
    appended_top1 = 0

    with torch.no_grad():
        for index in range(len(blocks)):
            x = _to_device(blocks[index: index + 1], device)
            states = model.encode_causal_sequence(x)
            features = states[:, :-1, :].reshape(-1, states.shape[-1])
            targets = x[:, 1:].reshape(-1)
            for start in range(0, targets.shape[0], args.chunk):
                stop = min(start + args.chunk, targets.shape[0])
                logits = model.lm_head(features[start:stop]).float()
                log_probs = torch.log_softmax(logits, dim=-1)
                picked = log_probs.gather(1, targets[start:stop, None]).squeeze(1)
                total_nll += float(-picked.sum())

                # Same prediction, renormalized over the vocabulary as it was
                # before the expansion.  The difference is the expansion's toll.
                old_slice = logits[:, :split]
                masked = torch.log_softmax(old_slice, dim=-1)
                keep = (targets[start:stop] < split)
                if bool(keep.any()):
                    idx = targets[start:stop][keep, None]
                    total_masked_nll += float(-masked.gather(1, idx.clamp(max=split - 1)).sum())

                mass = torch.exp(log_probs[:, split:]).sum(-1)
                appended_mass += float(mass.sum())
                appended_top1 += int((logits.argmax(-1) >= split).sum())
                total_targets += int(targets[start:stop].shape[0])
                del logits, log_probs, old_slice, masked, mass

    old_vocab_nll = total_nll - total_masked_nll
    result = {
        "schema": "brain3-vocabulary-cost-probe",
        "checkpoint": str(args.checkpoint),
        "checkpoint_step": int(checkpoint["global_step"]),
        "eval_blocks_sha256": manifest["blocks_sha256"],
        "device": str(device),
        "split": split,
        "vocab_size": int(model.config.vocab_size),
        "targets": total_targets,
        "ce_full_vocab": total_nll / total_targets,
        "ppl_full_vocab": exp_safe(total_nll / total_targets),
        "ce_original_vocab_only": total_masked_nll / total_targets,
        "ppl_original_vocab_only": exp_safe(total_masked_nll / total_targets),
        "ce_attributable_to_appended_rows": old_vocab_nll / total_targets,
        "ppl_ratio_full_over_original": exp_safe(
            (total_nll - total_masked_nll) / total_targets
        ),
        "appended_row_probability_mass": appended_mass / total_targets,
        "appended_row_top1_count": appended_top1,
        "note": (
            "Targets that are themselves in the appended range cannot be scored "
            "under the original vocabulary and are excluded from the masked CE."
        ),
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
