"""Author an explicit Foundation PASS receipt from immutable evaluation files.

This tool does not decide whether the scores are good enough.  `--approve` is an
explicit owner decision; the receipt only binds that decision to the exact
checkpoint and exact evidence bytes so stage promotion cannot happen by accident
or from stale results.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from brain3.learning_stages import LearningStage, validate_checkpoint_contract  # noqa: E402
from brain3.stage_promotion import GRADUATION_SCHEMA  # noqa: E402


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--controlled-competency", type=Path, required=True)
    parser.add_argument("--heldout-language", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--approve", action="store_true")
    parser.add_argument("--reason", required=True)
    args = parser.parse_args()
    if not args.approve:
        raise RuntimeError("receipt authoring requires explicit --approve")
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False, mmap=True)
    if validate_checkpoint_contract(checkpoint.get("extra")) is not LearningStage.FOUNDATION_PRETRAINING:
        raise RuntimeError("Foundation graduation receipt requires a Foundation checkpoint")
    evaluations = []
    for kind, path in (
        ("foundation_controlled_competency", args.controlled_competency),
        ("heldout_language", args.heldout_language),
    ):
        if not path.is_file():
            raise FileNotFoundError(path)
        evaluations.append({"kind": kind, "path": str(path.resolve()), "sha256": sha(path)})
    receipt = {
        "schema": GRADUATION_SCHEMA,
        "decision": "pass",
        "owner_approved": True,
        "checkpoint_step": int(checkpoint["global_step"]),
        "seen_tokens": int(checkpoint["seen_tokens"]),
        "reason": args.reason,
        "evaluations": evaluations,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(receipt, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
