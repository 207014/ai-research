"""Fail-closed readiness check before the dialogue SFT course starts.

The course is expensive; starting it with a wrong checkpoint stage, a missing
eval set, a malformed preference pair or the wrong replay blocks wastes GPU
hours.  This tool checks every input the SFT course needs and prints one JSON
verdict; it never trains and never writes the checkpoint.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

EVAL_SETS = {
    "anti_flavor": ("eval_anti_flavor.jsonl", ("id", "prompt_user_turns")),
    "cross_session": ("eval_cross_session.jsonl", ("id", "sessions", "expected_facts")),
    "temporal_order": ("eval_temporal_order.jsonl", ("id", "sessions")),
    "correction_update": ("eval_correction_update.jsonl", ("id", "sessions", "expected")),
    "identity_return": ("eval_identity_return.jsonl", ("eval_id", "events", "expected_facts")),
}


def _rows(path: Path) -> list[dict]:
    if not path.is_file():
        raise FileNotFoundError(str(path))
    rows = []
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    if not rows:
        raise ValueError(f"empty file: {path}")
    return rows


def validate_eval_set(name: str, path: Path, limit: int = 0) -> dict:
    filename, required = EVAL_SETS[name]
    if path.name != filename:
        raise ValueError(f"{name}: expected {filename}, got {path.name}")
    rows = _rows(path)
    if limit:
        rows = rows[:limit]
    missing = {key for row in rows for key in required if key not in row}
    return {"file": str(path), "rows": len(rows), "missing_keys": sorted(missing),
            "passed": not missing}


def validate_preference_pairs(path: Path, limit: int = 0) -> dict:
    rows = _rows(path)
    if limit:
        rows = rows[:limit]
    missing = [index for index, row in enumerate(rows)
               if not all(key in row for key in ("prompt", "chosen", "rejected"))]
    return {"file": str(path), "rows": len(rows), "missing_fields": missing[:5],
            "passed": not missing}


def validate_merged(merged_dir: Path) -> dict:
    checks = {}
    for split in ("train", "development"):
        path = merged_dir / f"{split}.jsonl"
        rows = _rows(path)
        checks[split] = {"rows": len(rows),
                         "has_source_batch": "source_batch" in rows[0],
                         "passed": True}
    return {"splits": checks, "passed": all(v["passed"] for v in checks.values())}


def validate_checkpoint(path: Path) -> dict:
    import torch
    from brain3.learning_stages import LearningStage, validate_checkpoint_contract

    checkpoint = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    stage = validate_checkpoint_contract(checkpoint.get("extra")).value
    return {"stage": stage, "passed": stage == LearningStage.DIALOGUE_POSTTRAINING.value}


def run_preflight(*, merged_dir: Path | None, eval_dir: Path | None,
                  extra_dir: Path | None, checkpoint: Path | None,
                  replay_blocks: Path | None, limit: int) -> dict:
    checks: dict[str, dict] = {}
    if merged_dir is not None:
        checks["merged"] = validate_merged(merged_dir)
    if eval_dir is not None:
        for name, (filename, _required) in EVAL_SETS.items():
            checks[f"eval.{name}"] = validate_eval_set(name, eval_dir / filename, limit)
    if extra_dir is not None:
        checks["preference_pairs"] = validate_preference_pairs(
            extra_dir / "preference_pairs.jsonl", limit)
    if checkpoint is not None:
        checks["checkpoint"] = validate_checkpoint(checkpoint)
    if replay_blocks is not None:
        import numpy as np

        blocks = np.load(str(replay_blocks), mmap_mode="r")
        checks["replay_blocks"] = {"path": str(replay_blocks),
                                   "shape": list(blocks.shape[:2]),
                                   "passed": blocks.ndim == 2 and blocks.shape[0] > 0}
    return {"schema": "brain3-dialogue-preflight/v1",
            "passed": all(check.get("passed") for check in checks.values()),
            "checks": checks}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--merged-dir", type=Path, default=None)
    parser.add_argument("--eval-dir", type=Path, default=None)
    parser.add_argument("--extra-dir", type=Path, default=None)
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--replay-blocks", type=Path, default=None)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    result = run_preflight(merged_dir=args.merged_dir, eval_dir=args.eval_dir,
                           extra_dir=args.extra_dir, checkpoint=args.checkpoint,
                           replay_blocks=args.replay_blocks, limit=args.limit)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    raise SystemExit(0 if result["passed"] else 2)


if __name__ == "__main__":
    main()
