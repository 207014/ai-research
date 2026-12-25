"""Turn the official memory evaluation into a pass/fail acceptance receipt.

The memory stage is accepted only when, on both held-out splits:

* recall beats no recall (mean CE without memory is higher than with memory),
* recall beats a shuffled bank (order-destroyed values are worse),
* no recalled evidence is newer than the probe (future_leaks == 0).

This wrapper only orchestrates the official evaluator; it invents no metric and
never writes the checkpoint.  Language regression is a separate acceptance step
(the competency battery / clean ruler), deliberately not folded in here.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

SPLITS = ("development", "confirmation")


def acceptance_verdict(dev: dict, confirmation: dict) -> dict:
    results = {}
    for split, payload in (("development", dev), ("confirmation", confirmation)):
        gain_off = payload.get("normal_gain_vs_off_ce")
        gain_shuffled = payload.get("normal_gain_vs_shuffled_ce")
        checks = {
            "normal_beats_off": bool(gain_off is not None and gain_off > 0),
            "normal_beats_shuffled": bool(gain_shuffled is not None and gain_shuffled > 0),
            "future_leaks_zero": int(payload.get("future_leaks") or 0) == 0,
            "probes_positive": int(payload.get("probes") or 0) > 0,
        }
        results[split] = {
            "checks": checks,
            "passed": all(checks.values()),
            "normal_gain_vs_off_ce": gain_off,
            "normal_gain_vs_shuffled_ce": gain_shuffled,
            "future_leaks": payload.get("future_leaks"),
            "probes": payload.get("probes"),
        }
    passed = all(results[split]["passed"] for split in SPLITS)
    return {"schema": "brain3-memory-stage-acceptance/v1",
            "passed": passed, "splits": results,
            "note": "language regression is a separate acceptance step"}


def run_evaluator(repo: Path, *, checkpoint: Path, corpus: Path, tokenizer: Path,
                  split: str, output: Path, device: str, limit: int) -> dict:
    command = [sys.executable, "-B", "tools/evaluate_memory_pretraining.py",
               "--checkpoint", str(checkpoint), "--corpus", str(corpus),
               "--tokenizer", str(tokenizer), "--split", split,
               "--output", str(output), "--device", device,
               "--limit", str(limit)]
    completed = subprocess.run(command, cwd=str(repo), capture_output=True,
                               text=True, encoding="utf-8", errors="replace")
    if completed.returncode != 0:
        raise RuntimeError(f"memory evaluator failed on {split}: "
                           f"{(completed.stderr or completed.stdout)[-500:]}")
    return json.loads(output.read_text(encoding="utf-8"))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--device", choices=("cpu", "cuda", "auto"), default="auto")
    parser.add_argument("--limit", type=int, default=128)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    payloads = {}
    for split in SPLITS:
        target = args.output_dir / f"memory_evaluation_{split}.json"
        payloads[split] = run_evaluator(
            args.repo, checkpoint=args.checkpoint, corpus=args.corpus,
            tokenizer=args.tokenizer, split=split, output=target,
            device=args.device, limit=args.limit)
    verdict = acceptance_verdict(payloads["development"], payloads["confirmation"])
    # Bind the verdict to this exact checkpoint file and step so a later stage
    # promotion can prove which weights earned the acceptance.
    import torch
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False, mmap=True)
    digest = hashlib.sha256()
    with args.checkpoint.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    verdict["checkpoint"] = str(args.checkpoint.resolve())
    verdict["checkpoint_sha256"] = digest.hexdigest()
    verdict["checkpoint_step"] = int(checkpoint["global_step"])
    verdict["seen_tokens"] = int(checkpoint["seen_tokens"])
    verdict["memory_store_uuid"] = (checkpoint.get("extra") or {}).get(
        "persistent_memory", {}).get("store_uuid")
    (args.output_dir / "memory_stage_acceptance.json").write_text(
        json.dumps(verdict, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(verdict, ensure_ascii=False, indent=2))
    raise SystemExit(0 if verdict["passed"] else 2)


if __name__ == "__main__":
    main()
