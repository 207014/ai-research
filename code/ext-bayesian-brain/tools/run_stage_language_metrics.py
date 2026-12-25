"""Collect the two language-regression receipts a stage transition needs.

`tools/compare_stage_metrics.py` compares a stage's metrics with the previous
receipt, but it needs the *after* files in the same shape as the graduation
evidence: `clean_ruler_result.json` (top-level `ce`) and
`competency_battery.json` (top-level `overall_accuracy`).  This wrapper produces
exactly those two files by running the official evaluators; it computes nothing
itself.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path


def build_commands(python: str, repo: Path, *, checkpoint: Path, tokenizer: Path,
                   output_dir: Path, device: str, smoke_limit: int = 0) -> list[list[str]]:
    clean = [python, "-B", "tools/evaluate_chinese_clean.py",
             "--checkpoint", str(checkpoint), "--tokenizer", str(tokenizer),
             "--output", str(output_dir / "clean_ruler_result.json"),
             "--device", device]
    battery = [python, "-B", "tools/run_foundation_competency_battery.py",
               "--checkpoint", str(checkpoint),
               "--output", str(output_dir / "competency_battery.json"),
               "--device", device, "--no-history"]
    if smoke_limit:
        battery.extend(["--limit", str(smoke_limit)])
    return [clean, battery]


def validate_outputs(output_dir: Path) -> dict:
    clean_path = output_dir / "clean_ruler_result.json"
    battery_path = output_dir / "competency_battery.json"
    missing = [str(path) for path in (clean_path, battery_path) if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"evaluator did not write: {missing}")
    clean = json.loads(clean_path.read_text(encoding="utf-8"))
    battery = json.loads(battery_path.read_text(encoding="utf-8"))
    if "ce" not in clean or "overall_accuracy" not in battery:
        raise ValueError("evaluator outputs are missing their top-level metric keys")
    return {"clean_ce": float(clean["ce"]),
            "competency_accuracy": float(battery["overall_accuracy"]),
            "checkpoint": clean.get("checkpoint"),
            "step": clean.get("checkpoint_step")}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--device", choices=("cpu", "cuda", "auto"), default="auto")
    parser.add_argument("--smoke-limit", type=int, default=0)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for command in build_commands(sys.executable, args.repo, checkpoint=args.checkpoint,
                                  tokenizer=args.tokenizer, output_dir=args.output_dir,
                                  device=args.device, smoke_limit=args.smoke_limit):
        completed = subprocess.run(command, cwd=str(args.repo), capture_output=True,
                                   text=True, encoding="utf-8", errors="replace")
        if completed.returncode != 0:
            raise RuntimeError(f"evaluator failed: {command[2]}\n"
                               f"{(completed.stderr or completed.stdout)[-800:]}")
    summary = validate_outputs(args.output_dir)
    (args.output_dir / "language_metrics_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
