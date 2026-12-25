"""Compare a stage's held-out metrics against the previous stage's receipt.

The memory stage is not accepted by recall gains alone: the same checkpoint must
also show that the four-domain language competence did not regress.  This tool
compares two directories:

* `before/competency_battery.json` + `before/clean_ruler_result.json`
  (the graduation evidence files), and
* `after/` with the same two file names produced after the memory course,
  plus `memory_stage_acceptance.json`.

It deliberately invents no new metric: it only applies the two thresholds that
the long-term task book already states (competency accuracy drop <= 0.02
absolute, clean-held-out CE increase <= 0.010) on top of the two measured
quantities, and reports each number beside its verdict.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

COMPETENCY_TOLERANCE = 0.02
LANGUAGE_CE_TOLERANCE = 0.010


def compare(before_competency: dict, after_competency: dict,
            before_clean: dict, after_clean: dict, acceptance: dict) -> dict:
    before_accuracy = float(before_competency.get("overall_accuracy"))
    after_accuracy = float(after_competency.get("overall_accuracy"))
    before_ce = float(before_clean.get("ce"))
    after_ce = float(after_clean.get("ce"))
    accuracy_drop = before_accuracy - after_accuracy
    ce_increase = after_ce - before_ce
    checks = {
        "memory_stage_accepted": bool(acceptance.get("passed")),
        "competency_not_regressed": accuracy_drop <= COMPETENCY_TOLERANCE,
        "language_not_regressed": ce_increase <= LANGUAGE_CE_TOLERANCE,
    }
    return {
        "schema": "brain3-stage-metric-comparison/v1",
        "passed": all(checks.values()),
        "checks": checks,
        "competency_before": before_accuracy,
        "competency_after": after_accuracy,
        "competency_accuracy_drop": accuracy_drop,
        "competency_tolerance": COMPETENCY_TOLERANCE,
        "language_ce_before": before_ce,
        "language_ce_after": after_ce,
        "language_ce_increase": ce_increase,
        "language_tolerance": LANGUAGE_CE_TOLERANCE,
    }


def _load(directory: Path, name: str) -> dict:
    path = directory / name
    if not path.is_file():
        raise FileNotFoundError(f"missing required metrics file: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--before", type=Path, required=True)
    parser.add_argument("--after", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = compare(
        _load(args.before, "competency_battery.json"),
        _load(args.after, "competency_battery.json"),
        _load(args.before, "clean_ruler_result.json"),
        _load(args.after, "clean_ruler_result.json"),
        _load(args.after, "memory_stage_acceptance.json"),
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    raise SystemExit(0 if result["passed"] else 2)


if __name__ == "__main__":
    main()
