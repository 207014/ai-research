"""Reproduce bounded numeric and byte-learning measurements independently.
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import random
import subprocess
import sys
import tempfile
import time
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mind_seed import (CoreConfig, SeedCore, SeedRuntime, ToySignalOrgan,
                      CharacterOrgan, FiniteContract, GoalSpec)  # noqa: E402


def checked_process(arguments: list[str], log_path: Path) -> dict:
    result = subprocess.run(
        [sys.executable, *arguments], cwd=ROOT, capture_output=True,
        encoding="utf-8", env={**os.environ, "PYTHONUTF8": "1"}, timeout=60,
    )
    log_path.write_text(result.stdout + result.stderr, encoding="utf-8")
    if result.returncode != 0:
        raise RuntimeError(f"command failed ({result.returncode}): {arguments}; see {log_path}")
    return {"arguments": arguments, "exit_code": result.returncode,
            "output": result.stdout.strip()}


def fit(core: SeedCore, gain: float) -> None:
    samples = random.Random(43811)
    for _ in range(1400):
        observed = samples.uniform(-0.65, 0.65)
        action = samples.uniform(-1.0, 1.0)
        # Only this evaluator knows the test environment's transition function.
        result = 0.5 * observed + gain * action + 0.04
        core.tick({"obs.signal": observed}, forced_actions={"act.motor": action})
        core.learn({"obs.signal": result})


def measure(core: SeedCore, gain: float, *, goals: bool) -> float:
    samples = random.Random(98621 if goals else 82997)
    errors = []
    for _ in range(240):
        observed = samples.uniform(-0.45, 0.45)
        if goals:
            goal = samples.uniform(-0.15, 0.15)
            _, actions = core.tick({"obs.signal": observed}, goals={"obs.signal": goal})
            actual = 0.5 * observed + gain * actions[0].value + 0.04
            errors.append(abs(actual - goal))
        else:
            action = samples.uniform(-1.0, 1.0)
            predicted, _ = core.tick(
                {"obs.signal": observed}, forced_actions={"act.motor": action}
            )
            actual = 0.5 * observed + gain * action + 0.04
            errors.append(abs(predicted["obs.signal"] - actual))
        core.learn({"obs.signal": actual}, update=False)
    return sum(errors) / len(errors)


def character_prediction(seed: int, learning_rate: float) -> dict:
    """Test a repeated-byte transition, not language or a rewarded output policy."""
    training_steps, holdout_steps = 192, 48
    data = (b"AB" * ((training_steps + holdout_steps) // 2 + 1))
    channels = [f"read.bit.{i}" for i in range(8)]
    core = SeedCore(CoreConfig(seed=seed, learning_rate=learning_rate),
                    prediction_channels=(*channels, "read.present"))
    def encoded(byte):
        return {**{f"read.bit.{i}": 1.0 if byte & (1 << i) else -1.0
                   for i in range(8)}, "read.present": 1.0}

    before = core.state_dict()
    for index in range(training_steps):
        core.tick(encoded(data[index]), forced_actions={"act.motor": 0.0})
        core.learn(encoded(data[index + 1]))
    errors = []
    for index in range(training_steps, training_steps + holdout_steps):
        prediction, _ = core.tick(encoded(data[index]), forced_actions={"act.motor": 0.0})
        target = encoded(data[index + 1])
        errors.extend(abs(prediction[key] - target[key]) for key in channels)
        core.learn(target, update=False)
    after = core.state_dict()
    # These are actual weights, excluding changing event/state/eligibility traces.
    weights_changed = any(before[key] != after[key] for key in (
        "input_weights", "gate_weights", "prediction_weights", "prediction_bias",
        "observation_effects", "action_effects", "conditional_effects"))
    return {"seed": seed, "learning_rate": learning_rate,
            "training_steps": training_steps, "holdout_steps": holdout_steps,
            "heldout_bit_mae": sum(errors) / len(errors),
            "weights_changed": weights_changed,
            "bytes_read": training_steps + holdout_steps,
            "scope": "new positions of repeated AB bytes; learning disabled during measurement"}


def feedback_learning(seed, relation, learning_rate):
    """Actual core-selected actions receive only teacher scores on recorded contexts."""
    config = CoreConfig(seed=seed, initial_nodes=4, initial_edges=4,
                        learning_rate=learning_rate)
    core = SeedCore(config)
    goal = GoalSpec.feedback()
    training_steps = 800
    for step in range(training_steps):
        state = (-1.0, 1.0)[step % 2]
        core.tick({"obs.signal": state}, objective=goal)
        context = core.capture_context()
        action = context["actions"]["act.motor"]
        # In this explicit finite environment, the next signal remains the
        # current state and the trusted teacher scores only the actual action.
        core.learn({"obs.signal": state})
        core.learn_result(context, {goal.result_channel: relation * state * action})
    tested = core.clone()
    tested.config = replace(tested.config, exploration=0)
    decisions = []
    for step in range(16):
        state = (-1.0, 1.0)[step % 2]
        _, actions = tested.tick({"obs.signal": state}, objective=goal)
        actual = actions[0].value
        decisions.append({"state": state, "action": actual,
                          "teacher_value": relation * state * actual})
        tested.learn({"obs.signal": state}, update=False)
    return {"seed": seed, "relation": relation, "learning_rate": learning_rate,
            "actual_scored_actions": training_steps, "evaluations": training_steps,
            "final_policy_checks": decisions,
            "correct_fraction": sum(d["teacher_value"] == 1 for d in decisions) / len(decisions),
            "scope": "two finite numerical states; core-selected continuous actions and scores bound to captured pre-action contexts; runtime authority/recovery checked separately; no language task"}


def main() -> int:
    started = time.perf_counter()
    previous_path = ROOT / "receipts" / "seed_validation.json"
    previous = json.loads(previous_path.read_text(encoding="utf-8")) if previous_path.exists() else {}
    failed_attempts = previous.get("failed_attempts", [])
    if previous.get("passed") is False:
        failed_attempts.append({
            "generated_at_utc": previous["generated_at_utc"],
            "source_sha256": previous["source_sha256"],
            "trusted_feedback_learning": previous.get("trusted_feedback_learning", []),
            "finding": "The former endpoint-local perturbation omitted the opposite action domain; 128 scored steps did not settle all four conditions.",
            "correction": "Existing birth exploration now samples the complete authorized interval; the declared 800-step course matches the whole-life learning regression.",
        })
    scratch = ROOT / "work" / "verification"
    scratch.mkdir(parents=True, exist_ok=True)
    tests = checked_process(
        ["-m", "pytest", "-q", f"--basetemp={scratch / 'pytest'}"], scratch / "pytest.txt"
    )
    metrics = []
    for seed in (0, 7, 19):
        for gain in (-0.4, 0.4):
            config = CoreConfig(seed=seed, initial_nodes=8, initial_edges=16, exploration=0.0)
            trained = SeedCore(config)
            frozen = SeedCore(replace(config, learning_rate=0.0))
            initial_digest = trained.state_digest()
            fit(trained, gain)
            fit(frozen, gain)
            prediction = measure(trained.clone(), gain, goals=False)
            control_prediction = measure(frozen.clone(), gain, goals=False)
            goal = measure(trained.clone(), gain, goals=True)
            control_goal = measure(frozen.clone(), gain, goals=True)
            metrics.append({
                "seed": seed, "gain": gain, "training_steps": 1400,
                "prediction_samples": 240, "goal_samples": 240,
                "trained_prediction_mae": prediction,
                "zero_lr_prediction_mae": control_prediction,
                "trained_goal_mae": goal, "zero_lr_goal_mae": control_goal,
                "prediction_improvement_fraction": 1.0 - prediction / control_prediction,
                "goal_improvement_fraction": 1.0 - goal / control_goal,
                "learned_action_effect": trained.action_effects["obs.signal"]["act.motor"],
                "initial_digest": initial_digest, "trained_digest": trained.state_digest(),
            })
    checks = [
        item["trained_prediction_mae"] < item["zero_lr_prediction_mae"] * 0.5
        and item["trained_goal_mae"] < item["zero_lr_goal_mae"] * 0.5
        for item in metrics
    ]
    character_metrics = []
    for seed in (0, 7, 19):
        trained = character_prediction(seed, 0.04)
        frozen = character_prediction(seed, 0.0)
        character_metrics.append({
            "trained": trained, "zero_learning_rate": frozen,
            "prediction_improvement_fraction": 1.0 - trained["heldout_bit_mae"] / frozen["heldout_bit_mae"],
        })
    character_learning = all(
        item["trained"]["weights_changed"] and not item["zero_learning_rate"]["weights_changed"]
        and item["prediction_improvement_fraction"] > 0.5 for item in character_metrics)
    feedback_metrics = []
    for seed in (7, 19):
        for relation in (-1, 1):
            feedback_metrics.append({"trained": feedback_learning(seed, relation, .04),
                                     "zero_learning_rate": feedback_learning(seed, relation, 0)})
    feedback_passed = all(item["trained"]["correct_fraction"] >= .9375
                          and item["trained"]["correct_fraction"] >
                          item["zero_learning_rate"]["correct_fraction"]
                          for item in feedback_metrics)
    with tempfile.TemporaryDirectory(prefix="process_", dir=scratch) as run_dir:
        run_root = Path(run_dir)
        split_dir, full_dir = run_root / "split", run_root / "full"
        common = ["--seed", "21", "--checkpoint-every", "8", "--target", "0", "--quiet"]
        prefix = ["-m", "mind_seed.cli", "demo"]
        first = checked_process(
            prefix + ["--steps", "23", "--checkpoint-dir", str(split_dir)] + common,
            scratch / "process_first.txt",
        )
        resumed = checked_process(
            prefix + ["--resume", "--steps", "41", "--checkpoint-dir", str(split_dir),
                      "--quiet"], scratch / "process_resumed.txt",
        )
        full = checked_process(
            prefix + ["--steps", "64", "--checkpoint-dir", str(full_dir)] + common,
            scratch / "process_full.txt",
        )
        split_summary, full_summary = json.loads(resumed["output"]), json.loads(full["output"])
        resume_matches = (split_summary["runtime_digest"] == full_summary["runtime_digest"]
                          and split_summary["end_step"] == full_summary["end_step"] == 64)
        final_checkpoint = split_dir / "checkpoint_000000000064.json"
        process_resume = {
            "split_steps": [23, 41], "continuous_steps": 64,
            "split_runtime_digest": split_summary["runtime_digest"],
            "continuous_runtime_digest": full_summary["runtime_digest"],
            "identical": resume_matches,
            "exit_codes": [first["exit_code"], resumed["exit_code"], full["exit_code"]],
            "certified_rewrites": full_summary["rewrites"],
        }
        prefix = ["-m", "mind_seed.cli", "teach"]
        split_dir, full_dir = run_root / "character_split", run_root / "character_full"
        first = checked_process(prefix + ["--text", "AB" * 16, "--goal-feedback",
                                         "--steps", "11", "--quiet",
                                         "--checkpoint-dir", str(split_dir)],
                                scratch / "character_first.txt")
        resumed = checked_process(prefix + ["--resume", "--steps", "21", "--quiet",
                                           "--checkpoint-dir", str(split_dir)],
                                  scratch / "character_resumed.txt")
        full = checked_process(prefix + ["--text", "AB" * 16, "--goal-feedback",
                                        "--steps", "32", "--quiet",
                                        "--checkpoint-dir", str(full_dir)],
                               scratch / "character_full.txt")
        split_summary, full_summary = json.loads(resumed["output"]), json.loads(full["output"])
        character_resume = {
            "split_steps": [11, 21], "continuous_steps": 32,
            "split_runtime_digest": split_summary["runtime_digest"],
            "continuous_runtime_digest": full_summary["runtime_digest"],
            "identical": split_summary["runtime_digest"] == full_summary["runtime_digest"],
            "bytes_read": split_summary["bytes_read_total"],
            "parameters_changed_after_resume": split_summary["parameters_changed"],
            "exit_codes": [first["exit_code"], resumed["exit_code"], full["exit_code"]],
        }
    program_results = []
    for channel in ("number.x", "sensor.unfamiliar"):
        core = SeedCore(CoreConfig(initial_nodes=1, initial_edges=0))
        runtime = SeedRuntime.local(core, ToySignalOrgan(), budget=1000)
        runtime.authorize_contract(FiniteContract([
            {"inputs": {channel: i}, "outputs": {"answer": i}} for i in (-1, 0, 1)
        ], fuel=32))
        records = [runtime.search_once() for _ in range(2)]
        holdout = [runtime.think({channel: i}, fuel=32)["outputs"] for i in (-7, 2, 13)]
        correct = all(number["answer"] == str(value)
                      for number, value in zip(holdout, (-7, 2, 13)))
        program_results.append({
            "input_channel": channel, "search_steps": 2,
            "accepted_rewrites": sum(int(record["accepted"]) for record in records),
            "holdout_outputs": holdout, "heldout_correct": correct,
            "scope": "finite declared identity task; short-program search, not language understanding",
        })
    tracked = sorted([
        *ROOT.joinpath("mind_seed").glob("*.py"),
        *ROOT.joinpath("tests").glob("test_*.py"), Path(__file__), ROOT / "pyproject.toml",
        ROOT / "AGENTS.md", ROOT / "docs" / "PROJECT_CHARTER.md",
        ROOT / "docs" / "SEED_CORE_SPEC.md",
    ])
    manifest = {path.relative_to(ROOT).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
                for path in tracked}
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True,
                          text=True, check=True).stdout.strip()
    passed = (all(checks) and resume_matches and all(r["heldout_correct"] for r in program_results)
              and character_learning and character_resume["identical"]
              and character_resume["bytes_read"] == 32
              and character_resume["parameters_changed_after_resume"] and feedback_passed)
    receipt = {
        "project_charter": "docs/PROJECT_CHARTER.md",
        "schema": 1, "scope": "bounded numeric and raw-character seed verification",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "python": platform.python_version(), "platform": platform.platform(),
        "git_head_at_verification": head, "source_sha256": manifest,
        "tests": tests, "learning_metrics": metrics, "process_resume": process_resume,
        "character_prediction": character_metrics, "character_process_resume": character_resume,
        "trusted_feedback_learning": feedback_metrics,
        "program_discovery": program_results,
        "elapsed_seconds": time.perf_counter() - started, "passed": passed,
        "failed_attempts": failed_attempts,
        "interpretation": {
            "bounded_online_learning": all(checks),
            "goal_selection_on_numeric_holdout": all(checks),
            "deterministic_process_resume": resume_matches,
            "finite_contract_program_search": True,
            "bounded_character_prediction": character_learning,
            "character_process_resume": character_resume["identical"],
            "teacher_score_changes_dialogue_policy_verified": False,
            "trusted_score_changes_contextual_numerical_actions": feedback_passed,
            "general_rewrite_instrument_tests_are_not_natural_growth_evidence": True,
            "unbounded_structural_improvement": False,
            "general-intelligence_claim": False,
        },
    }
    output = ROOT / "receipts" / "seed_validation.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(receipt, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                      encoding="utf-8")
    print(json.dumps({"passed": passed, "receipt": str(output),
                      "process_resume_identical": resume_matches,
                      "prediction_improvement_range": [
                          min(item["prediction_improvement_fraction"] for item in metrics),
                          max(item["prediction_improvement_fraction"] for item in metrics)],
                      "goal_improvement_range": [
                          min(item["goal_improvement_fraction"] for item in metrics),
                          max(item["goal_improvement_fraction"] for item in metrics)],
                      "program_discovery_tasks": len(program_results)},
                     ensure_ascii=False, indent=2))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
