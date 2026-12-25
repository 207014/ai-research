"""Diagnose the character predictor's action preference from one checkpoint.

Read-only: this script loads a saved Core, evaluates all 512 action
combinations for A/B/C/D, and compares the model's preferred byte with the
true byte. It does not train, rewrite, or touch the live subject.
"""

from __future__ import annotations

import argparse
import json
import sys
from itertools import product
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from mind_seed import SeedCore


def observations(byte):
    return {**{f"read.bit.{i}": 1.0 if byte & (1 << i) else -1.0
               for i in range(8)}, "read.present": 1.0}


def output_byte(actions):
    if actions.get("write.present", -1.0) <= 0:
        return None
    return sum(1 << i for i in range(8)
               if actions.get(f"write.bit.{i}", -1.0) > 0)


def true_score(target, actions):
    output = output_byte(actions)
    if output is None:
        return -1.0
    return (8 - (target ^ output).bit_count()) / 4 - 1


def analyze(core):
    result = core.result_channels[0]
    actions = list(core.action_channels)
    combos = list(product((-1.0, 1.0), repeat=len(actions)))
    rows = []
    for target in (65, 66, 67, 68):
        observed = observations(target)
        core.last_observations = observed
        core._activate(observed)
        scored = [(core._predict(dict(zip(actions, combo)))[result],
                   dict(zip(actions, combo))) for combo in combos]
        scored.sort(key=lambda item: item[0], reverse=True)
        best_prediction, best_action = scored[0]
        true_action = {f"write.bit.{i}": 1.0 if target & (1 << i) else -1.0
                       for i in range(8)}
        true_action["write.present"] = 1.0
        true_prediction = core._predict(true_action)[result]
        rank = sum(1 for prediction, _ in scored if prediction > true_prediction) + 1
        coefficients = {}
        for channel in actions:
            value = core.action_effects[result][channel]
            value += sum(weight * node.state for weight, node
                         in zip(core.conditional_effects[result][channel], core.nodes))
            coefficients[channel] = value
        rows.append({
            "input": target, "char": chr(target),
            "model_output": output_byte(best_action),
            "model_prediction": best_prediction,
            "model_true_score": true_score(target, best_action),
            "true_action_prediction": true_prediction,
            "true_action_rank": rank,
            "one_bit_from_model": (output_byte(best_action) is not None
                                   and (target ^ output_byte(best_action)).bit_count() == 1),
            "coefficient_present": coefficients["write.present"],
            "coefficient_bits": [coefficients[f"write.bit.{i}"] for i in range(8)],
        })
    return {"result_channel": result, "action_channels": actions,
            "step": core.step_index, "exploration": core.config.exploration,
            "rows": rows}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1] / "work" / "character_subject"
    path = args.checkpoint or max(root.glob("checkpoint_*.json"))
    state = json.loads(Path(path).read_text(encoding="utf-8"))["state"]
    print(json.dumps({"checkpoint": str(path), **analyze(SeedCore.from_state_dict(state["core"]))},
                     ensure_ascii=True, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
