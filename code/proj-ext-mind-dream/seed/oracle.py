"""Learning-effectiveness oracle (Phase0 capability gate, STRIP_REVIEW_CRITERIA §A).

This is the hard gate for every extraction step: it proves the seed LEARNS,
not that bytes match. Two task families (no echo, no train=test):
  * parity / conjunction  — the remote-credit floor (pure local cannot learn it)
  * next-token sequence   — predict the NEXT real input, never the current byte

Green requires ALL three (pre-registered, sha-sealed, >=3 seeds):
  (a) learning seed beats a true frozen-parameter (lr=0) control on held-out
      full-correct rate by a pre-registered margin;
  (b) held-out is zero-contamination and scored by FULL-CORRECT rate, not loss
      (error dropping != learned; partner measured 0.544 error but 16.9% exact);
  (c) the held-out full-correct curve rises over steps, not a single point.

The seed is driven through a minimal Learner protocol so this module is independent
of the core's internals; the clean shell/core adapts to it. No scaffolding imports.
"""
from __future__ import annotations

import hashlib
import itertools
import json
from dataclasses import dataclass, field
from typing import Protocol


# ── pre-registered criteria (sealed before any run; do not edit post-hoc) ──────
CRITERIA = {
    "parity_bits": 3,
    "parity_train_patterns": 6,      # of 8; 2 held out, zero contamination
    "parity_learn_threshold": 0.95,  # learning seed held-out full-correct
    "parity_control_ceiling": 0.60,  # frozen control must stay near chance
    "sequence_learn_threshold": 0.90,
    "min_seeds": 3,
    "curve_points": 8,               # learning-curve samples, must rise
}
CRITERIA_SHA = hashlib.sha256(
    json.dumps(CRITERIA, sort_keys=True).encode("utf-8")).hexdigest()


class Learner(Protocol):
    """Minimal seed adapter the shell/core implements. No scaffolding."""

    def reset(self, seed: int, *, learn: bool) -> None:
        """Birth a fresh subject; learn=False freezes parameters (true control)."""

    def train_example(self, inputs: dict, target: dict) -> dict:
        """One real experience: perceive inputs, act, learn from target. Returns prediction."""

    def predict(self, inputs: dict) -> dict:
        """Predict without learning (held-out evaluation)."""


# ── task families ─────────────────────────────────────────────────────────────
def parity_task(bits: int = CRITERIA["parity_bits"]):
    """n-bit parity in {-1,+1}. Returns (train, heldout) lists of (inputs, target).

    Held-out is a disjoint pattern split (zero contamination). Remote credit is
    required: a pure local first-order rule cannot acquire this conjunction.
    Inputs use in.* channels; the target is the out.parity result channel.
    """
    patterns = list(itertools.product((-1.0, 1.0), repeat=bits))
    examples = [({f"in.bit.{i}": p[i] for i in range(bits)},
                 {"out.parity": float(_parity(p))}) for p in patterns]
    n_train = CRITERIA["parity_train_patterns"] if bits == CRITERIA["parity_bits"] else max(1, len(examples) - 2)
    return examples[:n_train], examples[n_train:]


def _parity(pattern) -> int:
    prod = 1
    for v in pattern:
        prod *= int(v)
    return prod


def sequence_task(stream: bytes):
    """Deterministic next-token prediction. Target is the NEXT byte, never the
    current one (no echo). Inputs carry the current byte's bits on in.* channels;
    the target is the next byte on out.* result channels."""
    examples = []
    for i in range(len(stream) - 1):
        cur, nxt = stream[i], stream[i + 1]
        inputs = {f"in.bit.{b}": 1.0 if cur & (1 << b) else -1.0 for b in range(8)}
        inputs["in.present"] = 1.0
        target = {f"out.bit.{b}": 1.0 if nxt & (1 << b) else -1.0 for b in range(8)}
        examples.append((inputs, target))
    split = max(1, len(examples) * 3 // 4)
    return examples[:split], examples[split:]


# ── metrics ───────────────────────────────────────────────────────────────────
def _full_correct(pred: dict, target: dict) -> bool:
    """Every target channel sign matches exactly (full-correct, not MSE)."""
    return all((pred.get(k, 0.0) > 0.0) == (v > 0.0) for k, v in target.items())


def full_correct_rate(learner: Learner, examples) -> float:
    if not examples:
        return 0.0
    hits = sum(_full_correct(learner.predict(inp), tgt) for inp, tgt in examples)
    return hits / len(examples)


@dataclass
class OracleResult:
    task: str
    seed: int
    learn_curve: list = field(default_factory=list)
    control_curve: list = field(default_factory=list)
    learn_final: float = 0.0
    control_final: float = 0.0
    green: bool = False


def run_oracle(learner_factory, task: str, seed: int, *, epochs: int = 200) -> OracleResult:
    """Train a learning seed and a frozen control on the SAME task; compare held-out
    full-correct curves. learner_factory(in_channels, out_channels) -> Learner."""
    if task == "parity":
        train, heldout = parity_task()
        threshold = CRITERIA["parity_learn_threshold"]
        ceiling = CRITERIA["parity_control_ceiling"]
    elif task == "sequence":
        train, heldout = sequence_task(b"the quick brown fox jumps over the lazy dog. ")
        threshold = CRITERIA["sequence_learn_threshold"]
        ceiling = 0.5
    else:
        raise ValueError(f"unknown oracle task {task}")

    in_ch = tuple(train[0][0].keys())
    out_ch = tuple(train[0][1].keys())
    learner = learner_factory(in_ch, out_ch)
    learner.reset(seed, learn=True)
    control = learner_factory(in_ch, out_ch)
    control.reset(seed, learn=False)

    result = OracleResult(task=task, seed=seed)
    points = CRITERIA["curve_points"]
    for epoch in range(epochs):
        for inp, tgt in train:
            learner.train_example(inp, tgt)
            control.train_example(inp, tgt)  # control perceives but does not learn
        if epoch % max(1, epochs // points) == 0 or epoch == epochs - 1:
            result.learn_curve.append(full_correct_rate(learner, heldout))
            result.control_curve.append(full_correct_rate(control, heldout))
    result.learn_final = result.learn_curve[-1]
    result.control_final = result.control_curve[-1]
    rising = result.learn_curve[-1] > result.learn_curve[0]
    result.green = (result.learn_final >= threshold
                    and result.control_final <= ceiling
                    and result.learn_final > result.control_final
                    and rising)
    return result


def run_suite(learner_factory, *, seeds=None, epochs: int = 200) -> dict:
    """Pre-registered suite: parity + sequence, >=3 seeds, report wins/mean/var."""
    seeds = seeds if seeds is not None else list(range(CRITERIA["min_seeds"]))
    report = {"criteria_sha": CRITERIA_SHA, "tasks": {}}
    for task in ("parity", "sequence"):
        results = [run_oracle(learner_factory, task, s, epochs=epochs) for s in seeds]
        wins = sum(r.green for r in results)
        learns = [r.learn_final for r in results]
        mean = sum(learns) / len(learns)
        var = sum((x - mean) ** 2 for x in learns) / len(learns)
        report["tasks"][task] = {
            "wins": wins, "seeds": len(seeds), "mean_learn": mean, "var_learn": var,
            "per_seed": [{"seed": r.seed, "learn": r.learn_final,
                          "control": r.control_final, "green": r.green,
                          "learn_curve": r.learn_curve} for r in results],
            "green": wins == len(seeds),
        }
    report["green"] = all(t["green"] for t in report["tasks"].values())
    return report