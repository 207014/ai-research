"""Pre-registered canonical G/Q acceptance: cue identity + held-out context."""
from __future__ import annotations

import json

import torch

from brain3.local_error_division import (
    DivisionLocalErrorConfig,
    DivisionLocalErrorField,
)

INPUT = 8
OUTPUT = 8
CONTEXT = 2
CELLS = 16
STATE = 4
STEPS = 4000
EVAL_REPS = 16


def one_hot(i: int, n: int) -> torch.Tensor:
    x = torch.zeros(n); x[i] = 1.0
    return x


def make_field(seed: int, mode: str) -> DivisionLocalErrorField:
    sparse = mode == "sparse"
    field = DivisionLocalErrorField(DivisionLocalErrorConfig(
        input_dim=INPUT, output_dim=OUTPUT, context_dim=CONTEXT,
        n_cells=CELLS, n_cells_init=CELLS, state_dim=STATE,
        activation_eta=0.0,
        continuous_time=True, continuous_dt=0.1,
        continuous_tau_input=1.0, continuous_tau_hidden=1.0,
        conductance_synapse=(mode != "conductance_off"),
        conductance_tau=0.5,
        sparse_readout=sparse,
        sparse_history=8 if sparse else 1,
        sparse_dim=64 if sparse else 512,
        sparse_k=16 if sparse else 32,
        sparse_lr=0.05 if sparse else 0.1,
        sparse_wd=0.01,
        output_loss="ce",
        ensemble_loss=True,
        fixed_readout=False,
        per_cell_gain=True,
        context_readout=True,
        mass_lr=0.0,
        split_rate=0.0,
        lr_state=0.01,
        lr_pred=0.01,
        seed=seed,
    ))
    if mode == "wc_zero":
        field.W_c.zero_()
    return field


def train(field: DivisionLocalErrorField, seed: int) -> None:
    torch.manual_seed(seed)
    rng = torch.Generator().manual_seed(seed + 20000)
    ctx = one_hot(0, CONTEXT)
    for _ in range(STEPS):
        cue = int(torch.randint(0, INPUT, (1,), generator=rng))
        field.reset_thought()
        field.observe(one_hot(cue, INPUT), one_hot(cue, OUTPUT), ctx)
    return None


def evaluate(field: DivisionLocalErrorField, context: int) -> float:
    ctx = one_hot(context, CONTEXT)
    correct = 0
    total = 0
    for cue in range(INPUT):
        for _ in range(EVAL_REPS):
            field.reset_thought()
            out = field.forward(one_hot(cue, INPUT), ctx)
            correct += int(int(torch.argmax(out)) == cue)
            total += 1
    return correct / total


def run(seed: int, mode: str) -> dict:
    field = make_field(seed, mode)
    train(field, seed)
    return {
        "seed": seed,
        "mode": mode,
        "seen_top1": evaluate(field, 0),
        "heldout_top1": evaluate(field, 1),
    }


def main() -> int:
    modes = ("main", "conductance_off", "wc_zero", "sparse")
    rows = {mode: [run(seed, mode) for seed in (1, 2, 3)] for mode in modes}
    main_rows = rows["main"]
    main_pass = all(r["seen_top1"] >= 0.80 and r["heldout_top1"] >= 0.80
                    for r in main_rows)
    ablations = {}
    for mode in ("conductance_off", "wc_zero", "sparse"):
        drops = [m["heldout_top1"] - a["heldout_top1"]
                 for m, a in zip(main_rows, rows[mode])]
        ablations[mode] = {
            "heldout": [r["heldout_top1"] for r in rows[mode]],
            "drops": drops,
            "pass_2of3": sum(d >= 0.20 for d in drops) >= 2,
        }
    passed = main_pass and all(v["pass_2of3"] for v in ablations.values())
    result = {
        "main": main_rows,
        "ablations": ablations,
        "main_pass": main_pass,
        "passed": passed,
    }
    print(json.dumps(result, ensure_ascii=False))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())

