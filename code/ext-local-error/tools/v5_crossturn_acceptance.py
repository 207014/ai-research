"""Pre-registered cross-turn acceptance: turn1 encode, turn2 no-reset query."""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from canonical_config import canonical  # noqa: E402
from brain3.local_error_division import (  # noqa: E402
    DivisionLocalErrorConfig,
    DivisionLocalErrorField,
)

CFG = canonical()
M = CFG["model"]
T = CFG["task"]
PAIRS = [
    (0, 1), (0, 2), (1, 0), (1, 3),
    (2, 1), (2, 3), (3, 0), (3, 2),
    (0, 3), (1, 2), (2, 0), (3, 1),
]
TRAIN = set(PAIRS[:8])
HELD = set(PAIRS[8:])
D1 = D2 = 5


def one_hot(i: int, n: int) -> torch.Tensor:
    x = torch.zeros(n); x[i] = 1.0
    return x


def make_field(seed: int) -> DivisionLocalErrorField:
    field = DivisionLocalErrorField(DivisionLocalErrorConfig(
        input_dim=T["input_dim"], output_dim=T["output_dim"],
        context_dim=2, n_cells=T["n_cells"],
        n_cells_init=T["n_cells_init"], state_dim=T["state_dim"],
        activation_eta=0.0,
        continuous_time=True, continuous_dt=M["dt"],
        continuous_tau_input=1.0,
        continuous_tau_hidden=M["tau_hidden"],
        continuous_input_trace=False, input_trace_drive=False,
        binding_trace_drive=False,
        conductance_synapse=True, conductance_tau=M["tau_conductance"],
        recurrent_init=M["recurrent_init"],
        sparse_readout=False, fixed_readout=False,
        per_cell_gain=False, direct_sum_readout=True,
        ensemble_loss=False, context_readout=M["context_readout"],
        output_loss=M["output_loss"], mass_lr=0.0, split_rate=0.0,
        lr_state=M["lr_state"], lr_pred=M["lr_pred"],
        max_weight=M["max_weight"], seed=seed))
    field.W_c *= M["W_c_scale"] / 0.5
    field.Q *= M["Q_scale"] / 0.05
    return field


def turn1(field: DivisionLocalErrorField, a: int, b: int) -> torch.Tensor:
    zero = torch.zeros(T["input_dim"])
    field.reset_thought()
    field.advance(one_hot(a, T["input_dim"]))
    for _ in range(D1):
        field.advance(zero)
    field.advance(one_hot(b, T["input_dim"]))
    for _ in range(D2):
        field.advance(zero)
    return zero


def train(field: DivisionLocalErrorField, seed: int) -> None:
    torch.manual_seed(seed)
    rng = torch.Generator().manual_seed(seed + 90000)
    pairs = list(TRAIN)
    for i in range(T["train_episodes"]):
        a, b = pairs[int(torch.randint(0, len(pairs), (1,), generator=rng))]
        zero = turn1(field, a, b)
        field.observe(zero, one_hot(a, T["output_dim"]))
        if (i + 1) % 10000 == 0:
            print(f"seed={seed} episode={i + 1}", flush=True)


def evaluate(field: DivisionLocalErrorField,
             pairs: set[tuple[int, int]],
             reset: bool) -> float:
    ok = 0
    zero = torch.zeros(T["input_dim"])
    for a, b in pairs:
        turn1(field, a, b)
        if reset:
            field.reset_thought()
        out = field.forward(zero)
        ok += int(int(torch.argmax(out)) == a)
    return ok / len(pairs)


def checkpoint_diff(field: DivisionLocalErrorField) -> float:
    zero = torch.zeros(T["input_dim"])
    worst = 0.0
    with tempfile.TemporaryDirectory() as tmp:
        for idx, (a, b) in enumerate(PAIRS):
            turn1(field, a, b)
            ref = field.forward(zero).clone()
            path = Path(tmp) / f"turn1_{idx}.pt"
            field.save(path)
            loaded = DivisionLocalErrorField.load(path)
            out = loaded.forward(zero)
            worst = max(worst, float((out - ref).abs().max()))
    return worst


def run(seed: int) -> dict:
    field = make_field(seed)
    train(field, seed)
    return {
        "seed": seed,
        "seen": evaluate(field, TRAIN, reset=False),
        "heldout": evaluate(field, HELD, reset=False),
        "reset_seen": evaluate(field, TRAIN, reset=True),
        "reset_heldout": evaluate(field, HELD, reset=True),
        "checkpoint_max_abs_diff": checkpoint_diff(field),
    }


def main() -> int:
    rows = [run(s) for s in T["seeds"]]
    main_pass = all(r["seen"] >= T["threshold"]
                    and r["heldout"] >= T["threshold"] for r in rows)
    reset_pass = all(r["reset_seen"] <= 0.40
                     and r["reset_heldout"] <= 0.40 for r in rows)
    checkpoint_pass = all(r["checkpoint_max_abs_diff"] < 1e-6 for r in rows)
    result = {
        "main": rows,
        "main_pass": main_pass,
        "reset_pass": reset_pass,
        "checkpoint_pass": checkpoint_pass,
        "passed": main_pass and reset_pass and checkpoint_pass,
    }
    print(json.dumps(result, ensure_ascii=False))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
