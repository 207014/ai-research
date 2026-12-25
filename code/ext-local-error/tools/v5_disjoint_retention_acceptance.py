"""Disjoint-pair 3-turn retention acceptance: A/B equal updates, turn3 query only."""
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
A_TRAIN = [(0, 1), (1, 2), (2, 3), (3, 0)]
B_TRAIN = [(0, 2), (1, 3), (2, 0), (3, 1)]
A_HELD = [(0, 3), (2, 1)]
B_HELD = [(1, 0), (3, 2)]
D1 = D2 = 5


def one_hot(i: int, n: int) -> torch.Tensor:
    x = torch.zeros(n); x[i] = 1.0
    return x


def make_field(seed: int) -> DivisionLocalErrorField:
    f = DivisionLocalErrorField(DivisionLocalErrorConfig(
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
    f.W_c *= M["W_c_scale"] / 0.5
    f.Q *= M["Q_scale"] / 0.05
    return f


def encode(f: DivisionLocalErrorField, a: int, b: int,
           reset: bool) -> torch.Tensor:
    zero = torch.zeros(T["input_dim"])
    if reset:
        f.reset_thought()
    f.advance(one_hot(a, T["input_dim"]))
    for _ in range(D1):
        f.advance(zero)
    f.advance(one_hot(b, T["input_dim"]))
    for _ in range(D2):
        f.advance(zero)
    return zero


def train(f: DivisionLocalErrorField, seed: int) -> None:
    torch.manual_seed(seed)
    rng = torch.Generator().manual_seed(seed + 120000)
    for i in range(T["train_episodes"]):
        a, b = A_TRAIN[int(torch.randint(0, len(A_TRAIN), (1,), generator=rng))]
        zero = encode(f, a, b, reset=True)
        f.observe(zero, one_hot(a, T["output_dim"]))
        a2, b2 = B_TRAIN[int(torch.randint(0, len(B_TRAIN), (1,), generator=rng))]
        zero = encode(f, a2, b2, reset=False)
        f.observe(zero, one_hot(b2, T["output_dim"]))
        # turn3: pure query, no update
        a3, b3 = A_TRAIN[int(torch.randint(0, len(A_TRAIN), (1,), generator=rng))]
        encode(f, a3, b3, reset=False)
        f.forward(zero)
        if (i + 1) % 10000 == 0:
            print(f"seed={seed} episode={i + 1}", flush=True)


def eval_A(f: DivisionLocalErrorField, pairs, after_b: bool = False) -> float:
    zero = torch.zeros(T["input_dim"])
    ok = 0
    for a, b in pairs:
        encode(f, a, b, reset=True)
        if after_b:
            encode(f, a, b, reset=False)
            encode(f, a, b, reset=False)
        out = f.forward(zero)
        ok += int(int(torch.argmax(out)) == a)
    return ok / len(pairs)


def eval_B(f: DivisionLocalErrorField, pairs) -> float:
    zero = torch.zeros(T["input_dim"])
    ok = 0
    for a, b in pairs:
        encode(f, a, b, reset=True)
        out = f.forward(zero)
        ok += int(int(torch.argmax(out)) == b)
    return ok / len(pairs)


def reset_control(f: DivisionLocalErrorField, pairs) -> float:
    zero = torch.zeros(T["input_dim"])
    ok = 0
    for a, b in pairs:
        encode(f, a, b, reset=True)
        encode(f, a, b, reset=False)
        f.reset_thought()
        out = f.forward(zero)
        ok += int(int(torch.argmax(out)) == a)
    return ok / len(pairs)


def checkpoint_diff(f: DivisionLocalErrorField) -> float:
    zero = torch.zeros(T["input_dim"])
    worst = 0.0
    with tempfile.TemporaryDirectory() as tmp:
        for i, (a, b) in enumerate(A_TRAIN):
            encode(f, a, b, reset=True)
            ref = f.forward(zero).clone()
            path = Path(tmp) / f"t1_{i}.pt"
            f.save(path)
            loaded = DivisionLocalErrorField.load(path)
            out = loaded.forward(zero)
            worst = max(worst, float((out - ref).abs().max()))
    return worst


def run(seed: int) -> dict:
    f = make_field(seed)
    train(f, seed)
    return {
        "seed": seed,
        "a_after_turn1": eval_A(f, A_TRAIN),
        "b_after_turn2": eval_B(f, B_TRAIN),
        "a_after_b": eval_A(f, A_TRAIN, after_b=True),
        "a_held": eval_A(f, A_HELD, after_b=True),
        "b_held": eval_B(f, B_HELD),
        "reset_a": reset_control(f, A_TRAIN),
        "checkpoint_max_abs_diff": checkpoint_diff(f),
    }


def main() -> int:
    rows = [run(s) for s in T["seeds"]]
    main_pass = all(r["a_after_turn1"] >= T["threshold"]
                    and r["b_after_turn2"] >= T["threshold"]
                    and r["a_after_b"] >= T["threshold"]
                    and r["a_held"] >= T["threshold"] for r in rows)
    reset_pass = all(r["reset_a"] <= 0.40 for r in rows)
    ckpt_pass = all(r["checkpoint_max_abs_diff"] < 1e-6 for r in rows)
    result = {"main": rows, "main_pass": main_pass,
              "reset_pass": reset_pass, "checkpoint_pass": ckpt_pass,
              "passed": main_pass and reset_pass and ckpt_pass}
    print(json.dumps(result, ensure_ascii=False))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
