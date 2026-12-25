"""Pre-registered reachability acceptance: first-cue held-out."""
from __future__ import annotations

import json
import sys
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
]
TRAIN = set(PAIRS)
HELD = {(0, 3), (1, 2), (2, 0), (3, 1)}
D1 = D2 = 5


def one_hot(i: int, n: int) -> torch.Tensor:
    x = torch.zeros(n); x[i] = 1.0
    return x


def make_field(seed: int, mode: str) -> DivisionLocalErrorField:
    cond = mode not in ("no_cond_trace", "trace_only")
    trace = mode == "trace_only"
    field = DivisionLocalErrorField(DivisionLocalErrorConfig(
        input_dim=T["input_dim"], output_dim=T["output_dim"],
        context_dim=2, n_cells=T["n_cells"],
        n_cells_init=T["n_cells_init"], state_dim=T["state_dim"],
        activation_eta=0.0,
        continuous_time=True, continuous_dt=M["dt"],
        continuous_tau_input=1.0,
        continuous_tau_hidden=M["tau_hidden"],
        continuous_input_trace=trace, input_trace_drive=trace,
        binding_trace_drive=False,
        conductance_synapse=cond,
        conductance_tau=M["tau_conductance"],
        recurrent_init=M["recurrent_init"],
        sparse_readout=M["sparse_readout"],
        fixed_readout=M["fixed_readout"],
        per_cell_gain=M["per_cell_gain"],
        direct_sum_readout=M["direct_sum_readout"],
        ensemble_loss=M["ensemble_loss"],
        context_readout=M["context_readout"],
        output_loss=M["output_loss"],
        mass_lr=M["mass_lr"], split_rate=M["split_rate"],
        lr_state=M["lr_state"], lr_pred=M["lr_pred"],
        max_weight=M["max_weight"], seed=seed))
    if cond:
        field.W_c *= M["W_c_scale"] / 0.5
    field.Q *= M["Q_scale"] / 0.05
    if mode == "wc_zero":
        field.W_c.zero_()
    elif mode == "wc_equal" and field.W_c.numel() > 0:
        field.W_c[:] = field.W_c[:, :1]
    return field


def episode(field: DivisionLocalErrorField, a: int, b: int) -> torch.Tensor:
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
    rng = torch.Generator().manual_seed(seed + 70000)
    pairs = list(TRAIN)
    for _ in range(T["train_episodes"]):
        a, b = pairs[int(torch.randint(0, len(pairs), (1,), generator=rng))]
        zero = episode(field, a, b)
        field.observe(zero, one_hot(a, T["output_dim"]))


def evaluate(field: DivisionLocalErrorField, pairs: set[tuple[int, int]]) -> float:
    ok = 0
    for a, b in pairs:
        zero = episode(field, a, b)
        out = field.forward(zero)
        ok += int(int(torch.argmax(out)) == a)
    return ok / len(pairs)


def run(seed: int, mode: str) -> dict:
    field = make_field(seed, mode)
    train(field, seed)
    return {"seed": seed, "mode": mode,
            "seen": evaluate(field, TRAIN),
            "heldout": evaluate(field, HELD)}


def main() -> int:
    main_rows = [run(s, "main") for s in T["seeds"]]
    main_pass = all(r["seen"] >= T["threshold"]
                    and r["heldout"] >= T["threshold"]
                    for r in main_rows)
    result = {"main": main_rows, "main_pass": main_pass, "ablations": {}}
    if main_pass:
        for mode in ("no_cond_trace", "wc_zero", "wc_equal", "trace_only"):
            rows = [run(s, mode) for s in T["seeds"]]
            drops = [m["heldout"] - a["heldout"]
                     for m, a in zip(main_rows, rows)]
            result["ablations"][mode] = {
                "heldout": [r["heldout"] for r in rows],
                "drop": drops,
                "pass_2of3": sum(d >= T["ablation_drop"] for d in drops) >= 2,
            }
    result["passed"] = main_pass and all(
        v["pass_2of3"] for v in result["ablations"].values())
    print(json.dumps(result, ensure_ascii=False))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
