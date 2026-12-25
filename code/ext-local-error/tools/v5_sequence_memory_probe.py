"""One-shot canonical memory-probe training acceptance."""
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
MODEL = CFG["model"]
TASK = CFG["task"]
PAIRS = [
    (0, 1), (0, 2), (0, 3),
    (1, 0), (1, 2), (1, 3),
    (2, 0), (2, 1), (3, 0),
    (2, 3), (3, 1), (3, 2),
]
TRAIN = set(PAIRS[:9])
HELD = set(PAIRS[9:])
D1 = 5
D2 = 5


def one_hot(i: int, n: int) -> torch.Tensor:
    x = torch.zeros(n); x[i] = 1.0
    return x


def make_field(seed: int, mode: str) -> DivisionLocalErrorField:
    cond = mode not in ("no_cond_trace", "trace_only")
    trace = mode == "trace_only"
    field = DivisionLocalErrorField(DivisionLocalErrorConfig(
        input_dim=TASK["input_dim"], output_dim=TASK["output_dim"],
        context_dim=2, n_cells=TASK["n_cells"],
        n_cells_init=TASK["n_cells_init"], state_dim=TASK["state_dim"],
        activation_eta=0.0,
        continuous_time=True, continuous_dt=MODEL["dt"],
        continuous_tau_input=1.0,
        continuous_tau_hidden=MODEL["tau_hidden"],
        continuous_input_trace=trace,
        input_trace_drive=trace,
        binding_trace_drive=False,
        conductance_synapse=cond,
        conductance_tau=MODEL["tau_conductance"],
        recurrent_init=MODEL["recurrent_init"],
        sparse_readout=MODEL["sparse_readout"],
        fixed_readout=MODEL["fixed_readout"],
        per_cell_gain=MODEL["per_cell_gain"],
        context_readout=MODEL["context_readout"],
        output_loss=MODEL["output_loss"],
        ensemble_loss=MODEL["ensemble_loss"],
        mass_lr=MODEL["mass_lr"], split_rate=MODEL["split_rate"],
        lr_state=MODEL["lr_state"], lr_pred=MODEL["lr_pred"],
        max_weight=MODEL["max_weight"],
        seed=seed))
    if cond:
        field.W_c *= MODEL["W_c_scale"] / 0.5
    field.Q *= MODEL["Q_scale"] / 0.05
    if mode == "wc_zero":
        field.W_c.zero_()
    elif mode == "wc_equal" and field.W_c.numel() > 0:
        field.W_c[:] = field.W_c[:, :1]
    return field


def episode(field: DivisionLocalErrorField, a: int, b: int) -> torch.Tensor:
    zero = torch.zeros(TASK["input_dim"])
    field.reset_thought()
    field.advance(one_hot(a, TASK["input_dim"]))
    for _ in range(D1):
        field.advance(zero)
    field.advance(one_hot(b, TASK["input_dim"]))
    for _ in range(D2):
        field.advance(zero)
    return zero


def train(field: DivisionLocalErrorField, seed: int) -> None:
    torch.manual_seed(seed)
    rng = torch.Generator().manual_seed(seed + 50000)
    pairs = list(TRAIN)
    for _ in range(TASK["train_episodes"]):
        a, b = pairs[int(torch.randint(0, len(pairs), (1,), generator=rng))]
        idx = PAIRS.index((a, b))
        target = one_hot(idx, TASK["output_dim"])
        zero = episode(field, a, b)
        field.observe(zero, target)


def evaluate(field: DivisionLocalErrorField, pairs: set[tuple[int, int]]) -> float:
    correct = 0
    total = 0
    for a, b in pairs:
        idx = PAIRS.index((a, b))
        zero = episode(field, a, b)
        out = field.forward(zero)
        correct += int(int(torch.argmax(out)) == idx)
        total += 1
    return correct / total


def run(seed: int, mode: str) -> dict:
    field = make_field(seed, mode)
    train(field, seed)
    return {
        "seed": seed, "mode": mode,
        "seen": evaluate(field, TRAIN),
        "heldout": evaluate(field, HELD),
    }


def main() -> int:
    modes = ("main", "no_cond_trace", "wc_zero", "wc_equal", "trace_only")
    rows = {m: [run(s, m) for s in TASK["seeds"]] for m in modes}
    main_rows = rows["main"]
    main_pass = all(r["seen"] >= TASK["threshold"]
                    and r["heldout"] >= TASK["threshold"]
                    for r in main_rows)
    ablations = {}
    for mode in ("no_cond_trace", "wc_zero", "wc_equal", "trace_only"):
        drops = [m["heldout"] - a["heldout"]
                 for m, a in zip(main_rows, rows[mode])]
        ablations[mode] = {
            "heldout": [r["heldout"] for r in rows[mode]],
            "drop": drops,
            "pass_2of3": sum(d >= TASK["ablation_drop"] for d in drops) >= 2,
        }
    result = {
        "config": CFG["name"],
        "level": CFG["level"],
        "main": main_rows,
        "ablations": ablations,
        "main_pass": main_pass,
        "passed": main_pass and all(v["pass_2of3"] for v in ablations.values()),
    }
    print(json.dumps(result, ensure_ascii=False))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
