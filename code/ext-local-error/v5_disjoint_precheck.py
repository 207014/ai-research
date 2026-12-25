"""Disjoint-pair retention precheck: set separation and H representation."""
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
A_TRAIN = [(0, 1), (1, 2), (2, 3), (3, 0)]
B_TRAIN = [(0, 2), (1, 3), (2, 0), (3, 1)]
A_HELD = [(0, 3), (2, 1)]
B_HELD = [(1, 0), (3, 2)]
D1 = D2 = 5


def one_hot(i: int, n: int) -> torch.Tensor:
    x = torch.zeros(n); x[i] = 1.0
    return x


def make_field(seed: int = 1) -> DivisionLocalErrorField:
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


def turn1(f: DivisionLocalErrorField, a: int, b: int) -> None:
    zero = torch.zeros(T["input_dim"])
    f.reset_thought()
    f.advance(one_hot(a, T["input_dim"]))
    for _ in range(D1):
        f.advance(zero)
    f.advance(one_hot(b, T["input_dim"]))
    for _ in range(D2):
        f.advance(zero)


def main() -> int:
    f = make_field()
    pairs = A_TRAIN + B_TRAIN + A_HELD + B_HELD
    hs = []
    for a, b in pairs:
        turn1(f, a, b)
        hs.append(f.H_prev.reshape(-1).clone())
    h = torch.stack(hs)
    d = torch.cdist(h, h) + torch.eye(len(pairs)) * 1e9
    rank = int(torch.linalg.matrix_rank(
        torch.cat([h, torch.ones(len(pairs), 1)], dim=1)))
    set_ok = (not (set(A_TRAIN) & set(B_TRAIN))
              and not (set(A_TRAIN) & set(A_HELD))
              and not (set(B_TRAIN) & set(B_HELD)))
    result = {
        "a_train": len(A_TRAIN), "b_train": len(B_TRAIN),
        "a_held": len(A_HELD), "b_held": len(B_HELD),
        "sets_disjoint": set_ok,
        "h_shape": list(h.shape),
        "h_min_pairwise": float(d.min()),
        "h_rank_aug": rank,
        "representation_pass": float(d.min()) > 1e-3 and rank == len(pairs),
        "passed": set_ok and float(d.min()) > 1e-3 and rank == len(pairs),
    }
    print(json.dumps(result, ensure_ascii=False))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
