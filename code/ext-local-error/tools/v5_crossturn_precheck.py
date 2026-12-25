"""Cross-turn prechecks: H representation, reset control, checkpoint equality."""
from __future__ import annotations

import json
import math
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
D1 = D2 = 5


def one_hot(i: int, n: int) -> torch.Tensor:
    x = torch.zeros(n); x[i] = 1.0
    return x


def make_field(seed: int = 1) -> DivisionLocalErrorField:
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


def turn1(field: DivisionLocalErrorField, a: int, b: int) -> None:
    zero = torch.zeros(T["input_dim"])
    field.reset_thought()
    field.advance(one_hot(a, T["input_dim"]))
    for _ in range(D1):
        field.advance(zero)
    field.advance(one_hot(b, T["input_dim"]))
    for _ in range(D2):
        field.advance(zero)


def main() -> int:
    field = make_field()
    hs = []
    reset_ok = 0
    ckpt_max = 0.0
    with tempfile.TemporaryDirectory() as tmp:
        for a, b in PAIRS:
            turn1(field, a, b)
            hs.append(field.H_prev.reshape(-1).clone())
            ref = field.forward(torch.zeros(T["input_dim"])).clone()
            # reset control
            field.reset_thought()
            out = field.forward(torch.zeros(T["input_dim"]))
            reset_ok += int(int(torch.argmax(out)) == a)
            # checkpoint after turn1, reload, query
            turn1(field, a, b)
            path = Path(tmp) / "turn1.pt"
            field.save(path)
            loaded = DivisionLocalErrorField.load(path)
            got = loaded.forward(torch.zeros(T["input_dim"]))
            ckpt_max = max(ckpt_max, float((got - ref).abs().max()))
    h = torch.stack(hs)
    d = torch.cdist(h, h) + torch.eye(len(PAIRS)) * 1e9
    rank = int(torch.linalg.matrix_rank(
        torch.cat([h, torch.ones(len(PAIRS), 1)], dim=1)))
    result = {
        "h_min_pairwise": float(d.min()),
        "h_rank_aug": rank,
        "reset_accuracy": reset_ok / len(PAIRS),
        "checkpoint_max_abs_diff": ckpt_max,
        "representation_pass": float(d.min()) > 1e-3 and rank == 12,
        "reset_pass": reset_ok / len(PAIRS) <= 0.40,
        "checkpoint_pass": ckpt_max < 1e-6,
    }
    result["passed"] = all((result["representation_pass"],
                            result["reset_pass"],
                            result["checkpoint_pass"]))
    print(json.dumps(result, ensure_ascii=False))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
