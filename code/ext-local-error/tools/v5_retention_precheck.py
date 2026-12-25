"""Retention precheck: A-only/B-only learnability, H representation, pre-forward checkpoint."""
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
PRECHECK_STEPS = 50000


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


def encode(f: DivisionLocalErrorField, a: int, b: int) -> torch.Tensor:
    zero = torch.zeros(T["input_dim"])
    f.reset_thought()
    f.advance(one_hot(a, T["input_dim"]))
    for _ in range(D1):
        f.advance(zero)
    f.advance(one_hot(b, T["input_dim"]))
    for _ in range(D2):
        f.advance(zero)
    return zero


def train_only(f: DivisionLocalErrorField, pairs, label: str,
               seed: int) -> None:
    torch.manual_seed(seed)
    rng = torch.Generator().manual_seed(seed + 130000)
    for _ in range(PRECHECK_STEPS):
        a, b = pairs[int(torch.randint(0, len(pairs), (1,), generator=rng))]
        zero = encode(f, a, b)
        f.observe(zero, one_hot(a if label == "first" else b,
                                T["output_dim"]))


def evaluate(f: DivisionLocalErrorField, pairs, label: str) -> float:
    zero = torch.zeros(T["input_dim"])
    ok = 0
    for a, b in pairs:
        encode(f, a, b)
        out = f.forward(zero)
        ok += int(int(torch.argmax(out)) == (a if label == "first" else b))
    return ok / len(pairs)


def checkpoint_pre_forward() -> float:
    f = make_field(1)
    zero = torch.zeros(T["input_dim"])
    worst = 0.0
    with tempfile.TemporaryDirectory() as tmp:
        for i, (a, b) in enumerate(A_TRAIN):
            encode(f, a, b)
            path = Path(tmp) / f"pre_{i}.pt"
            f.save(path)
            loaded = DivisionLocalErrorField.load(path)
            out_ref = f.forward(zero)
            out_got = loaded.forward(zero)
            worst = max(worst, float((out_ref - out_got).abs().max()))
    return worst


def main() -> int:
    fa = make_field(1)
    train_only(fa, A_TRAIN, "first", 1)
    fb = make_field(1)
    train_only(fb, B_TRAIN, "second", 1)
    h = []
    fh = make_field(1)
    for a, b in A_TRAIN + B_TRAIN + A_HELD + B_HELD:
        encode(fh, a, b)
        h.append(fh.H_prev.reshape(-1).clone())
    h = torch.stack(h)
    d = torch.cdist(h, h) + torch.eye(len(h)) * 1e9
    rank = int(torch.linalg.matrix_rank(
        torch.cat([h, torch.ones(len(h), 1)], dim=1)))
    result = {
        "a_only_train": evaluate(fa, A_TRAIN, "first"),
        "a_only_held": evaluate(fa, A_HELD, "first"),
        "b_only_train": evaluate(fb, B_TRAIN, "second"),
        "b_only_held": evaluate(fb, B_HELD, "second"),
        "h_min_pairwise": float(d.min()),
        "h_rank_aug": rank,
        "checkpoint_pre_forward_max_abs_diff": checkpoint_pre_forward(),
        "steps": PRECHECK_STEPS,
    }
    result["passed"] = (
        result["a_only_train"] >= 0.80
        and result["a_only_held"] >= 0.80
        and result["b_only_train"] >= 0.80
        and result["b_only_held"] >= 0.80
        and result["h_min_pairwise"] > 1e-3
        and result["h_rank_aug"] == 12
        and result["checkpoint_pre_forward_max_abs_diff"] < 1e-6
    )
    print(json.dumps(result, ensure_ascii=False))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

