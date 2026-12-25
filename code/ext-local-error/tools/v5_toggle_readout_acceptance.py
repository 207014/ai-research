"""Toggle parity + readout-only credit acceptance (no structure training)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from brain3.local_error_division import (  # noqa: E402
    DivisionLocalErrorConfig,
    DivisionLocalErrorField,
)

K = 8
TRAIN = 1500
SEED = 1


def oh(i: int, n: int) -> torch.Tensor:
    x = torch.zeros(n)
    x[i] = 1.0
    return x


def field() -> DivisionLocalErrorField:
    f = DivisionLocalErrorField(DivisionLocalErrorConfig(
        input_dim=4, action_dim=1, action_readout=True,
        latched_toggle=True, toggle_gain=1.0, toggle_ticks=40,
        readout_only_credit=True,
        output_dim=4, context_dim=2, n_cells=8, n_cells_init=8,
        state_dim=8, continuous_time=True, continuous_dt=0.1,
        conductance_synapse=True, per_dim_conductance=True,
        conductance_tau=0.5, hetero_state=True,
        sparse_readout=False, fixed_readout=False,
        per_cell_gain=False, direct_sum_readout=True,
        ensemble_loss=False, context_readout=True,
        output_loss="ce", mass_lr=0.0, split_rate=0.0,
        lr_state=0.01, lr_pred=0.01, max_weight=200.0,
        seed=SEED))
    slow = f.R.diagonal(dim1=1, dim2=2)[0] > 2.0
    fast = f.tau_hidden_dims < 0.1
    mask = torch.ones_like(f.w_syn)
    mask[:, slow, :4] = 0.0
    mask[:, fast, 4] = 0.0
    f.set_synapse_mask(mask)
    f._slow = slow  # type: ignore[attr-defined]
    return f


def loo(x: np.ndarray, y: np.ndarray, classes: int) -> float:
    ok = 0
    for i in range(len(x)):
        keep = [j for j in range(len(x)) if j != i]
        a = np.c_[x[keep], np.ones(len(keep))]
        target = np.eye(classes)[y[keep]]
        w = np.linalg.lstsq(a, target, rcond=None)[0]
        ok += int(np.argmax(np.r_[x[i], 1.0] @ w) == y[i])
    return ok / len(x)


def main() -> int:
    torch.manual_seed(SEED)
    f = field()
    rng = torch.Generator().manual_seed(SEED + 2000)
    w = int(torch.randint(0, K, (1,), generator=rng))
    f.reset_thought()
    f.H_prev[:, f._slow] = 0.4293
    z = 0
    for _ in range(TRAIN):
        b = w // 2
        a = int(torch.randint(0, 3, (1,), generator=rng)) - 1
        w2 = (w + a) % K
        if a != 0:
            z ^= 1
            f.begin_toggle(a)
            for _ in range(f.cfg.toggle_ticks):
                f.advance_observation(oh(b, 4), torch.tensor([0.0]))
            for _ in range(4):
                f.advance_observation(oh(b, 4), torch.tensor([0.0]))
        f.learn_observation(oh(w2 // 2, 4), torch.tensor([float(a)]))
        w = w2

    f.reset_thought()
    f.H_prev[:, f._slow] = 0.4293
    h, zz = [], []
    w = int(torch.randint(0, K, (1,), generator=rng))
    z = 0
    for _ in range(200):
        b = w // 2
        a = int(torch.randint(0, 3, (1,), generator=rng)) - 1
        w2 = (w + a) % K
        if a != 0:
            z ^= 1
            f.begin_toggle(a)
            for _ in range(f.cfg.toggle_ticks):
                f.advance_observation(oh(b, 4), torch.tensor([0.0]))
            for _ in range(4):
                f.advance_observation(oh(b, 4), torch.tensor([0.0]))
        h.append(f.H_prev[0, f._slow].numpy().copy())
        zz.append(z)
        w = w2
    result = {
        "schema": "v5-toggle-readout/1",
        "train_steps": TRAIN,
        "loo_z": loo(np.array(h), np.array(zz), 2),
        "slow_dims": int(f._slow.sum()),
        "A_norm": float(f.A.abs().sum()),
    }
    print(json.dumps(result, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
