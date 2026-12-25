"""Dual-register Delta-E acceptance: state (b,z), action updates b', readout reads b'."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from brain3.local_error_division import (  # noqa: E402
    DivisionLocalErrorConfig,
    DivisionLocalErrorField,
)

K = 8
ACTIONS = (-1, 0, 1)
SAMPLES = 500
SEED = 1


def oh(i: int, n: int) -> torch.Tensor:
    x = torch.zeros(n)
    x[i] = 1.0
    return x


def field() -> DivisionLocalErrorField:
    f = DivisionLocalErrorField(DivisionLocalErrorConfig(
        input_dim=4, action_dim=1, action_readout=True,
        latched_toggle=True, toggle_gain=1.0, toggle_ticks=40,
        dual_register=True,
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
    f._slow = slow  # type: ignore[attr-defined]
    return f


def prep(f: DivisionLocalErrorField, b: int, z: int) -> None:
    f.reset_thought()
    f.H_prev[:, f._slow] = (0.4293 if z == 0 else -0.4293)
    f.set_observation_register(oh(b, 4))


def main() -> int:
    rng = torch.Generator().manual_seed(SEED + 4000)
    cond, marg = [], []
    for _ in range(SAMPLES):
        b = int(torch.randint(0, 4, (1,), generator=rng))
        z = int(torch.randint(0, 2, (1,), generator=rng))
        a = int(torch.randint(0, 3, (1,), generator=rng)) - 1
        w = 2 * b + z
        target = ((w + a) % 8) // 2
        ps = []
        for aa in ACTIONS:
            f = field()
            prep(f, b, z)
            f.begin_toggle(aa)
            ps.append(f.predict_observation())
        p_marg = torch.stack(ps).mean(dim=0)
        f = field()
        prep(f, b, z)
        f.begin_toggle(a)
        p_cond = f.predict_observation()
        cond.append(-torch.log(p_cond[target].clamp_min(1e-12)).item())
        marg.append(-torch.log(p_marg[target].clamp_min(1e-12)).item())
    e_cond = sum(cond) / len(cond)
    e_marg = sum(marg) / len(marg)
    res = {
        "schema": "v5-dual-register-delta-e/1",
        "samples": SAMPLES,
        "e_cond": e_cond,
        "e_marg": e_marg,
        "e_marg_world": 0.6365141682948128,
        "delta_e": e_marg - e_cond,
        "delta_ratio": (e_marg - e_cond) / 0.6365141682948128,
        "sanity": abs(e_marg - 0.6365141682948128) <= 0.05,
        "passed": (e_cond <= 1e-9 and abs(e_marg - 0.6365) <= 0.05),
    }
    print(json.dumps(res, ensure_ascii=False))
    Path("reports/v5_dual_register_delta_e.json").write_text(
        json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0 if res["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
