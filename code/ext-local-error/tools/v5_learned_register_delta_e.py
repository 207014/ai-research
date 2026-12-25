"""External upper bound: full-state transition table for the hidden-parity world.

This is NOT the canonical neuron. It enumerates all (b,z,a) pairs and stores the
next observation; E_cond -> 0 is a ceiling, not a generalization result.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import torch

K = 8
ACTIONS = (-1, 0, 1)
TRAIN = 1000
SAMPLES = 500
SEED = 1


def main() -> int:
    rng = torch.Generator().manual_seed(SEED + 5000)
    counts = torch.zeros(4, 4, 3, 2)  # [b, target, q, z]
    b, z = 0, 0
    for _ in range(TRAIN):
        a = int(torch.randint(0, 3, (1,), generator=rng)) - 1
        target = ((2 * b + z + a) % 8) // 2
        counts[b, target, a + 1, z] += 1.0
        b, z = target, (1 - z if a != 0 else z)

    cond, marg = [], []
    for _ in range(SAMPLES):
        b = int(torch.randint(0, 4, (1,), generator=rng))
        z = int(torch.randint(0, 2, (1,), generator=rng))
        a = int(torch.randint(0, 3, (1,), generator=rng)) - 1
        target = ((2 * b + z + a) % 8) // 2
        ps = []
        for aa in ACTIONS:
            p = torch.softmax(math.log(1e-6) + counts[b, :, aa + 1, z], dim=0)
            ps.append(p)
        p_marg = torch.stack(ps).mean(dim=0)
        p_cond = torch.softmax(math.log(1e-6) + counts[b, :, a + 1, z], dim=0)
        cond.append(-torch.log(p_cond[target].clamp_min(1e-12)).item())
        marg.append(-torch.log(p_marg[target].clamp_min(1e-12)).item())
    e_cond = sum(cond) / len(cond)
    e_marg = sum(marg) / len(marg)
    res = {
        "schema": "v5-register-table-baseline/1",
        "status": "external_upper_bound",
        "train_steps": TRAIN,
        "states_covered": 24,
        "held_out": False,
        "e_cond": e_cond,
        "e_marg": e_marg,
        "e_marg_world": 0.6365141682948128,
        "delta_e": e_marg - e_cond,
        "delta_ratio": (e_marg - e_cond) / 0.6365141682948128,
        "sanity": abs(e_marg - 0.6365141682948128) <= 0.05,
        "canonical": False,
        "passed": e_cond <= 1e-3 and abs(e_marg - 0.6365) <= 0.05,
    }
    print(json.dumps(res, ensure_ascii=False))
    Path("reports/v5_register_table_baseline.json").write_text(
        json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
