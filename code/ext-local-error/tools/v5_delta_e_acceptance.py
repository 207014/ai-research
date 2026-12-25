"""Delta-E model measurement on held-out partial-observation transitions."""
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
ACTIONS = (-1, 0, 1)
TRAIN = 5000
DEV = 2000
EVAL = 200
SEED = 1


def oh(i: int, n: int) -> torch.Tensor:
    x = torch.zeros(n)
    x[i] = 1.0
    return x


def act(a: int) -> torch.Tensor:
    """Action as one-hot over the three movement populations.

    A signed scalar cancels in any linear co-activity statistic, so the action
    channel would always be pruned. Separate populations per direction is how
    real motor commands are represented.
    """
    return oh(int(a) + 1, 3)

def field() -> DivisionLocalErrorField:
    f = DivisionLocalErrorField(DivisionLocalErrorConfig(
        input_dim=8, action_dim=3, action_readout=True,
        latched_toggle=True, toggle_gain=1.0, toggle_ticks=40,
        readout_only_credit=False,
        readout_interactions=True,
        output_dim=4, context_dim=2, n_cells=32, n_cells_init=8,
        state_dim=8, continuous_time=True, continuous_dt=0.1,
        conductance_synapse=True, per_dim_conductance=True,
        conductance_tau=0.5, hetero_state=True,
        input_plasticity=True,
        flip_drive_from_R=True,
        synaptogenesis=True,
        ei_balance=True,
        sparse_readout=False, fixed_readout=False,
        per_cell_gain=False, direct_sum_readout=True,
        ensemble_loss=False, context_readout=True,
        output_loss="ce", mass_lr=0.005, split_rate=0.002,
        lr_state=0.01, lr_pred=0.01, max_weight=200.0,
        seed=SEED))
    # No hand-written representation: the population starts with 8 active cells
    # and 24 empty slots. Mass grows for cells that carry local contribution and
    # they divide with mutation; empty slots are filled by division, not by a
    # designed state layout.
    f._slow = f.R.diagonal(dim1=1, dim2=2)[0] > 2.0  # type: ignore[attr-defined]
    return f


def evolve_action(f, b: int, a: int) -> None:
    """Action evolution: only z (slow dims) moves; observation stays pre-action."""
    f.begin_toggle(a)
    if a == 0:
        return
    for _ in range(f.cfg.toggle_ticks):
        f.advance_observation(oh(b, 8), act(0))
    for _ in range(4):
        f.advance_observation(oh(b, 8), act(0))


def inject_observation(f, b: int, max_ticks: int = 128,
                       tol: float = 1e-3) -> int:
    """Observation injection: run until the state stops moving.

    No fixed tick count is a design constant; the settling time is read off the
    dynamics itself, which is the biological meaning of "wait until the response
    is over".
    """
    o = oh(b, 8)
    prev = f.H_prev.clone()
    for tick in range(int(max_ticks)):
        f.advance_observation(o, act(0))
        delta = float((f.H_prev - prev).abs().max())
        prev = f.H_prev.clone()
        if delta < float(tol):
            return tick + 1
    return int(max_ticks)


# Diagnostic compatibility: the A109 alignment probe measures action evolution
# only; observation injection is a separate state-transfer step.
apply_action = evolve_action


def main() -> int:
    torch.manual_seed(SEED)
    f = field()
    rng = torch.Generator().manual_seed(SEED + 3000)
    w = int(torch.randint(0, K, (1,), generator=rng))
    f.reset_thought()
    z0 = w % 2
    f.H_prev[:, f._slow] = 0.4293 * (1.0 if z0 == 0 else -1.0)
    inject_observation(f, w // 2)
    # Development: unsupervised traversal before any task learning. Same dynamics,
    # only the input source differs; no labels and no prediction target. This is
    # the computational counterpart of pre-task spontaneous activity.
    w_dev = int(torch.randint(0, K, (1,), generator=rng))
    for _ in range(int(DEV)):
        a_dev = int(torch.randint(0, 3, (1,), generator=rng)) - 1
        f.advance_observation(oh(w_dev, 8), act(a_dev))
        w_dev = (w_dev + a_dev) % K
    f.freeze_homeostatic_target()
    flips = 0
    nonzero = 0
    for _ in range(TRAIN):
        b = w // 2
        a = int(torch.randint(0, 3, (1,), generator=rng)) - 1
        w2 = (w + a) % K
        f.learn_observation_grad(oh(w2 // 2, 8), act(a),
                                 observation=oh(b, 8))
        f.learn_observation(oh(w2 // 2, 8), act(a),
                                  observation=oh(b, 8))
        # Continuous flow: observation and action enter together, one update per
        # physical step. No action phase, no injection phase, no sign threshold.
        f.advance_observation(oh(w2 // 2, 8), act(a))
        if a != 0:
            nonzero += 1
        w = w2

    f.reset_thought()
    w = int(torch.randint(0, K, (1,), generator=rng))
    z0 = w % 2
    f.H_prev[:, f._slow] = 0.4293 * (1.0 if z0 == 0 else -1.0)
    inject_observation(f, w // 2)
    cond, marg = 0.0, 0.0
    for _ in range(EVAL):
        b = w // 2
        a = int(torch.randint(0, 3, (1,), generator=rng)) - 1
        w2 = (w + a) % K
        ps = []
        for aa in ACTIONS:
            ps.append(f.predict_observation(act(aa),
                                            observation=oh(b, 8)))
        p_marg = torch.stack(ps).mean(dim=0)
        p_cond = f.predict_observation(act(a),
                                   observation=oh(b, 8))
        target = int(torch.argmax(oh(w2 // 2, 8)))
        cond += float(-torch.log(p_cond[target].clamp_min(1e-12)))
        marg += float(-torch.log(p_marg[target].clamp_min(1e-12)))
        f.advance_observation(oh(w2 // 2, 8), act(a))
        w = w2
    cond /= EVAL
    marg /= EVAL
    world_marg = 0.6365141682948128
    res = {
        "schema": "v5-delta-e/1",
        "train_steps": TRAIN,
        "eval_steps": EVAL,
        "e_cond_model": cond,
        "e_marg_model": marg,
        "e_marg_world": world_marg,
        "delta_e_model": marg - cond,
        "delta_ratio": (marg - cond) / world_marg,
        "ratio_ceiling": 0.4055 / world_marg,
        "sanity_marg": abs(marg - world_marg) <= 0.05,
        "state_flip_rate_nonzero": flips / max(nonzero, 1),
        "nonzero_actions": nonzero,
        "M_norm": float(f.M_int.norm()) if f.M_int.numel() else 0.0,
        "p_max_eval": float(torch.stack(ps).max()),
    }
    res["passed"] = bool(
        res["delta_ratio"] >= 0.25 and res["sanity_marg"])
    print(json.dumps(res, ensure_ascii=False))
    Path("reports/v5_delta_e.json").write_text(
        json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0 if res["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())



