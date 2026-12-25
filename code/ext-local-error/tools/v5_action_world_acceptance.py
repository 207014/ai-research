"""Minimal partial-observation world: action enters state, predict next bin."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from brain3.local_error_division import (  # noqa: E402
    DivisionLocalErrorConfig,
    DivisionLocalErrorField,
)

K = 8
ACTIONS = (-1, 0, 1)
TRAIN_STEPS = 4000
EVAL_STEPS = 200
SEEDS = (1, 2, 3)


def one_hot(i: int, n: int) -> torch.Tensor:
    x = torch.zeros(n); x[i] = 1.0
    return x


def make_field(seed: int) -> DivisionLocalErrorField:
    return DivisionLocalErrorField(DivisionLocalErrorConfig(
        input_dim=4, action_dim=1, output_dim=4, context_dim=2,
        n_cells=16, n_cells_init=16, state_dim=4,
        activation_eta=0.0,
        continuous_time=True, continuous_dt=0.1,
        continuous_tau_input=1.0, continuous_tau_hidden=0.1,
        continuous_input_trace=False, input_trace_drive=False,
        binding_trace_drive=False,
        conductance_synapse=True, conductance_tau=0.5,
        recurrent_init=0.0,
        sparse_readout=False, fixed_readout=False,
        per_cell_gain=False, direct_sum_readout=True,
        ensemble_loss=False, context_readout=True,
        output_loss="ce", mass_lr=0.0, split_rate=0.0,
        lr_state=0.01, lr_pred=0.01, max_weight=200.0,
        seed=seed))


def train(field: DivisionLocalErrorField, seed: int) -> None:
    torch.manual_seed(seed)
    rng = torch.Generator().manual_seed(seed + 200000)
    w = int(torch.randint(0, K, (1,), generator=rng))
    field.reset_thought()
    for _ in range(TRAIN_STEPS):
        obs = one_hot(w // 2, 4)
        a = int(torch.randint(0, 3, (1,), generator=rng)) - 1
        w2 = (w + a) % K
        field.observe_observation(obs, one_hot(w2 // 2, 4), torch.tensor([float(a)]))
        w = w2


def eval_run(field: DivisionLocalErrorField, seed: int) -> dict:
    torch.manual_seed(seed + 300000)
    rng = torch.Generator().manual_seed(seed + 300000)
    w = int(torch.randint(0, K, (1,), generator=rng))
    field.reset_thought()
    cond = 0.0
    marg = 0.0
    n = 0
    with torch.no_grad():
        for _ in range(EVAL_STEPS):
            obs = one_hot(w // 2, 4)
            a = int(torch.randint(0, 3, (1,), generator=rng)) - 1
            w2 = (w + a) % K
            target = one_hot(w2 // 2, 4)
            pre = (field.H_prev.clone(), field.g_syn.clone(),
                   field.V_cond.clone())
            ps = []
            for aa in ACTIONS:
                field.H_prev = pre[0].clone()
                field.g_syn = pre[1].clone()
                field.V_cond = pre[2].clone()
                field.advance_observation(obs, torch.tensor([float(aa)]))
                ps.append(field.predict_observation())
            p_marg = torch.stack(ps).mean(dim=0)
            field.H_prev = pre[0].clone()
            field.g_syn = pre[1].clone()
            field.V_cond = pre[2].clone()
            field.advance_observation(obs, torch.tensor([float(a)]))
            p_cond = field.predict_observation()
            idx = int(torch.argmax(target))
            cond += float(-torch.log(p_cond[idx].clamp_min(1e-12)))
            marg += float(-torch.log(p_marg[idx].clamp_min(1e-12)))
            n += 1
            w = w2
    return {"e_cond": cond / n, "e_marg": marg / n}


def main() -> int:
    rows = []
    for seed in SEEDS:
        f = make_field(seed)
        train(f, seed)
        r = eval_run(f, seed)
        r["seed"] = seed
        r["delta_e"] = r["e_marg"] - r["e_cond"]
        r["delta_ratio"] = r["delta_e"] / 0.8676
        rows.append(r)
    result = {"rows": rows, "e_marg_world": 0.8676,
              "ratio_ceiling": 0.4055 / 0.8676}
    result["passed"] = all(r["delta_ratio"] >= 0.25
                           and abs(r["e_marg"] - 0.8676) <= 0.05
                           for r in rows)
    print(json.dumps(result, ensure_ascii=False))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
