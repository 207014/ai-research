"""Pre-registered sequence certificate: representation + per-cell H margin."""
from __future__ import annotations

import json
import math

import torch

from brain3.local_error_division import (
    DivisionLocalErrorConfig,
    DivisionLocalErrorField,
)

INPUT = 4
OUTPUT = 12
CELLS = 16
STATE = 4
D1 = 5
D2 = 5
PAIRS = [
    (0, 1), (0, 2), (0, 3),
    (1, 0), (1, 2), (1, 3),
    (2, 0), (2, 1), (3, 0),
    (2, 3), (3, 1), (3, 2),
]


def one_hot(i: int, n: int) -> torch.Tensor:
    x = torch.zeros(n); x[i] = 1.0
    return x


def make_field(seed: int = 1) -> DivisionLocalErrorField:
    return DivisionLocalErrorField(DivisionLocalErrorConfig(
        input_dim=INPUT, output_dim=OUTPUT, context_dim=2,
        n_cells=CELLS, n_cells_init=CELLS, state_dim=STATE,
        activation_eta=0.0,
        continuous_time=True, continuous_dt=0.1,
        continuous_tau_input=1.0, continuous_tau_hidden=0.1,
        continuous_input_trace=False,
        input_trace_drive=False,
        binding_trace_drive=False,
        conductance_synapse=True, conductance_tau=0.5,
        sparse_readout=False, fixed_readout=False,
        per_cell_gain=True, context_readout=True,
        output_loss="ce", ensemble_loss=True,
        mass_lr=0.0, split_rate=0.0,
        lr_state=0.01, lr_pred=0.01,
        max_weight=200.0,
        seed=seed))


def run_pair(field: DivisionLocalErrorField, a: int, b: int) -> tuple[torch.Tensor, torch.Tensor]:
    zero = torch.zeros(INPUT)
    field.reset_thought()
    field.advance(one_hot(a, INPUT))
    for _ in range(D1):
        field.advance(zero)
    field.advance(one_hot(b, INPUT))
    for _ in range(D2):
        field.advance(zero)
    return field.V_cond.clone(), field.H_prev.reshape(-1).clone()


def min_pairwise(x: torch.Tensor) -> float:
    d = torch.cdist(x, x)
    d = d + torch.eye(x.shape[0]) * 1e9
    return float(d.min())


def main() -> int:
    field = make_field()
    # Explicit canonical structural scale; class defaults unchanged.
    field.W_c *= 28.0          # 0.5 -> 14
    field.Q *= 3200.0          # 0.05 -> 160 (10% margin)
    vs, hs = [], []
    for a, b in PAIRS:
        v, h = run_pair(field, a, b)
        vs.append(v); hs.append(h)
    v = torch.stack(vs)
    h = torch.stack(hs)
    aug = torch.cat([v, torch.ones(v.shape[0], 1)], dim=1)
    q = field.Q.reshape(CELLS, STATE, OUTPUT)
    q_sv = torch.linalg.svdvals(q)
    qmin = float(q_sv[:, -1].min())
    wmin = float(field.W_c.abs().min())
    v_max = float(v.abs().max())
    max_wcv = max(float((field.W_c * vv[:, None]).abs().max())
                  for vv in v)
    h_norm2_max = max(float((hh ** 2).sum()) for hh in h)
    eta_pred = 0.01
    eta_h_norm2 = eta_pred * h_norm2_max
    d = torch.cdist(v, v) + torch.eye(len(PAIRS)) * 1e9
    dvmin = float(d.min())
    beta = math.exp(-0.1 / 0.1)
    m0 = math.log(11.0) + math.log(9.0)
    margin = qmin * (1.0 - beta) * wmin * dvmin
    saturation_pass = max_wcv <= 1.5
    q_stability_pass = eta_h_norm2 < 1.0
    result = {
        "v_min_pairwise": min_pairwise(v),
        "h_min_pairwise": min_pairwise(h),
        "v_max": v_max,
        "max_wc_v": max_wcv,
        "h_norm2_max": h_norm2_max,
        "eta_h_norm2": eta_h_norm2,
        "rank_v_aug": int(torch.linalg.matrix_rank(aug)),
        "qmin": qmin,
        "wmin": wmin,
        "dvmin": dvmin,
        "beta": beta,
        "m0": m0,
        "margin": margin,
        "saturation_pass": saturation_pass,
        "q_stability_pass": q_stability_pass,
        "margin_pass": margin >= m0,
        "representation_pass": (min_pairwise(v) > 1e-3
                                and min_pairwise(h) > 1e-3
                                and int(torch.linalg.matrix_rank(aug)) == 12),
    }
    result["passed"] = (result["representation_pass"]
                        and result["margin_pass"]
                        and result["saturation_pass"]
                        and result["q_stability_pass"])
    print(json.dumps(result, ensure_ascii=False))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())


