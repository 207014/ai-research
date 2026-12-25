"""Implementation identity for the exact dual live-probe evaluator.

This compares one finite, nonzero actual probe state and the two unnormalised
THEORY §40.18 Schur directions against MixedResponseInspector's canonical
objective_causal_rates by forward-mode JVP.  It is an implementation receipt,
not the finite-lifetime sign certificate.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from brain3.hex7_fixture import build_hex7_fixture
from brain3.mixed_response import MixedResponseInspector
from brain3.validated_actual_m3 import (
    RI,
    Q,
    actual_m3_rate,
    initial_actual_m3_state,
)
from brain3.validated_hex7_feedback import build_hex7_feedback_fixture


REPORT = Path("reports/a124_hex7_actual_m3_dual_evaluator_acceptance.json")
DTYPE = torch.float64
OWNER = 1


def _runtime_tensors(positions: torch.Tensor):
    hsum = torch.zeros((7, 2, 2), dtype=DTYPE)
    hdiff = torch.zeros_like(hsum)
    for k in range(6):
        i = 1 + k
        sigma = 1.0 if k % 2 == 0 else -1.0
        n = positions[i] / torch.linalg.vector_norm(positions[i])
        t = torch.stack((-n[1], n[0]))
        eye = torch.eye(2, dtype=DTYPE)
        hsum[i] = sigma * eye
        hdiff[i] = sigma * (torch.outer(n, n) - torch.outer(t, t))
    return hsum, hdiff


def _runtime_setup():
    world, field = build_hex7_fixture(dtype=DTYPE)
    ins = MixedResponseInspector(world, field)
    hsum, hdiff = _runtime_tensors(world.positions)

    u = 0.5
    amp = 1.0 / 9.0
    da_sum = -2000.0 / 238383.0
    de_sum = -500.0 / 2943.0
    dr = -27.0 / 40000.0

    P = torch.zeros((7, 2, 2), dtype=DTYPE)
    P[OWNER, 0, 0] = amp * u
    p_sum = torch.zeros_like(P)
    p_sum[OWNER, 0, 0] = da_sum * u

    live_state = ins.base_state.clone()
    live_state[ins._e_start + OWNER] -= 4.0 * amp * u

    zsum = torch.zeros(ins.n_state, dtype=DTYPE)
    zdiff = torch.zeros_like(zsum)
    for k in range(6):
        i = 1 + k
        sigma = 1.0 if k % 2 == 0 else -1.0
        n = world.positions[i] / torch.linalg.vector_norm(world.positions[i])
        zsum[2 * i : 2 * i + 2] = sigma * dr * n
        zdiff[2 * i : 2 * i + 2] = sigma * dr * n
        zsum[ins._e_start + i] = sigma * de_sum
    zsum[ins._e_start + OWNER] -= 4.0 * da_sum * u

    s0 = torch.zeros(ins.n_probe, dtype=DTYPE)
    p0 = ins.probe_coordinates(P)
    ssum = ins.probe_coordinates(hsum)
    sdiff = ins.probe_coordinates(hdiff)
    psum = ins.probe_coordinates(p_sum)
    pdiff = torch.zeros_like(psum)

    v0 = torch.cat((live_state, s0, p0))
    vsum = torch.cat((zsum, ssum, psum))
    vdiff = torch.cat((zdiff, sdiff, pdiff))

    def f(v: torch.Tensor) -> torch.Tensor:
        z = v[: ins.n_state]
        s = v[ins.n_state : ins.n_state + ins.n_probe]
        p = v[ins.n_state + ins.n_probe :]
        fast, sdot, pdot = ins.objective_causal_rates(z, s, p)
        return torch.cat((fast, sdot, pdot))

    base, j_sum = torch.func.jvp(f, (v0,), (vsum,))
    _, j_diff = torch.func.jvp(f, (v0,), (vdiff,))
    return world, ins, base.detach(), j_sum.detach(), j_diff.detach()


def _mid(x) -> float:
    return float(x.mid())


def _compressed_exact_vectors(rate):
    fast_b = torch.tensor([_mid(x.b) for x in rate.fast], dtype=DTYPE)
    fast_s = torch.tensor([_mid(x.s) for x in rate.fast], dtype=DTYPE)
    fast_d = torch.tensor([_mid(x.d) for x in rate.fast], dtype=DTYPE)
    probe_b = torch.tensor([_mid(rate.probe_D.b), _mid(rate.probe_O.b)], dtype=DTYPE)
    probe_s = torch.tensor([_mid(rate.probe_D.s), _mid(rate.probe_O.s)], dtype=DTYPE)
    probe_d = torch.tensor([_mid(rate.probe_D.d), _mid(rate.probe_O.d)], dtype=DTYPE)
    sdiff = torch.tensor(
        [[_mid(rate.sdiff_D[k]), _mid(rate.sdiff_O[k])] for k in range(6)],
        dtype=DTYPE,
    )
    return fast_b, fast_s, fast_d, probe_b, probe_s, probe_d, sdiff


def _tensor_do(t: torch.Tensor) -> torch.Tensor:
    return torch.stack((t[..., 0, 0] - t[..., 1, 1], 2.0 * t[..., 0, 1]), dim=-1)


def main() -> None:
    world, ins, base, jsum, jdiff = _runtime_setup()
    fx = build_hex7_feedback_fixture()
    state = initial_actual_m3_state(
        fx,
        u=RI.point(Q(1, 2)),
        cos2theta=RI.point(1),
        sin2theta=RI.point(0),
    )
    rate = actual_m3_rate(fx, state)
    eb, es, ed, epb, eps, epd, esdiff = _compressed_exact_vectors(rate)

    n0 = ins.n_state
    n1 = n0 + ins.n_probe
    rb = base[:n0]
    rs = jsum[:n0]
    rd = jdiff[:n0]

    runtime_p_b = ins.probe_tensor(base[n1:])
    runtime_p_s = ins.probe_tensor(jsum[n1:])
    runtime_p_d = ins.probe_tensor(jdiff[n1:])
    rp_b = _tensor_do(runtime_p_b[OWNER])
    rp_s = _tensor_do(runtime_p_s[OWNER])
    rp_d = _tensor_do(runtime_p_d[OWNER])

    runtime_s_diff = ins.probe_tensor(jdiff[n0:n1])
    rsdiff = _tensor_do(runtime_s_diff[1:])
    runtime_s_sum = ins.probe_tensor(jsum[n0:n1])

    errors = {
        "fast_base": float(torch.max(torch.abs(rb - eb)).item()),
        "fast_Hhat_sum": float(torch.max(torch.abs(rs - es)).item()),
        "fast_Hhat_diff": float(torch.max(torch.abs(rd - ed)).item()),
        "owner_probe_DO_base_rate": float(torch.max(torch.abs(rp_b - epb)).item()),
        "owner_probe_DO_sum_rate": float(torch.max(torch.abs(rp_s - eps)).item()),
        "owner_probe_DO_diff_rate": float(torch.max(torch.abs(rp_d - epd)).item()),
        "persistent_diff_DO_rate": float(torch.max(torch.abs(rsdiff - esdiff)).item()),
        "persistent_sum_corotation_should_zero": float(torch.max(torch.abs(runtime_s_sum)).item()),
        "nonowner_probe_rate_should_zero": float(
            torch.max(torch.abs(runtime_p_b[[0, 2, 3, 4, 5, 6]])).item()
        ),
    }

    eps_machine = torch.finfo(DTYPE).eps
    scale = max(
        1.0,
        float(torch.max(torch.abs(base)).item()),
        float(torch.max(torch.abs(jsum)).item()),
        float(torch.max(torch.abs(jdiff)).item()),
    )
    # Implementation identity only; never used in the strict Schur sign.
    budget = 16384.0 * eps_machine * scale
    passed = max(errors.values()) <= budget

    report = {
        "gate": "A124_actual_m3_exact_dual_evaluator_identity",
        "proof_status": "PASSED" if passed else "FAILED",
        "scope": (
            "pointwise implementation identity at actual finite probe u=1/2, theta=0; "
            "exact canonical dual evaluator versus runtime objective_causal_rates forward JVP; "
            "not a finite-time or sign certificate"
        ),
        "descriptor": {"u": 0.5, "theta": 0.0, "actual_amplitude": 1.0 / 9.0},
        "directions": ["Hhat_sum", "Hhat_diff"],
        "max_abs_errors": errors,
        "roundoff_budget_not_a_proof_tolerance": budget,
        "strict_sign_dependency": False,
        "passed": passed,
    }
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
