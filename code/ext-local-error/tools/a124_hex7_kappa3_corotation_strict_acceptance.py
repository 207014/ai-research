"""Identity acceptance for the objective-corotation terms in strict HEX7 kappa3 proof.

No lifetime-credit conclusion is drawn here.  The test only verifies that the
new strict interval objects implement the same local-spin / tensor-corotation /
fast-force algebra as the canonical runtime at the frozen HEX7 right-limit
state, and that the extended checkpoint state is losslessly serializable.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from brain3.hex7_fixture import build_hex7_fixture
from brain3.mixed_response import MixedResponseInspector
from brain3.validated_hex7_feedback import (
    Q, RI,
    build_hex7_feedback_fixture,
    first_fast_forcing_interval,
    _first_spin_interval,
    _orientation_tensor_box,
    orientation_fast_forcing_interval,
    spin_operator_norm_upper,
    initial_state, dump_state, load_state,
)

DTYPE = torch.float64
REPORT = ROOT / "reports" / "a124_hex7_kappa3_corotation_strict_acceptance.json"


def ri_distance(x: float, z: RI) -> float:
    lo, hi = float(z.lo), float(z.hi)
    if x < lo:
        return lo - x
    if x > hi:
        return x - hi
    return 0.0


def spin_tensor(omega: torch.Tensor) -> torch.Tensor:
    out = torch.zeros((omega.shape[0], 2, 2), dtype=omega.dtype)
    out[:, 0, 1] = -omega
    out[:, 1, 0] = omega
    return out


def main() -> int:
    fx = build_hex7_feedback_fixture()
    world, field = build_hex7_fixture(dtype=DTYPE)
    ins = MixedResponseInspector(world, field)
    z = ins.base_state
    s = ins.base_structure_coordinates
    jac = ins.first_jacobians(z, s)

    # Runtime tensors for H_3R and owner-local P_R.
    H = torch.zeros((7, 2, 2), dtype=DTYPE)
    for k in range(6):
        n = world.positions[1 + k]
        H[1 + k] = (1.0 if k % 2 == 0 else -1.0) * torch.outer(n, n)
    P = torch.zeros_like(H)
    P[1, 0, 0] = 1.0
    hc = ins.probe_coordinates(H)
    pc = ins.probe_coordinates(P)

    # At t=0, first velocity is exactly the direct structure/probe forcing:
    # Y(0)=0 and X(0)=QP has no position component while F_x has no resource column.
    vH = (jac.F_S @ hc)[:14].reshape(7, 2)
    vP = (jac.F_P @ pc)[:14].reshape(7, 2)
    omegaH_runtime = world.local_rigid_spin(vH)[:, 1, 0]
    omegaP_runtime = world.local_rigid_spin(vP)[:, 1, 0]

    ypoint = [RI.point(x) for x in fx.y0]
    bH = first_fast_forcing_interval(fx, ypoint, fx.H)
    bP = first_fast_forcing_interval(fx, ypoint, fx.P)
    omegaH_strict = _first_spin_interval(fx, bH[:fx.n_x])
    omegaP_strict = _first_spin_interval(fx, bP[:fx.n_x])
    spin_enclosure_error = max(
        [ri_distance(float(omegaH_runtime[i]), omegaH_strict[i]) for i in range(7)]
        + [ri_distance(float(omegaP_runtime[i]), omegaP_strict[i]) for i in range(7)]
    )

    # Deterministic integrated-angle witness: same commutator algebra as U_S/U_P.
    thetaX_q = [Q(1,16), Q(-1,32), Q(3,64), Q(-1,8), Q(5,64), Q(-3,32)]
    thetaY_q = Q(1,20)
    U_strict = _orientation_tensor_box(
        fx, [RI.point(x) for x in thetaX_q], RI.point(thetaY_q)
    )

    thetaX = torch.tensor([float(x) for x in thetaX_q], dtype=DTYPE)
    thetaY = torch.tensor(float(thetaY_q), dtype=DTYPE)
    spinX = torch.zeros((7,2,2), dtype=DTYPE)
    spinX[1:] = spin_tensor(thetaX)
    spinY = torch.zeros((7,2,2), dtype=DTYPE)
    spinY[1,0,1] = -thetaY
    spinY[1,1,0] = thetaY
    U_S_runtime = world.structure.corotation_rate(H, spinX)
    U_P_runtime = world.structure.corotation_rate(P, spinY)
    U_runtime = U_S_runtime + U_P_runtime
    tensor_enclosure_error = 0.0
    trace_max = 0.0
    for i in range(7):
        trace_max = max(trace_max, abs(float(torch.trace(U_runtime[i]))))
        for a in range(2):
            for b in range(2):
                tensor_enclosure_error = max(
                    tensor_enclosure_error,
                    ri_distance(float(U_runtime[i,a,b]), U_strict[i][a][b]),
                )

    f_strict = orientation_fast_forcing_interval(fx, ypoint, U_strict)
    f_runtime = jac.F_S @ ins.probe_coordinates(U_S_runtime) + jac.F_P @ ins.probe_coordinates(U_P_runtime)
    forcing_outside_interval = max(
        ri_distance(float(f_runtime[i]), f_strict[i]) for i in range(ins.n_state)
    )
    forcing_runtime_resource_abs = float(torch.max(torch.abs(f_runtime[14:])))

    spin_norm = spin_operator_norm_upper(fx)

    # Checkpoint exact roundtrip includes the seven new interval angle states.
    state0 = initial_state(fx)
    raw = dump_state(state0)
    state1 = load_state(raw)
    checkpoint_roundtrip = (
        dump_state(state1) == raw
        and len(state1.theta_X_boundary) == 6
        and state1.theta_Y_owner.lo == 0
        and state1.theta_Y_owner.hi == 0
    )

    # Runtime side is float64; use a derived arithmetic envelope only for the
    # runtime-vs-exact identity witness, never as a physical/model tolerance.
    scale = max(
        1.0,
        float(torch.max(torch.abs(jac.F_S))),
        float(torch.max(torch.abs(jac.F_P))),
        float(torch.max(torch.abs(U_runtime))),
    )
    roundoff_bound = (2.0**15) * torch.finfo(DTYPE).eps * scale
    checks = {
        "strict_spin_intervals_enclose_runtime_first_spin": bool(spin_enclosure_error <= roundoff_bound),
        "strict_orientation_tensor_encloses_runtime_commutator": bool(tensor_enclosure_error <= roundoff_bound),
        "orientation_commutator_trace_free": bool(trace_max <= roundoff_bound),
        "strict_orientation_fast_forcing_matches_runtime": bool(forcing_outside_interval <= roundoff_bound),
        "orientation_has_no_direct_resource_forcing": bool(forcing_runtime_resource_abs <= roundoff_bound),
        "derived_spin_operator_norm_below_one": bool(spin_norm < 1),
        "extended_checkpoint_exact_roundtrip": bool(checkpoint_roundtrip),
    }
    report = {
        "gate": "A124_HEX7_kappa3_objective_corotation_strict_identity",
        "scope": "identity/enclosure acceptance only; no kappa3 sign conclusion, morphology run, division, learning, training, or parameter scan",
        "errors": {
            "spin_enclosure_error": spin_enclosure_error,
            "orientation_tensor_enclosure_error": tensor_enclosure_error,
            "orientation_fast_forcing_outside_interval": forcing_outside_interval,
            "orientation_runtime_resource_abs": forcing_runtime_resource_abs,
            "orientation_trace_abs": trace_max,
            "runtime_roundoff_bound": roundoff_bound,
        },
        "derived": {
            "spin_operator_norm_upper_decimal": float(spin_norm),
            "spin_operator_norm_upper_exact_numerator": spin_norm.numerator,
            "spin_operator_norm_upper_exact_denominator": spin_norm.denominator,
        },
        "checks": checks,
        "passed": all(checks.values()),
    }
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
