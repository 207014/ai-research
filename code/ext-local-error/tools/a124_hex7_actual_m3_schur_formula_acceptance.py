"""Formula identity gate for THEORY.md §§40.18--40.19.

This is not the finite-lifetime Schur sign certificate.  It freezes and checks
all algebra that must be exact before the validated live-future propagator is
allowed to run:

* exact canonical m=3+ fast/structure blocks A,B;
* exact static Schur sum/difference directions;
* actual finite-probe amplitude and its state derivative;
* d=2 covariance-inverse sum/difference readouts and their tangents;
* implementation receipts for the same A/B projection, probe transaction and
  live operating-surplus == material-resource-rate identity.

The canonical proof layer uses SymPy rationals.  IEEE-754 implementation
receipts are reported separately and never enter strict sign acceptance.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import sys

import sympy as sp
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from brain3.hex7_fixture import build_hex7_fixture
from brain3.mixed_response import MixedResponseInspector


REPORT = Path("reports/a124_hex7_actual_m3_schur_formula_acceptance.json")
DTYPE = torch.float64
OWNER = 1
q = sp.Rational


def _physical_m3_plus_bases(ins: MixedResponseInspector, positions: torch.Tensor):
    """Runtime implementation receipt only: normalized m3+ basis."""
    root6 = torch.sqrt(torch.tensor(6.0, dtype=DTYPE, device=positions.device))
    Uz = torch.zeros((ins.n_state, 2), dtype=DTYPE, device=positions.device)
    Sr = torch.zeros((ins.n_material, 2, 2), dtype=DTYPE, device=positions.device)
    St = torch.zeros_like(Sr)
    for k in range(6):
        sign = 1.0 if k % 2 == 0 else -1.0
        i = 1 + k
        n = positions[i] / torch.linalg.vector_norm(positions[i])
        t = torch.stack((-n[1], n[0]))
        Uz[ins._e_start + i, 0] = sign / root6
        Uz[2 * i : 2 * i + 2, 1] = sign * n / root6
        Sr[i] = sign * torch.outer(n, n) / root6
        St[i] = sign * torch.outer(t, t) / root6
    Us = torch.stack((ins.probe_coordinates(Sr), ins.probe_coordinates(St)), dim=1)
    return Uz, Us


def _matrix_to_fraction_strings(M: sp.Matrix) -> list[list[str]]:
    return [[str(sp.factor(M[i, j])) for j in range(M.cols)] for i in range(M.rows)]


def _float_matrix(M: sp.Matrix) -> torch.Tensor:
    return torch.tensor(
        [[float(M[i, j]) for j in range(M.cols)] for i in range(M.rows)],
        dtype=DTYPE,
    )


def canonical_exact_checks() -> tuple[dict, dict[str, sp.Expr]]:
    # THEORY §40.18a.  These are canonical real-number model coefficients,
    # not re-interpretations of the neighboring binary runtime values.
    A = sp.Matrix([[q(-2943, 5000), 0], [0, -96]])
    B = sp.Matrix([[q(-1, 20), q(-1, 20)], [q(-81, 1250), 0]])
    expected_fast = sp.Matrix(
        [[q(-250, 2943), q(-250, 2943)], [q(-27, 40000), 0]]
    )
    fast = sp.simplify(-A.inv() * B)
    e_sum = sp.Matrix([1, 1])
    e_diff = sp.Matrix([1, -1])
    v_sum = sp.simplify(fast * e_sum)
    v_diff = sp.simplify(fast * e_diff)

    ap = q(1, 5)
    kappa = q(4)
    e = sp.symbols("e", positive=True)
    amp = sp.cancel(ap * e / (e + kappa * ap))
    amp_at_1 = sp.cancel(amp.subs(e, 1))
    amp_prime_at_1 = sp.cancel(sp.diff(amp, e).subs(e, 1))
    da_sum = sp.cancel(amp_prime_at_1 * v_sum[0])
    da_diff = sp.cancel(amp_prime_at_1 * v_diff[0])

    # THEORY §40.18k--o.  Verify the readout and tangent identities by symbolic
    # differentiation instead of copying their printed RHS as acceptance.
    xx, yy, xy = sp.symbols("xx yy xy", real=True)
    X = sp.Matrix([[xx, xy], [xy, yy]])
    Cinv = 12 * X + 6 * sp.trace(X) * sp.eye(2)
    ell_sum_Cinv = sp.expand((Cinv[0, 0] + Cinv[1, 1]) / 2)
    ell_diff_Cinv = sp.expand((Cinv[0, 0] - Cinv[1, 1]) / 2)

    a, u, Q, D = sp.symbols("a u Q D", nonzero=True, real=True)
    # raw trace and raw diagonal difference implied by
    # zeta=P/a-I/4 and raw=zeta*(q/a).
    raw_trace = (u - q(1, 2)) * Q / a
    raw_diff = Q * D / a**2
    ell_sum = sp.expand(12 * raw_trace)
    ell_diff = sp.expand(6 * raw_diff)

    eps = sp.symbols("eps", real=True)
    dQ, dD, da = sp.symbols("dQ dD da", real=True)
    ell_sum_eps = ell_sum.subs({Q: Q + eps * dQ, a: a + eps * da})
    ell_diff_eps = ell_diff.subs(
        {Q: Q + eps * dQ, D: D + eps * dD, a: a + eps * da}
    )
    dell_sum = sp.cancel(sp.diff(ell_sum_eps, eps).subs(eps, 0))
    dell_diff = sp.cancel(sp.diff(ell_diff_eps, eps).subs(eps, 0))
    expected_dell_sum = sp.cancel(12 * (u - q(1, 2)) * (dQ / a - Q * da / a**2))
    expected_dell_diff = sp.cancel(
        6 * ((dQ * D + Q * dD) / a**2 - 2 * Q * D * da / a**3)
    )
    diff_special = sp.cancel(dell_diff.subs({a: q(1, 9), da: 0}))

    # THEORY §40.43 exact compensated-tail identities.  These are symbolic
    # identities only; no finite-prefix or tail-sign result enters this gate.
    w, qb, qs, qd = sp.symbols("w qb qs qd", real=True)
    qbd, qsd, qdd = sp.symbols("qbd qsd qdd", real=True)
    Db, Ds, Dd = sp.symbols("Db Ds Dd", real=True)
    Dbd, Dsd, Ddd = sp.symbols("Dbd Dsd Ddd", real=True)
    uu = sp.symbols("uu", real=True)
    da0 = q(-2000, 238383)
    de0 = q(-500, 2943)
    c_comp = sp.cancel(-9 * da0 + de0 / 2)
    k_raw = sp.cancel(-6 * da0 / q(1, 9) ** 3 + q(3, 2) * de0 / q(1, 9) ** 2)

    h00_simplified = 54 * (uu - q(1, 2)) * (qs + c_comp * w * qb)
    h01_simplified = 54 * (uu - q(1, 2)) * qd
    h10_simplified = 243 * (qs * Db + qb * Ds) + k_raw * w * qb * Db
    h11_simplified = 243 * (qd * Db + qb * Dd)

    # Differentiate with w'=-w and then add h.  qbd/qsd/qdd and
    # Dbd/Dsd/Ddd denote the already-existing first-order canonical rates.
    r00_direct = sp.expand(
        sp.diff(h00_simplified, qb) * qbd
        + sp.diff(h00_simplified, qs) * qsd
        + sp.diff(h00_simplified, w) * (-w)
        + h00_simplified
    )
    r01_direct = sp.expand(
        sp.diff(h01_simplified, qd) * qdd + h01_simplified
    )
    r10_direct = sp.expand(
        sp.diff(h10_simplified, qb) * qbd
        + sp.diff(h10_simplified, qs) * qsd
        + sp.diff(h10_simplified, Db) * Dbd
        + sp.diff(h10_simplified, Ds) * Dsd
        + sp.diff(h10_simplified, w) * (-w)
        + h10_simplified
    )
    r11_direct = sp.expand(
        sp.diff(h11_simplified, qb) * qbd
        + sp.diff(h11_simplified, qd) * qdd
        + sp.diff(h11_simplified, Db) * Dbd
        + sp.diff(h11_simplified, Dd) * Ddd
        + h11_simplified
    )
    r00_expected = 54 * (uu - q(1, 2)) * (qsd + qs + c_comp * w * qbd)
    r01_expected = 54 * (uu - q(1, 2)) * (qdd + qd)
    r10_expected = (
        243 * ((qsd + qs) * Db + qs * Dbd + qbd * Ds + qb * (Dsd + Ds))
        + k_raw * w * (qbd * Db + qb * Dbd)
    )
    r11_expected = 243 * (
        (qdd + qd) * Db + qd * Dbd + qbd * Dd + qb * (Ddd + Dd)
    )

    checks = {
        "A_invertible": bool(A.det() != 0),
        "minus_AinvB_exact": bool(fast == expected_fast),
        "sum_direction_exact": bool(v_sum == sp.Matrix([q(-500, 2943), q(-27, 40000)])),
        "diff_direction_exact": bool(v_diff == sp.Matrix([0, q(-27, 40000)])),
        "actual_probe_amplitude_exact": bool(amp_at_1 == q(1, 9)),
        "actual_probe_amplitude_derivative_exact": bool(amp_prime_at_1 == q(4, 81)),
        "delta_a_sum_exact": bool(da_sum == q(-2000, 238383)),
        "delta_a_diff_exact_zero": bool(da_diff == 0),
        "covariance_inverse_sum_readout_exact": bool(ell_sum_Cinv == 12 * (xx + yy)),
        "covariance_inverse_diff_readout_exact": bool(ell_diff_Cinv == 6 * (xx - yy)),
        "sample_sum_formula_exact": bool(
            sp.cancel(ell_sum - 12 * Q * (u - q(1, 2)) / a) == 0
        ),
        "sample_diff_formula_exact": bool(
            sp.cancel(ell_diff - 6 * Q * D / a**2) == 0
        ),
        "sample_sum_tangent_exact": bool(sp.cancel(dell_sum - expected_dell_sum) == 0),
        "sample_diff_tangent_exact": bool(sp.cancel(dell_diff - expected_dell_diff) == 0),
        "diff_special_integrand_factor_486_exact": bool(
            sp.cancel(diff_special - 486 * (dQ * D + Q * dD)) == 0
        ),
        "compensated_c_exact_minus_250_over_26487": bool(c_comp == q(-250, 26487)),
        "compensated_k_raw_exact_1750_over_109": bool(k_raw == q(1750, 109)),
        "compensated_A00_identity_exact": bool(sp.expand(r00_direct - r00_expected) == 0),
        "compensated_A01_identity_exact": bool(sp.expand(r01_direct - r01_expected) == 0),
        "compensated_A10_identity_exact": bool(sp.expand(r10_direct - r10_expected) == 0),
        "compensated_A11_identity_exact": bool(sp.expand(r11_direct - r11_expected) == 0),
    }
    exact = {
        "A": A,
        "B": B,
        "fast": fast,
        "v_sum": v_sum,
        "v_diff": v_diff,
        "amp_at_1": amp_at_1,
        "amp_prime_at_1": amp_prime_at_1,
        "da_sum": da_sum,
        "da_diff": da_diff,
        "diff_special": diff_special,
        "compensated_c": c_comp,
        "compensated_k_raw": k_raw,
    }
    return checks, exact


def runtime_identity_receipt(exact: dict[str, sp.Expr]) -> dict:
    world, field = build_hex7_fixture(dtype=DTYPE)
    ins = MixedResponseInspector(world, field)
    zero_s = torch.zeros(ins.n_probe, dtype=DTYPE)
    first = ins.first_jacobians(
        state=ins.base_state,
        structure_coordinates=zero_s,
    )
    Uz, Us = _physical_m3_plus_bases(ins, world.positions)
    Uin = torch.zeros((ins.n_state + ins.n_probe, 4), dtype=DTYPE)
    Uin[: ins.n_state, :2] = Uz
    Uin[ins.n_state :, 2:] = Us
    Fred = Uz.T @ torch.cat((first.F_z, first.F_S), dim=1) @ Uin
    A_runtime = Fred[:, :2]
    B_runtime = Fred[:, 2:]
    fast_runtime = -torch.linalg.solve(A_runtime, B_runtime)

    A_expected = _float_matrix(exact["A"])
    B_expected = _float_matrix(exact["B"])
    fast_expected = _float_matrix(exact["fast"])
    A_abs = torch.abs(A_runtime - A_expected)
    B_abs = torch.abs(B_runtime - B_expected)
    fast_abs = torch.abs(fast_runtime - fast_expected)

    # This scale-aware bound is an implementation receipt only.  It is not
    # used by any strict sign/determinant inequality.
    eps = torch.finfo(DTYPE).eps
    scale = max(
        1.0,
        float(torch.max(torch.abs(A_expected)).item()),
        float(torch.max(torch.abs(B_expected)).item()),
    )
    implementation_roundoff_budget = 4096.0 * eps * scale

    # Actual runtime probe transaction at e=1.  We deliberately inspect the
    # stored pre-draw amplitude separately from the random p=u*a so the random
    # descriptor cannot affect this identity receipt.
    generator = torch.Generator(device=world.positions.device)
    generator.manual_seed(20261101)
    debit = world.begin_structure_probe(OWNER, generator=generator)
    stored_amp = float(world.structure._probe_amplitude[OWNER].item())
    p_trace = float(world.structure.probe_inventory()[OWNER].item() / world.structure.cfg.kappa_s)
    kappa = float(world.structure.cfg.kappa_s)
    debit_residual = float(debit[OWNER].item() + kappa * p_trace)
    amp_formula = (
        float(world.structure.cfg.probe_max)
        * 1.0
        / (1.0 + float(world.structure.cfg.kappa_s) * float(world.structure.cfg.probe_max))
    )

    # Live causal identity h_i == e_dot_i is checked on a genuinely finite
    # active probe state.  No persistent-structure principal is being updated
    # in this conditional future, exactly as THEORY §40.18.2 requires.
    p_coords = ins.probe_coordinates(world.structure.P.detach())
    # The inspector base state still has the pre-debit e.  Apply the actual
    # birth debit to the owner resource coordinate before comparing live rates.
    live_state = ins.base_state.clone()
    live_state[ins._e_start + OWNER] += debit[OWNER]
    fast = ins.fast_rate(live_state, p_coords)
    surplus = ins.operating_surplus(live_state, p_coords)
    live_residual = fast[ins._e_start : ins._source_index] - surplus

    scalar_roundoff_budget = 4096.0 * eps
    transaction_receipts_within_budget = bool(
        abs(debit_residual) <= scalar_roundoff_budget
        and torch.max(torch.abs(live_residual)).item() <= scalar_roundoff_budget
        and stored_amp == amp_formula
    )

    return {
        "status": "IMPLEMENTATION_IDENTITY_RECEIPT_NOT_USED_FOR_STRICT_SIGN",
        "runtime_A": A_runtime.tolist(),
        "runtime_B": B_runtime.tolist(),
        "runtime_minus_AinvB": fast_runtime.tolist(),
        "max_abs_A_minus_canonical_float": float(torch.max(A_abs).item()),
        "max_abs_B_minus_canonical_float": float(torch.max(B_abs).item()),
        "max_abs_fast_minus_canonical_float": float(torch.max(fast_abs).item()),
        "roundoff_budget_not_a_proof_tolerance": implementation_roundoff_budget,
        "scalar_roundoff_budget_not_a_proof_tolerance": scalar_roundoff_budget,
        "A_B_within_receipt_budget": bool(
            torch.max(A_abs).item() <= implementation_roundoff_budget
            and torch.max(B_abs).item() <= implementation_roundoff_budget
            and torch.max(fast_abs).item() <= implementation_roundoff_budget
        ),
        "runtime_probe_amplitude": stored_amp,
        "runtime_probe_amplitude_formula": amp_formula,
        "runtime_probe_amplitude_formula_exact_float_equality": bool(stored_amp == amp_formula),
        "runtime_probe_amplitude_minus_canonical_1_over_9": stored_amp - 1.0 / 9.0,
        "runtime_probe_birth_debit_plus_kappa_traceP": debit_residual,
        "runtime_live_owner_e_dot_minus_operating_surplus_max_abs": float(
            torch.max(torch.abs(live_residual)).item()
        ),
        "transaction_receipts_within_roundoff_budget": transaction_receipts_within_budget,
    }


def main() -> None:
    exact_checks, exact = canonical_exact_checks()
    runtime = runtime_identity_receipt(exact)
    passed = (
        all(exact_checks.values())
        and runtime["A_B_within_receipt_budget"]
        and runtime["transaction_receipts_within_roundoff_budget"]
    )

    report = {
        "gate": "A124_actual_m3_schur_formula_identity",
        "proof_status": "PASSED" if passed else "FAILED",
        "scope": (
            "THEORY §§40.18-40.19 algebra/implementation identity only; "
            "not the finite-lifetime Schur sign certificate"
        ),
        "canonical_exact_layer": {
            "semantics": "exact Q(sqrt(3)) canonical HEX7 with rational intended constants",
            "checks": exact_checks,
            "A": _matrix_to_fraction_strings(exact["A"]),
            "B": _matrix_to_fraction_strings(exact["B"]),
            "minus_AinvB": _matrix_to_fraction_strings(exact["fast"]),
            "sum_fast_direction": [str(x) for x in exact["v_sum"]],
            "diff_fast_direction": [str(x) for x in exact["v_diff"]],
            "probe_amplitude_at_e1": str(exact["amp_at_1"]),
            "probe_amplitude_derivative_at_e1": str(exact["amp_prime_at_1"]),
            "delta_a_sum": str(exact["da_sum"]),
            "delta_a_diff": str(exact["da_diff"]),
            "diff_sample_tangent_at_a_1_over_9": str(exact["diff_special"]),
            "compensated_c": str(exact["compensated_c"]),
            "compensated_k_raw": str(exact["compensated_k_raw"]),
        },
        "runtime_implementation_receipt": runtime,
        "strict_sign_dependency": {
            "uses_runtime_roundoff_receipt": False,
            "uses_any_finite_lifetime_response_result": False,
            "next_gate": "strict actual m3+ DC finite-probe Schur response + infinite-lifetime tail",
        },
        "passed": passed,
    }
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
