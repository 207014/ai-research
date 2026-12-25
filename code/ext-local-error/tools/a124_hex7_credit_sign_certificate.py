"""Exact analytic certificate for THEORY.md §33 HEX7 zero-structure credit signs.

No ODE integration, finite differences, time-window scan, morphology run, or
parameter tuning is performed.  The certificate uses only the frozen HEX7
geometry/configuration, exact rational resource algebra, exact quadratic-
radical inequalities, and the previously proved HEX7 rigidity gap.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import sympy as sp
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from brain3.hex7_fixture import build_hex7_fixture
from brain3.linear_response import LinearResponseInspector

REPORT = ROOT / "reports" / "a124_hex7_credit_sign_certificate.json"
DTYPE = torch.float64
q = sp.Rational
SQRT3 = sp.sqrt(3)


def exact_hex7_geometry():
    material = [
        (q(0), q(0)),
        (q(1), q(0)),
        (q(1, 2), SQRT3 / 2),
        (-q(1, 2), SQRT3 / 2),
        (-q(1), q(0)),
        (-q(1, 2), -SQRT3 / 2),
        (q(1, 2), -SQRT3 / 2),
    ]
    ring = material[1:]
    env = [
        ((ring[k][0] + ring[(k + 1) % 6][0]) / 2,
         (ring[k][1] + ring[(k + 1) % 6][1]) / 2)
        for k in range(6)
    ]
    cutoff_sq = q(25, 16)

    def d2(a, b):
        return sp.expand((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2)

    mat_edges = {
        (i, j)
        for i in range(7)
        for j in range(i + 1, 7)
        if bool(d2(material[i], material[j]) < cutoff_sq)
    }
    env_mat = {
        (a, i)
        for a in range(6)
        for i in range(7)
        if bool(d2(env[a], material[i]) < cutoff_sq)
    }
    env_edges = {
        (a, b)
        for a in range(6)
        for b in range(a + 1, 6)
        if bool(d2(env[a], env[b]) < cutoff_sq)
    }
    return material, env, mat_edges, env_mat, env_edges, d2


def exact_resource_generator(mat_edges, env_mat, env_edges, d2, material, env):
    """Reconstruct the frozen §33 resource generator from local formulas."""
    n_env, n_mat, n_y = 6, 7, 14
    M = sp.zeros(n_y, n_y)

    # Environment diffusion: G=1/4, V=1/4 -> flux_ab = C_a-C_b.
    for a, b in sorted(env_edges):
        M[a, a] -= 1
        M[a, b] += 1
        M[b, a] += 1
        M[b, b] -= 1

    # Environment-material exchange: (3/4)*(1/4)*K*(4*C_a-e_m).
    for a, mi in sorted(env_mat):
        dist2 = sp.simplify(d2(env[a], material[mi]))
        kernel = sp.simplify((1 - q(16, 25) * dist2) ** 2)
        cC = q(3, 4) * q(1, 4) * kernel * 4
        ce = -q(3, 4) * q(1, 4) * kernel
        m = n_env + mi
        M[a, a] -= cC
        M[a, m] -= ce
        M[m, a] += cC
        M[m, m] += ce

    # Material diffusion on every finite-range material edge, K(1)=81/625.
    g = q(1, 2) * q(81, 625)
    for i, j in sorted(mat_edges):
        ii, jj = n_env + i, n_env + j
        M[ii, ii] -= g
        M[ii, jj] += g
        M[jj, ii] += g
        M[jj, jj] -= g

    # Symmetric finite source and outflow.
    source_index = 13
    for a in range(n_env):
        M[a, source_index] += q(1, 48)
        M[a, a] -= q(1, 8)
    M[source_index, source_index] -= q(1, 8)
    return M


def quadratic_radical_coefficients(expr, root=SQRT3):
    """Return exact rationals A,B for expr=A+B*sqrt(3)."""
    expr = sp.collect(sp.expand(sp.radsimp(expr)), root)
    B = sp.simplify(expr.coeff(root))
    A = sp.simplify(expr - B * root)
    if not (A.is_Rational and B.is_Rational):
        raise AssertionError(f"expression is not rational + rational*sqrt(3): {expr}")
    return sp.Rational(A), sp.Rational(B)


def sign_quadratic_radical(expr) -> tuple[int, dict[str, str]]:
    """Exact sign of A+B*sqrt(3) using rational comparisons only."""
    A, B = quadratic_radical_coefficients(expr)
    if B == 0:
        sign = 1 if A > 0 else (-1 if A < 0 else 0)
        return sign, {"A": str(A), "B": str(B), "square_margin": "not_needed"}
    if A == 0:
        sign = 1 if B > 0 else -1
        return sign, {"A": str(A), "B": str(B), "square_margin": "not_needed"}
    if A > 0 and B > 0:
        return 1, {"A": str(A), "B": str(B), "square_margin": "not_needed"}
    if A < 0 and B < 0:
        return -1, {"A": str(A), "B": str(B), "square_margin": "not_needed"}
    margin = sp.simplify(A * A - 3 * B * B)
    if margin == 0:
        return 0, {"A": str(A), "B": str(B), "square_margin": str(margin)}
    if A > 0 and B < 0:
        sign = 1 if margin > 0 else -1
    elif A < 0 and B > 0:
        sign = -1 if margin > 0 else 1
    else:
        raise AssertionError("unreachable sign case")
    return sign, {"A": str(A), "B": str(B), "square_margin": str(margin)}


def exact_geometry_coupling_bound(R, owner, material, env, mat_edges, env_mat, d2):
    """Return D_owner^2 from THEORY §33.5 as an exact quadratic radical."""
    n_env = 6
    a = list(R.row(n_env + owner))
    E0 = q(21, 2)
    grad_half = q(672, 625)
    grad_center = q(416, 625) * SQRT3
    grad_one = q(576, 625)
    L = [sp.Integer(0)] * 7

    for env_i, mi in sorted(env_mat):
        dist2 = sp.simplify(d2(env[env_i], material[mi]))
        if dist2 == q(1, 4):
            grad = grad_half
        elif dist2 == q(3, 4):
            grad = grad_center
        else:
            raise AssertionError(f"unexpected env-material distance squared {dist2}")
        coeff = (
            abs(a[n_env + mi] - a[env_i])
            * q(3, 4) * q(1, 4) * grad * 4 * E0
        )
        L[mi] += coeff

    for i, j in sorted(mat_edges):
        coeff = abs(a[n_env + j] - a[n_env + i]) * q(1, 2) * grad_one * E0
        L[i] += coeff
        L[j] += coeff

    D2 = sp.simplify(sum((x * x for x in L), sp.Integer(0)))
    return D2, tuple(sp.simplify(x) for x in L)


def exact_probe_force_norms(material, mat_edges):
    """Exact unit active-force norms for the three pre-registered probes."""
    kernel_at_one = q(81, 625)

    def force_norm_sq(owner, P):
        F = [sp.Matrix([0, 0]) for _ in range(7)]
        for i, j in sorted(mat_edges):
            if owner not in (i, j):
                continue
            other = j if i == owner else i
            d = sp.Matrix([
                material[other][0] - material[owner][0],
                material[other][1] - material[owner][1],
            ])
            if sp.simplify(d.dot(d)) != 1:
                raise AssertionError("active probe edge is not unit length")
            amplitude = sp.simplify(kernel_at_one * (d.T * P * d)[0])
            F[owner] += amplitude * d
            F[other] -= amplitude * d
        return sp.simplify(sum((vec.dot(vec) for vec in F), sp.Integer(0)))

    # Centre isotropic probe sees six radial spokes.
    center_sq = force_norm_sq(0, sp.eye(2))
    # +x boundary owner: radial=x, tangential=y.
    radial_sq = force_norm_sq(1, sp.Matrix([[1, 0], [0, 0]]))
    tangential_sq = force_norm_sq(1, sp.Matrix([[0, 0], [0, 1]]))
    return center_sq, radial_sq, tangential_sq


def runtime_resource_jacobian():
    """Machine diagnostic connecting the exact generator to the frozen runtime formulas."""
    world, field = build_hex7_fixture(dtype=DTYPE)
    inspector = LinearResponseInspector(world, field)
    A, _B = inspector.dynamics_jacobians()
    n_x = world.n_material * world.spatial_dim
    M_runtime = A[n_x:, n_x:].detach()
    return world, field, M_runtime


def main() -> int:
    material, env, mat_edges, env_mat, env_edges, d2 = exact_hex7_geometry()
    M = exact_resource_generator(mat_edges, env_mat, env_edges, d2, material, env)

    offdiag_nonnegative = all(
        M[i, j] >= 0 for i in range(M.rows) for j in range(M.cols) if i != j
    )
    column_sums = [sp.simplify(sum(M[i, j] for i in range(M.rows))) for j in range(M.cols)]
    column_sums_nonpositive = all(x <= 0 for x in column_sums)

    R = (sp.eye(14) - M).inv()
    resolvent_nonnegative = all(x >= 0 for x in R)
    a_CC = sp.simplify(R[6, 6])
    a_AA = sp.simplify(R[7, 7])
    expected_a_CC = q(192810776, 314171429)
    expected_a_AA = q(1195191782682944923110281, 1668194626500180555386324)

    DC2, LC = exact_geometry_coupling_bound(R, 0, material, env, mat_edges, env_mat, d2)
    DA2, LA = exact_geometry_coupling_bound(R, 1, material, env, mat_edges, env_mat, d2)
    margin_DC = sp.simplify(q(47) ** 2 - DC2)
    margin_DA = sp.simplify(q(22) ** 2 - DA2)
    sign_DC, proof_DC = sign_quadratic_radical(margin_DC)
    sign_DA, proof_DA = sign_quadratic_radical(margin_DA)

    kC2, kR2, kT2 = exact_probe_force_norms(material, mat_edges)
    kC_margin = sp.simplify(q(1, 9) - kC2)
    kR_margin = sp.simplify(q(1, 16) - kR2)
    kT_margin = sp.simplify(q(1, 25) - kT2)

    # alpha_HEX7=24(7-sqrt(13)) >81 iff 87>24sqrt(13).
    alpha_square_margin = 87**2 - (24**2) * 13

    gC_lower = sp.simplify(
        (8 * (1 - a_CC) - q(1, 5) * a_CC - q(47, 246)) / 2
    )
    gR_lower = sp.simplify(
        4 * (1 - a_AA) - q(1, 10) * a_AA - q(11, 164)
    )
    gT_lower = sp.simplify(
        4 * (1 - a_AA) - q(1, 10) * a_AA - q(11, 205)
    )

    # Runtime-vs-exact generator diagnostic.  The proof itself uses M above;
    # this identity only confirms that frozen runtime formulas instantiate it.
    world, field, M_runtime = runtime_resource_jacobian()
    M_exact_float = torch.tensor(
        [[float(M[i, j]) for j in range(14)] for i in range(14)], dtype=DTYPE
    )
    runtime_generator_error = float(torch.max(torch.abs(M_runtime - M_exact_float)).item())
    eps = torch.finfo(DTYPE).eps
    generator_machine_bound = 512.0 * eps * max(
        1.0, float(torch.max(torch.abs(M_exact_float)).item())
    )

    checks = {
        "exact_support_counts": bool(len(mat_edges) == 12 and len(env_mat) == 18 and len(env_edges) == 6),
        "metzler_offdiagonal_nonnegative": bool(offdiag_nonnegative),
        "resource_column_sums_nonpositive": bool(column_sums_nonpositive),
        "resolvent_entrywise_nonnegative": bool(resolvent_nonnegative),
        "resolvent_center_diagonal_identity": bool(a_CC == expected_a_CC),
        "resolvent_boundary_diagonal_identity": bool(a_AA == expected_a_AA),
        "runtime_resource_generator_matches_exact_formula_to_machine_roundoff": bool(runtime_generator_error <= generator_machine_bound),
        "D_center_lt_47_exact": bool(sign_DC > 0),
        "D_boundary_lt_22_exact": bool(sign_DA > 0),
        "center_probe_force_lt_one_third_exact": bool(kC_margin > 0),
        "radial_probe_force_lt_one_quarter_exact": bool(kR_margin > 0),
        "tangential_probe_force_lt_one_fifth_exact": bool(kT_margin > 0),
        "hex7_mechanical_gap_gt_81_exact": bool(alpha_square_margin > 0),
        "g_C_gt_1_exact": bool(gC_lower > 1),
        "g_R_gt_nine_tenths_exact": bool(gR_lower > q(9, 10)),
        "g_T_gt_1_exact": bool(gT_lower > 1),
    }

    report = {
        "gate": "A124_HEX7_D6_zero_structure_credit_interior_entry",
        "scope": "finite exact-rational/quadratic-radical sign certificate only; no ODE integration, finite difference, morphology run, division, learning, training, or parameter scan",
        "frozen_fixture": {
            "n_material": 7,
            "n_environment": 6,
            "probe_mean_lifetime": world.structure.cfg.probe_mean_lifetime,
            "cohesive_cutoff": world.cohesive.cutoff,
            "source_inventory": float(field.source.item()),
            "source_rate": field.cfg.source_rate,
            "loss_rate": field.cfg.loss_rate,
        },
        "resource_generator": {
            "offdiagonal_nonnegative": offdiag_nonnegative,
            "column_sums_exact": [str(x) for x in column_sums],
            "resolvent_nonnegative": resolvent_nonnegative,
            "a_CC_exact": str(a_CC),
            "a_AA_exact": str(a_AA),
            "runtime_max_abs_error": runtime_generator_error,
            "derived_machine_roundoff_bound": generator_machine_bound,
        },
        "geometry_coupling": {
            "D_C_squared_exact": str(DC2),
            "D_A_squared_exact": str(DA2),
            "47_squared_minus_D_C_squared_exact": str(margin_DC),
            "22_squared_minus_D_A_squared_exact": str(margin_DA),
            "D_C_sign_proof": proof_DC,
            "D_A_sign_proof": proof_DA,
            "D_C_decimal": float(sp.N(sp.sqrt(DC2), 20)),
            "D_A_decimal": float(sp.N(sp.sqrt(DA2), 20)),
            "material_endpoint_coefficients_center": [str(x) for x in LC],
            "material_endpoint_coefficients_boundary": [str(x) for x in LA],
        },
        "mechanical": {
            "kF_center_squared_exact": str(kC2),
            "kF_radial_squared_exact": str(kR2),
            "kF_tangential_squared_exact": str(kT2),
            "one_ninth_minus_kF_center_squared": str(kC_margin),
            "one_sixteenth_minus_kF_radial_squared": str(kR_margin),
            "one_twentyfifth_minus_kF_tangential_squared": str(kT_margin),
            "alpha_hex7_exact": "24*(7-sqrt(13))",
            "alpha_gt_81_square_margin": alpha_square_margin,
        },
        "strict_credit_lower_bounds": {
            "g_C_exact": str(gC_lower),
            "g_C_decimal": float(gC_lower),
            "g_C_gt": "1",
            "g_R_exact": str(gR_lower),
            "g_R_decimal": float(gR_lower),
            "g_R_gt": "9/10",
            "g_T_exact": str(gT_lower),
            "g_T_decimal": float(gT_lower),
            "g_T_gt": "1",
        },
        "checks": checks,
        "all_three_strictly_positive_proved": bool(
            gC_lower > 0 and gR_lower > 0 and gT_lower > 0
        ),
        "passed": all(checks.values()),
    }
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
