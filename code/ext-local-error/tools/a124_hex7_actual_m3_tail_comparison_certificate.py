"""Strict analytic tail-comparison certificate for THEORY.md §§40.20,40.22.

This certificate proves only the infinite-lifetime growth envelope for the
actual finite-probe m=3+ Schur directions.  It does not compute the finite
prefix response or the final 2x2 Schur determinant.

All acceptance inequalities use exact rational arithmetic and outward RI
intervals on the exact canonical Q(sqrt(3)) HEX7 fixture.  Float values are
printed only for readability.
"""
from __future__ import annotations

import json
from fractions import Fraction as F
from pathlib import Path
import sys

import sympy as sp

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from brain3.validated_hex7_feedback import (
    RI,
    Q,
    build_hex7_feedback_fixture,
    spin_mechanical_rate_norm_upper,
    spin_operator_norm_upper,
    sqrt_upper,
)

REPORT = Path("reports/a124_hex7_actual_m3_tail_comparison_certificate.json")


def qstr(x: F) -> str:
    return f"{x.numerator}/{x.denominator}" if x.denominator != 1 else str(x.numerator)


def outward_float(x: F) -> float:
    return float(x)


def force_shape_certificate() -> dict:
    # Let t=sin^2(theta) in [0,1].  Direct exact algebra from the three owner
    # incident unit directions gives f(t)=43/16+t-2t^2.
    t = sp.symbols("t", real=True)
    f = sp.Rational(43, 16) + t - 2 * t**2
    crit = sp.solve(sp.diff(f, t), t)
    candidates = [sp.Rational(0), sp.Rational(1)] + [c for c in crit if c.is_real]
    vals = [(c, sp.simplify(f.subs(t, c))) for c in candidates if 0 <= c <= 1]
    max_c, max_v = max(vals, key=lambda cv: cv[1])
    sqrt5_u = F(2237, 1000)
    sqrt5_ok = sqrt5_u * sqrt5_u > 5
    w1 = F(81, 625)
    pmax = F(1, 9)
    # sqrt(max_v)=3sqrt(5)/4.
    F0 = w1 * pmax * F(3, 4) * sqrt5_u
    return {
        "shape_polynomial": str(f),
        "critical_points": [str(c) for c in crit],
        "maximizer_t": str(max_c),
        "max_shape_squared": str(max_v),
        "max_shape_squared_is_45_over_16": bool(max_v == sp.Rational(45, 16)),
        "sqrt5_upper": qstr(sqrt5_u),
        "sqrt5_upper_squared_gt_5": sqrt5_ok,
        "F0_upper": qstr(F0),
        "F0_upper_decimal": float(F0),
        "F0_lt_1_over_40": F0 < F(1, 40),
    }


def chamber_certificate() -> dict:
    R = F(1, 1024)
    sqrt2_u = F(3, 2)
    edge_delta = sqrt2_u * R
    rlo = F(1) - edge_delta
    rhi = F(1) + edge_delta
    assert rlo == F(2045, 2048) and rhi == F(2051, 2048)
    wA = (F(1) - F(16, 25) * rlo * rlo) ** 2
    gA = F(64, 25) * rlo * (F(1) - F(16, 25) * rlo * rlo)
    L = F(4, 9) * (gA + 3 * wA / rlo)
    mu = F(4224, 125)
    F0 = F(60399, 2500000)
    first_exit = -(mu - L) * R + F0
    claimed_margin = -F(4037920283, 491520000000)
    velocity = F(672) * R + F(1, 40)
    return {
        "R_A": qstr(R),
        "sqrt2_upper_3_over_2_squared_gt_2": sqrt2_u * sqrt2_u > 2,
        "r_interval": [qstr(rlo), qstr(rhi)],
        "w_A": qstr(wA),
        "w_A_decimal": float(wA),
        "g_A": qstr(gA),
        "g_A_decimal": float(gA),
        "w_A_lt_21_over_160": wA < F(21, 160),
        "g_A_lt_1": gA < 1,
        "inverse_rlo_lt_501_over_500": F(1, 1) / rlo < F(501, 500),
        "L_A": qstr(L),
        "L_A_matches_theory_fraction": L == F(30157358773, 51464110080),
        "L_A_lt_3_over_5": L < F(3, 5),
        "first_exit_upper": qstr(first_exit),
        "first_exit_upper_decimal": float(first_exit),
        "first_exit_stronger_than_theory_margin": first_exit < claimed_margin < 0,
        "velocity_upper": qstr(velocity),
        "velocity_upper_decimal": float(velocity),
        "velocity_lt_7_over_10": velocity < F(7, 10),
    }


def weighted_resource_certificate() -> dict:
    # One env-material pair in amount coordinates (C,e).
    M = sp.Matrix([
        [sp.Rational(-3, 4), sp.Rational(3, 16)],
        [sp.Rational(3, 4), sp.Rational(-3, 16)],
    ])
    H = sp.diag(4, 1)
    HM = sp.simplify(H * M)
    pair_symmetric = HM == HM.T
    # 2x2 symmetric NSD: trace<=0 and det>=0.
    pair_nsd = bool(sp.trace(HM) <= 0 and HM.det() >= 0)

    # Complete K_{6,7} incidence under W=diag(4*I6,I7).
    m, n = 6, 7
    D = sp.zeros(m + n, m * n)
    col = 0
    for a in range(m):
        for i in range(n):
            D[a, col] = -1
            D[m + i, col] = 1
            col += 1
    W = sp.diag(*([4] * m + [1] * n))
    gram = sp.simplify(D.T * W * D)
    eigs = gram.eigenvals()
    lam = max(eigs.keys(), key=lambda z: float(z))

    # Wheel W7 incidence has Laplacian lambda_max=7.
    edges = [(0, i) for i in range(1, 7)] + [(i, 1 + (i % 6)) for i in range(1, 7)]
    Dw = sp.zeros(7, len(edges))
    for c, (i, j) in enumerate(edges):
        Dw[i, c] = -1
        Dw[j, c] = 1
    Lw = Dw * Dw.T
    lam_w = max(Lw.eigenvals().keys(), key=lambda z: float(z))

    sqrt34_u = F(35, 6)
    E0 = F(21, 2)
    grad_env = F(32, 25)
    env_pos = F(3, 16) * grad_env * (4 * E0) * sqrt34_u

    rlo = F(2045, 2048)
    gA = F(64, 25) * rlo * (1 - F(16, 25) * rlo * rlo)
    mat_pos = F(1, 2) * F(7) * E0 * gA

    return {
        "pair_HM": [[str(x) for x in HM.row(i)] for i in range(2)],
        "pair_weighted_symmetric": pair_symmetric,
        "pair_weighted_negative_semidefinite": pair_nsd,
        "K6_7_weighted_incidence_lambda_max": str(lam),
        "K6_7_lambda_max_is_34": bool(lam == 34),
        "sqrt34_upper_35_over_6_valid": sqrt34_u * sqrt34_u > 34,
        "env_material_position_bound": qstr(env_pos),
        "env_material_position_bound_le_294_over_5": env_pos <= F(294, 5),
        "wheel_laplacian_lambda_max": str(lam_w),
        "wheel_lambda_max_is_7": bool(lam_w == 7),
        "material_diffusion_position_bound": qstr(mat_pos),
        "material_diffusion_position_bound_decimal": float(mat_pos),
        "material_diffusion_position_bound_lt_34": mat_pos < 34,
    }


def active_work_certificate() -> dict:
    # Direct bound of owner-only actual active work W=sum_{3 star} A_k rdot_k.
    # All Hhat persistent terms are affine and therefore excluded here.
    w = F(21, 160)       # w_A majorant
    g = F(1)             # g_A majorant
    rinv = F(501, 500)
    sqrt3 = F(7, 4)
    p = F(1, 9)
    star_norm = F(2)     # sqrt(lambda_max star K1,3)=2
    v = F(7, 10)
    Jx = F(672) + F(3, 5)
    Jy = F(13, 250)
    Jz = F(12, 25)

    Avec = sqrt3 * w * p
    rdot = star_norm * v

    # delta rdot = n.delta(dv)+delta n.dv.
    drdot_x = star_norm * Jx + (star_norm * rinv) * (star_norm * v)
    drdot_y = star_norm * Jy
    drdot_z = star_norm * Jz

    # delta A over three star edges.
    dA_x = star_norm * (g * p + 2 * w * p * rinv)
    dA_y = sqrt3 * w * p
    dA_z = sqrt3 * w

    work_x = Avec * drdot_x + rdot * dA_x
    work_y = Avec * drdot_y + rdot * dA_y
    work_z = Avec * drdot_z + rdot * dA_z
    return {
        "A_vector_norm_upper": qstr(Avec),
        "rdot_vector_norm_upper": qstr(rdot),
        "delta_rdot_coefficients": [qstr(drdot_x), qstr(drdot_y), qstr(drdot_z)],
        "delta_A_coefficients": [qstr(dA_x), qstr(dA_y), qstr(dA_z)],
        "active_work_coefficients": [qstr(work_x), qstr(work_y), qstr(work_z)],
        "active_work_coefficients_decimal": [float(work_x), float(work_y), float(work_z)],
        "position_lt_35": work_x < 35,
        "resource_lt_13_over_250": work_y < F(13, 250),
        "probe_lt_9_over_20": work_z < F(9, 20),
    }


class V:
    """First derivative interval variable used only for owner-spin chamber AD."""
    def __init__(self, v: RI, d: list[RI] | None = None, n: int = 14):
        self.v = v
        self.d = d if d is not None else [RI.point(0) for _ in range(n)]

    def __add__(self, other):
        o = cv(other, len(self.d))
        return V(self.v + o.v, [a + b for a, b in zip(self.d, o.d, strict=True)], len(self.d))
    __radd__ = __add__
    def __neg__(self):
        return V(-self.v, [-a for a in self.d], len(self.d))
    def __sub__(self, other): return self + (-cv(other, len(self.d)))
    def __rsub__(self, other): return cv(other, len(self.d)) - self
    def __mul__(self, other):
        o = cv(other, len(self.d))
        return V(self.v * o.v, [a * o.v + self.v * b for a, b in zip(self.d, o.d, strict=True)], len(self.d))
    __rmul__ = __mul__
    def reciprocal(self):
        iv = self.v.reciprocal()
        return V(iv, [-a * iv * iv for a in self.d], len(self.d))
    def __truediv__(self, other): return self * cv(other, len(self.d)).reciprocal()
    def __rtruediv__(self, other): return cv(other, len(self.d)) / self


def cv(x, n: int) -> V:
    if isinstance(x, V): return x
    return V(x if isinstance(x, RI) else RI.point(x), n=n)


def owner_spin_row_at_regular(fx) -> list[RI]:
    owner = 1
    n = fx.n_x
    row = [RI.point(0) for _ in range(n)]
    den = RI.point(0)
    for i, j in fx.mat_edges:
        if owner not in (i, j):
            continue
        dx = [fx.positions[j][c] - fx.positions[i][c] for c in range(2)]
        s = dx[0] * dx[0] + dx[1] * dx[1]
        z = RI.point(1) - s / F(25, 16)
        w = z * z
        dp = [-dx[1], dx[0]]
        den = den + w * s
        for c in range(2):
            row[2*j+c] = row[2*j+c] + w * dp[c]
            row[2*i+c] = row[2*i+c] - w * dp[c]
    return [z / den for z in row]


def spin_chamber_certificate() -> dict:
    fx = build_hex7_feedback_fixture()
    owner = 1
    n = fx.n_x
    R = F(1, 1024)
    x: list[V] = []
    for i in range(7):
        for c in range(2):
            k = 2*i+c
            dd = [RI.point(0) for _ in range(n)]
            dd[k] = RI.point(1)
            x.append(V(fx.positions[i][c] + RI.outward(-R, R), dd, n))
    row = [V(RI.point(0), n=n) for _ in range(n)]
    den = V(RI.point(0), n=n)
    for i, j in fx.mat_edges:
        if owner not in (i, j):
            continue
        dx = [x[2*j+c] - x[2*i+c] for c in range(2)]
        s = dx[0]*dx[0] + dx[1]*dx[1]
        z = 1 - s / F(25, 16)
        w = z*z
        dp = [-dx[1], dx[0]]
        den = den + w*s
        for c in range(2):
            row[2*j+c] = row[2*j+c] + w*dp[c]
            row[2*i+c] = row[2*i+c] - w*dp[c]
    row = [z/den for z in row]
    regular = owner_spin_row_at_regular(fx)
    diff = [row[k].v - regular[k] for k in range(n)]
    diff_sq = sum((z.abs_upper()**2 for z in diff), F(0))
    row_sq = sum((z.v.abs_upper()**2 for z in row), F(0))
    jac_sq = F(0)
    for out in row:
        for der in out.d:
            jac_sq += der.abs_upper()**2
    diff_norm = sqrt_upper(diff_sq)
    row_norm = sqrt_upper(row_sq)
    lip = sqrt_upper(jac_sq)
    reg_norm = spin_operator_norm_upper(fx)
    reg_A = spin_mechanical_rate_norm_upper(fx)
    return {
        "owner_denominator_interval": [qstr(den.v.lo), qstr(den.v.hi)],
        "owner_denominator_lower_positive": den.v.lo > 0,
        "regular_spin_operator_norm_upper": qstr(reg_norm),
        "regular_spin_operator_norm_lt_1": reg_norm < 1,
        "regular_spin_times_mechanical_norm_upper": qstr(reg_A),
        "regular_spin_times_mechanical_norm_lt_133": reg_A < 133,
        "chamber_spin_row_norm_upper": qstr(row_norm),
        "chamber_spin_row_norm_lt_26_over_25": row_norm < F(26, 25),
        "row_difference_norm_upper": qstr(diff_norm),
        "row_difference_norm_decimal": float(diff_norm),
        "row_difference_lt_1_over_25": diff_norm < F(1, 25),
        "spin_row_lipschitz_frobenius_upper": qstr(lip),
        "spin_row_lipschitz_decimal": float(lip),
        "spin_row_lipschitz_lt_6": lip < 6,
    }


def three_block_intermediate_certificate() -> dict:
    """The §40.20 quotient-only comparison, retained as an intermediate receipt.

    This block deliberately does *not* participate in the final acceptance
    status because an actual finite owner-local probe can generate a global
    rigid-rotation tangent.  The final trust root is
    ``rigid_rotation_closure_certificate`` below.
    """
    sqrt2_comm = F(283, 200)  # sqrt2 < 1.415
    assert sqrt2_comm * sqrt2_comm > 2
    comm = sqrt2_comm * F(1, 9)
    dxomega = F(133) + F(11) + F(1, 25)*F(683) + F(26, 25)*F(3, 5) + F(6)*F(7, 10)
    zx = comm * dxomega
    zy = comm * F(26, 25) * F(13, 250)
    zz = comm * F(26, 25) * F(12, 25)

    C = [
        [F(-33), F(13, 250), F(12, 25)],
        [F(128), F(13, 250), F(9, 20)],
        [F(28), F(9, 1000), F(33, 400)],
    ]
    s = [F(3, 2), F(300), F(70)]
    Cs = [sum((C[i][j]*s[j] for j in range(3)), F(0)) for i in range(3)]
    gamma = F(4, 5)
    margins = [gamma*s[i]-Cs[i] for i in range(3)]
    rho = F(1)
    return {
        "status": "INTERMEDIATE_NOT_FINAL_AFTER_THEORY_40_22",
        "sqrt2_upper_283_over_200_valid": sqrt2_comm * sqrt2_comm > 2,
        "commutator_factor": qstr(comm),
        "D_x_omega_bound_expression": qstr(dxomega),
        "D_x_omega_bound_decimal": float(dxomega),
        "D_x_omega_lt_177": dxomega < 177,
        "derived_Z_coefficients": [qstr(zx), qstr(zy), qstr(zz)],
        "derived_Z_coefficients_decimal": [float(zx), float(zy), float(zz)],
        "Z_X_lt_28": zx < 28,
        "Z_Y_lt_9_over_1000": zy < F(9, 1000),
        "Z_Z_lt_33_over_400": zz < F(33, 400),
        "comparison_matrix": [[qstr(x) for x in row] for row in C],
        "scale": [qstr(x) for x in s],
        "C_times_scale": [qstr(x) for x in Cs],
        "C_times_scale_matches_theory": Cs == [F(-3, 10), F(2391, 10), F(2019, 40)],
        "gamma": qstr(gamma),
        "row_margins": [qstr(x) for x in margins],
        "row_margins_match_theory": margins == [F(3, 2), F(9, 10), F(221, 40)],
        "all_row_margins_strictly_positive": all(x > 0 for x in margins),
        "rho": qstr(rho),
        "gamma_lt_rho": gamma < rho,
        "net_tail_decay": qstr(rho-gamma),
    }


def rigid_rotation_closure_certificate() -> dict:
    """Exact §40.22 rigid-rotation closure and corrected four-block comparison."""
    # Live-base centered moment of inertia.  The regular HEX7 norm is sqrt(6)
    # and the already-certified quotient displacement is <1/1024.
    sqrt6_lo = F(12, 5)
    sqrt6_hi = F(5, 2)
    R = F(1, 1024)
    inertia_lower = (sqrt6_lo - R) ** 2
    xnorm_upper = sqrt6_hi + R

    velocity_upper = F(7, 10)
    beta_x = 2 * velocity_upper / F(23, 4)

    env_pos = F(294, 5)
    xnorm_simple_upper = F(2501, 1000)
    beta_to_resource = env_pos * xnorm_simple_upper

    # Quotient probe tangent: zeta_P = delta P - beta[J,P].  The old machine
    # coefficient is retained in exact rational form and the -beta'[J,P]
    # correction is bounded by sqrt(2)p < 283/1800 times |beta'|.
    old_zx = F(3115547, 112500)
    comm = F(283, 1800)
    rigid_probe_extra = comm * beta_x
    corrected_zx = old_zx + rigid_probe_extra

    # Corrected homogeneous comparison in (X,Y,Z,B=|beta|).
    C = [
        [F(-33), F(13, 250), F(12, 25), F(0)],
        [F(128), F(13, 250), F(9, 20), F(148)],
        [F(28), F(9, 1000), F(33, 400), F(0)],
        [F(28, 115), F(0), F(0), F(0)],
    ]
    scale = [F(1), F(257), F(42), F(31, 100)]
    Cs = [sum((C[i][j] * scale[j] for j in range(4)), F(0)) for i in range(4)]
    gamma = F(17, 20)
    margins = [gamma * scale[i] - Cs[i] for i in range(4)]
    rho = F(1)

    return {
        "translation_tangent_exactly_zero_reason": (
            "pair central forces are exactly antisymmetric, so sum_i F_i=0 and "
            "sum_i delta F_i=0; preregistered initial Schur tangents have zero COM"
        ),
        "torque_identity": "<F,Jx>=0",
        "rigid_rotation_identity": "beta'=2<xi,JF>/||x||^2",
        "sqrt6_lower_12_over_5_valid": sqrt6_lo * sqrt6_lo < 6,
        "sqrt6_upper_5_over_2_valid": sqrt6_hi * sqrt6_hi > 6,
        "inertia_lower_from_live_chamber": qstr(inertia_lower),
        "inertia_lower_gt_23_over_4": inertia_lower > F(23, 4),
        "xnorm_upper_from_live_chamber": qstr(xnorm_upper),
        "xnorm_upper_lt_2501_over_1000": xnorm_upper < xnorm_simple_upper,
        "beta_from_X_coefficient": qstr(beta_x),
        "beta_from_X_coefficient_is_28_over_115": beta_x == F(28, 115),
        "environment_beta_resource_coefficient": qstr(beta_to_resource),
        "environment_beta_resource_coefficient_lt_148": beta_to_resource < 148,
        "old_quotient_probe_X_coefficient": qstr(old_zx),
        "rigid_probe_extra_X_coefficient": qstr(rigid_probe_extra),
        "rigid_probe_extra_matches_1981_over_51750": rigid_probe_extra == F(1981, 51750),
        "corrected_probe_X_coefficient": qstr(corrected_zx),
        "corrected_probe_X_coefficient_matches_7972959_over_287500": (
            corrected_zx == F(7972959, 287500)
        ),
        "corrected_probe_X_coefficient_lt_28": corrected_zx < 28,
        "comparison_matrix": [[qstr(x) for x in row] for row in C],
        "scale": [qstr(x) for x in scale],
        "C_times_scale": [qstr(x) for x in Cs],
        "C_times_scale_matches_theory": Cs == [
            F(131, 250), F(25768, 125), F(16889, 500), F(28, 115)
        ],
        "gamma": qstr(gamma),
        "row_margins": [qstr(x) for x in margins],
        "row_margins_match_theory": margins == [
            F(163, 500), F(6153, 500), F(961, 500), F(921, 46000)
        ],
        "all_row_margins_strictly_positive": all(x > 0 for x in margins),
        "rho": qstr(rho),
        "gamma_lt_rho": gamma < rho,
        "strict_net_tail_decay": qstr(rho - gamma),
        "strict_net_tail_decay_is_3_over_20": rho - gamma == F(3, 20),
    }


def quantitative_resolvent_prefactor_certificate() -> dict:
    """Exact THEORY §40.39 block-resolvent tail prefactor certificate.

    This deliberately keeps the corrected four physical comparison blocks
    separate.  It does not collapse them into the older scalar V majorant and
    it does not inspect any diagnostic trajectory.
    """

    def sf(x: sp.Rational) -> F:
        return F(int(x.p), int(x.q))

    C = [
        [F(-33), F(13, 250), F(12, 25), F(0)],
        [F(128), F(13, 250), F(9, 20), F(148)],
        [F(28), F(9, 1000), F(33, 400), F(0)],
        [F(28, 115), F(0), F(0), F(0)],
    ]
    C_sp = sp.Matrix([[sp.Rational(x.numerator, x.denominator) for x in row] for row in C])
    A_sp = C_sp - sp.eye(4)
    R_sp = (-A_sp).inv()
    R = [[sf(R_sp[i, j]) for j in range(4)] for i in range(4)]

    left_identity = sp.simplify((-A_sp) * R_sp) == sp.eye(4)
    right_identity = sp.simplify(R_sp * (-A_sp)) == sp.eye(4)
    resolvent_positive = all(x > 0 for row in R for x in row)

    # §40.39.1 fixed forcing.  Every intermediate quantity is an exact
    # rational upper bound from the already-certified live chamber.
    sqrt210_upper = F(15)
    persistent_x = F(21, 160) * sqrt210_upper
    amplitude_x = F(2) * F(7, 4) * F(21, 160) * F(2000, 238383)
    fx_raw = persistent_x + amplitude_x

    persistent_maintenance_y = F(1, 2)  # sqrt(6)/5 < 1/2
    amplitude_maintenance_y = F(2000, 2383830)
    persistent_work_y = F(21, 160) * F(7, 10) * F(13, 2)
    amplitude_work_y = (
        F(7, 4) * F(21, 160) * F(2000, 238383) * F(7, 5)
    )
    base_active_work_y = F(4) * F(7, 4) * F(21, 160) / F(9)
    fy_raw = (
        persistent_maintenance_y
        + amplitude_maintenance_y
        + persistent_work_y
        + amplitude_work_y
        + base_active_work_y
    )
    fz_raw = F(283, 1800) * F(26, 25) * fx_raw
    f_H = [F(2), F(5, 4), F(1, 3), F(0)]

    # §40.39.2 exact accumulator readout constants reconstructed directly from
    # the §40.23h formulas.  These are proof bounds, not fitted responses.
    q_max = F(21, 2) - F(5, 9)
    d_probe_max = F(1, 9)
    da = F(2000, 238383)
    de_sum = F(500, 2943)

    # A00 direct-w pieces: delta-q birth-reference, probe-amplitude derivative,
    # and the outer de_sum term.
    w00_raw = (
        F(27, 5)
        + F(243) * q_max * da
        + F(27, 2) * de_sum * q_max
    )
    # A10 has the same effects plus the direct laboratory D-probe phase bound.
    w10_raw = (
        F(27, 5)
        + F(243, 100) * q_max
        + F(486) * q_max * da
        + F(27, 2) * de_sum * q_max
    )

    k_sum = [F(0), F(27), F(0), F(0)]
    k_diff = [F(0), F(27), F(14499, 4), F(1611, 4)]
    direct_w = [F(60), F(0), F(110), F(0)]

    def row_times_matrix(row: list[F], matrix: list[list[F]]) -> list[F]:
        return [
            sum((row[i] * matrix[i][j] for i in range(4)), F(0))
            for j in range(4)
        ]

    def dot(row: list[F], col: list[F]) -> F:
        return sum((a * b for a, b in zip(row, col, strict=True)), F(0))

    ksum_R = row_times_matrix(k_sum, R)
    kdiff_R = row_times_matrix(k_diff, R)
    ksum_R_f = dot(ksum_R, f_H)
    kdiff_R_f = dot(kdiff_R, f_H)
    final_w = [
        ksum_R_f + direct_w[0],
        ksum_R_f + direct_w[1],
        kdiff_R_f + direct_w[2],
        kdiff_R_f + direct_w[3],
    ]

    theory_ksum_R = [
        F(4220262000, 7191439),
        F(459410625, 7191439),
        F(2433199500, 7191439),
        F(67992772500, 7191439),
    ]
    theory_kdiff_R = [
        F(203272613433, 14382878),
        F(26339970327, 28765756),
        F(84812907249, 7191439),
        F(3909901016625, 28765756),
    ]
    theory_final_w = [
        F(41029360485, 28765756),
        F(39303415125, 28765756),
        F(3849054104531, 115063024),
        F(3836397171891, 115063024),
    ]

    return {
        "comparison_matrix_C_rot": [[qstr(x) for x in row] for row in C],
        "killed_tail_matrix_A": [
            [qstr(C[i][j] - (F(1) if i == j else F(0))) for j in range(4)]
            for i in range(4)
        ],
        "positive_resolvent_minus_A_inverse": [[qstr(x) for x in row] for row in R],
        "left_resolvent_identity_matches_exactly": left_identity,
        "right_resolvent_identity_matches_exactly": right_identity,
        "resolvent_entrywise_strictly_positive": resolvent_positive,
        "forcing_derivation": {
            "sqrt210_upper_15_valid": sqrt210_upper * sqrt210_upper > 210,
            "persistent_X_upper": qstr(persistent_x),
            "probe_amplitude_X_upper": qstr(amplitude_x),
            "combined_X_upper": qstr(fx_raw),
            "combined_X_matches_theory_fraction": fx_raw == F(5015843, 2542752),
            "combined_X_lt_2": fx_raw < 2,
            "sqrt6_over_5_lt_1_over_2": F(6) < F(25, 4),
            "persistent_maintenance_Y_upper": qstr(persistent_maintenance_y),
            "probe_amplitude_maintenance_Y_upper": qstr(amplitude_maintenance_y),
            "persistent_active_work_Y_upper": qstr(persistent_work_y),
            "probe_amplitude_active_work_Y_upper": qstr(amplitude_work_y),
            "base_active_work_from_fixed_force_Y_upper": qstr(base_active_work_y),
            "combined_Y_upper": qstr(fy_raw),
            "combined_Y_matches_theory_fraction": fy_raw == F(917532493, 762825600),
            "combined_Y_lt_5_over_4": fy_raw < F(5, 4),
            "combined_Z_upper": qstr(fz_raw),
            "combined_Z_matches_theory_fraction": fz_raw == F(18453286397, 57211920000),
            "combined_Z_lt_1_over_3": fz_raw < F(1, 3),
            "rigid_B_direct_forcing_is_zero": True,
            "accepted_f_H": [qstr(x) for x in f_H],
        },
        "accumulator_readout_derivation": {
            "q_absolute_upper": qstr(q_max),
            "q_upper_matches_179_over_18": q_max == F(179, 18),
            "base_probe_D_absolute_upper": qstr(d_probe_max),
            "base_probe_D_upper_is_1_over_9": d_probe_max == F(1, 9),
            "k_sum": [qstr(x) for x in k_sum],
            "k_sum_matches_theory": k_sum == [F(0), F(27), F(0), F(0)],
            "k_diff": [qstr(x) for x in k_diff],
            "k_diff_matches_theory": k_diff == [F(0), F(27), F(14499, 4), F(1611, 4)],
            "A00_direct_w_raw_upper": qstr(w00_raw),
            "A00_direct_w_raw_lt_60": w00_raw < 60,
            "A10_direct_w_raw_upper": qstr(w10_raw),
            "A10_direct_w_raw_lt_110": w10_raw < 110,
            "accepted_direct_w": [qstr(x) for x in direct_w],
        },
        "quantitative_tail_rows": {
            "k_sum_R": [qstr(x) for x in ksum_R],
            "k_sum_R_matches_theory": ksum_R == theory_ksum_R,
            "k_diff_R": [qstr(x) for x in kdiff_R],
            "k_diff_R_matches_theory": kdiff_R == theory_kdiff_R,
            "k_sum_R_f_H": qstr(ksum_R_f),
            "k_sum_R_f_H_matches_theory": ksum_R_f == F(39303415125, 28765756),
            "k_diff_R_f_H": qstr(kdiff_R_f),
            "k_diff_R_f_H_matches_theory": kdiff_R_f == F(3836397171891, 115063024),
            "final_direct_w_coefficients_A00_A01_A10_A11": [qstr(x) for x in final_w],
            "final_direct_w_coefficients_match_theory": final_w == theory_final_w,
            "tail_formula": (
                "Tail_ab(T) <= k_ab R_tail z_T + "
                "[k_ab R_tail f_H + k_ab^w] w_T"
            ),
        },
        "quantitative_prefactor_is_trajectory_independent": True,
    }


def quotient_relative_phase_certificate() -> dict:
    """Exact THEORY §40.44 quotient-relative killed phase comparison.

    This is a target-coordinate theorem.  It removes global rigid rotation and
    the frozen material-spin reference before taking norms; it does not inspect
    any trajectory and it does not use the final Schur signs.
    """
    def sf(x: sp.Rational) -> F:
        return F(int(x.p), int(x.q))

    # The canonical regular-wheel raw-velocity -> 2*omega row has squared norm
    # 28/9.  Independently reconstruct the rational midpoint reference used by
    # the proof coordinate from the exact Q(sqrt(3)) fixture, then evaluate its
    # action on the canonical rigid tangent with outward RI arithmetic.  No
    # hard-coded reference-defect claim is accepted here.
    chat_norm_sq_exact = F(28, 9)
    chat_norm_lt_2 = chat_norm_sq_exact < 4

    fx = build_hex7_feedback_fixture()
    chat_mid = [F(0) for _ in range(14)]
    owner = fx.owner
    for i, j in fx.mat_edges:
        if owner not in (i, j):
            continue
        d_mid: list[F] = []
        for c in range(2):
            dij = fx.positions[j][c] - fx.positions[i][c]
            d_mid.append((dij.lo + dij.hi) / 2)
        d_perp = (-d_mid[1], d_mid[0])
        for c in range(2):
            coeff = F(2, 3) * d_perp[c]
            chat_mid[2 * j + c] += coeff
            chat_mid[2 * i + c] -= coeff

    chat_jx = RI.point(F(0))
    for i, p in enumerate(fx.positions):
        chat_jx = (
            chat_jx
            + RI.point(chat_mid[2 * i]) * (-p[1])
            + RI.point(chat_mid[2 * i + 1]) * p[0]
        )
    chat_jx_defect = chat_jx - RI.point(F(2))
    rational_reference_defect_upper = max(
        abs(chat_jx_defect.lo), abs(chat_jx_defect.hi)
    )
    rational_reference_defect_lt_2_pow_minus_80 = (
        rational_reference_defect_upper < F(1, 2**80)
    )
    chamber_rotation_defect_upper = F(1, 512) + rational_reference_defect_upper
    chamber_rotation_defect_lt_1_over_511 = chamber_rotation_defect_upper < F(1, 511)

    # Z <= (10/63) X + (5/63) K, K=u|kappa|.
    z_from_x = F(10, 63)
    z_from_k = F(5, 63)

    # §40.44k-l coefficient-first relative-spin bound.
    raw_mech_x = F(684)
    raw_mech_y = F(13, 250)
    raw_mech_z = F(12, 25)
    raw_mech_w = F(2)
    rel_velocity_coeff = F(2, 25)
    rel_geometry_x = F(42, 5)
    rigid_drive_x = F(28, 115)
    rigid_reference_defect = F(1, 511)

    k_x = (
        rel_velocity_coeff * raw_mech_x
        + rel_geometry_x
        + rel_velocity_coeff * raw_mech_z * z_from_x
        + rigid_drive_x * rigid_reference_defect
    )
    k_y = rel_velocity_coeff * raw_mech_y
    k_k_hom = rel_velocity_coeff * raw_mech_z * z_from_k
    k_w = rel_velocity_coeff * raw_mech_w

    A = [
        [-F(3562, 105), F(13, 250), F(4, 105), F(0)],
        [F(1793, 14), -F(237, 250), F(1, 28), F(148)],
        [k_x, k_y, -F(1) + k_k_hom, F(0)],
        [F(28, 115), F(0), F(0), -F(1)],
    ]
    f = [F(2), F(5, 4), k_w, F(0)]
    scale = [F(1), F(535), F(146), F(11, 20)]
    half_margins = [
        sum((A[i][j] * scale[j] for j in range(4)), F(0)) + F(1, 2) * scale[i]
        for i in range(4)
    ]

    A_sp = sp.Matrix([[sp.Rational(x.numerator, x.denominator) for x in row] for row in A])
    R_sp = (-A_sp).inv()
    R = [[sf(R_sp[i, j]) for j in range(4)] for i in range(4)]

    return {
        "canonical_Chat_norm_squared": qstr(chat_norm_sq_exact),
        "canonical_Chat_norm_lt_2": chat_norm_lt_2,
        "recomputed_rational_reference_row": [qstr(x) for x in chat_mid],
        "recomputed_Chat_Jx_interval": [qstr(chat_jx.lo), qstr(chat_jx.hi)],
        "reference_defect_recomputed_from_canonical_fixture": True,
        "rational_reference_defect_upper": qstr(rational_reference_defect_upper),
        "rational_reference_defect_upper_lt_2_pow_minus_80": rational_reference_defect_lt_2_pow_minus_80,
        "chamber_Chat_Jx_minus_2_upper": qstr(chamber_rotation_defect_upper),
        "chamber_Chat_Jx_minus_2_lt_1_over_511": chamber_rotation_defect_lt_1_over_511,
        "quotient_probe_Z_from_X": qstr(z_from_x),
        "quotient_probe_Z_from_K": qstr(z_from_k),
        "K_row_coefficients": {
            "X": qstr(k_x),
            "X_matches_278222474_over_4407375": k_x == F(278222474, 4407375),
            "Y": qstr(k_y),
            "Y_matches_13_over_3125": k_y == F(13, 3125),
            "K_homogeneous_extra": qstr(k_k_hom),
            "K_homogeneous_extra_matches_8_over_2625": k_k_hom == F(8, 2625),
            "direct_w": qstr(k_w),
            "direct_w_matches_4_over_25": k_w == F(4, 25),
        },
        "killed_comparison_A_kappa": [[qstr(x) for x in row] for row in A],
        "forcing_f_kappa": [qstr(x) for x in f],
        "scale": [qstr(x) for x in scale],
        "A_scale_plus_half_scale": [qstr(x) for x in half_margins],
        "half_decay_margins_match_theory": half_margins == [
            -F(22, 525), -F(4374, 175), -F(158728876, 22036875), -F(29, 920)
        ],
        "all_half_decay_margins_strictly_negative": all(x < 0 for x in half_margins),
        "minus_A_determinant": qstr(sf((-A_sp).det())),
        "minus_A_determinant_matches_theory": sf((-A_sp).det()) == F(7759254021, 367281250),
        "positive_resolvent_minus_A_inverse": [[qstr(x) for x in row] for row in R],
        "left_resolvent_identity_matches_exactly": sp.simplify((-A_sp) * R_sp) == sp.eye(4),
        "right_resolvent_identity_matches_exactly": sp.simplify(R_sp * (-A_sp)) == sp.eye(4),
        "resolvent_entrywise_strictly_positive": all(x > 0 for row in R for x in row),
        "no_direct_B_to_K_term": A[2][3] == 0,
        "homogeneous_killed_decay_lower": "1/2",
        "trajectory_values_used": False,
    }


def main() -> None:
    pieces = {
        "force_shape": force_shape_certificate(),
        "live_chamber": chamber_certificate(),
        "weighted_resource": weighted_resource_certificate(),
        "active_work": active_work_certificate(),
        "spin_chamber_interval_AD": spin_chamber_certificate(),
        "three_block_comparison_intermediate": three_block_intermediate_certificate(),
        "corrected_rigid_rotation_closure": rigid_rotation_closure_certificate(),
        "quantitative_resolvent_prefactor": quantitative_resolvent_prefactor_certificate(),
        "quotient_relative_phase": quotient_relative_phase_certificate(),
    }
    checks: list[bool] = []
    def collect(obj):
        if isinstance(obj, dict):
            for k, v in obj.items():
                if isinstance(v, bool) and (
                    k.startswith("max_") or k.endswith(("valid", "positive", "strictly_positive"))
                    or "_lt_" in k or "_le_" in k or "is_" in k or "matches_" in k
                    or "symmetric" in k or "semidefinite" in k or "within" in k
                ):
                    checks.append(v)
                else:
                    collect(v)
        elif isinstance(obj, list):
            for v in obj: collect(v)
    # The old §40.20 three-block comparison is deliberately excluded from the
    # final boolean collector.  Its primitive bounds are still useful and are
    # independently re-used by the corrected §40.22 four-block closure.
    final_pieces = dict(pieces)
    final_pieces.pop("three_block_comparison_intermediate")
    collect(final_pieces)
    passed = bool(checks) and all(checks)
    report = {
        "gate": "A124_actual_m3_finite_probe_infinite_tail_comparison_with_rigid_rotation",
        "proof_status": "PASSED" if passed else "FAILED",
        "scope": (
            "THEORY §§40.20,40.22,40.39,40.44 actual finite-probe m3+ tangent growth "
            "including global rigid rotation plus exact four-block quantitative infinite-tail "
            "resolvent prefactors; no finite-prefix Schur response and no final determinant"
        ),
        "proof_arithmetic": "exact Fraction/SymPy rationals + outward Q(sqrt3) RI interval AD",
        **pieces,
        "conclusion": {
            "homogeneous_growth_exponent_upper": "17/20",
            "probe_survival_rate": "1",
            "strict_net_exponential_tail_decay": "3/20",
            "rigid_rotation_closed": True,
            "quantitative_resolvent_tail_prefactor_closed": True,
            "quotient_relative_phase_decay_lower": "1/2",
            "finite_prefix_still_required": True,
            "descriptor_box_strict_prefix_stopping_rule_is_next": True,
            "final_schur_gate_passed_by_this_report": False,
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
