"""Validated read-only A124 nonstationary lifetime response certificate.

This module implements THEORY.md §§27--28.10 for the frozen D4 fixture.  It is
not a morphology simulator and it never updates persistent structure.  The
proof layer interprets model IEEE-754 constants as their exact binary rational
values, propagates rational centres, and attaches analytic error radii.

Only proof controls (time partition, rational centre precision, Taylor order)
may change.  No physical phenotype parameter is scanned or tuned here.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from fractions import Fraction
from math import isqrt
from pathlib import Path
from typing import Iterable, Sequence

from brain3.local_structure import LocalStructureConfig
from brain3.material_world import MaterialWorldConfig
from brain3.mechanochemistry import CohesiveBondConfig
from brain3.spatial_resource import SpatialResourceConfig


Q = Fraction
QVector = list[Q]
QMatrix = list[list[Q]]


def qf(value: float) -> Q:
    """Interpret one Python/IEEE-754 float as its exact binary rational."""
    return Q.from_float(float(value))


def qceil(x: Q) -> int:
    return -((-x.numerator) // x.denominator)


def sqrt_bounds(x: Q, *, bits: int = 160) -> tuple[Q, Q]:
    """Return dyadic rational lower/upper bounds for sqrt(x)."""
    if x < 0:
        raise ValueError("sqrt requires non-negative rational")
    if x == 0:
        return Q(0), Q(0)
    scale = 1 << int(bits)
    n = x.numerator
    d = x.denominator
    # floor(sqrt(n/d) * scale)
    target_floor = (n * scale * scale) // d
    lo_i = isqrt(target_floor)
    while (lo_i + 1) * (lo_i + 1) * d <= n * scale * scale:
        lo_i += 1
    while lo_i * lo_i * d > n * scale * scale:
        lo_i -= 1
    hi_i = lo_i
    if hi_i * hi_i * d < n * scale * scale:
        hi_i += 1
    return Q(lo_i, scale), Q(hi_i, scale)


def sqrt_upper(x: Q, *, bits: int = 160) -> Q:
    return sqrt_bounds(x, bits=bits)[1]


def sqrt_lower(x: Q, *, bits: int = 160) -> Q:
    return sqrt_bounds(x, bits=bits)[0]


def dyadic_round(x: Q, *, bits: int) -> tuple[Q, Q]:
    """Nearest dyadic centre and exact absolute rounding error."""
    scale = 1 << int(bits)
    sign = -1 if x < 0 else 1
    a = abs(x)
    q, r = divmod(a.numerator * scale, a.denominator)
    if 2 * r >= a.denominator:
        q += 1
    centre = Q(sign * q, scale)
    return centre, abs(x - centre)


def vec_l1(v: Sequence[Q]) -> Q:
    return sum((abs(x) for x in v), Q(0))


def vec_l2_upper(v: Sequence[Q], *, bits: int = 160) -> Q:
    return sqrt_upper(sum((x * x for x in v), Q(0)), bits=bits)


def zeros(rows: int, cols: int) -> QMatrix:
    return [[Q(0) for _ in range(cols)] for _ in range(rows)]


def eye(n: int) -> QMatrix:
    out = zeros(n, n)
    for i in range(n):
        out[i][i] = Q(1)
    return out


def mat_vec(a: QMatrix, x: Sequence[Q]) -> QVector:
    return [sum((aij * xj for aij, xj in zip(row, x, strict=True)), Q(0)) for row in a]


def mat_mul(a: QMatrix, b: QMatrix) -> QMatrix:
    if not a or not b:
        return []
    bt = list(zip(*b, strict=True))
    return [
        [sum((x * y for x, y in zip(row, col, strict=True)), Q(0)) for col in bt]
        for row in a
    ]


def mat_add(a: QMatrix, b: QMatrix) -> QMatrix:
    return [
        [x + y for x, y in zip(ar, br, strict=True)]
        for ar, br in zip(a, b, strict=True)
    ]


def mat_scale(a: QMatrix, s: Q) -> QMatrix:
    return [[s * x for x in row] for row in a]


def mat_induced_l1(a: QMatrix) -> Q:
    if not a:
        return Q(0)
    return max(
        sum((abs(a[i][j]) for i in range(len(a))), Q(0))
        for j in range(len(a[0]))
    )


def mat_frobenius_upper(a: QMatrix, *, bits: int = 160) -> Q:
    return sqrt_upper(
        sum((x * x for row in a for x in row), Q(0)), bits=bits
    )


def mat_1_to_2_upper(a: QMatrix, *, bits: int = 160) -> Q:
    """Upper bound for operator l1(input) -> l2(output)."""
    if not a:
        return Q(0)
    return max(
        sqrt_upper(sum((a[i][j] * a[i][j] for i in range(len(a))), Q(0)), bits=bits)
        for j in range(len(a[0]))
    )


def mat_2_to_1_upper(a: QMatrix, *, bits: int = 160) -> Q:
    """Upper bound for operator l2(input) -> l1(output)."""
    if not a:
        return Q(0)
    rows = len(a)
    return sqrt_upper(Q(rows), bits=bits) * mat_frobenius_upper(a, bits=bits)


def exp_series_tail_upper(z: Q, degree: int) -> Q:
    """Rigorous upper bound sum_{j>degree} z^j/j! for z>=0."""
    if z < 0:
        raise ValueError("z must be non-negative")
    m = int(degree)
    if m < 0:
        raise ValueError("degree must be non-negative")
    if z == 0:
        return Q(0)
    ratio = z / Q(m + 2)
    if ratio >= 1:
        raise ValueError("degree too small for geometric exponential-tail bound")
    first = z ** (m + 1)
    fact = 1
    for j in range(2, m + 2):
        fact *= j
    first /= fact
    return first / (Q(1) - ratio)


def choose_exp_degree(z: Q, target: Q, *, min_degree: int = 0) -> int:
    """Choose degree using only the analytic positive-series tail bound."""
    if target <= 0:
        raise ValueError("target must be positive")
    m = max(int(min_degree), max(0, qceil(z) - 1))
    while True:
        if z / Q(m + 2) < 1 and exp_series_tail_upper(z, m) <= target:
            return m
        m += 1


def exp_neg_interval(x: Q, *, bits: int = 140) -> tuple[Q, Q]:
    """Rigorous rational interval for exp(-x), x>=0.

    Scale x until <=1/2, use the alternating Taylor bracket, then repeatedly
    square the positive interval.  All endpoint arithmetic is exact rational.
    """
    if x < 0:
        raise ValueError("x must be non-negative")
    if x == 0:
        return Q(1), Q(1)
    s = 0
    y = x
    while y > Q(1, 2):
        y /= 2
        s += 1
    target = Q(1, 1 << (int(bits) + s + 4))
    total = Q(1)
    term = Q(1)
    lo = Q(0)
    hi = Q(1)
    k = 0
    while True:
        k += 1
        term *= -y / Q(k)
        total += term
        if k % 2:
            lo = total
        else:
            hi = total
        if lo > 0 and hi - lo <= target:
            break
        if k > 10000:
            raise RuntimeError("exp(-x) alternating enclosure failed to converge")
    for _ in range(s):
        lo, hi = lo * lo, hi * hi
    return lo, hi


def exp_pos_upper(x: Q, *, bits: int = 140) -> Q:
    """Rigorous rational upper bound for exp(x), x>=0."""
    if x < 0:
        raise ValueError("x must be non-negative")
    target = Q(1, 1 << int(bits))
    degree = choose_exp_degree(x, target)
    total = Q(1)
    term = Q(1)
    for j in range(1, degree + 1):
        term *= x / Q(j)
        total += term
    return total + exp_series_tail_upper(x, degree)


def phi_fraction(e: Q, e_half: Q) -> Q:
    """Proof-centre resource fraction; centre is projected to e>=0 only.

    Projection is used only to choose a numerical centre.  Since the exact
    physical baseline has e>=0, projection onto [0,infinity) cannot increase
    the distance to the exact e; the existing baseline radius remains valid.
    """
    ep = max(Q(0), e)
    return ep / (ep + e_half)


def compact_kernel_sq(distance_sq: Q, cutoff_sq: Q) -> Q:
    if distance_sq >= cutoff_sq:
        return Q(0)
    u = Q(1) - distance_sq / cutoff_sq
    return u * u


def compact_kernel_grad_first(
    a: tuple[Q, Q], b: tuple[Q, Q], cutoff_sq: Q
) -> tuple[Q, Q]:
    """Gradient wrt first point a of W(|a-b|^2)."""
    dx = a[0] - b[0]
    dy = a[1] - b[1]
    s = dx * dx + dy * dy
    if s >= cutoff_sq:
        return Q(0), Q(0)
    factor = -Q(4) * (Q(1) - s / cutoff_sq) / cutoff_sq
    return factor * dx, factor * dy


@dataclass(frozen=True)
class D4ValidatedFixture:
    n_material: int
    d: int
    n_env: int
    n_y: int
    n_x: int
    n_probe: int
    n_output: int
    positions: tuple[tuple[Q, Q], ...]
    env_positions: tuple[tuple[Q, Q], ...]
    y0: tuple[Q, ...]
    M: QMatrix
    M_x: tuple[QMatrix, ...]
    A_x: QMatrix
    Bx_unit: QMatrix
    C_y: QMatrix
    probe_owner: tuple[int, ...]
    probe_trace: tuple[Q, ...]
    kappa_s: Q
    e_half: Q
    active_scale: Q
    maintenance_rate: Q
    drag: Q
    rho: Q
    basis_offdiag: Q

    @property
    def material_y_start(self) -> int:
        return self.n_env

    @property
    def source_y_index(self) -> int:
        return self.n_y - 1


def build_d4_validated_fixture(*, symmetric_resource: bool = False) -> D4ValidatedFixture:
    """Build one exact-rational frozen D4 fixture.

    ``symmetric_resource=False`` is exactly the historical THEORY §28.9
    left/right-gradient fixture.  ``True`` is the separately pre-registered
    THEORY §30 fully-D4-symmetric resource fixture.  Mechanical geometry and
    phenotype are identical in both cases.
    """
    n_material = 5
    d = 2
    n_env = 4
    n_y = n_env + n_material + 1
    n_x = n_material * d
    n_probe = n_material * 3
    n_output = n_material

    positions = (
        (Q(0), Q(0)),
        (Q(1), Q(0)),
        (Q(-1), Q(0)),
        (Q(0), Q(1)),
        (Q(0), Q(-1)),
    )
    env_positions = (
        (Q(-1, 2), Q(-1, 2)),
        (Q(-1, 2), Q(1, 2)),
        (Q(1, 2), Q(1, 2)),
        (Q(1, 2), Q(-1, 2)),
    )

    cohesive_cfg = CohesiveBondConfig()
    world_cfg = MaterialWorldConfig()
    structure_cfg = LocalStructureConfig()
    resource_cfg = SpatialResourceConfig(
        material_volume=1.0,
        environment_diffusion_cutoff=1.25,
        environment_exchange_conductance=0.75,
        environment_exchange_cutoff=1.25,
        material_exchange_conductance=0.5,
        source_rate=0.125,
        loss_rate=0.125,
    )

    r0 = qf(cohesive_cfg.r0)
    delta = qf(cohesive_cfg.delta)
    bond_energy = qf(cohesive_cfg.bond_energy)
    cohesive_cutoff = r0 + delta
    cohesive_cutoff_sq = cohesive_cutoff * cohesive_cutoff
    env_cutoff = qf(resource_cfg.environment_exchange_cutoff)
    env_cutoff_sq = env_cutoff * env_cutoff
    material_volume = qf(resource_cfg.material_volume)
    px = qf(resource_cfg.environment_exchange_conductance)
    pm = qf(resource_cfg.material_exchange_conductance)
    source_rate = qf(resource_cfg.source_rate)
    loss_rate = qf(resource_cfg.loss_rate)
    drag = qf(world_cfg.drag)

    env_vol = [Q(1, 4)] * n_env
    if symmetric_resource:
        y0 = [Q(1, 4)] * n_env + [Q(1)] * n_material + [Q(2)]
        source_weights = (Q(1, 4), Q(1, 4), Q(1, 4), Q(1, 4))
        loss_weights = (Q(1), Q(1), Q(1), Q(1))
    else:
        y0 = [Q(9, 32), Q(9, 32), Q(7, 32), Q(7, 32)] + [Q(1)] * n_material + [Q(2)]
        source_weights = (Q(1, 2), Q(1, 2), Q(0), Q(0))
        loss_weights = (Q(0), Q(0), Q(1), Q(1))

    M = zeros(n_y, n_y)
    M_x = [zeros(n_y, n_y) for _ in range(n_x)]

    # Fixed environment square edges, G=1/4.
    env_edges = ((0, 1), (1, 2), (2, 3), (3, 0))
    g_edge = Q(1, 4)
    for a, b in env_edges:
        M[a][a] -= g_edge / env_vol[a]
        M[a][b] += g_edge / env_vol[b]
        M[b][a] += g_edge / env_vol[a]
        M[b][b] -= g_edge / env_vol[b]

    # Environment <-> material exchange and its position derivatives.
    for a, ya in enumerate(env_positions):
        for i, xi in enumerate(positions):
            dx = ya[0] - xi[0]
            dy = ya[1] - xi[1]
            s = dx * dx + dy * dy
            w = compact_kernel_sq(s, env_cutoff_sq)
            if w == 0:
                continue
            yi = n_env + i
            ccoef = px * w
            ecoef = px * env_vol[a] * w / material_volume
            M[a][a] -= ccoef
            M[a][yi] += ecoef
            M[yi][a] += ccoef
            M[yi][yi] -= ecoef

            # derivative wrt material position = negative derivative wrt env point
            gx_first, gy_first = compact_kernel_grad_first(ya, xi, env_cutoff_sq)
            grad_material = (-gx_first, -gy_first)
            for c, dw in enumerate(grad_material):
                kidx = i * d + c
                dc = px * dw
                de = px * env_vol[a] * dw / material_volume
                Mk = M_x[kidx]
                Mk[a][a] -= dc
                Mk[a][yi] += de
                Mk[yi][a] += dc
                Mk[yi][yi] -= de

    # Material internal diffusion and derivatives.
    for i in range(n_material):
        for j in range(i + 1, n_material):
            xi, xj = positions[i], positions[j]
            dx = xi[0] - xj[0]
            dy = xi[1] - xj[1]
            s = dx * dx + dy * dy
            w = compact_kernel_sq(s, cohesive_cutoff_sq)
            if w == 0:
                continue
            yi, yj = n_env + i, n_env + j
            coef = pm * w / material_volume
            M[yi][yi] -= coef
            M[yi][yj] += coef
            M[yj][yi] += coef
            M[yj][yj] -= coef

            gx, gy = compact_kernel_grad_first(xi, xj, cohesive_cutoff_sq)
            for c, dw_i in enumerate((gx, gy)):
                dw_j = -dw_i
                for owner, dw in ((i, dw_i), (j, dw_j)):
                    Mk = M_x[owner * d + c]
                    dc = pm * dw / material_volume
                    Mk[yi][yi] -= dc
                    Mk[yi][yj] += dc
                    Mk[yj][yi] += dc
                    Mk[yj][yj] -= dc

    # Finite source weights are frozen by the selected THEORY fixture.
    source_index = n_y - 1
    for a, weight in enumerate(source_weights):
        M[a][source_index] += source_rate * weight
    M[source_index][source_index] -= source_rate

    # Real outflow weights are likewise fixture data, not a proof control.
    for a, weight in enumerate(loss_weights):
        M[a][a] -= loss_rate * weight

    # Exact equilibrium cohesive Hessian, then A_x=-(1/drag)H.
    H = zeros(n_x, n_x)
    stiffness = Q(6) * bond_energy / (delta * delta)
    active_kernel_values: dict[tuple[int, int], tuple[Q, Q, Q]] = {}
    for i in range(n_material):
        for j in range(i + 1, n_material):
            xi, xj = positions[i], positions[j]
            dx = xj[0] - xi[0]
            dy = xj[1] - xi[1]
            s = dx * dx + dy * dy
            if s >= cohesive_cutoff_sq:
                continue
            # In this fixture every active pair has exact distance r0=1.
            if s != r0 * r0:
                raise AssertionError("D4 cohesive edge is not exactly at r0")
            nx, ny = dx / r0, dy / r0
            active_kernel_values[(i, j)] = (compact_kernel_sq(s, cohesive_cutoff_sq), nx, ny)
            nn = ((nx * nx, nx * ny), (ny * nx, ny * ny))
            for a in range(d):
                for b in range(d):
                    val = stiffness * nn[a][b]
                    ia, ib = i * d + a, i * d + b
                    ja, jb = j * d + a, j * d + b
                    H[ia][ib] += val
                    H[ja][jb] += val
                    H[ia][jb] -= val
                    H[ja][ib] -= val
    A_x = mat_scale(H, -Q(1) / drag)

    # Actual runtime symmetric basis: xx, yy, then off-diagonal float 1/sqrt(2).
    s_off = qf(2.0 ** -0.5)
    basis = (
        ((Q(1), Q(0)), (Q(0), Q(0))),
        ((Q(0), Q(0)), (Q(0), Q(1))),
        ((Q(0), s_off), (s_off, Q(0))),
    )
    probe_owner: list[int] = []
    probe_trace: list[Q] = []
    for i in range(n_material):
        for E in basis:
            probe_owner.append(i)
            probe_trace.append(E[0][0] + E[1][1])

    Bx_unit = zeros(n_x, n_probe)
    active_scale = qf(structure_cfg.active_force_scale)
    for (i, j), (w, nx, ny) in active_kernel_values.items():
        nvec = (nx, ny)
        for owner in (i, j):
            for alpha, E in enumerate(basis):
                proj = (
                    nx * (E[0][0] * nx + E[0][1] * ny)
                    + ny * (E[1][0] * nx + E[1][1] * ny)
                )
                if proj == 0:
                    continue
                col = owner * 3 + alpha
                amp = active_scale * w * proj / drag
                for c in range(d):
                    Bx_unit[i * d + c][col] += amp * nvec[c]
                    Bx_unit[j * d + c][col] -= amp * nvec[c]

    C_y = [row[:] for row in M[n_env : n_env + n_material]]

    return D4ValidatedFixture(
        n_material=n_material,
        d=d,
        n_env=n_env,
        n_y=n_y,
        n_x=n_x,
        n_probe=n_probe,
        n_output=n_output,
        positions=positions,
        env_positions=env_positions,
        y0=tuple(y0),
        M=M,
        M_x=tuple(M_x),
        A_x=A_x,
        Bx_unit=Bx_unit,
        C_y=C_y,
        probe_owner=tuple(probe_owner),
        probe_trace=tuple(probe_trace),
        kappa_s=qf(structure_cfg.kappa_s),
        e_half=qf(structure_cfg.e_half),
        active_scale=active_scale,
        maintenance_rate=qf(structure_cfg.maintenance_rate),
        drag=drag,
        rho=Q(1) / qf(structure_cfg.probe_mean_lifetime),
        basis_offdiag=s_off,
    )


def build_d4_symmetric_validated_fixture() -> D4ValidatedFixture:
    """Exact THEORY §30 D4-symmetric resource fixture."""
    return build_d4_validated_fixture(symmetric_resource=True)


@dataclass(frozen=True)
class GlobalBounds:
    E0: Q
    m1: Q
    ax2: Q
    kM: Q
    kR: Q
    cy: Q
    k: Q
    cx: Q
    LA: Q
    C_bound: Q


@dataclass(frozen=True)
class ColumnBounds:
    column: int
    owner: int
    basis_index: int
    trace: Q
    kF: Q
    kP: Q
    kD: Q
    q: Q
    by: Q
    d0: Q
    Lb: Q
    a0: Q
    a1: Q
    a2: Q


@dataclass(frozen=True)
class LinearProbeBounds:
    """Bounds for a proof-only linear combination of local probe directions."""

    label: str
    owner: int
    trace: Q
    bx_unit: tuple[Q, ...]
    kF: Q
    kP: Q
    kD: Q
    q: Q
    by: Q
    d0: Q
    Lb: Q
    a0: Q
    a1: Q
    a2: Q


ProbeBounds = ColumnBounds | LinearProbeBounds


def build_global_bounds(fx: D4ValidatedFixture, *, sqrt_bits: int = 160) -> GlobalBounds:
    E0 = vec_l1(fx.y0)
    m1 = mat_induced_l1(fx.M)
    ax2 = mat_frobenius_upper(fx.A_x, bits=sqrt_bits)

    mk_norms = [mat_induced_l1(Mk) for Mk in fx.M_x]
    kM = sqrt_upper(sum((v * v for v in mk_norms), Q(0)), bits=sqrt_bits)

    rk_norms: list[Q] = []
    for Mk in fx.M_x:
        selected = [row[:] for row in Mk[fx.n_env : fx.n_env + fx.n_material]]
        rk_norms.append(mat_1_to_2_upper(selected, bits=sqrt_bits))
    kR = sqrt_upper(sum((v * v for v in rk_norms), Q(0)), bits=sqrt_bits)

    cy = mat_1_to_2_upper(fx.C_y, bits=sqrt_bits)
    k = kM * E0
    cx = kR * E0
    rho = fx.rho
    LA = (
        kM * m1 * E0
        + rho * (kR * m1 * E0 + rho * (kR * E0 + cy))
    )
    return GlobalBounds(
        E0=E0,
        m1=m1,
        ax2=ax2,
        kM=kM,
        kR=kR,
        cy=cy,
        k=k,
        cx=cx,
        LA=LA,
        C_bound=cx + cy,
    )


def column_bounds(
    fx: D4ValidatedFixture,
    gb: GlobalBounds,
    column: int,
    *,
    sqrt_bits: int = 160,
) -> ColumnBounds:
    owner = fx.probe_owner[column]
    basis_index = column % 3
    trace = fx.probe_trace[column]
    bx_col = [fx.Bx_unit[r][column] for r in range(fx.n_x)]
    kF = vec_l2_upper(bx_col, bits=sqrt_bits)
    kP = abs(trace)  # one probe coordinate -> one material-resource row
    kD = abs(trace)  # one probe coordinate -> one local-output row
    ca = fx.maintenance_rate
    q = fx.kappa_s * abs(trace)
    by = ca * kP
    d0 = ca * kD
    Lb = (
        (kF + ca * kP) * gb.m1 * gb.E0 / fx.e_half
        + fx.rho * ca * kD * (gb.m1 * gb.E0 / fx.e_half + fx.rho)
    )
    a0 = d0 + gb.cy * q
    a1 = gb.cx * kF + gb.cy * by
    a2 = Q(1, 2) * gb.cy * gb.k * kF
    return ColumnBounds(
        column=column,
        owner=owner,
        basis_index=basis_index,
        trace=trace,
        kF=kF,
        kP=kP,
        kD=kD,
        q=q,
        by=by,
        d0=d0,
        Lb=Lb,
        a0=a0,
        a1=a1,
        a2=a2,
    )


def linear_probe_bounds(
    fx: D4ValidatedFixture,
    gb: GlobalBounds,
    *,
    label: str,
    owner: int,
    trace: Q,
    bx_unit: Sequence[Q],
    sqrt_bits: int = 160,
) -> LinearProbeBounds:
    """Build the same rigorous bounds for an exact proof-space linear probe."""
    if len(bx_unit) != fx.n_x:
        raise ValueError("wrong proof forcing length")
    if not (0 <= owner < fx.n_material):
        raise ValueError("proof owner out of range")
    bx = tuple(Q(x) for x in bx_unit)
    kF = vec_l2_upper(bx, bits=sqrt_bits)
    kP = abs(trace)
    kD = abs(trace)
    ca = fx.maintenance_rate
    q = fx.kappa_s * abs(trace)
    by = ca * kP
    d0 = ca * kD
    Lb = (
        (kF + ca * kP) * gb.m1 * gb.E0 / fx.e_half
        + fx.rho * ca * kD * (gb.m1 * gb.E0 / fx.e_half + fx.rho)
    )
    a0 = d0 + gb.cy * q
    a1 = gb.cx * kF + gb.cy * by
    a2 = Q(1, 2) * gb.cy * gb.k * kF
    return LinearProbeBounds(
        label=str(label),
        owner=int(owner),
        trace=Q(trace),
        bx_unit=bx,
        kF=kF,
        kP=kP,
        kD=kD,
        q=q,
        by=by,
        d0=d0,
        Lb=Lb,
        a0=a0,
        a1=a1,
        a2=a2,
    )


def d4_contrast_bounds(
    fx: D4ValidatedFixture,
    gb: GlobalBounds,
    owner: int,
    sign: int,
    *,
    sqrt_bits: int = 160,
) -> LinearProbeBounds:
    """Exact xx +/- yy proof contrast from THEORY §28.13."""
    if sign not in (-1, 1):
        raise ValueError("contrast sign must be +/-1")
    xx = owner * 3
    yy = xx + 1
    trace = fx.probe_trace[xx] + Q(sign) * fx.probe_trace[yy]
    bx = [
        fx.Bx_unit[r][xx] + Q(sign) * fx.Bx_unit[r][yy]
        for r in range(fx.n_x)
    ]
    return linear_probe_bounds(
        fx,
        gb,
        label=("sum" if sign > 0 else "difference"),
        owner=owner,
        trace=trace,
        bx_unit=bx,
        sqrt_bits=sqrt_bits,
    )


def tail_bound(cb: ProbeBounds, rho: Q, T: Q, *, exp_bits: int = 160) -> Q:
    _, exp_hi = exp_neg_interval(rho * T, bits=exp_bits)
    poly = (
        cb.a0
        + cb.a1 * (T + Q(1) / rho)
        + cb.a2 * (T * T + Q(2) * T / rho + Q(2) / (rho * rho))
    )
    return exp_hi * poly


def true_v_bound(cb: ProbeBounds, gb: GlobalBounds, rho: Q, t: Q) -> Q:
    xx = cb.kF * t
    yy = cb.q + cb.by * t + Q(1, 2) * gb.k * cb.kF * t * t
    hh = rho * (
        cb.a0 * t
        + Q(1, 2) * cb.a1 * t * t
        + Q(1, 3) * cb.a2 * t * t * t
    )
    return xx + yy + hh


def segment_resource_bounds(
    fx: D4ValidatedFixture,
    gb: GlobalBounds,
    y_start_centre: Sequence[Q],
    y_start_radius: Q,
) -> tuple[Q, Q]:
    """Rigorous resource amount/rate bounds on one forward segment.

    For exact ``y_s`` in the certified start ball,

        y(t)     = exp(M(t-t_s)) y_s,
        y_dot(t) = exp(M(t-t_s)) M y_s.

    The positive resource semigroup is l1-contractive.  Therefore the bounds
    below hold on the *whole* following segment, not only at its midpoint.
    This is much tighter than repeatedly using ``||M||_1 ||y(0)||_1``.
    """
    amount_bound = vec_l1(y_start_centre) + y_start_radius
    rate_centre = mat_vec(fx.M, y_start_centre)
    rate_bound = vec_l1(rate_centre) + gb.m1 * y_start_radius
    return amount_bound, rate_bound


def segment_lipschitz_A(
    fx: D4ValidatedFixture,
    gb: GlobalBounds,
    rate_bound: Q,
    cx_tube_bound: Q,
) -> Q:
    """Strict time-Lipschitz bound for Abar on one resource segment."""
    rho = fx.rho
    return (
        gb.kM * rate_bound
        + rho * (
            gb.kR * rate_bound
            + rho * (cx_tube_bound + gb.cy)
        )
    )


def segment_lipschitz_b(
    fx: D4ValidatedFixture,
    cb: ProbeBounds,
    rate_bound: Q,
) -> Q:
    """Strict time-Lipschitz bound for one bbar probe column."""
    ca = fx.maintenance_rate
    rho = fx.rho
    return (
        (cb.kF + ca * cb.kP) * rate_bound / fx.e_half
        + rho * ca * cb.kD * (rate_bound / fx.e_half + rho)
    )


def segment_true_v_tube_bound(
    fx: D4ValidatedFixture,
    gb: GlobalBounds,
    cb: ProbeBounds,
    v_start_centre: Sequence[Q],
    v_start_radius: Q,
    ay_tube_bound: Q,
    cx_tube_bound: Q,
    h: Q,
    *,
    sqrt_bits: int = 160,
) -> Q:
    """Bound the exact tangent+credit state everywhere on one segment.

    The triangular physical structure is used directly: stable mechanical
    and resource diagonal blocks are contractive, while only x->y and
    (x,y)->H couplings can grow the norm.  This avoids a global-in-time
    polynomial bound that forgets the already-certified state at the segment
    entrance.
    """
    n_state = fx.n_x + fx.n_y
    x0 = vec_l2_upper(v_start_centre[: fx.n_x], bits=sqrt_bits) + v_start_radius
    y0 = vec_l1(v_start_centre[fx.n_x : n_state]) + v_start_radius
    h0 = vec_l2_upper(v_start_centre[n_state:], bits=sqrt_bits) + v_start_radius

    by = cb.by
    d0 = cb.d0
    kf = cb.kF
    rho = fx.rho

    xh = x0 + kf * h
    yh = (
        y0
        + (ay_tube_bound * x0 + by) * h
        + Q(1, 2) * ay_tube_bound * kf * h * h
    )
    hh = h0 + rho * (
        d0 * h
        + cx_tube_bound * (x0 * h + Q(1, 2) * kf * h * h)
        + gb.cy
        * (
            y0 * h
            + Q(1, 2) * (ay_tube_bound * x0 + by) * h * h
            + Q(1, 6) * ay_tube_bound * kf * h * h * h
        )
    )
    return xh + yh + hh


def centre_coupling_bounds(
    fx: D4ValidatedFixture,
    A_state: QMatrix,
    C: QMatrix,
    *,
    sqrt_bits: int = 160,
) -> tuple[Q, Q]:
    """Strict norms of the *actual frozen centre* x->y and x->output blocks."""
    A_yx = [row[: fx.n_x] for row in A_state[fx.n_x :]]
    C_x = [row[: fx.n_x] for row in C]
    ay = mat_2_to_1_upper(A_yx, bits=sqrt_bits)
    cx = mat_frobenius_upper(C_x, bits=sqrt_bits)
    return ay, cx


def assemble_coefficients(
    fx: D4ValidatedFixture,
    y_centre: Sequence[Q],
    weight_centre: Q,
) -> tuple[QMatrix, list[QVector], list[QVector], QMatrix, QMatrix]:
    """Return Abar plus per-column bbar, Q columns, and A/C diagnostic blocks."""
    if len(y_centre) != fx.n_y:
        raise ValueError("wrong resource-state length")

    A_yx = zeros(fx.n_y, fx.n_x)
    for k, Mk in enumerate(fx.M_x):
        col = mat_vec(Mk, y_centre)
        for r, value in enumerate(col):
            A_yx[r][k] = value

    n_state = fx.n_x + fx.n_y
    A_state = zeros(n_state, n_state)
    for i in range(fx.n_x):
        for j in range(fx.n_x):
            A_state[i][j] = fx.A_x[i][j]
    for i in range(fx.n_y):
        for j in range(fx.n_x):
            A_state[fx.n_x + i][j] = A_yx[i][j]
        for j in range(fx.n_y):
            A_state[fx.n_x + i][fx.n_x + j] = fx.M[i][j]

    C_x = [row[:] for row in A_yx[fx.n_env : fx.n_env + fx.n_material]]
    C = zeros(fx.n_output, n_state)
    for i in range(fx.n_output):
        for j in range(fx.n_x):
            C[i][j] = C_x[i][j]
        for j in range(fx.n_y):
            C[i][fx.n_x + j] = fx.C_y[i][j]

    n_v = n_state + fx.n_output
    Abar = zeros(n_v, n_v)
    for i in range(n_state):
        for j in range(n_state):
            Abar[i][j] = A_state[i][j]
    for i in range(fx.n_output):
        for j in range(n_state):
            Abar[n_state + i][j] = weight_centre * C[i][j]

    b_columns: list[QVector] = []
    q_columns: list[QVector] = []
    ca = fx.maintenance_rate
    for col in range(fx.n_probe):
        owner = fx.probe_owner[col]
        trace = fx.probe_trace[col]
        e_index = fx.n_env + owner
        phi = phi_fraction(y_centre[e_index], fx.e_half)

        Bx = [phi * fx.Bx_unit[r][col] for r in range(fx.n_x)]
        By = [Q(0) for _ in range(fx.n_y)]
        By[e_index] = -ca * phi * trace
        D = [Q(0) for _ in range(fx.n_output)]
        D[owner] = -ca * phi * trace
        b_columns.append(Bx + By + [weight_centre * x for x in D])

        Qcol = [Q(0) for _ in range(n_state)]
        Qcol[fx.n_x + e_index] = -fx.kappa_s * trace
        q_columns.append(Qcol + [Q(0) for _ in range(fx.n_output)])

    return Abar, b_columns, q_columns, A_state, C


def assemble_linear_probe(
    fx: D4ValidatedFixture,
    cb: LinearProbeBounds,
    y_centre: Sequence[Q],
    weight_centre: Q,
) -> tuple[QVector, QVector]:
    """Exact b/Q vectors for one proof-only local linear probe."""
    if len(y_centre) != fx.n_y:
        raise ValueError("wrong resource-state length")
    n_state = fx.n_x + fx.n_y
    e_index = fx.n_env + cb.owner
    phi = phi_fraction(y_centre[e_index], fx.e_half)

    Bx = [phi * value for value in cb.bx_unit]
    By = [Q(0) for _ in range(fx.n_y)]
    By[e_index] = -fx.maintenance_rate * phi * cb.trace
    D = [Q(0) for _ in range(fx.n_output)]
    D[cb.owner] = -fx.maintenance_rate * phi * cb.trace
    b = Bx + By + [weight_centre * x for x in D]

    q = [Q(0) for _ in range(n_state + fx.n_output)]
    q[fx.n_x + e_index] = -fx.kappa_s * cb.trace
    return b, q


def to_sparse_rows(a: QMatrix) -> list[dict[int, Q]]:
    return [
        {j: x for j, x in enumerate(row) if x != 0}
        for row in a
    ]


def sparse_mat_vec(rows: Sequence[dict[int, Q]], x: Sequence[Q]) -> QVector:
    return [sum((value * x[j] for j, value in row.items()), Q(0)) for row in rows]


def v_norm_upper(v: Sequence[Q], fx: D4ValidatedFixture, *, bits: int = 160) -> Q:
    n_state = fx.n_x + fx.n_y
    if len(v) != n_state + fx.n_output:
        raise ValueError("wrong V length")
    x_part = v[: fx.n_x]
    y_part = v[fx.n_x : n_state]
    h_part = v[n_state:]
    return (
        vec_l2_upper(x_part, bits=bits)
        + vec_l1(y_part)
        + vec_l2_upper(h_part, bits=bits)
    )


def round_v_dyadic(
    v: Sequence[Q], fx: D4ValidatedFixture, *, bits: int, sqrt_bits: int = 160
) -> tuple[QVector, Q]:
    rounded: QVector = []
    diff: QVector = []
    for x in v:
        c, e = dyadic_round(x, bits=bits)
        rounded.append(c)
        diff.append(e)
    return rounded, v_norm_upper(diff, fx, bits=sqrt_bits)


def round_y_dyadic(y: Sequence[Q], *, bits: int) -> tuple[QVector, Q]:
    rounded: QVector = []
    err = Q(0)
    for x in y:
        c, e = dyadic_round(x, bits=bits)
        rounded.append(c)
        err += e
    return rounded, err


def linear_taylor_action(
    A_rows: Sequence[dict[int, Q]],
    v: Sequence[Q],
    h: Q,
    degree: int,
) -> QVector:
    total = list(v)
    term = list(v)
    for j in range(1, degree + 1):
        Av = sparse_mat_vec(A_rows, term)
        factor = h / Q(j)
        term = [factor * x for x in Av]
        total = [a + b for a, b in zip(total, term, strict=True)]
    return total


def affine_taylor_action(
    Abar_rows: Sequence[dict[int, Q]],
    b: Sequence[Q],
    v: Sequence[Q],
    h: Q,
    degree: int,
    *,
    active_indices: Sequence[int] | None = None,
) -> QVector:
    """Exact rational Taylor centre of exp(h [[A,b],[0,0]]) [v;1]."""
    total = list(v)
    term_v = list(v)
    term_c = Q(1)
    active = None if active_indices is None else frozenset(active_indices)
    for j in range(1, degree + 1):
        if active is None:
            Av = sparse_mat_vec(Abar_rows, term_v)
            if term_c != 0:
                Av = [x + term_c * bi for x, bi in zip(Av, b, strict=True)]
        else:
            Av = [Q(0) for _ in term_v]
            for r in active:
                row = Abar_rows[r]
                value = sum(
                    (coef * term_v[c] for c, coef in row.items() if c in active),
                    Q(0),
                )
                if term_c != 0:
                    value += term_c * b[r]
                Av[r] = value
        factor = h / Q(j)
        if active is None:
            term_v = [factor * x for x in Av]
        else:
            term_v = [
                factor * x if r in active else Q(0)
                for r, x in enumerate(Av)
            ]
        term_c = Q(0)
        if active is None:
            total = [a + bval for a, bval in zip(total, term_v, strict=True)]
        else:
            for r in active:
                total[r] += term_v[r]
    return total


def _d4_column_causal_indices(
    fx: D4ValidatedFixture,
    cb: ColumnBounds,
) -> tuple[int, ...]:
    """Exact invariant coordinates for one D4 probe column (THEORY §28.12)."""
    n_state = fx.n_x + fx.n_y
    adjacency: list[set[int]] = [set() for _ in range(n_state)]

    for r in range(fx.n_x):
        for c in range(fx.n_x):
            if fx.A_x[r][c] != 0:
                adjacency[c].add(r)
    for r in range(fx.n_y):
        for c in range(fx.n_y):
            if fx.M[r][c] != 0:
                adjacency[fx.n_x + c].add(fx.n_x + r)
    for k in range(fx.n_x):
        for r in range(fx.n_y):
            if any(value != 0 for value in fx.M_x[k][r]):
                adjacency[k].add(fx.n_x + r)

    seeds: set[int] = {
        r for r in range(fx.n_x) if fx.Bx_unit[r][cb.column] != 0
    }
    if cb.trace != 0:
        seeds.add(fx.n_x + fx.n_env + cb.owner)

    reachable = set(seeds)
    frontier = list(seeds)
    while frontier:
        c = frontier.pop()
        for r in adjacency[c]:
            if r not in reachable:
                reachable.add(r)
                frontier.append(r)

    # Only this probe owner's accumulated credit can affect its certificate.
    reachable.add(n_state + cb.owner)
    return tuple(sorted(reachable))


def _d4_linear_probe_causal_indices(
    fx: D4ValidatedFixture,
    cb: LinearProbeBounds,
) -> tuple[int, ...]:
    """Exact invariant coordinates for a proof-only linear probe."""
    n_state = fx.n_x + fx.n_y
    adjacency: list[set[int]] = [set() for _ in range(n_state)]
    for r in range(fx.n_x):
        for c in range(fx.n_x):
            if fx.A_x[r][c] != 0:
                adjacency[c].add(r)
    for r in range(fx.n_y):
        for c in range(fx.n_y):
            if fx.M[r][c] != 0:
                adjacency[fx.n_x + c].add(fx.n_x + r)
    for k in range(fx.n_x):
        for r in range(fx.n_y):
            if any(value != 0 for value in fx.M_x[k][r]):
                adjacency[k].add(fx.n_x + r)

    seeds = {r for r, value in enumerate(cb.bx_unit) if value != 0}
    if cb.trace != 0:
        seeds.add(fx.n_x + fx.n_env + cb.owner)
    reachable = set(seeds)
    frontier = list(seeds)
    while frontier:
        c = frontier.pop()
        for r in adjacency[c]:
            if r not in reachable:
                reachable.add(r)
                frontier.append(r)
    reachable.add(n_state + cb.owner)
    return tuple(sorted(reachable))


@dataclass(frozen=True)
class CertificateControls:
    horizon: Q = Q(20)
    step: Q = Q(1, 4)
    proof_bits: int = 120
    centre_bits: int = 96
    sqrt_bits: int = 160
    numerical_guard_bits: int = 24

    def __post_init__(self) -> None:
        if self.horizon <= 0 or self.step <= 0:
            raise ValueError("horizon/step must be positive")
        if self.horizon / self.step != int(self.horizon / self.step):
            raise ValueError("horizon must be an integer multiple of step")
        if self.proof_bits <= 0 or self.centre_bits <= 0 or self.sqrt_bits <= 0:
            raise ValueError("proof precisions must be positive")
        if self.numerical_guard_bits <= 0:
            raise ValueError("numerical_guard_bits must be positive")


def _step_error_budget(h: Q, controls: CertificateControls) -> Q:
    """Per-step proof-only numerical budget required by THEORY §28.10.

    The budget is O(h^2); it never enters the phenotype or physical equations.
    """
    if h <= 0:
        raise ValueError("proof step must be positive")
    return h * h / Q(1 << controls.numerical_guard_bits)


def _dyadic_bits_for_sum_error(target: Q, n_terms: int, minimum: int) -> int:
    """Choose bits so n_terms * 2^-bits <= target (safe nearest-round bound)."""
    if target <= 0:
        raise ValueError("target must be positive")
    bits = max(1, int(minimum))
    n = max(1, int(n_terms))
    while Q(n, 1 << bits) > target:
        bits += 1
    return bits


def _mixed_operator_upper(a: QMatrix, fx: D4ValidatedFixture, *, bits: int) -> Q:
    """Safe operator bound for the proof mixed norm via the full l1 norm."""
    if not a:
        return Q(0)
    conversion = max(
        Q(1),
        sqrt_upper(Q(fx.n_x), bits=bits),
        sqrt_upper(Q(fx.n_output), bits=bits),
    )
    return conversion * mat_induced_l1(a)


def _round_matrix_dyadic(a: QMatrix, *, bits: int) -> tuple[QMatrix, QMatrix]:
    rounded: QMatrix = []
    diff: QMatrix = []
    for row in a:
        r_row: QVector = []
        d_row: QVector = []
        for x in row:
            c, e = dyadic_round(x, bits=bits)
            r_row.append(c)
            d_row.append(e)
        rounded.append(r_row)
        diff.append(d_row)
    return rounded, diff


def _round_coefficients_with_budget(
    fx: D4ValidatedFixture,
    Abar: QMatrix,
    bcols: Sequence[QVector],
    h: Q,
    controls: CertificateControls,
    *,
    needed_columns: Iterable[int] | None = None,
) -> tuple[QMatrix, list[QVector], Q, list[Q]]:
    """Dyadic proof centres plus exact enclosure radii for frozen coefficients."""
    budget = _step_error_budget(h, controls) / 8
    bits = _dyadic_bits_for_sum_error(
        budget,
        max(1, len(Abar) * len(Abar)),
        controls.centre_bits,
    )
    while True:
        A_round, A_diff = _round_matrix_dyadic(Abar, bits=bits)
        A_radius = _mixed_operator_upper(A_diff, fx, bits=controls.sqrt_bits)
        if A_radius <= budget:
            break
        bits += 8

    needed = None if needed_columns is None else frozenset(int(j) for j in needed_columns)
    b_round: list[QVector] = []
    b_radii: list[Q] = []
    for j, b in enumerate(bcols):
        if needed is not None and j not in needed:
            # This column is mathematically unused (exact zero or mirror-derived).
            # Do not spend proof arithmetic on an enclosure that can never be read.
            b_round.append([Q(0) for _ in b])
            b_radii.append(Q(0))
            continue
        local_bits = _dyadic_bits_for_sum_error(
            budget, max(1, len(b)), controls.centre_bits
        )
        while True:
            rb, err = round_v_dyadic(
                b, fx, bits=local_bits, sqrt_bits=controls.sqrt_bits
            )
            if err <= budget:
                b_round.append(rb)
                b_radii.append(err)
                break
            local_bits += 8
    return A_round, b_round, A_radius, b_radii


@dataclass
class ColumnCertificate:
    centre_coordinate: Q
    finite_radius: Q
    tail_radius: Q

    @property
    def total_radius(self) -> Q:
        return self.finite_radius + self.tail_radius


@dataclass
class MaterialTensorCertificate:
    material: int
    coordinate_centres: tuple[Q, Q, Q]
    coordinate_radii: tuple[Q, Q, Q]
    tensor_xx: Q
    tensor_xy: Q
    tensor_yy: Q
    tensor_radius: Q
    lambda_max_centre_lower: Q
    anisotropy_centre_lower: Q
    positive_margin_lower: Q
    anisotropy_margin_lower: Q

    @property
    def positive_proved(self) -> bool:
        return self.positive_margin_lower > 0

    @property
    def anisotropy_proved(self) -> bool:
        return self.anisotropy_margin_lower > 0


@dataclass
class D4TruthCertificate:
    controls: CertificateControls
    materials: tuple[MaterialTensorCertificate, ...]
    max_baseline_radius: Q
    max_finite_radius: Q
    horizon: Q
    step: Q


@dataclass
class MaterialContrastCertificate:
    material: int
    sum_centre: Q
    sum_radius: Q
    diff_centre: Q
    diff_radius: Q
    anisotropy_lower: Q
    lambda_max_lower: Q

    @property
    def anisotropy_proved(self) -> bool:
        return self.anisotropy_lower > 0

    @property
    def positive_proved(self) -> bool:
        return self.lambda_max_lower > 0

    @property
    def positive_anisotropic_proved(self) -> bool:
        return self.positive_proved and self.anisotropy_proved


@dataclass
class D4ContrastTruthCertificate:
    controls: CertificateControls
    materials: tuple[MaterialContrastCertificate, ...]
    max_baseline_radius: Q
    max_finite_radius: Q
    horizon: Q
    step: Q


@dataclass
class MaterialAnytimeContrastCertificate:
    material: int
    sum_centre: Q
    sum_radius_to_infinity: Q
    diff_centre: Q
    diff_radius_to_infinity: Q
    anisotropy_lower: Q
    lambda_max_lower: Q
    lambda_max_upper: Q

    @property
    def positive_anisotropic_proved(self) -> bool:
        return self.anisotropy_lower > 0 and self.lambda_max_lower > 0

    @property
    def strictly_negative_proved(self) -> bool:
        return self.lambda_max_upper < 0


@dataclass
class D4ContrastAnytimeCertificate:
    controls: CertificateControls
    next_step: int
    time: Q
    materials: tuple[MaterialAnytimeContrastCertificate, ...]
    positive_anisotropic_existence_proved: bool
    all_materials_strictly_negative: bool
    status: str


def _baseline_step(
    fx: D4ValidatedFixture,
    gb: GlobalBounds,
    y_centre: Sequence[Q],
    y_radius: Q,
    h: Q,
    controls: CertificateControls,
) -> tuple[QVector, Q]:
    budget = _step_error_budget(h, controls)
    ynorm = max(Q(1), vec_l1(y_centre))
    target = (budget / 4) / ynorm
    z = gb.m1 * h
    degree = choose_exp_degree(z, target)
    A_rows = to_sparse_rows(fx.M)
    raw = linear_taylor_action(A_rows, y_centre, h, degree)
    trunc = exp_series_tail_upper(z, degree) * vec_l1(y_centre)
    centre_bits = _dyadic_bits_for_sum_error(
        budget / 4, len(raw), controls.centre_bits
    )
    rounded, round_err = round_y_dyadic(raw, bits=centre_bits)
    if trunc > budget / 4 or round_err > budget / 4:
        raise AssertionError("baseline proof numerical budget was not met")
    # Exact resource semigroup is l1-contractive.
    return rounded, y_radius + trunc + round_err


def _weight_midpoint(rho: Q, t: Q, controls: CertificateControls) -> tuple[Q, Q]:
    lo, hi = exp_neg_interval(rho * t, bits=controls.proof_bits)
    lo *= rho
    hi *= rho
    exact_centre = (lo + hi) / 2
    interval_radius = (hi - lo) / 2
    budget = _step_error_budget(controls.step, controls) / 8
    centre_bits = _dyadic_bits_for_sum_error(
        budget, 1, controls.centre_bits
    )
    rounded, projection = dyadic_round(exact_centre, bits=centre_bits)
    return rounded, interval_radius + projection


def _centre_propagator_polynomial(
    gb: GlobalBounds,
    ay_centre_bound: Q,
    cx_centre_bound: Q,
    weight_centre: Q,
    h: Q,
    coefficient_A_radius: Q = Q(0),
) -> tuple[Q, Q]:
    w = abs(weight_centre)
    linear = ay_centre_bound + w * (cx_centre_bound + gb.cy)
    quad = Q(1, 2) * w * gb.cy * ay_centre_bound
    p_h = Q(1) + linear * h + quad * h * h
    psi_h = h + Q(1, 2) * linear * h * h + Q(1, 3) * quad * h * h * h
    if coefficient_A_radius > 0:
        inflation = exp_pos_upper(coefficient_A_radius * h)
        p_h *= inflation
        psi_h *= inflation
    return p_h, psi_h


def _frozen_k_norm_upper(
    fx: D4ValidatedFixture,
    gb: GlobalBounds,
    cb: ProbeBounds,
    ay_centre_bound: Q,
    cx_centre_bound: Q,
    weight_centre: Q,
    coefficient_A_radius: Q = Q(0),
) -> Q:
    w = abs(weight_centre)
    aop = max(
        gb.ax2 + ay_centre_bound + w * cx_centre_bound,
        gb.m1 + w * gb.cy,
    )
    bop = cb.kF + fx.maintenance_rate * cb.kP + w * fx.maintenance_rate * cb.kD
    return max(aop, bop) + coefficient_A_radius


def _one_column_step(
    fx: D4ValidatedFixture,
    gb: GlobalBounds,
    cb: ProbeBounds,
    Abar_rows: Sequence[dict[int, Q]],
    bbar: Sequence[Q],
    v_centre: Sequence[Q],
    v_radius: Q,
    y_mid: Sequence[Q],
    y_mid_radius: Q,
    weight_centre: Q,
    weight_radius: Q,
    segment_rate_bound: Q,
    ay_centre_bound: Q,
    cx_centre_bound: Q,
    coefficient_A_radius: Q,
    coefficient_b_radius: Q,
    active_indices: Sequence[int],
    controls: CertificateControls,
) -> tuple[QVector, Q]:
    h = controls.step
    ca = fx.maintenance_rate

    delta_y_tube = y_mid_radius + Q(1, 2) * h * segment_rate_bound
    ay_tube_bound = ay_centre_bound + gb.kM * delta_y_tube
    cx_tube_bound = cx_centre_bound + gb.kR * delta_y_tube

    eps_A_mid = (
        gb.kM * y_mid_radius
        + weight_radius * (cx_centre_bound + gb.kR * y_mid_radius + gb.cy)
        + abs(weight_centre) * gb.kR * y_mid_radius
        + coefficient_A_radius
    )
    eps_b_mid = (
        (cb.kF + ca * cb.kP) * y_mid_radius / fx.e_half
        + weight_radius * cb.d0
        + abs(weight_centre) * ca * cb.kD * y_mid_radius / fx.e_half
        + coefficient_b_radius
    )
    local_LA = segment_lipschitz_A(
        fx, gb, segment_rate_bound, cx_tube_bound
    )
    local_Lb = segment_lipschitz_b(fx, cb, segment_rate_bound)
    delta_A = Q(1, 2) * h * local_LA + eps_A_mid
    delta_b = Q(1, 2) * h * local_Lb + eps_b_mid

    p_h, psi_h = _centre_propagator_polynomial(
        gb,
        ay_centre_bound,
        cx_centre_bound,
        weight_centre,
        h,
        coefficient_A_radius,
    )
    v_tube = segment_true_v_tube_bound(
        fx,
        gb,
        cb,
        v_centre,
        v_radius,
        ay_tube_bound,
        cx_tube_bound,
        h,
        sqrt_bits=controls.sqrt_bits,
    )
    model_error = psi_h * (
        delta_A * v_tube + delta_b
    )

    k_norm = _frozen_k_norm_upper(
        fx,
        gb,
        cb,
        ay_centre_bound,
        cx_centre_bound,
        weight_centre,
        coefficient_A_radius,
    )
    z = k_norm * h
    norm_aug = v_norm_upper(v_centre, fx, bits=controls.sqrt_bits) + Q(1)
    budget = _step_error_budget(h, controls)
    target = (budget / 4) / max(Q(1), norm_aug)
    degree = choose_exp_degree(z, target)
    raw = affine_taylor_action(
        Abar_rows,
        bbar,
        v_centre,
        h,
        degree,
        active_indices=active_indices,
    )
    trunc = exp_series_tail_upper(z, degree) * norm_aug
    centre_bits = _dyadic_bits_for_sum_error(
        budget / 4, len(raw), controls.centre_bits
    )
    rounded, round_err = round_v_dyadic(
        raw, fx, bits=centre_bits, sqrt_bits=controls.sqrt_bits
    )
    if trunc > budget / 4 or round_err > budget / 4:
        raise AssertionError("tangent proof numerical budget was not met")
    radius = p_h * v_radius + model_error + trunc + round_err
    return rounded, radius


_CHECKPOINT_SCHEMA = "A124_D4_28.12_reduced_validated_response_v3_hex"
_CONTRAST_CHECKPOINT_SCHEMA = "A124_D4_28.13_contrast_validated_response_v2_hex"
_D4_MIRROR_DERIVED_COLUMNS = {12: 9, 13: 10}


def _int_hex_dump(x: int) -> str:
    sign = "-" if x < 0 else "+"
    return sign + format(abs(int(x)), "x")


def _int_hex_load(x: str) -> int:
    if not x or x[0] not in "+-":
        raise ValueError("invalid checkpoint hex integer")
    value = int(x[1:], 16)
    return -value if x[0] == "-" else value


def _q_dump(x: Q) -> str:
    # Hex avoids CPython's decimal int<->str digit safety limit while keeping
    # the Fraction value exact bit-for-bit for arbitrarily large proof states.
    return f"h:{_int_hex_dump(x.numerator)}/{_int_hex_dump(x.denominator)}"


def _q_load(x: str) -> Q:
    raw = str(x)
    if not raw.startswith("h:"):
        raise ValueError("checkpoint Fraction encoding mismatch")
    numerator, denominator = raw[2:].split("/", 1)
    return Q(_int_hex_load(numerator), _int_hex_load(denominator))


def _signed_permutation_matrix(mapping: Sequence[int], signs: Sequence[int]) -> QMatrix:
    if len(mapping) != len(signs):
        raise ValueError("mapping/sign length mismatch")
    out = zeros(len(mapping), len(mapping))
    for src, (dst, sign) in enumerate(zip(mapping, signs, strict=True)):
        out[int(dst)][src] = Q(int(sign))
    return out


def _assert_d4_mirror_reduction(fx: D4ValidatedFixture) -> None:
    """Exact algebraic identity behind THEORY §28.11.

    This is a frozen-fixture identity, not an empirical symmetry check.
    """
    if (fx.n_material, fx.d, fx.n_env) != (5, 2, 4):
        raise AssertionError("D4 mirror reduction used on wrong fixture")

    pm = (0, 1, 2, 4, 3)
    pe = (1, 0, 3, 2)
    px_map: list[int] = []
    px_sign: list[int] = []
    for i in range(fx.n_material):
        for c, sign in enumerate((1, -1)):
            px_map.append(pm[i] * fx.d + c)
            px_sign.append(sign)
    py_map = list(pe)
    py_map.extend(fx.n_env + pm[i] for i in range(fx.n_material))
    py_map.append(fx.n_y - 1)
    ph_map = list(pm)

    Px = _signed_permutation_matrix(px_map, px_sign)
    Py = _signed_permutation_matrix(py_map, [1] * fx.n_y)
    Ph = _signed_permutation_matrix(ph_map, [1] * fx.n_output)

    if mat_vec(Py, fx.y0) != list(fx.y0):
        raise AssertionError("D4 initial resource state lost y-reflection symmetry")
    if mat_mul(Py, fx.M) != mat_mul(fx.M, Py):
        raise AssertionError("D4 resource generator is not mirror-equivariant")
    if mat_mul(Px, fx.A_x) != mat_mul(fx.A_x, Px):
        raise AssertionError("D4 mechanical Hessian is not mirror-equivariant")
    if mat_mul(Ph, fx.C_y) != mat_mul(fx.C_y, Py):
        raise AssertionError("D4 output rows are not mirror-equivariant")

    for src in range(fx.n_x):
        dst = px_map[src]
        sign = px_sign[src]
        lhs = mat_mul(Py, fx.M_x[src])
        rhs = mat_scale(mat_mul(fx.M_x[dst], Py), Q(sign))
        if lhs != rhs:
            raise AssertionError("D4 resource position derivative lost mirror covariance")

    for src_owner in range(fx.n_material):
        dst_owner = pm[src_owner]
        for basis_index, basis_sign in enumerate((1, 1, -1)):
            src_col = src_owner * 3 + basis_index
            dst_col = dst_owner * 3 + basis_index
            src = [[fx.Bx_unit[r][src_col]] for r in range(fx.n_x)]
            transformed = mat_mul(Px, src)
            expected = [
                [Q(basis_sign) * fx.Bx_unit[r][dst_col]]
                for r in range(fx.n_x)
            ]
            if transformed != expected:
                raise AssertionError("D4 probe forcing lost mirror covariance")
            if fx.probe_trace[src_col] != fx.probe_trace[dst_col]:
                raise AssertionError("D4 probe trace lost mirror invariance")

    # Axial contacts make every xy probe exactly null, not merely small.
    for col in (2, 5, 8, 11, 14):
        if fx.probe_trace[col] != 0:
            raise AssertionError("D4 xy probe has nonzero trace")
        if any(fx.Bx_unit[r][col] != 0 for r in range(fx.n_x)):
            raise AssertionError("D4 xy probe has nonzero mechanical forcing")


def _checkpoint_controls(controls: CertificateControls) -> dict[str, object]:
    return {
        "horizon": _q_dump(controls.horizon),
        "step": _q_dump(controls.step),
        "proof_bits": controls.proof_bits,
        "centre_bits": controls.centre_bits,
        "sqrt_bits": controls.sqrt_bits,
        "numerical_guard_bits": controls.numerical_guard_bits,
    }


def _save_truth_checkpoint(
    path: Path,
    controls: CertificateControls,
    next_step: int,
    y_centre: Sequence[Q],
    y_radius: Q,
    max_y_radius: Q,
    v_centres: Sequence[Sequence[Q]],
    v_radii: Sequence[Q],
    *,
    schema: str = _CHECKPOINT_SCHEMA,
) -> None:
    payload = {
        "schema": str(schema),
        "controls": _checkpoint_controls(controls),
        "next_step": int(next_step),
        "y_centre": [_q_dump(x) for x in y_centre],
        "y_radius": _q_dump(y_radius),
        "max_y_radius": _q_dump(max_y_radius),
        "v_centres": [[_q_dump(x) for x in row] for row in v_centres],
        "v_radii": [_q_dump(x) for x in v_radii],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
    tmp.replace(path)


def _load_truth_checkpoint(
    path: Path,
    controls: CertificateControls,
    *,
    n_y: int,
    n_probe: int,
    n_v: int,
    total_steps: int,
    schema: str = _CHECKPOINT_SCHEMA,
) -> tuple[int, QVector, Q, Q, list[QVector], list[Q]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("schema") != str(schema):
        raise ValueError("truth-ball checkpoint schema mismatch")
    if payload.get("controls") != _checkpoint_controls(controls):
        raise ValueError("truth-ball checkpoint proof controls mismatch")
    next_step = int(payload["next_step"])
    if not (0 <= next_step <= total_steps):
        raise ValueError("truth-ball checkpoint step is out of range")
    y_centre = [_q_load(x) for x in payload["y_centre"]]
    v_centres = [[_q_load(x) for x in row] for row in payload["v_centres"]]
    v_radii = [_q_load(x) for x in payload["v_radii"]]
    if len(y_centre) != n_y:
        raise ValueError("truth-ball checkpoint y dimension mismatch")
    if len(v_centres) != n_probe or len(v_radii) != n_probe:
        raise ValueError("truth-ball checkpoint probe dimension mismatch")
    if any(len(row) != n_v for row in v_centres):
        raise ValueError("truth-ball checkpoint tangent dimension mismatch")
    return (
        next_step,
        y_centre,
        _q_load(payload["y_radius"]),
        _q_load(payload["max_y_radius"]),
        v_centres,
        v_radii,
    )


def certify_d4_truth_ball(
    controls: CertificateControls | None = None,
    *,
    checkpoint_path: str | Path | None = None,
    checkpoint_every: int = 25,
) -> D4TruthCertificate:
    """Compute the validated truth ball for the frozen §28.9 fixture.

    This function performs no parameter search and no morphology.  It returns
    a proof object; callers decide only whether its Weyl margins are positive,
    negative, or unresolved.
    """
    controls = controls or CertificateControls()
    if checkpoint_every <= 0:
        raise ValueError("checkpoint_every must be positive")
    fx = build_d4_validated_fixture()
    _assert_d4_mirror_reduction(fx)
    gb = build_global_bounds(fx, sqrt_bits=controls.sqrt_bits)
    columns = [column_bounds(fx, gb, j, sqrt_bits=controls.sqrt_bits) for j in range(fx.n_probe)]
    causal_indices = [_d4_column_causal_indices(fx, cb) for cb in columns]

    n_state = fx.n_x + fx.n_y
    n_v = n_state + fx.n_output

    v_centres: list[QVector] = []
    v_radii: list[Q] = []
    active: list[bool] = []
    for cb in columns:
        qvec = [Q(0) for _ in range(n_v)]
        owner_e = fx.n_x + fx.n_env + cb.owner
        qvec[owner_e] = -fx.kappa_s * cb.trace
        v_centres.append(qvec)
        v_radii.append(Q(0))
        # An exactly zero Q/B/D column remains identically zero.
        active.append(
            cb.column not in _D4_MIRROR_DERIVED_COLUMNS
            and not (cb.q == 0 and cb.kF == 0 and cb.by == 0 and cb.d0 == 0)
        )
    active_columns = tuple(j for j, enabled in enumerate(active) if enabled)

    steps = int(controls.horizon / controls.step)
    checkpoint = Path(checkpoint_path) if checkpoint_path is not None else None
    if checkpoint is not None and checkpoint.exists():
        (
            start_step,
            y_centre,
            y_radius,
            max_y_radius,
            v_centres,
            v_radii,
        ) = _load_truth_checkpoint(
            checkpoint,
            controls,
            n_y=fx.n_y,
            n_probe=fx.n_probe,
            n_v=n_v,
            total_steps=steps,
        )
    else:
        start_step = 0
        y_centre = list(fx.y0)
        y_radius = Q(0)
        max_y_radius = Q(0)

    for kstep in range(start_step, steps):
        t0 = Q(kstep) * controls.step
        tm = t0 + controls.step / 2
        segment_amount_bound, segment_rate_bound = segment_resource_bounds(
            fx, gb, y_centre, y_radius
        )

        y_mid, y_mid_radius = _baseline_step(
            fx, gb, y_centre, y_radius, controls.step / 2, controls
        )
        max_y_radius = max(max_y_radius, y_mid_radius)
        w_centre, w_radius = _weight_midpoint(fx.rho, tm, controls)
        Abar_exact, bcols_exact, _, A_state, C = assemble_coefficients(
            fx, y_mid, w_centre
        )
        Abar, bcols, A_round_radius, b_round_radii = _round_coefficients_with_budget(
            fx,
            Abar_exact,
            bcols_exact,
            controls.step,
            controls,
            needed_columns=active_columns,
        )
        Abar_rows = to_sparse_rows(Abar)
        ay_centre_bound, cx_centre_bound = centre_coupling_bounds(
            fx, A_state, C, sqrt_bits=controls.sqrt_bits
        )

        for j, cb in enumerate(columns):
            if not active[j]:
                continue
            v_centres[j], v_radii[j] = _one_column_step(
                fx,
                gb,
                cb,
                Abar_rows,
                bcols[j],
                v_centres[j],
                v_radii[j],
                y_mid,
                y_mid_radius,
                w_centre,
                w_radius,
                segment_rate_bound,
                ay_centre_bound,
                cx_centre_bound,
                A_round_radius,
                b_round_radii[j],
                causal_indices[j],
                controls,
            )

        y_centre, y_radius = _baseline_step(
            fx, gb, y_centre, y_radius, controls.step, controls
        )
        max_y_radius = max(max_y_radius, y_radius)
        if checkpoint is not None and (
            (kstep + 1) % checkpoint_every == 0 or (kstep + 1) == steps
        ):
            _save_truth_checkpoint(
                checkpoint,
                controls,
                kstep + 1,
                y_centre,
                y_radius,
                max_y_radius,
                v_centres,
                v_radii,
            )

    column_certificates: list[ColumnCertificate] = []
    for j, cb in enumerate(columns):
        mirror_source = _D4_MIRROR_DERIVED_COLUMNS.get(j)
        if mirror_source is not None:
            src = column_certificates[mirror_source]
            src_cb = columns[mirror_source]
            if (
                cb.kF,
                cb.kP,
                cb.kD,
                cb.q,
                cb.by,
                cb.d0,
                cb.a0,
                cb.a1,
                cb.a2,
            ) != (
                src_cb.kF,
                src_cb.kP,
                src_cb.kD,
                src_cb.q,
                src_cb.by,
                src_cb.d0,
                src_cb.a0,
                src_cb.a1,
                src_cb.a2,
            ):
                raise AssertionError("mirror-derived D4 columns do not share bounds")
            column_certificates.append(
                ColumnCertificate(
                    centre_coordinate=src.centre_coordinate,
                    finite_radius=src.finite_radius,
                    tail_radius=src.tail_radius,
                )
            )
        else:
            h_index = n_state + cb.owner
            centre = v_centres[j][h_index]
            tail = tail_bound(cb, fx.rho, controls.horizon, exp_bits=controls.proof_bits)
            column_certificates.append(
                ColumnCertificate(
                    centre_coordinate=centre,
                    finite_radius=v_radii[j],
                    tail_radius=tail,
                )
            )

    materials: list[MaterialTensorCertificate] = []
    s = fx.basis_offdiag
    g_off = Q(2) * s * s
    for i in range(fx.n_material):
        certs = column_certificates[i * 3 : i * 3 + 3]
        centres = tuple(c.centre_coordinate for c in certs)
        radii = tuple(c.total_radius for c in certs)
        tensor_xx = centres[0]
        tensor_yy = centres[1]
        tensor_xy = s * centres[2]
        radius_sq = radii[0] ** 2 + radii[1] ** 2 + g_off * radii[2] ** 2
        tensor_radius = sqrt_upper(radius_sq, bits=controls.sqrt_bits)

        disc = (tensor_xx - tensor_yy) ** 2 + Q(4) * tensor_xy * tensor_xy
        disc_sqrt_lo = sqrt_lower(disc, bits=controls.sqrt_bits)
        lambda_max_lower = (tensor_xx + tensor_yy + disc_sqrt_lo) / 2
        gap_lower = disc_sqrt_lo
        materials.append(
            MaterialTensorCertificate(
                material=i,
                coordinate_centres=(centres[0], centres[1], centres[2]),
                coordinate_radii=(radii[0], radii[1], radii[2]),
                tensor_xx=tensor_xx,
                tensor_xy=tensor_xy,
                tensor_yy=tensor_yy,
                tensor_radius=tensor_radius,
                lambda_max_centre_lower=lambda_max_lower,
                anisotropy_centre_lower=gap_lower,
                positive_margin_lower=lambda_max_lower - tensor_radius,
                anisotropy_margin_lower=gap_lower - Q(2) * tensor_radius,
            )
        )

    return D4TruthCertificate(
        controls=controls,
        materials=tuple(materials),
        max_baseline_radius=max_y_radius,
        max_finite_radius=max(v_radii) if v_radii else Q(0),
        horizon=controls.horizon,
        step=controls.step,
    )


def certify_d4_contrast_truth_ball(
    controls: CertificateControls | None = None,
    *,
    checkpoint_path: str | Path | None = None,
    checkpoint_every: int = 25,
) -> D4ContrastTruthCertificate:
    """Validated direct sum/difference certificate from THEORY §28.13.

    This proves the same frozen ``G_tau`` as ``certify_d4_truth_ball`` but
    propagates the exact proof-space contrasts ``E_xx+E_yy`` and
    ``E_xx-E_yy``.  No phenotype, fixture, lifetime, horizon, or step is
    changed here.
    """
    controls = controls or CertificateControls()
    if checkpoint_every <= 0:
        raise ValueError("checkpoint_every must be positive")

    fx = build_d4_validated_fixture()
    _assert_d4_mirror_reduction(fx)
    gb = build_global_bounds(fx, sqrt_bits=controls.sqrt_bits)

    # Material 4 is the exact y-reflection of material 3.  Propagate only the
    # four independent material representatives, each in sum/difference form.
    probes: list[LinearProbeBounds] = []
    for owner in (0, 1, 2, 3):
        probes.append(
            d4_contrast_bounds(fx, gb, owner, +1, sqrt_bits=controls.sqrt_bits)
        )
        probes.append(
            d4_contrast_bounds(fx, gb, owner, -1, sqrt_bits=controls.sqrt_bits)
        )
    causal_indices = [_d4_linear_probe_causal_indices(fx, cb) for cb in probes]

    n_state = fx.n_x + fx.n_y
    n_v = n_state + fx.n_output
    v_centres: list[QVector] = []
    v_radii: list[Q] = []
    for cb in probes:
        _, qvec = assemble_linear_probe(fx, cb, fx.y0, Q(0))
        v_centres.append(qvec)
        v_radii.append(Q(0))

    steps = int(controls.horizon / controls.step)
    checkpoint = Path(checkpoint_path) if checkpoint_path is not None else None
    if checkpoint is not None and checkpoint.exists():
        (
            start_step,
            y_centre,
            y_radius,
            max_y_radius,
            v_centres,
            v_radii,
        ) = _load_truth_checkpoint(
            checkpoint,
            controls,
            n_y=fx.n_y,
            n_probe=len(probes),
            n_v=n_v,
            total_steps=steps,
            schema=_CONTRAST_CHECKPOINT_SCHEMA,
        )
    else:
        start_step = 0
        y_centre = list(fx.y0)
        y_radius = Q(0)
        max_y_radius = Q(0)

    for kstep in range(start_step, steps):
        t0 = Q(kstep) * controls.step
        tm = t0 + controls.step / 2
        _, segment_rate_bound = segment_resource_bounds(
            fx, gb, y_centre, y_radius
        )

        y_mid, y_mid_radius = _baseline_step(
            fx, gb, y_centre, y_radius, controls.step / 2, controls
        )
        max_y_radius = max(max_y_radius, y_mid_radius)
        w_centre, w_radius = _weight_midpoint(fx.rho, tm, controls)

        # Abar is common to all perturbation directions.  The physical basis
        # b-columns returned here are intentionally ignored; each contrast b
        # is assembled exactly from its combined trace/forcing below.
        Abar_exact, _, _, A_state, C = assemble_coefficients(
            fx, y_mid, w_centre
        )
        b_exact: list[QVector] = []
        for cb in probes:
            bvec, _ = assemble_linear_probe(fx, cb, y_mid, w_centre)
            b_exact.append(bvec)
        Abar, bcols, A_round_radius, b_round_radii = _round_coefficients_with_budget(
            fx,
            Abar_exact,
            b_exact,
            controls.step,
            controls,
        )
        Abar_rows = to_sparse_rows(Abar)
        ay_centre_bound, cx_centre_bound = centre_coupling_bounds(
            fx, A_state, C, sqrt_bits=controls.sqrt_bits
        )

        for j, cb in enumerate(probes):
            v_centres[j], v_radii[j] = _one_column_step(
                fx,
                gb,
                cb,
                Abar_rows,
                bcols[j],
                v_centres[j],
                v_radii[j],
                y_mid,
                y_mid_radius,
                w_centre,
                w_radius,
                segment_rate_bound,
                ay_centre_bound,
                cx_centre_bound,
                A_round_radius,
                b_round_radii[j],
                causal_indices[j],
                controls,
            )

        y_centre, y_radius = _baseline_step(
            fx, gb, y_centre, y_radius, controls.step, controls
        )
        max_y_radius = max(max_y_radius, y_radius)
        if checkpoint is not None and (
            (kstep + 1) % checkpoint_every == 0 or (kstep + 1) == steps
        ):
            _save_truth_checkpoint(
                checkpoint,
                controls,
                kstep + 1,
                y_centre,
                y_radius,
                max_y_radius,
                v_centres,
                v_radii,
                schema=_CONTRAST_CHECKPOINT_SCHEMA,
            )

    pair_certificates: list[ColumnCertificate] = []
    for j, cb in enumerate(probes):
        h_index = n_state + cb.owner
        pair_certificates.append(
            ColumnCertificate(
                centre_coordinate=v_centres[j][h_index],
                finite_radius=v_radii[j],
                tail_radius=tail_bound(
                    cb,
                    fx.rho,
                    controls.horizon,
                    exp_bits=controls.proof_bits,
                ),
            )
        )

    unique_materials: list[MaterialContrastCertificate] = []
    for owner in (0, 1, 2, 3):
        sum_cert = pair_certificates[2 * owner]
        diff_cert = pair_certificates[2 * owner + 1]
        sum_radius = sum_cert.total_radius
        diff_radius = diff_cert.total_radius
        anisotropy_lower = abs(diff_cert.centre_coordinate) - diff_radius
        lambda_max_lower = (
            sum_cert.centre_coordinate
            - sum_radius
            + max(Q(0), anisotropy_lower)
        ) / 2
        unique_materials.append(
            MaterialContrastCertificate(
                material=owner,
                sum_centre=sum_cert.centre_coordinate,
                sum_radius=sum_radius,
                diff_centre=diff_cert.centre_coordinate,
                diff_radius=diff_radius,
                anisotropy_lower=anisotropy_lower,
                lambda_max_lower=lambda_max_lower,
            )
        )

    # Bottom arm is the exact mirror of the top arm (§28.11).  Reflection
    # leaves E_xx/E_yy and therefore both sum/difference scalar credits intact.
    top = unique_materials[3]
    materials = unique_materials + [
        MaterialContrastCertificate(
            material=4,
            sum_centre=top.sum_centre,
            sum_radius=top.sum_radius,
            diff_centre=top.diff_centre,
            diff_radius=top.diff_radius,
            anisotropy_lower=top.anisotropy_lower,
            lambda_max_lower=top.lambda_max_lower,
        )
    ]

    return D4ContrastTruthCertificate(
        controls=controls,
        materials=tuple(materials),
        max_baseline_radius=max_y_radius,
        max_finite_radius=max(v_radii) if v_radii else Q(0),
        horizon=controls.horizon,
        step=controls.step,
    )


def _contrast_future_radius_from_state(
    fx: D4ValidatedFixture,
    gb: GlobalBounds,
    cb: LinearProbeBounds,
    v_centre: Sequence[Q],
    v_radius: Q,
    time: Q,
    controls: CertificateControls,
) -> Q:
    """Strict remaining credit radius from ``time`` to infinity (§28.14)."""
    n_state = fx.n_x + fx.n_y
    if len(v_centre) != n_state + fx.n_output:
        raise ValueError("wrong checkpoint tangent dimension")
    x0 = vec_l2_upper(v_centre[: fx.n_x], bits=controls.sqrt_bits) + v_radius
    y0 = vec_l1(v_centre[fx.n_x : n_state]) + v_radius
    p0 = cb.d0 + gb.cx * x0 + gb.cy * y0
    p1 = gb.cx * cb.kF + gb.cy * (gb.k * x0 + cb.by)
    p2 = Q(1, 2) * gb.cy * gb.k * cb.kF
    _, exp_hi = exp_neg_interval(fx.rho * time, bits=controls.proof_bits)
    return exp_hi * (
        p0 + p1 / fx.rho + Q(2) * p2 / (fx.rho * fx.rho)
    )


def _contrast_future_radius_from_state_gap(
    fx: D4ValidatedFixture,
    gb: GlobalBounds,
    cb: LinearProbeBounds,
    v_centre: Sequence[Q],
    v_radius: Q,
    time: Q,
    controls: CertificateControls,
) -> Q:
    """D4 mechanical-gap remainder from ``time`` to infinity (§28.15).

    The frozen D4 cohesive operator has exact positive reachable spectrum
    ``{-96,-288}``; probe forcing lies in that positive-stiffness range.  This
    removes the spurious linear mechanical accumulation used by the generic
    §28.14 bound without changing the target ``G_tau``.
    """
    n_state = fx.n_x + fx.n_y
    if len(v_centre) != n_state + fx.n_output:
        raise ValueError("wrong checkpoint tangent dimension")
    alpha = Q(96)
    x0 = vec_l2_upper(v_centre[: fx.n_x], bits=controls.sqrt_bits) + v_radius
    y0 = vec_l1(v_centre[fx.n_x : n_state]) + v_radius
    xss = cb.kF / alpha
    rho = fx.rho

    expected_x = xss + (x0 - xss) * rho / (rho + alpha)
    expected_y = (
        y0
        + (gb.k * xss + cb.by) / rho
        + gb.k * (x0 - xss) / (rho + alpha)
    )
    bracket = cb.d0 + gb.cx * expected_x + gb.cy * expected_y
    if bracket < 0:
        raise AssertionError("mechanical-gap future bound became negative")
    _, exp_hi = exp_neg_interval(rho * time, bits=controls.proof_bits)
    return exp_hi * bracket


def d4_contrast_anytime_from_checkpoint(
    checkpoint_path: str | Path,
    controls: CertificateControls | None = None,
) -> D4ContrastAnytimeCertificate:
    """Read-only infinite-horizon decision from one exact contrast checkpoint.

    This never advances or mutates the proof.  It loads the exact state already
    certified at the checkpoint and adds the D4 mechanical-gap analytic
    remainder from that time to infinity, as frozen in THEORY §28.15.  The
    generic §28.14 bound remains available as a fallback helper.
    """
    controls = controls or CertificateControls(horizon=Q(20), step=Q(1, 100))
    fx = build_d4_validated_fixture()
    gb = build_global_bounds(fx, sqrt_bits=controls.sqrt_bits)
    probes: list[LinearProbeBounds] = []
    for owner in (0, 1, 2, 3):
        probes.append(
            d4_contrast_bounds(fx, gb, owner, +1, sqrt_bits=controls.sqrt_bits)
        )
        probes.append(
            d4_contrast_bounds(fx, gb, owner, -1, sqrt_bits=controls.sqrt_bits)
        )

    n_state = fx.n_x + fx.n_y
    n_v = n_state + fx.n_output
    total_steps = int(controls.horizon / controls.step)
    (
        next_step,
        _y_centre,
        _y_radius,
        _max_y_radius,
        v_centres,
        v_radii,
    ) = _load_truth_checkpoint(
        Path(checkpoint_path),
        controls,
        n_y=fx.n_y,
        n_probe=len(probes),
        n_v=n_v,
        total_steps=total_steps,
        schema=_CONTRAST_CHECKPOINT_SCHEMA,
    )
    time = Q(next_step) * controls.step

    centres: list[Q] = []
    radii: list[Q] = []
    for cb, centre_vec, radius in zip(probes, v_centres, v_radii, strict=True):
        h_index = n_state + cb.owner
        centres.append(centre_vec[h_index])
        future = _contrast_future_radius_from_state_gap(
            fx, gb, cb, centre_vec, radius, time, controls
        )
        radii.append(radius + future)

    unique: list[MaterialAnytimeContrastCertificate] = []
    for owner in (0, 1, 2, 3):
        s_c = centres[2 * owner]
        r_s = radii[2 * owner]
        d_c = centres[2 * owner + 1]
        r_d = radii[2 * owner + 1]
        anisotropy_lower = abs(d_c) - r_d
        lambda_max_lower = (
            s_c - r_s + max(Q(0), anisotropy_lower)
        ) / 2
        lambda_max_upper = (
            s_c + r_s + abs(d_c) + r_d
        ) / 2
        unique.append(
            MaterialAnytimeContrastCertificate(
                material=owner,
                sum_centre=s_c,
                sum_radius_to_infinity=r_s,
                diff_centre=d_c,
                diff_radius_to_infinity=r_d,
                anisotropy_lower=anisotropy_lower,
                lambda_max_lower=lambda_max_lower,
                lambda_max_upper=lambda_max_upper,
            )
        )

    top = unique[3]
    materials = unique + [
        MaterialAnytimeContrastCertificate(
            material=4,
            sum_centre=top.sum_centre,
            sum_radius_to_infinity=top.sum_radius_to_infinity,
            diff_centre=top.diff_centre,
            diff_radius_to_infinity=top.diff_radius_to_infinity,
            anisotropy_lower=top.anisotropy_lower,
            lambda_max_lower=top.lambda_max_lower,
            lambda_max_upper=top.lambda_max_upper,
        )
    ]
    positive = any(m.positive_anisotropic_proved for m in materials)
    all_negative = all(m.strictly_negative_proved for m in materials)
    status = "pass" if positive else ("strict_negative" if all_negative else "unresolved")
    return D4ContrastAnytimeCertificate(
        controls=controls,
        next_step=next_step,
        time=time,
        materials=tuple(materials),
        positive_anisotropic_existence_proved=positive,
        all_materials_strictly_negative=all_negative,
        status=status,
    )


def fraction_decimal(x: Q, digits: int = 16) -> str:
    """Human-readable decimal only; never used by proof logic."""
    sign = "-" if x < 0 else ""
    x = abs(x)
    scale = 10 ** int(digits)
    n = (x.numerator * scale) // x.denominator
    whole, frac = divmod(n, scale)
    return f"{sign}{whole}.{frac:0{digits}d}"


def fraction_exact(x: Q) -> str:
    # Exact report representation must remain valid even when the validated
    # Fraction contains integers beyond CPython's decimal int<->str safety
    # limit.  Reuse the lossless hexadecimal checkpoint encoding.
    return _q_dump(x)
