"""Validated low-dimensional prefix enclosures for THEORY.md §39 kappa_3.

The physical/reduced ODE is supplied by :mod:`brain3.hex7_kappa3_sectors`.
This module only supplies proof arithmetic: fixed-point dyadic intervals,
first-exit tube enclosures, contraction-aware Euler radius propagation, and
rigorous exponential-weight quadrature.  No physical parameter is changed.
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction as Q
from functools import lru_cache
import json
from math import factorial, isqrt
from pathlib import Path

import sympy as sp

from brain3 import hex7_kappa3_sectors as D
from brain3.validated_response import exp_neg_interval

BITS = 72
SCALE = 1 << BITS
R3 = sp.Symbol("R3", real=True)


def _floor_ratio(n: int, d: int) -> int:
    return n // d


def _ceil_ratio(n: int, d: int) -> int:
    return -((-n) // d)


def _round_ratio(n: int, d: int) -> int:
    if n >= 0:
        return (2 * n + d) // (2 * d)
    return -((2 * (-n) + d) // (2 * d))


@dataclass(frozen=True)
class DI:
    lo: int
    hi: int

    def __post_init__(self) -> None:
        if self.lo > self.hi:
            raise ValueError("empty dyadic interval")

    @staticmethod
    def point_int(x: int) -> "DI":
        return DI(x, x)

    @staticmethod
    def rational(x: Q | int) -> "DI":
        q = Q(x)
        return DI(
            _floor_ratio(q.numerator * SCALE, q.denominator),
            _ceil_ratio(q.numerator * SCALE, q.denominator),
        )

    @staticmethod
    def rational_bounds(lo: Q, hi: Q) -> "DI":
        if lo > hi:
            raise ValueError("bad rational interval")
        return DI(
            _floor_ratio(lo.numerator * SCALE, lo.denominator),
            _ceil_ratio(hi.numerator * SCALE, hi.denominator),
        )

    def __neg__(self) -> "DI":
        return DI(-self.hi, -self.lo)

    def __add__(self, other) -> "DI":
        o = as_di(other)
        return DI(self.lo + o.lo, self.hi + o.hi)

    __radd__ = __add__

    def __sub__(self, other) -> "DI":
        return self + (-as_di(other))

    def __rsub__(self, other) -> "DI":
        return as_di(other) - self

    def __mul__(self, other) -> "DI":
        o = as_di(other)
        p = (self.lo * o.lo, self.lo * o.hi, self.hi * o.lo, self.hi * o.hi)
        return DI(_floor_ratio(min(p), SCALE), _ceil_ratio(max(p), SCALE))

    __rmul__ = __mul__

    def reciprocal(self) -> "DI":
        if self.lo <= 0 <= self.hi:
            raise ZeroDivisionError("interval reciprocal crosses zero")
        vals_lo = []
        vals_hi = []
        for x in (self.lo, self.hi):
            vals_lo.append(_floor_ratio(SCALE * SCALE, x) if x > 0 else _floor_ratio(SCALE * SCALE, x))
            vals_hi.append(_ceil_ratio(SCALE * SCALE, x) if x > 0 else _ceil_ratio(SCALE * SCALE, x))
        # reciprocal reverses order on each same-sign interval; taking min/max is safe.
        return DI(min(vals_lo + vals_hi), max(vals_lo + vals_hi))

    def __truediv__(self, other) -> "DI":
        return self * as_di(other).reciprocal()

    def __rtruediv__(self, other) -> "DI":
        return as_di(other) / self

    def __pow__(self, n: int) -> "DI":
        if not isinstance(n, int):
            raise TypeError("only integer interval powers are supported")
        if n == 0:
            return DI.point_int(SCALE)
        if n < 0:
            return (self ** (-n)).reciprocal()
        out = DI.point_int(SCALE)
        base = self
        k = n
        while k:
            if k & 1:
                out = out * base
            k >>= 1
            if k:
                base = base * base
        return out

    def abs_upper(self) -> int:
        return max(abs(self.lo), abs(self.hi))

    def midpoint(self) -> int:
        return (self.lo + self.hi) // 2

    def radius_about(self, c: int) -> int:
        return max(c - self.lo, self.hi - c)

    def to_float_pair(self) -> tuple[float, float]:
        return self.lo / SCALE, self.hi / SCALE


def as_di(x) -> DI:
    if isinstance(x, DI):
        return x
    if isinstance(x, Q):
        return DI.rational(x)
    if isinstance(x, int):
        return DI.rational(x)
    raise TypeError(type(x))


_r3_floor = isqrt(3 * SCALE * SCALE)
SQRT3_DI = DI(_r3_floor, _r3_floor + 1)
ZERO = DI.point_int(0)
ONE = DI.point_int(SCALE)


def _compile(expr, index: dict[sp.Symbol, int]):
    expr = sp.sympify(expr).xreplace({sp.sqrt(3): R3})
    if expr == R3:
        return ("r3",)
    if expr.is_Rational:
        return ("c", DI.rational(Q(int(expr.p), int(expr.q))))
    if expr.is_Symbol:
        return ("v", index[expr])
    if expr.is_Add:
        return ("a", tuple(_compile(x, index) for x in expr.args))
    if expr.is_Mul:
        return ("m", tuple(_compile(x, index) for x in expr.args))
    if expr.is_Pow and expr.exp.is_Integer:
        return ("p", _compile(expr.base, index), int(expr.exp))
    raise TypeError(f"unsupported SymPy node: {expr!r}")


def _eval(node, values: list[DI], cache: dict[object, DI] | None = None) -> DI:
    # The compiled exact expression trees share many structurally identical
    # rational subexpressions (especially powers of eB+1 and mixed forcing
    # factors).  Interval arithmetic here is deterministic integer arithmetic,
    # so evaluating one identical node twice can only repeat work; it cannot
    # add information.  Share one cache across every RHS/Jacobian entry in a
    # single box evaluation, turning the expression forest into an exact DAG
    # without changing any outward bound or arithmetic formula.
    if cache is not None:
        hit = cache.get(node)
        if hit is not None:
            return hit
    tag = node[0]
    if tag == "c":
        out = node[1]
    elif tag == "v":
        out = values[node[1]]
    elif tag == "r3":
        out = SQRT3_DI
    elif tag == "a":
        out = ZERO
        for x in node[1]:
            out = out + _eval(x, values, cache)
    elif tag == "m":
        out = ONE
        for x in node[1]:
            out = out * _eval(x, values, cache)
    elif tag == "p":
        out = _eval(node[1], values, cache) ** node[2]
    else:
        raise RuntimeError(tag)
    if cache is not None:
        cache[node] = out
    return out


@dataclass(frozen=True)
class CompiledBlock:
    m: int
    mixed_sector: int
    variables: tuple[sp.Symbol, ...]
    f_nodes: tuple[object, ...]
    jac_rows: tuple[tuple[tuple[int, object], ...], ...]
    target_index: int
    x_start: int
    x_dim: int
    q1_indices: tuple[int, int] | None
    q1_forcing_nodes: tuple[object, object] | None

    @property
    def dim(self) -> int:
        return len(self.variables)

    def f(self, box: list[DI]) -> list[DI]:
        cache: dict[object, DI] = {}
        return [_eval(n, box, cache) for n in self.f_nodes]

    def jac(self, box: list[DI]) -> list[list[tuple[int, DI]]]:
        cache: dict[object, DI] = {}
        return [[(j, _eval(n, box, cache)) for j, n in row] for row in self.jac_rows]

    def q1_forcing(self, box: list[DI]) -> tuple[DI, DI]:
        if self.q1_forcing_nodes is None:
            raise ValueError("block has no q=1 reachable mechanical subflow")
        cache: dict[object, DI] = {}
        return tuple(_eval(n, box, cache) for n in self.q1_forcing_nodes)  # type: ignore[return-value]


@lru_cache(maxsize=4)
def compile_block(m: int) -> CompiledBlock:
    d = D.full_fast_jet(int(m))
    xs = list(d["xs"])
    xdot = list(d["Xdot"])
    ydot = list(d["Ydot"])
    zdot = list(d["Zdot"])
    udot = d["Udot"] if m in (1, 2) else None

    # THEORY §39.12: the owner-local m=1 probe can never excite the rigid
    # translation zero mode.  The exact invariant in the full physical sector
    # is x_C + 3 u_R - 3 u_T = 0.  Verify the vector field preserves the
    # constraint symbolically before eliminating x_C; no numerical projector
    # or tolerance is allowed here.
    if m == 1:
        if len(xs) != 5 or len(xdot) != 5:
            raise AssertionError("unexpected m=1 fast-sector dimension")
        relation = {xs[0]: -3 * xs[1] + 3 * xs[2]}
        invariant_rate = sp.simplify(
            (xdot[0] + 3 * xdot[1] - 3 * xdot[2]).subs(relation)
        )
        if invariant_rate != 0:
            raise AssertionError(
                f"m=1 rigid-translation invariant is not exact: {invariant_rate}"
            )
        ydot = [sp.simplify(e.subs(relation)) for e in ydot]
        xdot = [sp.simplify(e.subs(relation)) for e in xdot[1:]]
        zdot = [sp.simplify(e.subs(relation)) for e in zdot]
        if udot is not None:
            udot = sp.simplify(udot.subs(relation))
        xs = xs[1:]

    # THEORY §39.13: the same center-of-mass invariant is a property of the
    # physical q=1 sector itself, not of X_1 only.  The m=2 mixed tangent lands
    # in q=5~1 and therefore its Z_1 position coordinates carry the identical
    # unreachable rigid-translation mode.  Remove it exactly before interval
    # arithmetic can assign an artificial non-contracting radius to it.
    zs = list(d["zs"])
    if d["q"] == 1:
        if len(zs) != 5 or len(zdot) != 5:
            raise AssertionError("unexpected q=1 mixed-sector dimension")
        relation_z = {zs[0]: -3 * zs[1] + 3 * zs[2]}
        invariant_rate_z = sp.simplify(
            (zdot[0] + 3 * zdot[1] - 3 * zdot[2]).subs(relation_z)
        )
        if invariant_rate_z != 0:
            raise AssertionError(
                f"q=1 mixed rigid-translation invariant is not exact: {invariant_rate_z}"
            )
        zdot = [sp.simplify(e.subs(relation_z)) for e in zdot[1:]]
        zs = zs[1:]

    # THEORY §39.18: objective corotation U_S is physically required, but on
    # the frozen D6 geometry its coefficient is an exact linear primitive of
    # the probe position tangent.  Propagating u as an independent neutral
    # state integrates the same X-position enclosure error a second time and
    # creates non-physical wrapping.  Eliminate only the redundant state; its
    # full contribution to Zdot is retained by exact symbolic substitution.
    if m in (1, 2):
        if udot is None:
            raise AssertionError("objective spin state unexpectedly absent")
        if m == 1:
            # After §39.12, xs[0:2] are (u_R,u_T) on
            # x_C=-3 u_R+3 u_T.  The full primitive
            # (11 x_C+24 u_R)/18 therefore reduces to this expression.
            u_expr = sp.Rational(1, 6) * (-3 * xs[0] + 11 * xs[1])
        else:
            # m=2 position coordinates start with (u_R,u_T).
            u_expr = sp.Rational(1, 2) * (xs[0] + xs[1])

        primitive_rate = sp.simplify(
            sum(sp.diff(u_expr, x) * f for x, f in zip(xs, xdot, strict=True))
        )
        if sp.simplify(primitive_rate - udot) != 0:
            raise AssertionError(
                f"m={m} objective U_S primitive identity failed: "
                f"{sp.simplify(primitive_rate - udot)}"
            )
        if any(d["u"] in e.free_symbols for e in ydot + xdot):
            raise AssertionError("objective mixed state leaked into first-order dynamics")
        zdot = [sp.simplify(e.subs({d["u"]: u_expr})) for e in zdot]
        if any(d["u"] in e.free_symbols for e in zdot):
            raise AssertionError("objective mixed state remained after exact primitive substitution")

    # THEORY §39.21: the weighted q=1 reachable proof basis is a property of
    # the sector, not of X_1 specifically.  The m=2 mixed tangent lands in
    # q=5~1; after §39.13 removes z_C, transform its remaining mechanical
    # coordinates exactly as (z_R,z_T)=(z_R,2*z_T_half).  The target resource
    # coordinates and all physical mixed forcing are unchanged apart from this
    # invertible rational coordinate representation.
    if d["q"] == 1:
        if len(zs) != 4 or len(zdot) != 4:
            raise AssertionError("unexpected q=1 reachable mixed-sector dimension")
        old_z_t = zs[1]
        proof_z_t = sp.Symbol("z2_half", real=True)
        proof_sub_z = {old_z_t: 2 * proof_z_t}

        zdot = [
            sp.simplify(zdot[0].subs(proof_sub_z)),
            sp.simplify(zdot[1].subs(proof_sub_z) / 2),
            *[sp.simplify(e.subs(proof_sub_z)) for e in zdot[2:]],
        ]
        zs = [zs[0], proof_z_t, *zs[2:]]

        if any(old_z_t in e.free_symbols for e in zdot):
            raise AssertionError("old q=1 z_T coordinate remained after proof similarity")

        expected_q1_mech = sp.Matrix([[-456, 432], [-36, -72]])
        transformed_q1_mech = sp.simplify(
            sp.Matrix(zdot[:2]).jacobian(sp.Matrix(zs[:2]))
        )
        if transformed_q1_mech != expected_q1_mech:
            raise AssertionError(
                "q=1 mixed exact proof-basis mechanical operator mismatch: "
                f"{transformed_q1_mech}"
            )

    # THEORY §39.19: after removing the m=1 rigid translation, the reachable
    # mechanical 2x2 block is strictly stable but axis-aligned boxes in the
    # physical (u_R,u_T) coordinates contain an artificial non-contracting
    # direction.  Use the exact rational proof similarity
    #
    #     old u_R = y_R,
    #     old u_T = 2 y_T,
    #
    # only inside this validated block.  This changes no physical state or
    # sector weight; every occurrence in X/Z forcing is transformed exactly.
    if m == 1:
        if len(xs) != 4 or len(xdot) != 4:
            raise AssertionError("unexpected m=1 reachable fast-sector dimension")
        old_u_t = xs[1]
        proof_u_t = sp.Symbol("x2_half", real=True)
        proof_sub = {old_u_t: 2 * proof_u_t}

        ydot = [sp.simplify(e.subs(proof_sub)) for e in ydot]
        xdot = [
            sp.simplify(xdot[0].subs(proof_sub)),
            sp.simplify(xdot[1].subs(proof_sub) / 2),
            *[sp.simplify(e.subs(proof_sub)) for e in xdot[2:]],
        ]
        zdot = [sp.simplify(e.subs(proof_sub)) for e in zdot]
        xs = [xs[0], proof_u_t, *xs[2:]]

        if any(old_u_t in e.free_symbols for e in ydot + xdot + zdot):
            raise AssertionError("old m=1 u_T coordinate remained after proof similarity")

        expected_mech = sp.Matrix([[-456, 432], [-36, -72]])
        transformed_mech = sp.simplify(
            sp.Matrix(xdot[:2]).jacobian(sp.Matrix(xs[:2]))
        )
        if transformed_mech != expected_mech:
            raise AssertionError(
                "m=1 exact proof-basis mechanical operator mismatch: "
                f"{transformed_mech}"
            )

        expected_q = sp.Matrix([sp.Rational(-891, 5000), sp.Rational(-243, 10000)])
        phi_eB = D.eB / (D.eB + 1)
        forcing_residual = sp.simplify(
            sp.Matrix(xdot[:2])
            - expected_mech * sp.Matrix(xs[:2])
            - expected_q * phi_eB
        )
        if any(sp.simplify(e) != 0 for e in forcing_residual):
            raise AssertionError(
                "m=1 exact semigroup forcing identity failed: "
                f"{forcing_residual}"
            )

    # THEORY §39.11: m=0 and m=3 radial reflection-even probe motion has
    # exactly zero local spin, so its objective U_S channel is absent by
    # identity rather than by numerical smallness.  Assert that identity at
    # compile time so the strict proof cannot silently rely on the deletion.
    if m in (0, 3):
        bad_spin = [sp.simplify(e) for e in d["spin_residual"] if sp.simplify(e) != 0]
        if bad_spin:
            raise AssertionError(f"m={m} radial sector spin is not exactly zero: {bad_spin}")

    variables = list(D.BASE) + list(d["ys"]) + xs + zs
    # THEORY §39.23: canonicalize the exact rational ODE before interval
    # compilation.  Leaving algebraically identical factors such as
    # (eB+1)/(eB+1) in the expression tree creates pure interval dependency
    # width and can turn a constant stable coefficient into a wide fake range.
    # This is exact symbolic algebra, not a numerical simplification.
    rhs = [sp.cancel(e) for e in (list(D.baseline_rate()) + ydot + xdot + zdot)]
    idx = {s: i for i, s in enumerate(variables)}
    f_nodes = tuple(_compile(e, idx) for e in rhs)
    jac_rows = []
    for e in rhs:
        row = []
        for s in e.free_symbols:
            if s not in idx:
                continue
            de = sp.cancel(sp.diff(e, s))
            if de != 0:
                row.append((idx[s], _compile(de, idx)))
        row.sort(key=lambda x: x[0])
        jac_rows.append(tuple(row))
    x_start = 4 + 2
    x_dim = len(xs)
    z_start = x_start + x_dim
    target_index = len(variables) - 1  # e_B is final coordinate of every mixed sector basis.

    # THEORY §39.24: q=1 is one exact reachable mechanical sector, regardless
    # of whether it occurs as the m=1 probe tangent X_1 or as the m=2 mixed
    # tangent Z_1.  In the weighted proof coordinates of §§39.19/39.21 both
    # obey ydot=A_Q1*y+g(t) with the same constant rational homogeneous block.
    # Derive g from the already canonicalized physical RHS, assert that it is
    # independent of y, and compile it once as block metadata.  This prevents
    # the endpoint propagator from becoming an m-specific numerical patch.
    q1_indices: tuple[int, int] | None = None
    q1_forcing_nodes: tuple[object, object] | None = None
    if m == 1 or d["q"] == 1:
        q1_indices = (x_start, x_start + 1) if m == 1 else (z_start, z_start + 1)
        A_q1 = sp.Matrix([[-456, 432], [-36, -72]])
        q1_vars = sp.Matrix([variables[i] for i in q1_indices])
        q1_rhs = sp.Matrix([rhs[i] for i in q1_indices])
        q1_jac = sp.simplify(q1_rhs.jacobian(q1_vars))
        if q1_jac != A_q1:
            raise AssertionError(
                f"m={m} q=1 homogeneous mechanical operator mismatch: {q1_jac}"
            )
        residual = [sp.cancel(e) for e in (q1_rhs - A_q1 * q1_vars)]
        q1_symbols = set(q1_vars)
        if any(q1_symbols.intersection(e.free_symbols) for e in residual):
            raise AssertionError(
                f"m={m} q=1 residual forcing still depends on q=1 state: {residual}"
            )
        q1_forcing_nodes = tuple(_compile(e, idx) for e in residual)  # type: ignore[assignment]

    return CompiledBlock(
        m=m, mixed_sector=d["q"], variables=tuple(variables),
        f_nodes=f_nodes, jac_rows=tuple(jac_rows), target_index=target_index,
        x_start=x_start, x_dim=x_dim,
        q1_indices=q1_indices, q1_forcing_nodes=q1_forcing_nodes,
    )


def _initial_center(block: CompiledBlock) -> list[int]:
    out = [0] * block.dim
    vals = [Q(1, 4), Q(1), Q(1), Q(2)]
    for i, v in enumerate(vals):
        iv = DI.rational(v)
        if iv.lo != iv.hi:
            raise AssertionError("initial dyadic state unexpectedly inexact")
        out[i] = iv.lo
    # Physical probe inventory debit: every radial Fourier probe has e_B amplitude -4.
    out[block.x_start + block.x_dim - 1] = -4 * SCALE
    return out


def _ceil_scaled_product(a_scaled: int, b_scaled: int) -> int:
    return _ceil_ratio(a_scaled * b_scaled, SCALE)


def _qmat_mul(A: tuple[tuple[Q, ...], ...], B: tuple[tuple[Q, ...], ...]) -> tuple[tuple[Q, ...], ...]:
    if not A or not B or len(A[0]) != len(B):
        raise ValueError("incompatible rational matrix product")
    return tuple(
        tuple(sum((A[i][k] * B[k][j] for k in range(len(B))), Q(0)) for j in range(len(B[0])))
        for i in range(len(A))
    )


@lru_cache(maxsize=32)
def _q1_semigroup_data(
    h_den: int, order: int = 12
) -> tuple[
    tuple[tuple[DI, DI], tuple[DI, DI]],
    tuple[tuple[tuple[Q, Q], tuple[Q, Q]], ...],
    Q,
]:
    """Strict §39.24 semigroup data for the exact reachable q=1 subflow.

    Returns an interval enclosure of exp(Ah), exact rational powers A^n for
    n=0..order, and the operator-infinity Taylor tail R_N.  The forcing is
    supplied by the compiled physical block and may be nonautonomous.
    """
    if h_den <= 0 or order < 0:
        raise ValueError("invalid semigroup controls")

    A = (
        (Q(-456), Q(432)),
        (Q(-36), Q(-72)),
    )
    I2 = (
        (Q(1), Q(0)),
        (Q(0), Q(1)),
    )
    h = Q(1, h_den)

    # P_N = sum_{n=0}^N (Ah)^n/n!, entirely in exact rationals.
    power = I2
    P = [[Q(int(i == j)) for j in range(2)] for i in range(2)]
    powers: list[tuple[tuple[Q, Q], tuple[Q, Q]]] = [I2]
    for n in range(1, order + 1):
        power = _qmat_mul(power, A)
        coeff = h**n / factorial(n)
        for i in range(2):
            for j in range(2):
                P[i][j] += power[i][j] * coeff
        powers.append(power)

    r = Q(888, h_den)
    if r >= order + 2:
        raise ValueError("q=1 semigroup Taylor tail ratio is not contractive")
    tail = (r ** (order + 1) / factorial(order + 1)) / (Q(1) - r / (order + 2))

    E = tuple(
        tuple(DI.rational_bounds(P[i][j] - tail, P[i][j] + tail) for j in range(2))
        for i in range(2)
    )
    return E, tuple(powers), tail


def _q1_mechanical_endpoint(
    block: CompiledBlock,
    center: list[int],
    radius: list[int],
    step_box: list[DI],
    *,
    h_den: int,
    order: int = 12,
) -> tuple[tuple[int, int], tuple[int, int]]:
    """Validated §39.24 endpoint for any reachable q=1 mechanical pair."""
    if block.q1_indices is None:
        raise ValueError("block has no q=1 reachable mechanical subflow")
    E, powers, exp_tail = _q1_semigroup_data(h_den, order)
    h = Q(1, h_den)

    y0 = [
        DI(center[i] - radius[i], center[i] + radius[i])
        for i in block.q1_indices
    ]

    endpoint = [ZERO, ZERO]
    for i in range(2):
        for j in range(2):
            endpoint[i] = endpoint[i] + E[i][j] * y0[j]

    # The whole-step first-exit tube strictly encloses every variable entering
    # the nonautonomous forcing.  For each component g_j(s) in interval G_j,
    # tau^n>=0 implies its weighted integral is contained in
    # G_j*h^(n+1)/(n+1).  Multiplication by exact A^n then encloses the full
    # variation-of-constants polynomial without freezing the finite-source
    # trajectory or introducing a correlation assumption.
    G = block.q1_forcing(step_box)
    for n, An in enumerate(powers):
        weight = h ** (n + 1) / factorial(n + 1)
        for i in range(2):
            for j in range(2):
                endpoint[i] = endpoint[i] + DI.rational(An[i][j] * weight) * G[j]

    tail_coeff = DI.rational(h * exp_tail).hi
    forcing_abs = max(g.abs_upper() for g in G)
    forcing_tail = _ceil_scaled_product(tail_coeff, forcing_abs)
    for i in range(2):
        endpoint[i] = endpoint[i] + DI(-forcing_tail, forcing_tail)

    c_out = tuple(x.midpoint() for x in endpoint)
    r_out = tuple(x.radius_about(c) for x, c in zip(endpoint, c_out, strict=True))
    return c_out, r_out


def _tube(
    center: list[int], radius: list[int], block: CompiledBlock, h_den: int
) -> tuple[list[DI], list[DI], list[list[tuple[int, DI]]]]:
    # THEORY §39.14: use a moving predictor tube.  A static box around the
    # step-start centre would count the deterministic h*f(c) drift itself as
    # uncertainty and can fail even for stiff, strongly stable mechanical
    # modes.  Here the predictor carries that O(h) motion; R encloses only the
    # defect from the predictor, which is O(h^2) for a point initial state.
    point = [DI.point_int(x) for x in center]
    fp = block.f(point)
    slope = [fi.midpoint() for fi in fp]

    predictor_hull: list[DI] = []
    for c, v in zip(center, slope, strict=True):
        dlo = _floor_ratio(v, h_den)
        dhi = _ceil_ratio(v, h_den)
        predictor_hull.append(DI(min(c, c + dlo, c + dhi), max(c, c + dlo, c + dhi)))

    # THEORY §§39.16--39.17: do not crawl to the fixed point one dyadic ulp at
    # a time, and do not collapse mechanically/resource-scaled coordinates to
    # one scalar radius.  First evaluate T(R) on the minimal moving tube, then
    # construct a componentwise a-posteriori supersolution R+Delta.  The final
    # acceptance condition is an exact integer inequality; the monotone search
    # used to find Delta is not part of the trust root.
    R = [rr + 2 for rr in radius]
    box0 = [DI(p.lo - rr, p.hi + rr) for p, rr in zip(predictor_hull, R, strict=True)]
    fb0 = block.f(box0)
    defect0 = [fb0[i] - DI.point_int(slope[i]) for i in range(block.dim)]
    candidate0 = [
        radius[i] + _ceil_ratio(defect0[i].abs_upper(), h_den) + 2
        for i in range(block.dim)
    ]
    if all(candidate0[i] <= R[i] for i in range(block.dim)):
        return box0, fb0, block.jac(box0)

    excess = [max(0, candidate0[i] - R[i]) for i in range(block.dim)]
    delta = list(excess)
    if not any(delta):
        raise AssertionError("non-closing tube has no positive radius excess")

    contraction_den = SCALE * h_den
    while True:
        Rplus = [rr + dd for rr, dd in zip(R, delta, strict=True)]
        box = [DI(p.lo - rr, p.hi + rr) for p, rr in zip(predictor_hull, Rplus, strict=True)]
        J = block.jac(box)

        # Exact §39.17 certificate, coordinate by coordinate:
        #   D*Delta_i >= D*d_i + sum_j |J_ij(B)|*Delta_j,
        # where D=SCALE*h_den.  Every quantity here is an integer outward
        # bound, so no floating contraction estimate enters the proof.
        numerators = []
        certified = True
        for i, row in enumerate(J):
            coupling = sum(val.abs_upper() * delta[j] for j, val in row)
            rhs_num = contraction_den * excess[i] + coupling
            numerators.append(rhs_num)
            if contraction_den * delta[i] < rhs_num:
                certified = False

        if certified:
            # The componentwise mean-value inequality proves T(Rplus)<=Rplus.
            # Evaluate f once on the certified final tube for quadrature and
            # endpoint remainder propagation.  Return this same final-box J;
            # the outer endpoint propagator must not recompute an identical
            # strict Jacobian a second time.
            return box, block.f(box), J

        # Candidate search is not part of the trust root (§39.17).  Do not
        # re-evaluate the expensive interval Jacobian after every tiny monotone
        # update.  Freeze this trial-box A_ij and compute its complete integer
        # comparison closure first; this is only a search oracle.  Then enlarge
        # that candidate by a fixed rational headroom and re-evaluate J on the
        # genuinely larger box.  Acceptance still occurs only through the exact
        # integer inequality above using that final-box Jacobian.
        fixed = list(delta)
        while True:
            fixed_required = []
            for i, row in enumerate(J):
                coupling = sum(val.abs_upper() * fixed[j] for j, val in row)
                fixed_required.append(
                    _ceil_ratio(contraction_den * excess[i] + coupling, contraction_den)
                )
            fixed_new = [max(old, req) for old, req in zip(fixed, fixed_required, strict=True)]
            if fixed_new == fixed:
                break
            fixed = fixed_new

        # 5/4 is merely deterministic search headroom, not a certificate
        # constant.  The next loop iteration recomputes the true final-box J
        # and either proves the exact inequality or enlarges again.
        new_delta = [
            max(old + 1, _ceil_ratio(5 * cand, 4)) if cand > old else old
            for old, cand in zip(delta, fixed, strict=True)
        ]
        if new_delta == delta:
            raise AssertionError("uncertified componentwise tube search made no progress")
        delta = new_delta


def _round_step_delta(fc: int, h_den: int) -> tuple[int, int]:
    q = _round_ratio(fc, h_den)
    # true scaled increment represented by fc/h_den; q is the new scaled-center increment.
    err_num = abs(q * h_den - fc)
    err = _ceil_ratio(err_num, h_den)
    return q, err


@dataclass
class PrefixState:
    step_index: int
    center: list[int]
    radius: list[int]
    integral: DI
    min_target_tube_lo: int
    max_radius: int


@dataclass(frozen=True)
class TailCertificate:
    """Exact §39.22 weighted-contraction certificate for one reduced block.

    ``scales`` are positive dyadic coordinates in the module-wide ``SCALE``
    units and absorb the theorem's common radius R.  The trust root is only
    endpoint containment plus the exact integer row inequalities recorded in
    ``row_margins``; candidate-scale construction is deliberately external.
    """

    m: int
    step_index: int
    h_den: int
    alpha: Q
    scales: tuple[int, ...]
    containment_margins: tuple[int, ...]
    row_margins: tuple[int, ...]
    tail_abs_upper: int

    def tail_interval(self) -> DI:
        return DI(-self.tail_abs_upper, self.tail_abs_upper)

    def to_report(self) -> dict:
        return {
            "m": self.m,
            "step_index": self.step_index,
            "time": self.step_index / self.h_den,
            "alpha": {
                "numerator": self.alpha.numerator,
                "denominator": self.alpha.denominator,
                "decimal": float(self.alpha),
            },
            "scales_hex": [hex(x) for x in self.scales],
            "scales_decimal": [x / SCALE for x in self.scales],
            "containment_margins_hex": [hex(x) for x in self.containment_margins],
            "row_margins_integer": [str(x) for x in self.row_margins],
            "tail_abs_upper_hex": hex(self.tail_abs_upper),
            "tail_abs_upper_decimal": self.tail_abs_upper / SCALE,
        }


def initial_prefix_state(m: int) -> PrefixState:
    b = compile_block(m)
    c = _initial_center(b)
    return PrefixState(0, c, [0] * b.dim, ZERO, 0, 0)


def strict_tail_certificate(
    state: PrefixState,
    *,
    m: int,
    h_den: int,
    scales: list[int] | tuple[int, ...],
    alpha: Q = Q(1, 100),
) -> TailCertificate:
    """Verify THEORY §39.22 using only outward dyadic/integer arithmetic.

    The first four coordinates are the nonnegative physical baseline and use
    the half-box ``[0,s_i]``.  Every tangent/mixed coordinate uses
    ``[-s_i,s_i]``.  For the comparison matrix C we take ``upper(J_ii)`` on
    the diagonal and ``sup |J_ij|`` off diagonal.  With scaled integers
    ``a_ij`` and ``s_i``, the exact row condition

        C s <= -alpha s

    is equivalent to

        alpha.den * sum_j a_ij s_j
        + alpha.num * SCALE * s_i <= 0.

    No floating-point quantity participates in acceptance.
    """
    if h_den <= 0 or state.step_index < 0:
        raise ValueError("invalid tail-certificate controls")
    if alpha <= 0:
        raise ValueError("tail contraction alpha must be positive")
    block = compile_block(m)
    ss = tuple(int(x) for x in scales)
    if len(ss) != block.dim or any(x <= 0 for x in ss):
        raise ValueError("tail scales must be positive and match block dimension")

    containment: list[int] = []
    domain: list[DI] = []
    for i, (c, r, s) in enumerate(zip(state.center, state.radius, ss, strict=True)):
        lo = c - r
        hi = c + r
        if i < 4:
            if lo < 0:
                raise ValueError(f"baseline endpoint coordinate {i} crosses zero: {lo}")
            margin = min(lo, s - hi)
            if margin < 0:
                raise ValueError(f"baseline endpoint coordinate {i} is outside tail domain")
            domain.append(DI(0, s))
        else:
            mag = max(abs(lo), abs(hi))
            margin = s - mag
            if margin < 0:
                raise ValueError(f"tangent endpoint coordinate {i} is outside tail domain")
            domain.append(DI(-s, s))
        containment.append(margin)

    J = block.jac(domain)
    row_margins: list[int] = []
    an = alpha.numerator
    ad = alpha.denominator
    for i, row in enumerate(J):
        entries = {j: val for j, val in row}
        comparison_sum = 0
        for j, s in enumerate(ss):
            val = entries.get(j)
            if val is None:
                aij = 0
            elif i == j:
                aij = val.hi
            else:
                aij = val.abs_upper()
            comparison_sum += aij * s
        lhs = ad * comparison_sum + an * SCALE * ss[i]
        if lhs > 0:
            raise ValueError(
                f"tail contraction row {i} failed exact inequality by {lhs} integer units"
            )
        row_margins.append(-lhs)

    _, exp_hi = exp_neg_interval(Q(state.step_index, h_den), bits=110)
    target_scale = Q(ss[block.target_index], SCALE)
    tail_q = exp_hi * target_scale / (Q(1) + alpha)
    tail_abs_upper = DI.rational(tail_q).hi

    return TailCertificate(
        m=m,
        step_index=state.step_index,
        h_den=h_den,
        alpha=alpha,
        scales=ss,
        containment_margins=tuple(containment),
        row_margins=tuple(row_margins),
        tail_abs_upper=tail_abs_upper,
    )


def weight_integrals(total_steps: int, h_den: int) -> list[DI]:
    out = []
    for k in range(total_steps):
        lo0, hi0 = exp_neg_interval(Q(k, h_den), bits=110)
        lo1, hi1 = exp_neg_interval(Q(k + 1, h_den), bits=110)
        out.append(DI.rational_bounds(lo0 - hi1, hi0 - lo1))
    return out


def weight_integrals_range(start_step: int, count: int, h_den: int) -> list[DI]:
    if start_step < 0 or count < 0:
        raise ValueError("weight interval range must be nonnegative")
    out = []
    for k in range(start_step, start_step + count):
        lo0, hi0 = exp_neg_interval(Q(k, h_den), bits=110)
        lo1, hi1 = exp_neg_interval(Q(k + 1, h_den), bits=110)
        out.append(DI.rational_bounds(lo0 - hi1, hi0 - lo1))
    return out


def advance_prefix(state: PrefixState, *, m: int, steps: int, h_den: int, weights: list[DI]) -> PrefixState:
    block = compile_block(m)
    c = list(state.center)
    r = list(state.radius)
    integ = state.integral
    min_target = state.min_target_tube_lo
    max_radius = state.max_radius
    if len(weights) == steps:
        local_weights = True
    elif len(weights) >= state.step_index + steps:
        local_weights = False
    else:
        raise ValueError("insufficient exponential-weight intervals for requested steps")
    start_step = state.step_index
    for kk in range(start_step, start_step + steps):
        box, fB, J = _tube(c, r, block, h_den)
        min_target = min(min_target, box[block.target_index].lo)

        # Rigorous quadrature: the entire step's target lies in the tube.
        w = weights[kk - start_step] if local_weights else weights[kk]
        integ = integ + w * box[block.target_index]

        # Point rate and dyadic center Euler update.
        point = [DI.point_int(x) for x in c]
        fC = block.f(point)
        cnew = [0] * block.dim
        ferr = [0] * block.dim
        for i, fi in enumerate(fC):
            mid = fi.midpoint()
            ferr[i] = fi.radius_about(mid)
            dq, derr = _round_step_delta(mid, h_den)
            cnew[i] = c[i] + dq
            ferr[i] = _ceil_ratio(ferr[i], h_den) + derr

        # Componentwise radius propagation with |I+hJ(B)|, preserving stable
        # negative diagonal cancellation instead of replacing it by 1+h|J|.
        rnew = [0] * block.dim
        f_abs = [x.abs_upper() for x in fB]
        for i in range(block.dim):
            coeffs = {j: val for j, val in J[i]}
            prop = 0
            g2 = 0
            for j in range(block.dim):
                Jij = coeffs.get(j, ZERO)
                hJ = Jij / h_den
                Mij = hJ + (ONE if i == j else ZERO)
                prop += _ceil_scaled_product(Mij.abs_upper(), r[j])
                if Jij.lo != 0 or Jij.hi != 0:
                    g2 += _ceil_scaled_product(Jij.abs_upper(), f_abs[j])
            trunc = _ceil_ratio(g2, 2 * h_den * h_den)
            rnew[i] = prop + trunc + ferr[i] + 2

        # THEORY §39.24: every reachable q=1 mechanical pair is the same exact
        # constant-coefficient subflow.  Replace its generic Euler endpoint by
        # one shared semigroup/nonautonomous-convolution enclosure.  The moving
        # first-exit tube remains the certified whole-step enclosure used by
        # quadrature and forcing evaluation, so no intermediate behavior is
        # omitted and the stiff homogeneous flow is not paid twice.
        if block.q1_indices is not None:
            mech_c, mech_r = _q1_mechanical_endpoint(block, c, r, box, h_den=h_den)
            for ii, idx in enumerate(block.q1_indices):
                cnew[idx] = mech_c[ii]
                rnew[idx] = mech_r[ii]

        c, r = cnew, rnew
        max_radius = max(max_radius, max(r))
    return PrefixState(state.step_index + steps, c, r, integ, min_target, max_radius)


def state_report(state: PrefixState, *, h_den: int) -> dict:
    return {
        "step_index": state.step_index,
        "time": state.step_index / h_den,
        "integral_lower": state.integral.lo / SCALE,
        "integral_upper": state.integral.hi / SCALE,
        "min_target_tube_lower": state.min_target_tube_lo / SCALE,
        "max_component_radius": state.max_radius / SCALE,
    }


def dump_prefix_state(path: str | Path, state: PrefixState, *, m: int, h_den: int) -> None:
    """Persist the exact dyadic proof state; all integers are hex-encoded."""
    payload = {
        "schema": "A124_kappa3_validated_prefix_v1_hex",
        "m": int(m),
        "h_den": int(h_den),
        "bits": BITS,
        "step_index": int(state.step_index),
        "center": [hex(int(x)) for x in state.center],
        "radius": [hex(int(x)) for x in state.radius],
        "integral": [hex(int(state.integral.lo)), hex(int(state.integral.hi))],
        "min_target_tube_lo": hex(int(state.min_target_tube_lo)),
        "max_radius": hex(int(state.max_radius)),
    }
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
    tmp.replace(p)


def _hex_int(text: str) -> int:
    return int(text, 16)


def load_prefix_state(path: str | Path, *, m: int, h_den: int) -> PrefixState:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if payload.get("schema") != "A124_kappa3_validated_prefix_v1_hex":
        raise ValueError("wrong kappa3 prefix checkpoint schema")
    if int(payload["m"]) != int(m) or int(payload["h_den"]) != int(h_den):
        raise ValueError("kappa3 prefix checkpoint controls mismatch")
    if int(payload["bits"]) != BITS:
        raise ValueError("kappa3 prefix checkpoint dyadic precision mismatch")
    block = compile_block(m)
    center = [_hex_int(x) for x in payload["center"]]
    radius = [_hex_int(x) for x in payload["radius"]]
    if len(center) != block.dim or len(radius) != block.dim:
        raise ValueError("kappa3 prefix checkpoint dimension mismatch")
    ilo, ihi = payload["integral"]
    return PrefixState(
        step_index=int(payload["step_index"]),
        center=center,
        radius=radius,
        integral=DI(_hex_int(ilo), _hex_int(ihi)),
        min_target_tube_lo=_hex_int(payload["min_target_tube_lo"]),
        max_radius=_hex_int(payload["max_radius"]),
    )
