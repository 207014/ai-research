"""Exact-interval physical evaluator for THEORY.md §§40.18--40.19.

This module is deliberately below the time integrator.  It evaluates one
actual finite-probe live future and the two pre-registered unnormalised m=3+
Schur directions in a single dual interval algebra over the exact canonical
HEX7 model.  It introduces no new physics and performs no morphology update.

The dual coefficients are:
  b : finite-probe live state,
  s : Hhat_sum directional tangent,
  d : Hhat_diff directional tangent.

Only first tangents are represented.  The temporary probe is stored by its
constant trace T and traceless coordinates D=Pxx-Pyy, O=2Pxy.  The diff
persistent tangent is stored the same way on the six boundary materials.
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from math import factorial, isqrt
from typing import Sequence

from brain3.validated_response import Q, exp_neg_interval, sqrt_upper
from brain3.validated_mixed_response import RI, as_ri
from brain3.validated_hex7_feedback import (
    Hex7FeedbackFixture,
    build_hex7_feedback_fixture,
    _ri_sqrt,
)


# Fixed-dyadic interval backend used by the §40.23 prefix proof.  The existing
# RI/Fraction backend remains the reference algebra for formula/identity gates;
# DI is only a faster outward representation of the same real intervals.
_DI_BITS = 88
_DI_SCALE = 1 << _DI_BITS


def _ceil_div(n: int, d: int) -> int:
    if d <= 0:
        raise ValueError("positive divisor required")
    return -((-n) // d)


@dataclass(frozen=True)
class DI:
    """Outward fixed-dyadic interval with denominator 2**_DI_BITS."""

    lo: int
    hi: int

    def __post_init__(self) -> None:
        if self.lo > self.hi:
            raise ValueError("empty dyadic interval")

    @staticmethod
    def _q_bounds(x) -> tuple[Q, Q]:
        if isinstance(x, DI):
            return Q(x.lo, _DI_SCALE), Q(x.hi, _DI_SCALE)
        if isinstance(x, RI):
            return x.lo, x.hi
        q = Q(x)
        return q, q

    @classmethod
    def point(cls, x) -> "DI":
        lo_q, hi_q = cls._q_bounds(x)
        lo = (lo_q.numerator * _DI_SCALE) // lo_q.denominator
        hi = _ceil_div(hi_q.numerator * _DI_SCALE, hi_q.denominator)
        return cls(lo, hi)

    @classmethod
    def from_scaled(cls, lo: int, hi: int) -> "DI":
        return cls(int(lo), int(hi))

    def lo_q(self) -> Q:
        return Q(self.lo, _DI_SCALE)

    def hi_q(self) -> Q:
        return Q(self.hi, _DI_SCALE)

    def mid_q(self) -> Q:
        return Q(self.lo + self.hi, 2 * _DI_SCALE)

    def rad_q(self) -> Q:
        return Q(self.hi - self.lo, 2 * _DI_SCALE)

    def abs_upper_q(self) -> Q:
        return Q(max(abs(self.lo), abs(self.hi)), _DI_SCALE)

    def __neg__(self) -> "DI":
        return DI(-self.hi, -self.lo)

    def __add__(self, other) -> "DI":
        o = DI.point(other)
        return DI(self.lo + o.lo, self.hi + o.hi)

    __radd__ = __add__

    def __sub__(self, other) -> "DI":
        return self + (-DI.point(other))

    def __rsub__(self, other) -> "DI":
        return DI.point(other) - self

    def __mul__(self, other) -> "DI":
        o = DI.point(other)
        p = (
            self.lo * o.lo,
            self.lo * o.hi,
            self.hi * o.lo,
            self.hi * o.hi,
        )
        return DI(min(p) // _DI_SCALE, _ceil_div(max(p), _DI_SCALE))

    __rmul__ = __mul__

    @staticmethod
    def _floor_ratio(n: int, d: int) -> int:
        if d < 0:
            n, d = -n, -d
        return n // d

    @staticmethod
    def _ceil_ratio(n: int, d: int) -> int:
        if d < 0:
            n, d = -n, -d
        return _ceil_div(n, d)

    def reciprocal(self) -> "DI":
        if self.lo <= 0 <= self.hi:
            raise ZeroDivisionError("dyadic interval reciprocal crosses zero")
        n = _DI_SCALE * _DI_SCALE
        vals = ((n, self.lo), (n, self.hi))
        lo = min(self._floor_ratio(a, b) for a, b in vals)
        hi = max(self._ceil_ratio(a, b) for a, b in vals)
        return DI(lo, hi)

    def __truediv__(self, other) -> "DI":
        return self * DI.point(other).reciprocal()

    def __rtruediv__(self, other) -> "DI":
        return DI.point(other) / self

    def sqrt(self) -> "DI":
        if self.lo < 0:
            raise ValueError("sqrt interval crosses negative values")
        lo = isqrt(self.lo * _DI_SCALE)
        target = self.hi * _DI_SCALE
        hi = isqrt(target)
        if hi * hi < target:
            hi += 1
        return DI(lo, hi)

    def positive_part(self) -> "DI":
        return DI(max(0, self.lo), max(0, self.hi))

    def square(self) -> "DI":
        """Exact dependency-aware enclosure of x^2 for one interval x."""
        if self.lo <= 0 <= self.hi:
            lo = 0
        else:
            lo_num = min(self.lo * self.lo, self.hi * self.hi)
            lo = lo_num // _DI_SCALE
        hi_num = max(self.lo * self.lo, self.hi * self.hi)
        hi = _ceil_div(hi_num, _DI_SCALE)
        return DI(lo, hi)


@dataclass(frozen=True)
class JI:
    """Nested proof dual: interval value plus one interval Jacobian action."""

    v: DI
    t: DI

    @classmethod
    def point(cls, x) -> "JI":
        if isinstance(x, JI):
            return x
        return cls(DI.point(x), DI.point(0))

    def __neg__(self) -> "JI":
        return JI(-self.v, -self.t)

    def __add__(self, other) -> "JI":
        o = JI.point(other)
        return JI(self.v + o.v, self.t + o.t)

    __radd__ = __add__

    def __sub__(self, other) -> "JI":
        return self + (-JI.point(other))

    def __rsub__(self, other) -> "JI":
        return JI.point(other) - self

    def __mul__(self, other) -> "JI":
        o = JI.point(other)
        return JI(self.v * o.v, self.t * o.v + self.v * o.t)

    __rmul__ = __mul__

    def reciprocal(self) -> "JI":
        inv = self.v.reciprocal()
        return JI(inv, -self.t * inv * inv)

    def __truediv__(self, other) -> "JI":
        return self * JI.point(other).reciprocal()

    def __rtruediv__(self, other) -> "JI":
        return JI.point(other) / self

    def sqrt(self) -> "JI":
        root = self.v.sqrt()
        return JI(root, self.t / (DI.point(2) * root))

    def positive_part(self) -> "JI":
        pv = self.v.positive_part()
        if self.v.hi <= 0:
            pt = DI.point(0)
        elif self.v.lo >= 0:
            pt = self.t
        else:
            # Generalized derivative of max(x,0) on a box crossing zero:
            # alpha*t, alpha in [0,1].  This is only used inside globally C1
            # positive-square expressions, where it encloses the true second
            # directional derivative across the branch join.
            alpha = DI.from_scaled(0, _DI_SCALE)
            pt = alpha * self.t
        return JI(pv, pt)

    def square(self) -> "JI":
        return JI(self.v.square(), DI.point(2) * self.v * self.t)

    def lo_q(self) -> Q:
        return self.v.lo_q()

    def hi_q(self) -> Q:
        return self.v.hi_q()

    def abs_upper_q(self) -> Q:
        return self.v.abs_upper_q()


def _scalar_point_like(reference, x):
    if isinstance(x, type(reference)):
        return x
    return type(reference).point(x)


def _scalar_zero_like(reference):
    return type(reference).point(0)


def _scalar_sqrt(x):
    if isinstance(x, RI):
        return _ri_sqrt(x)
    return x.sqrt()


def _scalar_positive_part(x):
    if isinstance(x, RI):
        return RI.outward(max(Q(0), x.lo), max(Q(0), x.hi))
    return x.positive_part()


def _scalar_square(x):
    if isinstance(x, RI):
        if x.lo <= 0 <= x.hi:
            return RI.outward(Q(0), max(x.lo * x.lo, x.hi * x.hi))
        return RI.outward(
            min(x.lo * x.lo, x.hi * x.hi),
            max(x.lo * x.lo, x.hi * x.hi),
        )
    return x.square()


def _scalar_bounds_q(x) -> tuple[Q, Q]:
    if isinstance(x, RI):
        return x.lo, x.hi
    if isinstance(x, DI):
        return x.lo_q(), x.hi_q()
    if isinstance(x, JI):
        return x.v.lo_q(), x.v.hi_q()
    raise TypeError(f"unsupported scalar interval type {type(x)!r}")


def _owner_phase_reference_row_q(
    fx: Hex7FeedbackFixture,
) -> tuple[Q, ...]:
    """§40.33 frozen rational raw-velocity -> probe phase-rate row.

    The row uses exactly the same rational midpoint reference geometry as the
    strict mechanical semigroup.  It is a proof-coordinate object only; the
    true algebraic local spin remains in ``actual_m3_spin`` and every mismatch
    is retained in the explicit relative-phase residual.
    """
    row = [Q(0) for _ in range(14)]
    owner = fx.owner
    for i, j in fx.mat_edges:
        if owner not in (i, j):
            continue
        d: list[Q] = []
        for c in range(2):
            lo, hi = _scalar_bounds_q(fx.positions[j][c] - fx.positions[i][c])
            d.append((lo + hi) / 2)
        d_perp = (-d[1], d[0])
        for c in range(2):
            coeff = Q(2, 3) * d_perp[c]
            row[2 * j + c] += coeff
            row[2 * i + c] -= coeff
    return tuple(row)


def _owner_phase_reference_action(
    fx: Hex7FeedbackFixture,
    values: Sequence[object],
):
    """Apply the fixed §40.33 rational row without changing scalar backend."""
    if len(values) != 14:
        raise ValueError("owner phase reference action requires 14 mechanical values")
    like = values[0]
    out = _scalar_zero_like(like)
    for coeff, value in zip(
        _owner_phase_reference_row_q(fx), values, strict=True
    ):
        out = out + _scalar_point_like(like, coeff) * value
    return out


@dataclass(frozen=True)
class D2:
    b: object
    s: object
    d: object

    @staticmethod
    def constant(x, *, scalar_type=RI) -> "D2":
        if isinstance(x, scalar_type):
            b = x
        elif scalar_type is RI:
            b = as_ri(x)
        else:
            b = scalar_type.point(x)
        z = scalar_type.point(0)
        return D2(b, z, z)

    @staticmethod
    def variable(base, sum_tangent=0, diff_tangent=0, *, scalar_type=RI) -> "D2":
        def cv(x):
            if isinstance(x, scalar_type):
                return x
            if scalar_type is RI:
                return as_ri(x)
            return scalar_type.point(x)
        return D2(cv(base), cv(sum_tangent), cv(diff_tangent))

    def _constant_like(self, x) -> "D2":
        z = _scalar_zero_like(self.b)
        return D2(_scalar_point_like(self.b, x), z, z)

    def __neg__(self) -> "D2":
        return D2(-self.b, -self.s, -self.d)

    def __add__(self, other) -> "D2":
        o = other if isinstance(other, D2) else self._constant_like(other)
        return D2(self.b + o.b, self.s + o.s, self.d + o.d)

    __radd__ = __add__

    def __sub__(self, other) -> "D2":
        return self + (-(other if isinstance(other, D2) else self._constant_like(other)))

    def __rsub__(self, other) -> "D2":
        return self._constant_like(other) - self

    def __mul__(self, other) -> "D2":
        o = other if isinstance(other, D2) else self._constant_like(other)
        return D2(
            self.b * o.b,
            self.s * o.b + self.b * o.s,
            self.d * o.b + self.b * o.d,
        )

    __rmul__ = __mul__

    def reciprocal(self) -> "D2":
        inv = self.b.reciprocal()
        inv2 = inv * inv
        return D2(inv, -self.s * inv2, -self.d * inv2)

    def __truediv__(self, other) -> "D2":
        o = other if isinstance(other, D2) else self._constant_like(other)
        return self * o.reciprocal()

    def __rtruediv__(self, other) -> "D2":
        return self._constant_like(other) / self

    def square(self) -> "D2":
        two = _scalar_point_like(self.b, 2)
        return D2(
            _scalar_square(self.b),
            two * self.b * self.s,
            two * self.b * self.d,
        )


def as_d2(x, *, like: D2 | None = None) -> D2:
    if isinstance(x, D2):
        return x
    if like is None:
        return D2.constant(x)
    return like._constant_like(x)


def d2_sqrt(x: D2) -> D2:
    r = _scalar_sqrt(x.b)
    inv2r = r.reciprocal() / 2
    return D2(r, x.s * inv2r, x.d * inv2r)


def d2_positive_square(x: D2) -> D2:
    """C1 map max(x,0)^2 with a rigorous derivative interval at x=0."""
    p = _scalar_positive_part(x.b)
    coeff = Q(2) * p
    return D2(p * p, coeff * x.s, coeff * x.d)


def _dot(a: Sequence[D2], b: Sequence[D2]) -> D2:
    if not a:
        raise ValueError("empty dual dot product")
    out = a[0] * 0
    for x, y in zip(a, b, strict=True):
        out = out + (x.square() if x is y else x * y)
    return out


def _phi(e: D2) -> D2:
    return e / (e + 1)


def _kernel_from_squared_distance(s: D2) -> D2:
    # Canonical cutoff = 5/4.  The positive-square representation is globally
    # C1 and therefore remains valid even when an env/material pair crosses the
    # compact resource cutoff.
    z = as_d2(1, like=s) - s / Q(25, 16)
    return d2_positive_square(z)


def _cohesive_gradient(r: D2) -> D2:
    """Canonical wheel-edge dU/dr on the §40.15 certified r<5/4 chamber.

    Compression: 96(r-1).
    Tension:     96(r-1)-384(r-1)^2.
    The combined C1 formula is 96d-384 max(d,0)^2.
    """
    d = r - 1
    return Q(96) * d - Q(384) * d2_positive_square(d)


def _cohesive_reference_split(
    fx: Hex7FeedbackFixture,
    i: int,
    j: int,
    xi: Sequence[D2],
    xj: Sequence[D2],
):
    """Exact §40.25 reference-linear + nonlinear cohesive pair split.

    The returned ``total`` is algebraically identical to the canonical
    cohesive force on endpoint ``i`` throughout the certified r<5/4 chamber.
    ``residual`` has value and first derivative zero at the regular reference;
    it is the only cohesive term the §40.24 semigroup proof encloses.
    """
    if len(xi) != 2 or len(xj) != 2:
        raise ValueError("HEX7 cohesive split requires 2-D endpoint coordinates")
    like = xi[0]
    dx = [xj[c] - xi[c] for c in range(2)]
    n0 = [
        as_d2(fx.positions[j][c], like=like)
        - as_d2(fx.positions[i][c], like=like)
        for c in range(2)
    ]
    zedge = [dx[c] - n0[c] for c in range(2)]
    alpha = _dot(n0, zedge)
    beta = _dot(zedge, zedge)
    s = _dot(dx, dx)
    r = d2_sqrt(s)
    one = as_d2(1, like=like)
    d = (Q(2) * alpha + beta) / (r + one)
    n = [dx[c] / r for c in range(2)]

    # Exact dependency-preserving identities from THEORY §40.25.
    n_minus_n0 = [
        (zedge[c] - d * n0[c]) / r
        for c in range(2)
    ]
    d_minus_alpha = (beta - alpha * d) / (r + one)
    dpos2 = d2_positive_square(d)
    linear = [Q(96) * alpha * n0[c] for c in range(2)]
    smooth_residual = [
        Q(96) * (d * n_minus_n0[c] + d_minus_alpha * n0[c])
        for c in range(2)
    ]
    tension_residual = [
        -Q(384) * dpos2 * n[c]
        for c in range(2)
    ]
    residual = [
        smooth_residual[c] + tension_residual[c]
        for c in range(2)
    ]
    total = [linear[c] + residual[c] for c in range(2)]
    return total, residual, n, s, r, smooth_residual, tension_residual


def _actual_m3_mechanical_force_terms(
    fx: Hex7FeedbackFixture,
    x: Sequence[Sequence[D2]],
    e: Sequence[D2],
    Teff,
):
    """Shared canonical mechanical pair evaluator plus §40.25 residual view."""
    zero = x[0][0] * 0
    total_force = [[zero, zero] for _ in range(7)]
    residual_force = [[zero, zero] for _ in range(7)]
    smooth_force = [[zero, zero] for _ in range(7)]
    tension_force = [[zero, zero] for _ in range(7)]
    active_force = [[zero, zero] for _ in range(7)]
    active_pairs = []
    for i, j in fx.mat_edges:
        (
            cohesive,
            cohesive_residual,
            n,
            s,
            _r,
            cohesive_smooth,
            cohesive_tension,
        ) = _cohesive_reference_split(
            fx, i, j, x[i], x[j]
        )
        W = _kernel_from_squared_distance(s)
        ai = _phi(e[i]) * W * _tensor_proj(n, Teff[i])
        aj = _phi(e[j]) * W * _tensor_proj(n, Teff[j])
        active = [(ai + aj) * n[c] for c in range(2)]
        pair = [cohesive[c] + active[c] for c in range(2)]
        pair_residual = [cohesive_residual[c] + active[c] for c in range(2)]
        for c in range(2):
            total_force[i][c] = total_force[i][c] + pair[c]
            total_force[j][c] = total_force[j][c] - pair[c]
            residual_force[i][c] = residual_force[i][c] + pair_residual[c]
            residual_force[j][c] = residual_force[j][c] - pair_residual[c]
            smooth_force[i][c] = smooth_force[i][c] + cohesive_smooth[c]
            smooth_force[j][c] = smooth_force[j][c] - cohesive_smooth[c]
            tension_force[i][c] = tension_force[i][c] + cohesive_tension[c]
            tension_force[j][c] = tension_force[j][c] - cohesive_tension[c]
            active_force[i][c] = active_force[i][c] + active[c]
            active_force[j][c] = active_force[j][c] - active[c]
        active_pairs.append((i, j, n, W, ai, aj))
    return (
        total_force,
        residual_force,
        active_pairs,
        smooth_force,
        tension_force,
        active_force,
    )


def _actual_m3_spin_from_mechanics(
    x: Sequence[Sequence[D2]],
    vel: Sequence[Sequence[D2]],
    active_pairs,
) -> tuple[D2, ...]:
    """Canonical local rigid spin from the already-evaluated wheel mechanics."""
    zero = x[0][0] * 0
    spin_num = [zero for _ in range(7)]
    spin_den = [zero for _ in range(7)]
    for i, j, _n, W, _ai, _aj in active_pairs:
        dx = [x[j][c] - x[i][c] for c in range(2)]
        dv = [vel[j][c] - vel[i][c] for c in range(2)]
        dperp = [-dx[1], dx[0]]
        num = W * _dot(dperp, dv)
        den = W * _dot(dx, dx)
        spin_num[i] = spin_num[i] + num
        spin_num[j] = spin_num[j] + num
        spin_den[i] = spin_den[i] + den
        spin_den[j] = spin_den[j] + den
    return tuple(spin_num[i] / spin_den[i] for i in range(7))


def _actual_m3_owner_relative_phase_from_mechanics(
    fx: Hex7FeedbackFixture,
    x: Sequence[Sequence[D2]],
    vel: Sequence[Sequence[D2]],
    active_pairs,
) -> tuple[object, object]:
    """§40.35 coefficient-first ``2*domega-Chat*dvel`` for the owner.

    The direct quotient-rule form is algebraically identical to differentiating
    the canonical rigid-fit spin.  Its only purpose is to preserve the common
    velocity dependency *before* intervalization: for every mechanical velocity
    coordinate the current spin coefficient and the frozen proof row are first
    subtracted, and only then multiplied by the killed velocity tangent.
    """
    owner = fx.owner
    zero = x[0][0].b * 0
    numerator = zero
    denominator = zero
    velocity_coeff = [zero for _ in range(14)]
    incident = []

    for i, j, _n, W, _ai, _aj in active_pairs:
        if owner not in (i, j):
            continue
        dx = [x[j][c] - x[i][c] for c in range(2)]
        dv = [vel[j][c] - vel[i][c] for c in range(2)]
        db = [dx[c].b for c in range(2)]
        vb = [dv[c].b for c in range(2)]
        wb = W.b
        dperp_b = [-db[1], db[0]]
        cross_b = dperp_b[0] * vb[0] + dperp_b[1] * vb[1]
        r2_b = db[0] * db[0] + db[1] * db[1]
        numerator = numerator + wb * cross_b
        denominator = denominator + wb * r2_b
        for c in range(2):
            coeff = wb * dperp_b[c]
            velocity_coeff[2 * j + c] = velocity_coeff[2 * j + c] + coeff
            velocity_coeff[2 * i + c] = velocity_coeff[2 * i + c] - coeff
        incident.append((dx, dv, W, db, vb, wb, cross_b, r2_b))

    two = _scalar_point_like(denominator, 2)
    two_over_den = two / denominator
    two_num_over_den2 = two * numerator / (denominator * denominator)
    chat = _owner_phase_reference_row_q(fx)

    def one_direction(attr: str):
        geom_num = zero
        den_tangent = zero
        vel_tangent: list[object] = []
        for i in range(7):
            for c in range(2):
                vel_tangent.append(getattr(vel[i][c], attr))

        for dx, _dv, W, db, vb, wb, cross_b, r2_b in incident:
            dt = [getattr(dx[c], attr) for c in range(2)]
            wt = getattr(W, attr)
            dperp_t = [-dt[1], dt[0]]
            geom_num = geom_num + wt * cross_b + wb * (
                dperp_t[0] * vb[0] + dperp_t[1] * vb[1]
            )
            den_tangent = den_tangent + wt * r2_b + two * wb * (
                db[0] * dt[0] + db[1] * dt[1]
            )

        out = zero
        for q in range(14):
            current_coeff = two_over_den * velocity_coeff[q]
            frozen_coeff = _scalar_point_like(current_coeff, chat[q])
            out = out + (current_coeff - frozen_coeff) * vel_tangent[q]
        out = out + two_over_den * geom_num - two_num_over_den2 * den_tangent
        return out

    return one_direction("s"), one_direction("d")


def actual_m3_owner_relative_phase(
    fx: Hex7FeedbackFixture,
    state: ActualM3State,
    *,
    sum_structure_weight=None,
) -> tuple[object, object]:
    """Shared §40.35 direct relative-spin readout for proof coordinates."""
    z = state.fast
    x = [list(z[2 * i : 2 * i + 2]) for i in range(7)]
    e = list(z[20:27])
    Teff = _effective_tensors(
        fx, state, sum_structure_weight=sum_structure_weight
    )
    vel, _residual, active_pairs, _smooth, _tension, _active = _actual_m3_mechanical_force_terms(
        fx, x, e, Teff
    )
    return _actual_m3_owner_relative_phase_from_mechanics(
        fx, x, vel, active_pairs
    )


def actual_m3_spin(
    fx: Hex7FeedbackFixture,
    state: ActualM3State,
    *,
    sum_structure_weight=None,
) -> tuple[D2, ...]:
    """Shared readout of canonical local spin for §40.26 proof geometry."""
    z = state.fast
    x = [list(z[2 * i : 2 * i + 2]) for i in range(7)]
    e = list(z[20:27])
    Teff = _effective_tensors(
        fx, state, sum_structure_weight=sum_structure_weight
    )
    forces, _residual, active_pairs, _smooth, _tension, _active = _actual_m3_mechanical_force_terms(
        fx, x, e, Teff
    )
    return _actual_m3_spin_from_mechanics(x, forces, active_pairs)


def actual_m3_corotation_residuals(
    fx: Hex7FeedbackFixture,
    state: ActualM3State,
    *,
    omega_reference: Sequence[object],
    sum_structure_weight=None,
) -> tuple[tuple[object, object], ...]:
    """§40.26 residuals after exact constant-skew semigroup removal.

    Group order is owner probe base, owner probe killed-sum, owner probe
    killed-diff, then the six boundary persistent killed-diff tensors.  This
    function deliberately evaluates the residual algebraically; it never
    intervalizes the full corotation RHS and subtracts the skew block later.
    """
    if len(omega_reference) != 7:
        raise ValueError("HEX7 corotation residual needs seven spin references")
    omega = actual_m3_spin(
        fx, state, sum_structure_weight=sum_structure_weight
    )
    op = omega[fx.owner]
    ref_owner = _scalar_point_like(op.b, omega_reference[fx.owner])
    dw = op.b - ref_owner
    two = _scalar_point_like(op.b, 2)

    # Base probe orientation residual: 2(omega-omega_c) J v.
    base = (
        -two * dw * state.probe_O.b,
        two * dw * state.probe_D.b,
    )
    # Killed tangent residuals additionally contain 2 delta_omega J v_base.
    sum_res = (
        -two * dw * state.probe_O.s - two * op.s * state.probe_O.b,
        two * dw * state.probe_D.s + two * op.s * state.probe_D.b,
    )
    diff_res = (
        -two * dw * state.probe_O.d - two * op.d * state.probe_O.b,
        two * dw * state.probe_D.d + two * op.d * state.probe_D.b,
    )

    out: list[tuple[object, object]] = [base, sum_res, diff_res]
    for k in range(6):
        ob = omega[1 + k].b
        ref = _scalar_point_like(ob, omega_reference[1 + k])
        dwo = ob - ref
        two_k = _scalar_point_like(ob, 2)
        out.append((
            -two_k * dwo * state.sdiff_O[k],
            two_k * dwo * state.sdiff_D[k],
        ))
    return tuple(out)


def _tensor_from_tdo(T: D2, D: D2, O: D2):
    return (
        ((T + D) / 2, O / 2),
        (O / 2, (T - D) / 2),
    )


def _tensor_add(a, b):
    return tuple(
        tuple(a[i][j] + b[i][j] for j in range(2))
        for i in range(2)
    )


def _tensor_proj(n: Sequence[D2], T) -> D2:
    if not n:
        raise ValueError("empty tensor direction")
    out = n[0] * 0
    for a in range(2):
        for b in range(2):
            out = out + n[a] * T[a][b] * n[b]
    return out


@dataclass(frozen=True)
class ActualM3State:
    # fast order: 14 positions, 6 environment C, 7 material e, source
    fast: tuple[D2, ...]
    # owner temporary probe T is constant; D/O corotate.
    probe_T: D2
    probe_D: D2
    probe_O: D2
    # Hhat_diff persistent traceless coordinates for boundary k=0..5.
    sdiff_D: tuple[RI, ...]
    sdiff_O: tuple[RI, ...]
    # owner e(0+) dual value, used to recover q=e-e(0+) exactly.
    owner_e_initial: D2

    def __post_init__(self) -> None:
        if len(self.fast) != 28:
            raise ValueError("actual HEX7 fast state must have dimension 28")
        if len(self.sdiff_D) != 6 or len(self.sdiff_O) != 6:
            raise ValueError("m3+ diff corotation state must have six boundary entries")


@dataclass(frozen=True)
class ActualM3Rate:
    fast: tuple[D2, ...]
    probe_D: D2
    probe_O: D2
    sdiff_D: tuple[RI, ...]
    sdiff_O: tuple[RI, ...]
    # Objective local spin readout from the *same* mechanics DAG that produced
    # ``fast``.  Carrying it with the rate prevents interval dependency loss
    # when proof coordinates need both velocity and spin (§40.35).
    omega: tuple[D2, ...] | None = None

    def __post_init__(self) -> None:
        if len(self.fast) != 28:
            raise ValueError("actual HEX7 fast rate must have dimension 28")
        if len(self.sdiff_D) != 6 or len(self.sdiff_O) != 6:
            raise ValueError("m3+ diff corotation rate must have six boundary entries")
        if self.omega is not None and len(self.omega) != 7:
            raise ValueError("actual HEX7 local spin readout must have seven entries")


def _zero_d2() -> D2:
    return D2.constant(0)


def initial_actual_m3_state(
    fx: Hex7FeedbackFixture,
    *,
    u,
    cos2theta,
    sin2theta,
    scalar_type=RI,
) -> ActualM3State:
    """Initial live state after the actual owner-local atomic probe debit."""
    if fx.n_material != 7 or fx.n_env != 6 or fx.owner != 1:
        raise ValueError("actual m3 proof requires the frozen HEX7 boundary owner")
    ulo, uhi = _scalar_bounds_q(u)
    if ulo < 0 or uhi > 1:
        raise ValueError("descriptor u must lie in [0,1]")

    def S(x):
        if isinstance(x, scalar_type):
            return x
        if scalar_type is RI:
            return as_ri(x)
        return scalar_type.point(x)

    dr = Q(-27, 40000)
    de_sum = Q(-500, 2943)
    da_sum = Q(-2000, 238383)
    amp = Q(1, 9)

    fast: list[D2] = []
    # Positions and both Schur-direction radial tangents.
    for i in range(7):
        if i == 0:
            sigma = Q(0)
            n = (S(0), S(0))
        else:
            k = i - 1
            sigma = Q(1 if k % 2 == 0 else -1)
            n = (S(fx.positions[i][0]), S(fx.positions[i][1]))
        for c in range(2):
            tangent = S(sigma * dr) * n[c]
            fast.append(D2.variable(
                fx.positions[i][c], tangent, tangent, scalar_type=scalar_type
            ))

    # Environment resource.
    fast.extend(
        D2.variable(Q(1, 4), 0, 0, scalar_type=scalar_type) for _ in range(6)
    )

    # Material resource.  Hhat_sum carries alternating boundary resource;
    # Hhat_diff has exact zero resource coefficient.  The owner birth debit
    # contributes -4*a*u to the base and -4*delta_a*u to Hhat_sum.
    owner_e_initial: D2 | None = None
    for i in range(7):
        if i == 0:
            val = D2.variable(1, 0, 0, scalar_type=scalar_type)
        else:
            k = i - 1
            sigma = Q(1 if k % 2 == 0 else -1)
            if i == fx.owner:
                # Use the same canonical expression tree as the §40.23 q
                # reconstruction so fixed-dyadic outward rounding is identical.
                val = _owner_initial_reference(like=S(0), w=S(1), u=u)
            else:
                val = D2(S(1), S(sigma * de_sum), S(0))
        fast.append(val)
        if i == fx.owner:
            owner_e_initial = val
    assert owner_e_initial is not None

    fast.append(D2.variable(2, 0, 0, scalar_type=scalar_type))  # finite source inventory

    # Temporary owner probe.  Trace is exactly a*u; descriptor direction is
    # independent of the base-state Schur perturbation.
    T = D2(S(amp) * u, S(da_sum) * u, S(0))
    Dp = T * as_d2(cos2theta, like=T)
    Op = T * as_d2(sin2theta, like=T)

    # Hhat_diff persistent tensors sigma(nn^T-tt^T), represented by
    # D=Sxx-Syy and O=2Sxy.  Their amount is fixed; only objective angle moves.
    sd: list[object] = []
    so: list[object] = []
    for k in range(6):
        i = 1 + k
        sigma = Q(1 if k % 2 == 0 else -1)
        nx, ny = S(fx.positions[i][0]), S(fx.positions[i][1])
        sd.append(S(Q(2) * sigma) * (nx * nx - ny * ny))
        so.append(S(Q(4) * sigma) * nx * ny)

    return ActualM3State(
        fast=tuple(fast),
        probe_T=T,
        probe_D=Dp,
        probe_O=Op,
        sdiff_D=tuple(sd),
        sdiff_O=tuple(so),
        owner_e_initial=owner_e_initial,
    )


def _effective_tensors(
    fx: Hex7FeedbackFixture,
    state: ActualM3State,
    *,
    sum_structure_weight=None,
):
    out = []
    like = state.fast[0]
    zero = like * 0
    zs = _scalar_zero_like(like.b)
    if sum_structure_weight is None:
        sum_structure_weight = _scalar_point_like(like.b, 1)
    for i in range(7):
        if i == 0:
            sigma = Q(0)
            Ts = zero
            Ds = zero
            Os = zero
        else:
            k = i - 1
            sigma = Q(1 if k % 2 == 0 else -1)
            # Hhat_sum = sigma I: trace tangent 2 sigma, no traceless part.
            Ts = D2(
                zs,
                _scalar_point_like(like.b, Q(2) * sigma) * sum_structure_weight,
                zs,
            )
            Ds = D2(zs, zs, state.sdiff_D[k])
            Os = D2(zs, zs, state.sdiff_O[k])
        T = _tensor_from_tdo(Ts, Ds, Os)
        if i == fx.owner:
            P = _tensor_from_tdo(state.probe_T, state.probe_D, state.probe_O)
            T = _tensor_add(T, P)
        out.append(T)
    return tuple(out)


def actual_m3_rate(
    fx: Hex7FeedbackFixture,
    state: ActualM3State,
    *,
    sum_structure_weight=None,
) -> ActualM3Rate:
    """Evaluate the exact canonical live ODE and both Schur tangents."""
    z = state.fast
    x = [list(z[2 * i : 2 * i + 2]) for i in range(7)]
    C = list(z[14:20])
    e = list(z[20:27])
    source = z[27]
    Teff = _effective_tensors(
        fx, state, sum_structure_weight=sum_structure_weight
    )

    zero = z[0] * 0
    (
        forces,
        _mechanical_residual,
        active_pairs,
        _smooth,
        _tension,
        _active,
    ) = _actual_m3_mechanical_force_terms(
        fx, x, e, Teff
    )

    vel = forces  # drag = 1

    # Environment diffusion on the fixed six-cycle.
    env_rate = [zero for _ in range(6)]
    for a, b in fx.env_edges:
        flux = C[a] - C[b]
        env_rate[a] = env_rate[a] - flux
        env_rate[b] = env_rate[b] + flux

    # Environment-material compact exchange.  All 42 pairs are evaluated with
    # the global C1 positive-square kernel; no hidden support switch is assumed.
    mat_env = [zero for _ in range(7)]
    for a in range(6):
        for i in range(7):
            disp = [as_d2(fx.env_positions[a][c], like=z[0]) - x[i][c] for c in range(2)]
            W = _kernel_from_squared_distance(_dot(disp, disp))
            flux = Q(3, 16) * W * (Q(4) * C[a] - e[i])
            env_rate[a] = env_rate[a] - flux
            mat_env[i] = mat_env[i] + flux

    # Material diffusion: support is the same certified wheel.
    mat_int = [zero for _ in range(7)]
    for i, j in fx.mat_edges:
        disp = [x[i][c] - x[j][c] for c in range(2)]
        W = _kernel_from_squared_distance(_dot(disp, disp))
        flux = Q(1, 2) * W * (e[i] - e[j])
        mat_int[i] = mat_int[i] - flux
        mat_int[j] = mat_int[j] + flux

    # Real active mechanical work paid by each endpoint.
    work = [zero for _ in range(7)]
    for i, j, n, _W, ai, aj in active_pairs:
        rel = [vel[j][c] - vel[i][c] for c in range(2)]
        rdot = _dot(n, rel)
        work[i] = work[i] + ai * rdot
        work[j] = work[j] + aj * rdot

    maintenance = []
    for i in range(7):
        tr = Teff[i][0][0] + Teff[i][1][1]
        maintenance.append(Q(1, 10) * _phi(e[i]) * tr)

    # Source/outflow boundary.
    for a in range(6):
        env_rate[a] = env_rate[a] + source / 48 - C[a] / 8
    source_rate = -source / 8

    fast_rate: list[D2] = []
    for i in range(7):
        fast_rate.extend(vel[i])
    fast_rate.extend(env_rate)
    for i in range(7):
        fast_rate.append(mat_env[i] + mat_int[i] + work[i] - maintenance[i])
    fast_rate.append(source_rate)

    # Objective local spin from the same shared wheel mechanics.
    omega = _actual_m3_spin_from_mechanics(x, vel, active_pairs)

    # Temporary owner probe traceless orientation.  Trace amount is constant.
    op = omega[fx.owner]
    probe_D_rate = -Q(2) * op * state.probe_O
    probe_O_rate = Q(2) * op * state.probe_D

    # Hhat_diff persistent tangent has zero base amount, hence only the base
    # spin transports it; delta(omega)*S_base is identically absent.
    sd_rate = []
    so_rate = []
    for k in range(6):
        ob = omega[1 + k].b
        sd_rate.append(-Q(2) * ob * state.sdiff_O[k])
        so_rate.append(Q(2) * ob * state.sdiff_D[k])

    return ActualM3Rate(
        fast=tuple(fast_rate),
        probe_D=probe_D_rate,
        probe_O=probe_O_rate,
        sdiff_D=tuple(sd_rate),
        sdiff_O=tuple(so_rate),
        omega=omega,
    )


def actual_m3_mechanical_residual(
    fx: Hex7FeedbackFixture,
    state: ActualM3State,
    *,
    sum_structure_weight=None,
) -> tuple[D2, ...]:
    """Return only the §40.25 nonlinear mechanical residual in 14 coordinates.

    This is not a second dynamics implementation: it is the residual view of
    the same shared pair evaluator used by ``actual_m3_rate``.  The omitted
    reference-linear term is exactly ``A_x (X-X*)``.
    """
    z = state.fast
    x = [list(z[2 * i : 2 * i + 2]) for i in range(7)]
    e = list(z[20:27])
    Teff = _effective_tensors(
        fx, state, sum_structure_weight=sum_structure_weight
    )
    (
        _total,
        residual,
        _active_pairs,
        _smooth,
        _tension,
        _active,
    ) = _actual_m3_mechanical_force_terms(
        fx, x, e, Teff
    )
    out: list[D2] = []
    for i in range(7):
        out.extend(residual[i])
    if len(out) != 14:
        raise AssertionError("unexpected HEX7 mechanical residual dimension")
    return tuple(out)


def actual_m3_mechanical_residual_components(
    fx: Hex7FeedbackFixture,
    state: ActualM3State,
    *,
    sum_structure_weight=None,
) -> tuple[tuple[D2, ...], tuple[D2, ...], tuple[D2, ...]]:
    """Shared residual ledger: smooth cohesive, tension correction, active.

    These are views of the same canonical pair evaluator used by
    ``actual_m3_rate``; no second dynamics implementation is introduced.
    """
    z = state.fast
    x = [list(z[2 * i : 2 * i + 2]) for i in range(7)]
    e = list(z[20:27])
    Teff = _effective_tensors(
        fx, state, sum_structure_weight=sum_structure_weight
    )
    (
        _total,
        _residual,
        _active_pairs,
        smooth,
        tension,
        active,
    ) = _actual_m3_mechanical_force_terms(fx, x, e, Teff)

    def flatten(v) -> tuple[D2, ...]:
        out: list[D2] = []
        for i in range(7):
            out.extend(v[i])
        if len(out) != 14:
            raise AssertionError("unexpected HEX7 residual component dimension")
        return tuple(out)

    return flatten(smooth), flatten(tension), flatten(active)


def killed_actual_m3_rate(
    fx: Hex7FeedbackFixture,
    state: ActualM3State,
    *,
    w,
    u,
) -> ActualM3Rate:
    """§40.23 exact killed-tangent rate; physical base is unchanged."""
    like = state.fast[0].b
    w = _scalar_point_like(like, w)
    u = _scalar_point_like(like, u)
    zero = _scalar_zero_like(like)
    amp = _scalar_point_like(like, Q(1, 9))
    da = _scalar_point_like(like, Q(-2000, 238383))

    # Reconstruct the killed trace tangent w*delta_a*u without modifying the
    # physical temporary-probe amount a*u.
    probe_T = D2(amp * u, w * da * u, zero)
    eval_state = ActualM3State(
        fast=state.fast,
        probe_T=probe_T,
        probe_D=state.probe_D,
        probe_O=state.probe_O,
        sdiff_D=state.sdiff_D,
        sdiff_O=state.sdiff_O,
        owner_e_initial=state.owner_e_initial,
    )
    raw = actual_m3_rate(
        fx, eval_state, sum_structure_weight=w
    )

    def kill(r: D2, x: D2) -> D2:
        return D2(r.b, r.s - x.s, r.d - x.d)

    return ActualM3Rate(
        fast=tuple(kill(r, x) for r, x in zip(raw.fast, state.fast, strict=True)),
        probe_D=kill(raw.probe_D, state.probe_D),
        probe_O=kill(raw.probe_O, state.probe_O),
        sdiff_D=tuple(
            r - x for r, x in zip(raw.sdiff_D, state.sdiff_D, strict=True)
        ),
        sdiff_O=tuple(
            r - x for r, x in zip(raw.sdiff_O, state.sdiff_O, strict=True)
        ),
        # ``omega`` is a readout, not a killed state coordinate.  Preserve the
        # exact same-DAG spin duals from the un-killed canonical mechanics.
        omega=raw.omega,
    )


def schur_accumulator_rate(state: ActualM3State, *, w, u):
    """Four §40.23h transformed-Schur integrands in (sum,diff) basis."""
    like = state.fast[0].b
    w = _scalar_point_like(like, w)
    u = _scalar_point_like(like, u)
    zero = _scalar_zero_like(like)
    amp = _scalar_point_like(like, Q(1, 9))
    da = _scalar_point_like(like, Q(-2000, 238383))
    de_sum = _scalar_point_like(like, Q(-500, 2943))

    e0_base = _scalar_point_like(like, 1) - _scalar_point_like(like, 4) * amp * u
    e0_sum = w * (de_sum - _scalar_point_like(like, 4) * da * u)
    e0 = D2(e0_base, e0_sum, zero)
    q = state.fast[21] - e0

    a = D2(amp, w * da, zero)
    y_sum = q * (
        u - _scalar_point_like(like, Q(1, 2))
    ) * _scalar_point_like(like, 12) / a
    y_diff = q * state.probe_D * _scalar_point_like(like, 6) / (a * a)

    half = _scalar_point_like(like, Q(1, 2))
    quarter = _scalar_point_like(like, Q(1, 4))
    return (
        half * y_sum.s + quarter * de_sum * w * y_sum.b,
        half * y_sum.d,
        half * y_diff.s + quarter * de_sum * w * y_diff.b,
        half * y_diff.d,
    )


@dataclass(frozen=True)
class ActualM3PrefixState:
    """§§40.23/40.28/40.30/40.33 proof state in phase coordinates."""

    # Same fast order as ActualM3State except index 21 stores q, not owner e.
    fast_q: tuple[D2, ...]
    # Owner temporary-probe objective phase plus §40.33 material-relative
    # killed phase coordinates zeta_sum/zeta_diff.  The historical field names
    # are retained to avoid changing serialized proof-state layout.
    probe_phase_q: object
    probe_phase_sum: object
    probe_phase_diff: object
    probe_phase_chart: int
    # Six half-angle coordinates for persistent Hhat_diff orientation.
    sdiff_phase_q: tuple[object, ...]
    # Exact chart metadata, one bit per boundary material; not ODE coordinates.
    sdiff_phase_chart: tuple[int, ...]
    w: object
    accumulators: tuple[object, object, object, object]
    # Static descriptor proof coordinates, all with zero ODE rate.
    u: object
    probe_c0: object
    probe_s0: object

    def __post_init__(self) -> None:
        if len(self.fast_q) != 28:
            raise ValueError("actual m3 prefix fast/q state must have dimension 28")
        if self.probe_phase_chart not in (0, 1):
            raise ValueError("actual m3 probe phase chart bit must be 0 or 1")
        if len(self.sdiff_phase_q) != 6 or len(self.sdiff_phase_chart) != 6:
            raise ValueError("actual m3 prefix phase state must have six boundary entries")
        if any(x not in (0, 1) for x in self.sdiff_phase_chart):
            raise ValueError("actual m3 phase chart bits must be 0 or 1")


@dataclass(frozen=True)
class ActualM3PrefixProofState:
    """§40.37 joint box + structured mechanical L2 certificate.

    ``state`` is the axis-aligned enclosure used by nonlinear interval
    evaluation.  ``mechanical_centres`` and ``mechanical_l2_radii`` are the
    authoritative semigroup certificates for the base / killed-sum /
    killed-diff 14-D mechanical blocks.  The L2 radii are never reconstructed
    from coordinate widths after initialization.
    """

    state: ActualM3PrefixState
    mechanical_centres: tuple[
        tuple[DI, ...], tuple[DI, ...], tuple[DI, ...]
    ]
    mechanical_l2_radii: tuple[Q, Q, Q]

    def __post_init__(self) -> None:
        if len(self.mechanical_centres) != 3:
            raise ValueError("actual m3 proof state requires three mechanical centres")
        if len(self.mechanical_l2_radii) != 3:
            raise ValueError("actual m3 proof state requires three mechanical L2 radii")
        if any(r < 0 for r in self.mechanical_l2_radii):
            raise ValueError("mechanical L2 radii must be non-negative")

        flat = flatten_actual_m3_prefix_state(self.state)
        for g, centres in enumerate(self.mechanical_centres):
            if len(centres) != 14:
                raise ValueError("each mechanical proof centre must have dimension 14")
            radius = self.mechanical_l2_radii[g]
            rr = _ceil_div(radius.numerator * _DI_SCALE, radius.denominator)
            for k, centre in enumerate(centres):
                if not isinstance(centre, DI) or centre.lo != centre.hi:
                    raise TypeError("mechanical proof centres must be point DI values")
                idx = 3 * k + g
                box = flat[idx]
                if not isinstance(box, DI):
                    raise TypeError("strict proof-state enclosure must use DI coordinates")
                # The coordinate box is an auxiliary outer enclosure of the
                # same structured ball.  It may be tightened by independent
                # intersections, but it may never extend outside the ball's
                # coordinate projection.
                if box.lo < centre.lo - rr or box.hi > centre.hi + rr:
                    raise ValueError(
                        "mechanical coordinate box exceeds authoritative L2-ball projection"
                    )


@dataclass(frozen=True)
class ActualM3PrefixRate:
    fast_q: tuple[D2, ...]
    probe_phase_q: object
    probe_phase_sum: object
    probe_phase_diff: object
    sdiff_phase_q: tuple[object, ...]
    w: object
    accumulators: tuple[object, object, object, object]


def flatten_actual_m3_prefix_state(state: ActualM3PrefixState) -> tuple[object, ...]:
    """Canonical 101-coordinate order for the §§40.23/40.28/40.30 engine."""
    out: list[object] = []
    for x in state.fast_q:
        out.extend((x.b, x.s, x.d))
    out.extend((state.probe_phase_q, state.probe_phase_sum, state.probe_phase_diff))
    out.extend(state.sdiff_phase_q)
    out.append(state.w)
    out.extend(state.accumulators)
    out.extend((state.u, state.probe_c0, state.probe_s0))
    if len(out) != 101:
        raise AssertionError("unexpected actual m3 prefix dimension")
    return tuple(out)


def unflatten_actual_m3_prefix_state(
    values: Sequence[object],
    *,
    phase_charts: Sequence[int] | None = None,
    probe_phase_chart: int = 0,
) -> ActualM3PrefixState:
    if len(values) != 101:
        raise ValueError("actual m3 prefix flat state must have dimension 101")
    if probe_phase_chart not in (0, 1):
        raise ValueError("actual m3 probe phase chart must be one bit")
    if phase_charts is None:
        phase_charts = (0,) * 6
    phase_charts = tuple(int(x) for x in phase_charts)
    if len(phase_charts) != 6 or any(x not in (0, 1) for x in phase_charts):
        raise ValueError("actual m3 phase charts must be six bits")
    k = 0
    fast: list[D2] = []
    for _ in range(28):
        fast.append(D2(values[k], values[k + 1], values[k + 2]))
        k += 3
    probe_phase_q = values[k]
    probe_phase_sum = values[k + 1]
    probe_phase_diff = values[k + 2]
    k += 3
    sdiff_phase_q = tuple(values[k : k + 6])
    k += 6
    w = values[k]
    k += 1
    accumulators = tuple(values[k : k + 4])
    k += 4
    u = values[k]
    probe_c0 = values[k + 1]
    probe_s0 = values[k + 2]
    k += 3
    if k != 101:
        raise AssertionError("actual m3 prefix unflatten cursor mismatch")
    return ActualM3PrefixState(
        fast_q=tuple(fast),
        probe_phase_q=probe_phase_q,
        probe_phase_sum=probe_phase_sum,
        probe_phase_diff=probe_phase_diff,
        probe_phase_chart=probe_phase_chart,
        sdiff_phase_q=sdiff_phase_q,
        sdiff_phase_chart=phase_charts,
        w=w,
        accumulators=accumulators,  # type: ignore[arg-type]
        u=u,
        probe_c0=probe_c0,
        probe_s0=probe_s0,
    )


def flatten_actual_m3_prefix_rate(rate: ActualM3PrefixRate, *, like_u) -> tuple[object, ...]:
    out: list[object] = []
    for x in rate.fast_q:
        out.extend((x.b, x.s, x.d))
    out.extend((rate.probe_phase_q, rate.probe_phase_sum, rate.probe_phase_diff))
    out.extend(rate.sdiff_phase_q)
    out.append(rate.w)
    out.extend(rate.accumulators)
    zero = _scalar_zero_like(like_u)
    out.extend((zero, zero, zero))  # u, cos(2theta), sin(2theta) are static
    if len(out) != 101:
        raise AssertionError("unexpected actual m3 prefix rate dimension")
    return tuple(out)


def lift_actual_m3_prefix_state(
    state: ActualM3PrefixState,
    tangent: Sequence[DI],
) -> ActualM3PrefixState:
    """Lift a DI state box to one nested JI Jacobian action."""
    flat = flatten_actual_m3_prefix_state(state)
    if len(tangent) != len(flat):
        raise ValueError("actual m3 prefix tangent dimension mismatch")
    lifted = []
    for value, direction in zip(flat, tangent, strict=True):
        if not isinstance(value, DI):
            raise TypeError("nested proof lift requires a DI state box")
        lifted.append(JI(value, direction))
    return unflatten_actual_m3_prefix_state(
        lifted,
        phase_charts=state.sdiff_phase_chart,
        probe_phase_chart=state.probe_phase_chart,
    )


def _di_center_radius(x: DI) -> tuple[DI, int]:
    mid = (x.lo + x.hi) // 2
    return DI.from_scaled(mid, mid), max(mid - x.lo, x.hi - mid)


def _di_hull(a: DI, b: DI) -> DI:
    return DI(min(a.lo, b.lo), max(a.hi, b.hi))


def _di_intersection(a: DI, b: DI) -> DI:
    """Strict intersection of two independently certified enclosures."""
    lo = max(a.lo, b.lo)
    hi = min(a.hi, b.hi)
    if lo > hi:
        raise AssertionError("independent strict endpoint enclosures are disjoint")
    return DI(lo, hi)


def _scaled_ceil_q(x: Q) -> int:
    if x < 0:
        raise ValueError("non-negative radius required")
    return _ceil_div(x.numerator * _DI_SCALE, x.denominator)


def _prefix_flat_rate(
    fx: Hex7FeedbackFixture,
    state: ActualM3PrefixState,
) -> tuple[object, ...]:
    rate = actual_m3_prefix_rate(fx, state)
    return flatten_actual_m3_prefix_rate(rate, like_u=state.u)


def actual_m3_prefix_step(
    fx: Hex7FeedbackFixture,
    proof_state: ActualM3PrefixProofState,
    *,
    h: Q,
    max_tube_iterations: int = 10,
) -> tuple[ActualM3PrefixProofState, dict[str, object]]:
    """One §§40.23--40.37 validated step with persistent L2 certificates.

    The 42 mechanical coordinates use frozen-semigroup predictors and L2
    uncertainty blocks.  The two owner-probe material-relative killed phases
    use the exact ``-I`` contraction plus the step-local base-mechanics coupling
    of §40.34.  All objective orientations, including the owner temporary probe
    and six persistent Hhat_diff tensors, are phase coordinates
    (§§40.28,40.30,40.33), so no laboratory-frame skew block remains.  Every
    other nonmechanical coordinate uses the generic moving-linear predictor /
    nested-Jv endpoint with §40.29 intersection.
    """
    state = proof_state.state
    h = Q(h)
    if h <= 0:
        raise ValueError("proof step must be positive")
    flat = flatten_actual_m3_prefix_state(state)
    if any(not isinstance(x, DI) for x in flat):
        raise TypeError("actual m3 prefix step requires DI coordinates")
    flat = tuple(flat)  # type: ignore[assignment]
    n_flat = len(flat)
    if n_flat != 101:
        raise AssertionError("unexpected §40.30 prefix proof dimension")

    mech_groups = (
        tuple(3 * i for i in range(14)),
        tuple(3 * i + 1 for i in range(14)),
        tuple(3 * i + 2 for i in range(14)),
    )
    mech_owner: dict[int, int] = {}
    for g, indices in enumerate(mech_groups):
        for idx in indices:
            mech_owner[idx] = g
    mech_indices = frozenset(mech_owner)
    # §§40.33--40.34: flat 85/86 are material-relative killed owner-probe phases
    # zeta_sum/zeta_diff.  Their exact homogeneous operator is the scalar -1;
    # the stiff killed-mechanical->spin reference coupling has already been
    # removed algebraically by zeta=chi-Chat*xhat.  The remaining first-order
    # base-geometry connection term is absorbed below into a step-local
    # base-mechanics -> zeta triangular reference.
    chi_groups = ((85,), (86,))
    chi_owner = {85: 0, 86: 1}
    chi_indices = frozenset(chi_owner)
    # THEORY §40.42: u/cos(2theta)/sin(2theta) are immutable descriptor
    # parameter intervals, not numerically propagated zero-speed states.  They
    # remain present with their full width in every dynamic RHS/Jacobian box,
    # but their own tube/endpoint map is the exact identity.
    static_descriptor_indices = frozenset((98, 99, 100))
    structured_indices = mech_indices | chi_indices | static_descriptor_indices

    def exact_point_q(x) -> Q:
        lo, hi = _scalar_bounds_q(x)
        if lo != hi:
            raise ValueError("frozen reference operator must be a point")
        return lo

    def interval_mid_q(x) -> Q:
        lo, hi = _scalar_bounds_q(x)
        return (lo + hi) / 2

    # THEORY §40.27: the true HEX7 A_x contains algebraic sqrt(3)
    # coefficients and is stored as a rigorous interval enclosure.  Never
    # pretend its interval midpoint is the exact physical operator.  Instead
    # build an exact rational Gram reference Ahat=-96 Rhat^T Rhat from
    # certified edge-direction midpoints.  Ahat is exactly symmetric
    # negative-semidefinite; A_x-Ahat is paid explicitly below as a residual.
    Rhat_q: list[list[Q]] = []
    for i, j in fx.mat_edges:
        row = [Q(0) for _ in range(14)]
        for c in range(2):
            d = fx.positions[j][c] - fx.positions[i][c]
            nhat = interval_mid_q(d)
            row[2 * i + c] = -nhat
            row[2 * j + c] = nhat
        Rhat_q.append(row)

    Ahat0_q: list[list[Q]] = []
    for r in range(14):
        row: list[Q] = []
        for c in range(14):
            gram = sum((edge[r] * edge[c] for edge in Rhat_q), Q(0))
            row.append(-Q(96) * gram)
        Ahat0_q.append(row)

    Ahatk_q = [row[:] for row in Ahat0_q]
    for i in range(14):
        Ahatk_q[i][i] -= 1
    Arefs_q = (Ahat0_q, Ahatk_q, Ahatk_q)

    def q_mat_vec(A: Sequence[Sequence[Q]], v: Sequence[Q]) -> list[Q]:
        out: list[Q] = []
        for row in A:
            z = Q(0)
            for a, x in zip(row, v, strict=True):
                z = z + a * x
            out.append(z)
        return out

    def q_matrix_inf_norm(A: Sequence[Sequence[Q]]) -> Q:
        return max((sum((abs(x) for x in row), Q(0)) for row in A), default=Q(0))

    def q_l2_upper(v: Sequence[Q]) -> Q:
        return sqrt_upper(sum((x * x for x in v), Q(0)))

    def di_from_q_bounds(lo: Q, hi: Q) -> DI:
        if lo > hi:
            raise ValueError("empty rational interval")
        lo_i = (lo.numerator * _DI_SCALE) // lo.denominator
        hi_i = _ceil_div(hi.numerator * _DI_SCALE, hi.denominator)
        return DI.from_scaled(lo_i, hi_i)

    # Rigorous enclosure of the true algebraic reference operator mismatch.
    # This term is usually tiny, but it is part of the trust root rather than
    # being silently rounded away.
    Aerr_DI: list[list[DI]] = []
    for r in range(14):
        row: list[DI] = []
        for c in range(14):
            lo, hi = _scalar_bounds_q(fx.A_x[r][c])
            row.append(
                di_from_q_bounds(
                    lo - Ahat0_q[r][c],
                    hi - Ahat0_q[r][c],
                )
            )
        Aerr_DI.append(row)

    def di_mat_vec(A: Sequence[Sequence[DI]], v: Sequence[DI]) -> list[DI]:
        if len(A) != len(v):
            raise ValueError("interval matrix/vector dimension mismatch")
        out: list[DI] = []
        for row in A:
            if len(row) != len(v):
                raise ValueError("interval matrix must be square")
            z = DI.point(0)
            for a, x in zip(row, v, strict=True):
                z = z + a * x
            out.append(z)
        return out

    def frozen_predictor_endpoint(
        A: Sequence[Sequence[Q]],
        c: Sequence[DI],
        v: Sequence[DI],
        *,
        order: int = 32,
    ) -> tuple[list[DI], Q]:
        """Validated §40.27 frozen-linear predictor endpoint.

        p(h)=c+sum_n A^n v h^(n+1)/(n+1)!; the returned scalar is a
        componentwise absolute Taylor-tail bound shared by the block.
        """
        if len(A) != len(c) or len(c) != len(v):
            raise ValueError("frozen predictor dimension mismatch")
        cq = [exact_point_q(x) for x in c]
        vq = [exact_point_q(x) for x in v]
        if not cq:
            return [], Q(0)
        if any(len(row) != len(cq) for row in A):
            raise ValueError("frozen predictor operator must be square")

        a_norm = q_matrix_inf_norm(A)
        r = h * a_norm
        n = max(0, int(order))
        while r >= n + 3:
            n += 8

        total = list(cq)
        power_v = list(vq)  # A^0 v
        h_power = h
        for j in range(n + 1):
            coeff = h_power / factorial(j + 1)
            total = [x + coeff * y for x, y in zip(total, power_v, strict=True)]
            power_v = q_mat_vec(A, power_v)
            h_power *= h

        v_inf = max((abs(x) for x in vq), default=Q(0))
        if v_inf == 0 or r == 0:
            tail = Q(0)
        else:
            first = h * v_inf * (r ** (n + 1)) / factorial(n + 2)
            ratio = r / (n + 3)
            if ratio >= 1:
                raise AssertionError("frozen predictor Taylor tail did not converge")
            tail = first / (1 - ratio)
        return [di_from_q_bounds(x - tail, x + tail) for x in total], tail

    def l2_upper(v: Sequence[DI]) -> Q:
        return sqrt_upper(sum((x.abs_upper_q() ** 2 for x in v), Q(0)))

    centres: list[DI] = []
    radii: list[int] = []
    for x in flat:
        c, r = _di_center_radius(x)  # type: ignore[arg-type]
        centres.append(c)
        radii.append(r)
    # §40.37: mechanical reference centres/radii are authoritative structured
    # proof data.  Coordinate-box midpoints are only auxiliary interval data and
    # may never replace the L2 certificate.
    for g, indices in enumerate(mech_groups):
        rr = _scaled_ceil_q(proof_state.mechanical_l2_radii[g])
        for k, idx in enumerate(indices):
            centres[idx] = proof_state.mechanical_centres[g][k]
            # This per-coordinate radius is used only when generic coordinates
            # need a safe axis-aligned seed for cross-coupling.  It is NOT used
            # to reconstruct the mechanical L2 radius.
            radii[idx] = rr
    centre_state = unflatten_actual_m3_prefix_state(
        centres,
        phase_charts=state.sdiff_phase_chart,
        probe_phase_chart=state.probe_phase_chart,
    )
    fc_raw = _prefix_flat_rate(fx, centre_state)
    fc: list[DI] = []
    velocity: list[DI] = []
    for x in fc_raw:
        if not isinstance(x, DI):
            raise TypeError("DI centre rate unexpectedly changed scalar backend")
        fc.append(x)
        m = (x.lo + x.hi) // 2
        velocity.append(DI.from_scaled(m, m))

    def relative_phase_expr(
        prefix_state: ActualM3PrefixState,
    ) -> tuple[object, object]:
        """§40.35 coefficient-first canonical relative-spin expression."""
        physical = reconstruct_actual_m3_prefix_physical(fx, prefix_state)
        return actual_m3_owner_relative_phase(
            fx,
            physical,
            sum_structure_weight=prefix_state.w,
        )

    # THEORY §40.34: freeze only the genuine remaining base-position -> zeta
    # Jacobian at the current step centre.  Each coefficient is the rational
    # midpoint of the rigorous nested-Jv derivative interval.  Any algebraic /
    # finite-box mismatch is retained later by subtracting this same rational
    # row inside the explicit residual DAG; no midpoint is trusted as physics.
    Bhat_sum_q: list[Q] = []
    Bhat_diff_q: list[Q] = []
    zero_dir = DI.point(0)
    one_dir = DI.point(1)
    for k in range(14):
        tangent = [zero_dir for _ in range(n_flat)]
        tangent[3 * k] = one_dir
        lifted = lift_actual_m3_prefix_state(centre_state, tangent)
        rel_sum, rel_diff = relative_phase_expr(lifted)
        if not isinstance(rel_sum, JI) or not isinstance(rel_diff, JI):
            raise TypeError("base-to-relative-phase Jacobian did not return JI")
        Bhat_sum_q.append(interval_mid_q(rel_sum.t))
        Bhat_diff_q.append(interval_mid_q(rel_diff.t))
    Bhat_norm_q = (
        q_l2_upper(Bhat_sum_q),
        q_l2_upper(Bhat_diff_q),
    )

    # Generic coordinates retain the moving-linear predictor.  Only the three
    # mechanical blocks and the coupled base-mechanics/zeta block use structured
    # frozen-semigroup predictors; all objective rotations have already been
    # removed by phase coordinates.
    linear_end = [c + v * h for c, v in zip(centres, velocity, strict=True)]
    predictor_end = list(linear_end)
    predictor_hull = [
        _di_hull(c, p) for c, p in zip(centres, linear_end, strict=True)
    ]
    structured_predictor_tails: list[Q] = []

    def install_structured_predictor(
        indices: Sequence[int],
        A: Sequence[Sequence[Q]],
    ) -> None:
        block_c = [centres[i] for i in indices]
        block_v = [velocity[i] for i in indices]
        endpoint, tail = frozen_predictor_endpoint(A, block_c, block_v)
        structured_predictor_tails.append(tail)
        Av = q_mat_vec(A, [exact_point_q(x) for x in block_v])
        curvature = (h * h / 2) * q_l2_upper(Av)
        curvature_i = _scaled_ceil_q(curvature) + 2
        for k, idx in enumerate(indices):
            predictor_end[idx] = endpoint[k]
            base_hull = _di_hull(centres[idx], linear_end[idx])
            predictor_hull[idx] = DI(
                base_hull.lo - curvature_i,
                base_hull.hi + curvature_i,
            )

    # §40.34 lower-triangular reference on
    # (14 base mechanical coordinates, zeta_sum, zeta_diff).  The top block is
    # exactly the same Ahat_0 used by the mechanical trust root.
    base_rel_indices = tuple(mech_groups[0]) + (85, 86)
    Arel_q = [[Q(0) for _ in range(16)] for _ in range(16)]
    for r in range(14):
        for c in range(14):
            Arel_q[r][c] = Ahat0_q[r][c]
    for c in range(14):
        Arel_q[14][c] = Bhat_sum_q[c]
        Arel_q[15][c] = Bhat_diff_q[c]
    Arel_q[14][14] = Q(-1)
    Arel_q[15][15] = Q(-1)
    install_structured_predictor(base_rel_indices, Arel_q)
    # The killed sum/diff mechanical blocks retain their own Ahat_0-I
    # references.  Do not reinstall the base block or zeta scalars separately;
    # doing so would overwrite the §40.34 correlated predictor.
    install_structured_predictor(mech_groups[1], Ahatk_q)
    install_structured_predictor(mech_groups[2], Ahatk_q)

    group_initial_q = list(proof_state.mechanical_l2_radii)
    group_R = [_scaled_ceil_q(r) + 2 for r in group_initial_q]
    chi_initial_q = [
        Q(radii[idx], _DI_SCALE)
        for (idx,) in chi_groups
    ]
    chi_R = [_scaled_ceil_q(r) + 2 for r in chi_initial_q]

    # Candidate search is not trusted.  Mechanical entries use group_R; R is
    # meaningful only for nonmechanical coordinates.
    R = list(radii)
    for i in range(n_flat):
        if i in structured_indices:
            continue
        defect = (fc[i] - velocity[i]).abs_upper_q()
        R[i] = max(R[i], radii[i] + _scaled_ceil_q(h * defect) + 2)

    def build_tube_box() -> list[DI]:
        box: list[DI] = []
        for i, p in enumerate(predictor_hull):
            if i in static_descriptor_indices:
                box.append(flat[i])
                continue
            mg = mech_owner.get(i)
            cg = chi_owner.get(i)
            if mg is not None:
                rr = group_R[mg]
            elif cg is not None:
                rr = chi_R[cg]
            else:
                rr = R[i]
            box.append(DI(p.lo - rr, p.hi + rr))
        return box

    # THEORY §40.36: the canonical mechanical force is C1 across r=1, while
    # its tangent field is only Lipschitz there.  Mechanical first-exit therefore
    # uses the exact finite difference G(B)-G(C) of the same canonical residual
    # expression.  It must NOT lift that already-first-order tangent residual
    # through JI and manufacture an unnecessary generalized second derivative.
    centre_physical_residual = reconstruct_actual_m3_prefix_physical(
        fx, centre_state
    )
    centre_mechanical_residual = actual_m3_mechanical_residual(
        fx,
        centre_physical_residual,
        sum_structure_weight=centre_state.w,
    )

    def mechanical_residual_norms(
        box_state: ActualM3PrefixState,
        box_flat: Sequence[DI],
    ) -> tuple[Q, Q, Q]:
        box_physical = reconstruct_actual_m3_prefix_physical(fx, box_state)
        box_residual = actual_m3_mechanical_residual(
            fx,
            box_physical,
            sum_structure_weight=box_state.w,
        )
        if len(box_residual) != 14 or len(centre_mechanical_residual) != 14:
            raise AssertionError("unexpected nonlinear mechanical residual dimension")

        norms: list[Q] = []
        for g, indices in enumerate(mech_groups):
            coeff_name = ("b", "s", "d")[g]
            delta_mech = [box_flat[idx] - centres[idx] for idx in indices]
            mismatch = di_mat_vec(Aerr_DI, delta_mech)
            residual: list[DI] = []
            for k, (xb, xc, idx) in enumerate(zip(
                box_residual, centre_mechanical_residual, indices, strict=True
            )):
                vb = getattr(xb, coeff_name)
                vc = getattr(xc, coeff_name)
                if not isinstance(vb, DI) or not isinstance(vc, DI):
                    raise TypeError(
                        "direct mechanical finite difference requires DI coefficients"
                    )
                residual.append(
                    (vb - vc) + mismatch[k] + (fc[idx] - velocity[idx])
                )
            norms.append(l2_upper(residual))
        return norms[0], norms[1], norms[2]

    def zeta_residual_norms(
        box_state: ActualM3PrefixState,
        box_flat: Sequence[DI],
    ) -> tuple[Q, Q]:
        """§40.34 residual after the step-local base->zeta reference split.

        ``r_rel=2*delta_omega-Chat*vraw_hat`` is formed as one nested-dual
        expression before taking the Jacobian action.  Then the rational
        ``Bhat * delta_x_base`` reference action is subtracted from that same
        dependency graph.  The known ``-zeta`` term is absent because it is
        propagated by the structured reference semigroup.
        """
        delta_all = [x - c for x, c in zip(box_flat, centres, strict=True)]
        lifted_prefix = lift_actual_m3_prefix_state(box_state, delta_all)
        rel_sum, rel_diff = relative_phase_expr(lifted_prefix)
        delta_x_base = [delta_all[3 * k] for k in range(14)]
        ref_sum = DI.point(0)
        ref_diff = DI.point(0)
        for bs, bd, dx in zip(
            Bhat_sum_q, Bhat_diff_q, delta_x_base, strict=True
        ):
            ref_sum = ref_sum + DI.point(bs) * dx
            ref_diff = ref_diff + DI.point(bd) * dx
        norms: list[Q] = []
        for idx, rel, ref in zip(
            (85, 86), (rel_sum, rel_diff), (ref_sum, ref_diff), strict=True
        ):
            if not isinstance(rel, JI):
                raise TypeError("explicit relative-phase residual action did not return JI")
            residual = rel.t - ref + (fc[idx] - velocity[idx])
            norms.append(residual.abs_upper_q())
        return norms[0], norms[1]

    tube_iterations = 0
    tube_box: list[DI] | None = None
    tube_rate: list[DI] | None = None
    group_need_q: tuple[Q, Q, Q] | None = None
    chi_need_q: tuple[Q, Q] | None = None
    for tube_iterations in range(1, max_tube_iterations + 1):
        tube_box = build_tube_box()
        box_state = unflatten_actual_m3_prefix_state(
            tube_box,
            phase_charts=state.sdiff_phase_chart,
            probe_phase_chart=state.probe_phase_chart,
        )
        try:
            fb_raw = _prefix_flat_rate(fx, box_state)
        except ZeroDivisionError as exc:
            top_nonmech = sorted(
                (
                    (Q(R[i], _DI_SCALE), i)
                    for i in range(n_flat)
                    if i not in structured_indices
                ),
                reverse=True,
            )[:8]
            raise RuntimeError(
                "actual m3 tube left a certified-positive denominator chamber; "
                f"iteration={tube_iterations}, "
                f"mechanical_radii={[float(Q(r, _DI_SCALE)) for r in group_R]}, "
                f"chi_radii={[float(Q(r, _DI_SCALE)) for r in chi_R]}, "
                f"largest_nonmechanical_radii={[(i, float(r)) for r, i in top_nonmech]}"
            ) from exc
        tube_rate = []
        need = list(R)
        for i, x in enumerate(fb_raw):
            if not isinstance(x, DI):
                raise TypeError("DI tube rate unexpectedly changed scalar backend")
            tube_rate.append(x)
            if i in structured_indices:
                continue
            req = radii[i] + _scaled_ceil_q(
                h * (x - velocity[i]).abs_upper_q()
            )
            need[i] = req

        residual_norms = mechanical_residual_norms(
            box_state, tube_box
        )
        group_need_q = tuple(
            r0 + h * rg
            for r0, rg in zip(group_initial_q, residual_norms, strict=True)
        )
        group_need = [_scaled_ceil_q(x) for x in group_need_q]

        chi_residuals = zeta_residual_norms(box_state, tube_box)
        base_R_q = Q(group_R[0], _DI_SCALE)
        chi_need_q = tuple(
            r0 + h * (bn * base_R_q + rg)
            for r0, bn, rg in zip(
                chi_initial_q, Bhat_norm_q, chi_residuals, strict=True
            )
        )
        chi_need = [_scaled_ceil_q(x) for x in chi_need_q]

        nonmech_ok = all(
            need[i] <= R[i]
            for i in range(n_flat)
            if i not in structured_indices
        )
        mech_ok = all(
            n <= rr for n, rr in zip(group_need, group_R, strict=True)
        )
        chi_ok = all(
            n <= rr for n, rr in zip(chi_need, chi_R, strict=True)
        )
        if nonmech_ok and mech_ok and chi_ok:
            break
        for i in range(n_flat):
            if i in structured_indices:
                continue
            n = need[i]
            if n > R[i]:
                R[i] = n + max(2, n // 16)
        group_R = [
            max(rr, n + max(2, n // 16))
            for rr, n in zip(group_R, group_need, strict=True)
        ]
        chi_R = [
            max(rr, n + max(2, n // 16))
            for rr, n in zip(chi_R, chi_need, strict=True)
        ]
    else:
        raise RuntimeError("actual m3 moving first-exit tube failed to close")

    assert (
        tube_box is not None
        and tube_rate is not None
        and group_need_q is not None
        and chi_need_q is not None
    )
    # Trust-root re-evaluation on the final candidate box.
    final_box_state = unflatten_actual_m3_prefix_state(
        tube_box,
        phase_charts=state.sdiff_phase_chart,
        probe_phase_chart=state.probe_phase_chart,
    )
    final_fb_raw = _prefix_flat_rate(fx, final_box_state)
    final_fb: list[DI] = []
    for i, x in enumerate(final_fb_raw):
        if not isinstance(x, DI):
            raise TypeError("DI final tube rate unexpectedly changed scalar backend")
        final_fb.append(x)
        if i in structured_indices:
            continue
        req = radii[i] + _scaled_ceil_q(
            h * (x - velocity[i]).abs_upper_q()
        )
        if req > R[i]:
            raise AssertionError("actual m3 moving first-exit inequality not certified")

    final_residual_norms = mechanical_residual_norms(
        final_box_state, tube_box
    )
    # Read-only §40.36 candidate accounting: the cohesive law is C1 at r=1
    # but its tangent field is only Lipschitz there.  A first-exit proof does
    # not require differentiating that tangent field a second time.  Compare
    # the current nested-Jv enclosure with the direct finite difference
    # G(B)-G(c) of the *same* explicit mechanical residual.  This is diagnostic
    # only here; propagation still uses final_residual_norms above.
    final_physical_residual = reconstruct_actual_m3_prefix_physical(
        fx, final_box_state
    )
    centre_physical_residual = reconstruct_actual_m3_prefix_physical(
        fx, centre_state
    )
    box_residual_dual = actual_m3_mechanical_residual(
        fx,
        final_physical_residual,
        sum_structure_weight=final_box_state.w,
    )
    centre_residual_dual = actual_m3_mechanical_residual(
        fx,
        centre_physical_residual,
        sum_structure_weight=centre_state.w,
    )
    box_component_duals = actual_m3_mechanical_residual_components(
        fx,
        final_physical_residual,
        sum_structure_weight=final_box_state.w,
    )
    centre_component_duals = actual_m3_mechanical_residual_components(
        fx,
        centre_physical_residual,
        sum_structure_weight=centre_state.w,
    )
    component_difference_norms: dict[str, tuple[Q, Q, Q]] = {}
    for component_name, box_component, centre_component in zip(
        ("smooth_cohesive", "tension_correction", "active_force"),
        box_component_duals,
        centre_component_duals,
        strict=True,
    ):
        group_norms: list[Q] = []
        for g in range(3):
            coeff_name = ("b", "s", "d")[g]
            delta_component: list[DI] = []
            for xb, xc in zip(box_component, centre_component, strict=True):
                vb = getattr(xb, coeff_name)
                vc = getattr(xc, coeff_name)
                if not isinstance(vb, DI) or not isinstance(vc, DI):
                    raise TypeError("mechanical component difference requires DI coefficients")
                delta_component.append(vb - vc)
            group_norms.append(l2_upper(delta_component))
        component_difference_norms[component_name] = (
            group_norms[0], group_norms[1], group_norms[2]
        )
    direct_difference_norms: list[Q] = []
    for g, indices in enumerate(mech_groups):
        coeff_name = ("b", "s", "d")[g]
        delta_mech = [tube_box[idx] - centres[idx] for idx in indices]
        mismatch = di_mat_vec(Aerr_DI, delta_mech)
        residual_components: list[DI] = []
        for k, (xb, xc, idx) in enumerate(zip(
            box_residual_dual, centre_residual_dual, indices, strict=True
        )):
            vb = getattr(xb, coeff_name)
            vc = getattr(xc, coeff_name)
            if not isinstance(vb, DI) or not isinstance(vc, DI):
                raise TypeError("direct mechanical residual difference requires DI coefficients")
            residual_components.append(
                (vb - vc) + mismatch[k] + (fc[idx] - velocity[idx])
            )
        direct_difference_norms.append(l2_upper(residual_components))
    # Read-only branch accounting on the same certified final tube.  Record the
    # base bond-extension intervals r-1; these do not alter the proof and are
    # used only to decide whether a later branch-specific theorem is even
    # admissible edge by edge.
    final_physical_for_branch = reconstruct_actual_m3_prefix_physical(
        fx, final_box_state
    )
    final_x_for_branch = [
        list(final_physical_for_branch.fast[2 * i : 2 * i + 2])
        for i in range(7)
    ]
    final_bond_extensions: list[tuple[Q, Q]] = []
    final_bond_extension_duals: list[tuple[tuple[Q, Q], tuple[Q, Q], tuple[Q, Q]]] = []
    for i, j in fx.mat_edges:
        _tot, _res, _n, _s, r, _smooth, _tension = _cohesive_reference_split(
            fx,
            i,
            j,
            final_x_for_branch[i],
            final_x_for_branch[j],
        )
        d = r - 1
        dlo, dhi = _scalar_bounds_q(d.b)
        final_bond_extensions.append((dlo, dhi))
        final_bond_extension_duals.append((
            _scalar_bounds_q(d.b),
            _scalar_bounds_q(d.s),
            _scalar_bounds_q(d.d),
        ))
    final_group_need_q = tuple(
        r0 + h * rg
        for r0, rg in zip(group_initial_q, final_residual_norms, strict=True)
    )
    for need_q, rr in zip(final_group_need_q, group_R, strict=True):
        if _scaled_ceil_q(need_q) > rr:
            raise AssertionError("actual m3 mechanical semigroup tube not certified")

    final_chi_residuals = zeta_residual_norms(final_box_state, tube_box)

    # Read-only proof-accounting diagnostic: split the final relative-phase
    # Jacobian action by state-coordinate groups on the *same* certified box.
    # This does not alter any enclosure or propagation decision; it only shows
    # which already-certified coordinates dominate the explicit residual.
    zeta_debug_groups = {
        "base_mechanical": tuple(mech_groups[0]),
        "sum_mechanical": tuple(mech_groups[1]),
        "diff_mechanical": tuple(mech_groups[2]),
        "env_fast": tuple(range(42, 60)),
        "material_q_fast": tuple(range(60, 81)),
        "source_fast": tuple(range(81, 84)),
        "probe_base_phase": (84,),
        "relative_phases": (85, 86),
        "persistent_phases": tuple(range(87, 93)),
        "survival_w": (93,),
        "accumulators": tuple(range(94, 98)),
        "descriptor": tuple(range(98, 101)),
    }
    zeta_group_actions: dict[str, tuple[Q, Q]] = {}
    full_delta = [x - c for x, c in zip(tube_box, centres, strict=True)]
    for name, indices in zeta_debug_groups.items():
        active = set(indices)
        tangent = [
            full_delta[i] if i in active else DI.point(0)
            for i in range(n_flat)
        ]
        lifted = lift_actual_m3_prefix_state(final_box_state, tangent)
        rel_sum, rel_diff = relative_phase_expr(lifted)
        if not isinstance(rel_sum, JI) or not isinstance(rel_diff, JI):
            raise TypeError("relative-phase group accounting did not return JI")
        ref_sum = DI.point(0)
        ref_diff = DI.point(0)
        if name == "base_mechanical":
            for bs, bd, k in zip(
                Bhat_sum_q, Bhat_diff_q, range(14), strict=True
            ):
                dx = tangent[3 * k]
                ref_sum = ref_sum + DI.point(bs) * dx
                ref_diff = ref_diff + DI.point(bd) * dx
        zeta_group_actions[name] = (
            (rel_sum.t - ref_sum).abs_upper_q(),
            (rel_diff.t - ref_diff).abs_upper_q(),
        )
    final_base_R_q = Q(group_R[0], _DI_SCALE)
    final_chi_need_q = tuple(
        r0 + h * (bn * final_base_R_q + rg)
        for r0, bn, rg in zip(
            chi_initial_q, Bhat_norm_q, final_chi_residuals, strict=True
        )
    )
    for need_q, rr in zip(final_chi_need_q, chi_R, strict=True):
        if _scaled_ceil_q(need_q) > rr:
            raise AssertionError("actual m3 relative-phase contraction tube not certified")

    # Contraction-aware endpoint action (I+hJ(B))[-r,r].
    seed_r = [DI.from_scaled(-r, r) for r in radii]
    lifted_r = lift_actual_m3_prefix_state(final_box_state, seed_r)
    jr_raw = _prefix_flat_rate(fx, lifted_r)
    action_radius: list[Q] = []
    for seed, x in zip(seed_r, jr_raw, strict=True):
        if not isinstance(x, JI):
            raise TypeError("nested radius action did not return JI")
        action_radius.append((seed + x.t * h).abs_upper_q())

    # Taylor defect J(B)F(B), also as one Jacobian action.
    lifted_f = lift_actual_m3_prefix_state(final_box_state, final_fb)
    jf_raw = _prefix_flat_rate(fx, lifted_f)
    jf_abs: list[Q] = []
    for x in jf_raw:
        if not isinstance(x, JI):
            raise TypeError("nested flow action did not return JI")
        jf_abs.append(x.t.abs_upper_q())

    exp_h_lower, exp_h_upper = exp_neg_interval(h)
    # §40.37 authoritative mechanical endpoint balls.  The predictor endpoint
    # itself is an interval vector, so its outward/Taylor uncertainty is paid
    # exactly once as an L2 centre uncertainty.  These radii, not the 14
    # coordinate widths, are carried into the next proof state.
    mechanical_dynamics_endpoint_q = (
        group_initial_q[0] + h * final_residual_norms[0],
        exp_h_upper * group_initial_q[1]
        + (Q(1) - exp_h_lower) * final_residual_norms[1],
        exp_h_upper * group_initial_q[2]
        + (Q(1) - exp_h_lower) * final_residual_norms[2],
    )
    next_mechanical_centres: list[tuple[DI, ...]] = []
    mechanical_predictor_centre_uncertainty: list[Q] = []
    mechanical_endpoint_q_list: list[Q] = []
    for g, indices in enumerate(mech_groups):
        group_centres: list[DI] = []
        eps: list[Q] = []
        for idx in indices:
            pred = predictor_end[idx]
            pred_mid = (pred.lo + pred.hi) // 2
            group_centres.append(DI.from_scaled(pred_mid, pred_mid))
            eps.append(
                Q(max(pred_mid - pred.lo, pred.hi - pred_mid), _DI_SCALE)
            )
        eps_l2 = sqrt_upper(sum((x * x for x in eps), Q(0)))
        next_mechanical_centres.append(tuple(group_centres))
        mechanical_predictor_centre_uncertainty.append(eps_l2)
        mechanical_endpoint_q_list.append(
            mechanical_dynamics_endpoint_q[g] + eps_l2
        )
    mechanical_endpoint_q = tuple(mechanical_endpoint_q_list)
    chi_endpoint_q = tuple(
        exp_h_upper * r0 + h * (bn * final_base_R_q + rg)
        for r0, bn, rg in zip(
            chi_initial_q, Bhat_norm_q, final_chi_residuals, strict=True
        )
    )

    new_values: list[DI] = []
    max_radius_q = Q(0)
    for i in range(n_flat):
        if i in static_descriptor_indices:
            # Exact parameter-flow identity (§40.42).  Do not add integrator
            # rounding to a set which is not a dynamic coordinate.
            new_values.append(flat[i])
            continue
        pred = predictor_end[i]
        pred_mid = (pred.lo + pred.hi) // 2
        pred_round = max(pred_mid - pred.lo, pred.hi - pred_mid)
        g = mech_owner.get(i)
        if g is not None:
            centre = next_mechanical_centres[g][i // 3]
            radius_i = _scaled_ceil_q(mechanical_endpoint_q[g])
            candidate = DI(centre.lo - radius_i, centre.hi + radius_i)
            tube_slice = DI(pred.lo - group_R[g], pred.hi + group_R[g])
            endpoint = _di_intersection(candidate, tube_slice)
            max_radius_q = max(max_radius_q, endpoint.rad_q())
            new_values.append(endpoint)
            continue
        cg = chi_owner.get(i)
        if cg is not None:
            radius_q = chi_endpoint_q[cg] + Q(pred_round + 2, _DI_SCALE)
            radius_i = _scaled_ceil_q(radius_q)
            candidate = DI(pred_mid - radius_i, pred_mid + radius_i)
            tube_slice = DI(pred.lo - chi_R[cg], pred.hi + chi_R[cg])
            endpoint = _di_intersection(candidate, tube_slice)
            max_radius_q = max(max_radius_q, endpoint.rad_q())
            new_values.append(endpoint)
            continue
        defect = (fc[i] - velocity[i]).abs_upper_q()
        radius_q = (
            action_radius[i]
            + h * defect
            + (h * h / 2) * jf_abs[i]
            + Q(pred_round + 2, _DI_SCALE)
        )
        radius_i = _scaled_ceil_q(radius_q)
        candidate = DI(pred_mid - radius_i, pred_mid + radius_i)
        tube_slice = DI(pred.lo - R[i], pred.hi + R[i])
        endpoint = _di_intersection(candidate, tube_slice)
        max_radius_q = max(max_radius_q, endpoint.rad_q())
        new_values.append(endpoint)

    next_state = unflatten_actual_m3_prefix_state(
        new_values,
        phase_charts=state.sdiff_phase_chart,
        probe_phase_chart=state.probe_phase_chart,
    )
    next_state = canonicalize_actual_m3_phase_charts(next_state)
    next_proof_state = ActualM3PrefixProofState(
        state=next_state,
        mechanical_centres=(
            next_mechanical_centres[0],
            next_mechanical_centres[1],
            next_mechanical_centres[2],
        ),
        mechanical_l2_radii=(
            mechanical_endpoint_q[0],
            mechanical_endpoint_q[1],
            mechanical_endpoint_q[2],
        ),
    )
    return next_proof_state, {
        "tube_iterations": tube_iterations,
        "max_tube_radius": max(
            max(
                Q(R[i], _DI_SCALE)
                for i in range(n_flat)
                if i not in structured_indices
            ),
            max(Q(r, _DI_SCALE) for r in group_R),
            max(Q(r, _DI_SCALE) for r in chi_R),
        ),
        "max_endpoint_radius": max_radius_q,
        "mechanical_tube_radii": tuple(Q(r, _DI_SCALE) for r in group_R),
        "mechanical_input_radii": tuple(group_initial_q),
        "mechanical_dynamics_endpoint_radii": mechanical_dynamics_endpoint_q,
        "mechanical_predictor_centre_uncertainties": tuple(
            mechanical_predictor_centre_uncertainty
        ),
        "mechanical_endpoint_radii": mechanical_endpoint_q,
        "mechanical_final_residual_norms": final_residual_norms,
        "mechanical_direct_difference_norms": tuple(direct_difference_norms),
        "mechanical_component_direct_difference_norms": component_difference_norms,
        "final_bond_extension_intervals": tuple(final_bond_extensions),
        "final_bond_extension_duals": tuple(final_bond_extension_duals),
        "chi_tube_radii": tuple(Q(r, _DI_SCALE) for r in chi_R),
        "chi_endpoint_radii": chi_endpoint_q,
        "zeta_tube_radii": tuple(Q(r, _DI_SCALE) for r in chi_R),
        "zeta_endpoint_radii": chi_endpoint_q,
        "zeta_base_reference_norms": Bhat_norm_q,
        "zeta_final_residual_norms": final_chi_residuals,
        "zeta_residual_group_actions": zeta_group_actions,
        "max_structured_predictor_tail": max(
            structured_predictor_tails, default=Q(0)
        ),
        "phase_charts": next_state.sdiff_phase_chart,
        "phase_intervals": next_state.sdiff_phase_q,
        "probe_phase_chart": next_state.probe_phase_chart,
        "probe_phase_interval": next_state.probe_phase_q,
        "probe_phase_sum_interval": next_state.probe_phase_sum,
        "probe_phase_diff_interval": next_state.probe_phase_diff,
    }


def _owner_initial_reference(*, like, w, u) -> D2:
    """Exact owner e(0+) reference in killed coordinates."""
    w = _scalar_point_like(like, w)
    u = _scalar_point_like(like, u)
    zero = _scalar_zero_like(like)
    amp = _scalar_point_like(like, Q(1, 9))
    da = _scalar_point_like(like, Q(-2000, 238383))
    de_sum = _scalar_point_like(like, Q(-500, 2943))
    e0_base = _scalar_point_like(like, 1) - _scalar_point_like(like, 4) * amp * u
    e0_sum = w * (de_sum - _scalar_point_like(like, 4) * da * u)
    return D2(e0_base, e0_sum, zero)


def _initial_persistent_sdiff_pairs(
    fx: Hex7FeedbackFixture,
    *,
    like,
) -> tuple[tuple[object, object], ...]:
    """Exact/outward initial persistent Hhat_diff traceless pairs.

    The algebraic HEX7 reference coordinates (including sqrt(3) enclosures)
    are preserved in the active scalar backend; nothing is rationalized here.
    """
    out: list[tuple[object, object]] = []
    for k in range(6):
        i = 1 + k
        sign = Q(1 if k % 2 == 0 else -1)
        nx = _scalar_point_like(like, fx.positions[i][0])
        ny = _scalar_point_like(like, fx.positions[i][1])
        D0 = _scalar_point_like(like, Q(2) * sign) * (
            _scalar_square(nx) - _scalar_square(ny)
        )
        O0 = _scalar_point_like(like, Q(4) * sign) * nx * ny
        out.append((D0, O0))
    return tuple(out)


def canonicalize_actual_m3_phase_charts(
    state: ActualM3PrefixState,
) -> ActualM3PrefixState:
    """Exact §§40.28/40.30 projective chart canonicalization on a DI endpoint."""
    probe_q = state.probe_phase_q
    probe_chart = state.probe_phase_chart
    if not isinstance(probe_q, DI):
        raise TypeError("probe phase chart canonicalization requires a DI endpoint")
    probe_lo, probe_hi = probe_q.lo_q(), probe_q.hi_q()
    if probe_lo >= 1 or probe_hi <= -1:
        probe_q = -DI.point(1) / probe_q
        probe_chart = 1 - probe_chart

    phases = list(state.sdiff_phase_q)
    charts = list(state.sdiff_phase_chart)
    for k, q in enumerate(phases):
        if not isinstance(q, DI):
            raise TypeError("phase chart canonicalization requires DI endpoints")
        lo, hi = q.lo_q(), q.hi_q()
        if lo >= 1 or hi <= -1:
            # Whole box is sign-definite and outside the central chart.
            phases[k] = -DI.point(1) / q
            charts[k] = 1 - charts[k]
    return ActualM3PrefixState(
        fast_q=state.fast_q,
        probe_phase_q=probe_q,
        probe_phase_sum=state.probe_phase_sum,
        probe_phase_diff=state.probe_phase_diff,
        probe_phase_chart=probe_chart,
        sdiff_phase_q=tuple(phases),
        sdiff_phase_chart=tuple(charts),
        w=state.w,
        accumulators=state.accumulators,
        u=state.u,
        probe_c0=state.probe_c0,
        probe_s0=state.probe_s0,
    )


def initial_actual_m3_prefix_state(
    fx: Hex7FeedbackFixture,
    *,
    u,
    cos2theta,
    sin2theta,
    scalar_type=RI,
) -> ActualM3PrefixState:
    """Initial §§40.23/40.28/40.30 state for one descriptor proof box."""
    physical = initial_actual_m3_state(
        fx,
        u=u,
        cos2theta=cos2theta,
        sin2theta=sin2theta,
        scalar_type=scalar_type,
    )
    zero = scalar_type.point(0)
    q0 = D2(zero, zero, zero)
    fast_q = list(physical.fast)
    fast_q[20 + fx.owner] = q0

    def S(x):
        if isinstance(x, scalar_type):
            return x
        if scalar_type is RI:
            return as_ri(x)
        return scalar_type.point(x)

    # §40.33 coordinate identity is zeta=chi-Chat*xhat.  The canonical initial
    # laboratory killed phase chi is exactly zero, while the Schur mechanical
    # tangent is already nonzero, so initialise zeta from that same physical
    # state rather than silently resetting the new coordinate to zero.
    zeta_sum = -_owner_phase_reference_action(
        fx, [fast_q[k].s for k in range(14)]
    )
    zeta_diff = -_owner_phase_reference_action(
        fx, [fast_q[k].d for k in range(14)]
    )

    return ActualM3PrefixState(
        fast_q=tuple(fast_q),
        probe_phase_q=zero,
        probe_phase_sum=zeta_sum,
        probe_phase_diff=zeta_diff,
        probe_phase_chart=0,
        sdiff_phase_q=(zero, zero, zero, zero, zero, zero),
        sdiff_phase_chart=(0, 0, 0, 0, 0, 0),
        w=scalar_type.point(1),
        accumulators=(zero, zero, zero, zero),
        u=S(u),
        probe_c0=S(cos2theta),
        probe_s0=S(sin2theta),
    )


def initial_actual_m3_prefix_proof_state(
    fx: Hex7FeedbackFixture,
    *,
    u,
    cos2theta,
    sin2theta,
) -> ActualM3PrefixProofState:
    """Initialize §40.37 structured proof data exactly once from the DI box.

    The initial algebraic HEX7 coordinates can contain tiny outward intervals
    (notably from sqrt(3)).  At initialization only, convert those 14 coordinate
    uncertainties into one authoritative L2 radius per mechanical block.  All
    later steps propagate these radii directly and never rebuild them from the
    coordinate boxes.
    """
    state = initial_actual_m3_prefix_state(
        fx,
        u=u,
        cos2theta=cos2theta,
        sin2theta=sin2theta,
        scalar_type=DI,
    )
    flat = flatten_actual_m3_prefix_state(state)
    mech_groups = (
        tuple(3 * i for i in range(14)),
        tuple(3 * i + 1 for i in range(14)),
        tuple(3 * i + 2 for i in range(14)),
    )
    centres_out: list[tuple[DI, ...]] = []
    radii_out: list[Q] = []
    for indices in mech_groups:
        centres: list[DI] = []
        eps: list[Q] = []
        for idx in indices:
            x = flat[idx]
            if not isinstance(x, DI):
                raise TypeError("initial strict proof state requires DI coordinates")
            mid = (x.lo + x.hi) // 2
            centres.append(DI.from_scaled(mid, mid))
            eps.append(Q(max(mid - x.lo, x.hi - mid), _DI_SCALE))
        centres_out.append(tuple(centres))
        radii_out.append(sqrt_upper(sum((e * e for e in eps), Q(0))))
    return ActualM3PrefixProofState(
        state=state,
        mechanical_centres=(centres_out[0], centres_out[1], centres_out[2]),
        mechanical_l2_radii=(radii_out[0], radii_out[1], radii_out[2]),
    )


def reconstruct_actual_m3_prefix_physical(
    fx: Hex7FeedbackFixture,
    state: ActualM3PrefixState,
) -> ActualM3State:
    """Exact §§40.23/40.28/40.30/40.33 reconstruction of physical state."""
    like = state.fast_q[0].b
    e0 = _owner_initial_reference(like=like, w=state.w, u=state.u)
    fast = list(state.fast_q)
    fast[21] = e0 + state.fast_q[21]

    zero = _scalar_zero_like(like)
    amp = _scalar_point_like(like, Q(1, 9))
    da = _scalar_point_like(like, Q(-2000, 238383))
    w = _scalar_point_like(like, state.w)
    u = _scalar_point_like(like, state.u)
    probe_T = D2(amp * u, w * da * u, zero)

    # THEORY §§40.30/40.33: reconstruct laboratory killed phase from the
    # material-relative proof coordinate zeta and the frozen rational material
    # rotation readout Chat*xhat.  No laboratory-frame (D,O) coordinate is
    # propagated independently.
    one = _scalar_point_like(like, 1)
    two = _scalar_point_like(like, 2)
    probe_q = _scalar_point_like(like, state.probe_phase_q)
    probe_q2 = _scalar_square(probe_q)
    probe_denom = one + probe_q2
    probe_eps = _scalar_point_like(
        like, 1 if state.probe_phase_chart == 0 else -1
    )
    probe_c = probe_eps * (one - probe_q2) / probe_denom
    probe_s = probe_eps * two * probe_q / probe_denom
    c0 = _scalar_point_like(like, state.probe_c0)
    s0 = _scalar_point_like(like, state.probe_s0)
    rD = probe_c * c0 - probe_s * s0
    rO = probe_s * c0 + probe_c * s0
    A = amp * u
    B = w * da * u
    chi_sum = (
        _scalar_point_like(like, state.probe_phase_sum)
        + _owner_phase_reference_action(
            fx, [state.fast_q[k].s for k in range(14)]
        )
    )
    chi_diff = (
        _scalar_point_like(like, state.probe_phase_diff)
        + _owner_phase_reference_action(
            fx, [state.fast_q[k].d for k in range(14)]
        )
    )
    probe_D = D2(
        A * rD,
        B * rD - A * chi_sum * rO,
        -A * chi_diff * rO,
    )
    probe_O = D2(
        A * rO,
        B * rO + A * chi_sum * rD,
        A * chi_diff * rD,
    )

    initial_pairs = _initial_persistent_sdiff_pairs(fx, like=like)
    sdiff_D: list[object] = []
    sdiff_O: list[object] = []
    for q, chart, (D0, O0) in zip(
        state.sdiff_phase_q,
        state.sdiff_phase_chart,
        initial_pairs,
        strict=True,
    ):
        q = _scalar_point_like(like, q)
        q2 = _scalar_square(q)
        denom = one + q2
        eps = _scalar_point_like(like, 1 if chart == 0 else -1)
        c = eps * (one - q2) / denom
        s = eps * two * q / denom
        sdiff_D.append(w * (c * D0 - s * O0))
        sdiff_O.append(w * (s * D0 + c * O0))
    return ActualM3State(
        fast=tuple(fast),
        probe_T=probe_T,
        probe_D=probe_D,
        probe_O=probe_O,
        sdiff_D=tuple(sdiff_D),
        sdiff_O=tuple(sdiff_O),
        owner_e_initial=e0,
    )


def actual_m3_prefix_rate(
    fx: Hex7FeedbackFixture,
    state: ActualM3PrefixState,
) -> ActualM3PrefixRate:
    """Canonical §§40.23/40.28/40.30/40.33--40.35 proof-coordinate ODE."""
    physical = reconstruct_actual_m3_prefix_physical(fx, state)
    raw = killed_actual_m3_rate(
        fx,
        physical,
        w=state.w,
        u=state.u,
    )
    like = state.fast_q[0].b
    e0 = _owner_initial_reference(like=like, w=state.w, u=state.u)

    # q_base_dot=e_owner_dot.  For qhat=w(delta e-delta e0),
    # qhat_dot=ehat_dot+w*delta e0, because (w delta e0)_dot=-w delta e0.
    q_rate = D2(raw.fast[21].b, raw.fast[21].s + e0.s, raw.fast[21].d)
    fast_rate = list(raw.fast)
    fast_rate[21] = q_rate
    # §40.28 exact phase ODE.  Persistent tensor amplitude is carried exactly
    # by w=e^-t; only its objective phase remains as a dynamic scalar.
    if raw.omega is None:
        raise AssertionError("canonical killed rate did not retain same-DAG local spin")
    omega = raw.omega
    owner_spin = omega[fx.owner]
    probe_one = _scalar_point_like(state.probe_phase_q, 1)
    probe_phase_q_rate = owner_spin.b * (
        probe_one + _scalar_square(state.probe_phase_q)
    )
    # §§40.33/40.35 material-relative killed phase.  Use the coefficient-first
    # quotient-rule identity for 2*domega-Chat*vraw itself; forming separate
    # interval-valued spin/velocity readouts and subtracting them would destroy
    # the common pair-force dependency before the strict proof sees it.
    rel_sum, rel_diff = actual_m3_owner_relative_phase(
        fx,
        physical,
        sum_structure_weight=state.w,
    )
    probe_phase_sum_rate = rel_sum - state.probe_phase_sum
    probe_phase_diff_rate = rel_diff - state.probe_phase_diff

    phase_rate: list[object] = []
    for k, phase_q in enumerate(state.sdiff_phase_q):
        one = _scalar_point_like(phase_q, 1)
        phase_rate.append(
            omega[1 + k].b * (one + _scalar_square(phase_q))
        )
    acc_rate = schur_accumulator_rate(physical, w=state.w, u=state.u)
    return ActualM3PrefixRate(
        fast_q=tuple(fast_rate),
        probe_phase_q=probe_phase_q_rate,
        probe_phase_sum=probe_phase_sum_rate,
        probe_phase_diff=probe_phase_diff_rate,
        sdiff_phase_q=tuple(phase_rate),
        w=-state.w,
        accumulators=acc_rate,
    )


def actual_m3_prefix_compensated_schur_readout(
    fx: Hex7FeedbackFixture,
    state: ActualM3PrefixState,
) -> dict[str, tuple[object, object, object, object]]:
    """§40.43 exact ``h`` and ``(d/dt+1)h`` Schur readouts.

    This is a pure algebraic view of the existing canonical prefix ODE.  It
    introduces no new state and differentiates no C1 force law a second time:
    every time derivative below is taken from the already-computed first-order
    canonical rate.  The compensated residual is therefore valid across the
    cohesive C1 join used by the strict proof.
    """
    physical = reconstruct_actual_m3_prefix_physical(fx, state)
    killed = killed_actual_m3_rate(
        fx,
        physical,
        w=state.w,
        u=state.u,
    )
    like = state.fast_q[0].b
    e0 = _owner_initial_reference(like=like, w=state.w, u=state.u)
    q_rate = D2(
        killed.fast[21].b,
        killed.fast[21].s + e0.s,
        killed.fast[21].d,
    )
    h = schur_accumulator_rate(physical, w=state.w, u=state.u)

    q = state.fast_q[21]
    D = physical.probe_D
    D_rate = killed.probe_D
    u = _scalar_point_like(like, state.u)
    w = _scalar_point_like(like, state.w)
    half = _scalar_point_like(like, Q(1, 2))
    c = _scalar_point_like(like, Q(-250, 26487))
    fifty_four = _scalar_point_like(like, 54)

    # A00/A01 after exact cancellation of a=1/9 and delta-a terms.
    r00 = fifty_four * (u - half) * (
        q_rate.s + q.s + c * w * q_rate.b
    )
    r01 = fifty_four * (u - half) * (q_rate.d + q.d)

    # A10/A11 are most safely differentiated in the original q*D form.
    # 3/a^2=243 and the remaining direct-w coefficient is exactly 1750/109.
    amp = _scalar_point_like(like, Q(1, 9))
    scale = _scalar_point_like(like, 3) / (amp * amp)
    k_raw = _scalar_point_like(like, Q(1750, 109))

    def product_residual(attr: str):
        qt = getattr(q, attr)
        qrt = getattr(q_rate, attr)
        Dt = getattr(D, attr)
        Drt = getattr(D_rate, attr)
        return scale * (
            (qrt + qt) * D.b
            + qt * D_rate.b
            + q_rate.b * Dt
            + q.b * (Drt + Dt)
        )

    r10 = product_residual("s") + k_raw * w * (
        q_rate.b * D.b + q.b * D_rate.b
    )
    r11 = product_residual("d")
    return {
        "integrand": h,
        "compensated_residual": (r00, r01, r10, r11),
    }


def actual_m3_prefix_tail_blocks(
    fx: Hex7FeedbackFixture,
    proof_state: ActualM3PrefixProofState,
) -> dict[str, object]:
    """THEORY §40.41 physical four-block readout at one strict endpoint.

    The result is deliberately built from the authoritative structured
    mechanical L2 certificates plus the physical resource/phase intervals.
    It never replaces the four comparison blocks by a maximum 101-D
    coordinate radius.
    """

    state = proof_state.state

    def point_q(x: DI) -> Q:
        if not isinstance(x, DI) or x.lo != x.hi:
            raise TypeError("tail-block mechanical centres must be point DI values")
        return x.lo_q()

    def norm_upper_q(values: Sequence[Q]) -> Q:
        return sqrt_upper(sum((x * x for x in values), Q(0)))

    def abs_upper_bounds(x) -> Q:
        lo, hi = _scalar_bounds_q(x)
        return max(abs(lo), abs(hi))

    def positive_denominator_ratio(
        nlo: Q, nhi: Q, dlo: Q, dhi: Q
    ) -> tuple[Q, Q]:
        if nlo > nhi or dlo <= 0 or dlo > dhi:
            raise ValueError("invalid positive-denominator interval quotient")
        if nlo >= 0:
            return nlo / dhi, nhi / dlo
        if nhi <= 0:
            return nlo / dlo, nhi / dhi
        return nlo / dlo, nhi / dlo

    xbar = [point_q(x) for x in proof_state.mechanical_centres[0]]
    eta_centres = (
        [point_q(x) for x in proof_state.mechanical_centres[1]],
        [point_q(x) for x in proof_state.mechanical_centres[2]],
    )
    rx = proof_state.mechanical_l2_radii[0]
    reta = (
        proof_state.mechanical_l2_radii[1],
        proof_state.mechanical_l2_radii[2],
    )

    x2 = sum((x * x for x in xbar), Q(0))
    xnorm_u = norm_upper_q(xbar)
    inertia_lo = x2 - Q(2) * xnorm_u * rx - rx * rx
    inertia_hi = x2 + Q(2) * xnorm_u * rx + rx * rx
    if inertia_lo <= 0:
        raise AssertionError("§40.41 rigid quotient lost its positive inertia chamber")

    chat = _owner_phase_reference_row_q(fx)
    chat_norm_u = norm_upper_q(chat)
    physical = reconstruct_actual_m3_prefix_physical(fx, state)

    # The state stores q at the owner, so use the exact physical reconstruction
    # before reading resource tangents.
    env_resource = physical.fast[14:20]
    mat_resource = physical.fast[20:27]
    directions = ("s", "d")
    zetas = (state.probe_phase_sum, state.probe_phase_diff)
    u_lo, u_hi = _scalar_bounds_q(state.u)
    if u_lo < 0 or u_hi > 1:
        raise AssertionError("descriptor amplitude escaped [0,1]")

    blocks: list[tuple[Q, Q, Q, Q]] = []
    beta_intervals: list[tuple[Q, Q]] = []
    chi_intervals: list[tuple[Q, Q]] = []
    quotient_phase_intervals: list[tuple[Q, Q]] = []

    for direction, etabar, rj, zeta in zip(
        directions, eta_centres, reta, zetas, strict=True
    ):
        eta_norm_u = norm_upper_q(etabar)

        # J(x,y)=(-y,x), matching the canonical positive local-spin convention.
        nbar = Q(0)
        for i in range(7):
            xx, xy = xbar[2 * i], xbar[2 * i + 1]
            ex, ey = etabar[2 * i], etabar[2 * i + 1]
            nbar += ex * (-xy) + ey * xx
        eps_n = rj * xnorm_u + eta_norm_u * rx + rj * rx
        beta_lo, beta_hi = positive_denominator_ratio(
            nbar - eps_n,
            nbar + eps_n,
            inertia_lo,
            inertia_hi,
        )
        beta_intervals.append((beta_lo, beta_hi))
        B = max(abs(beta_lo), abs(beta_hi))

        # §40.41e: keep the authoritative L2 ball; never re-box it.
        X = eta_norm_u + rj

        resource_sq = Q(0)
        for item in env_resource:
            coeff = getattr(item, direction)
            a = abs_upper_bounds(coeff)
            resource_sq += Q(4) * a * a
        for item in mat_resource:
            coeff = getattr(item, direction)
            a = abs_upper_bounds(coeff)
            resource_sq += a * a
        Y = sqrt_upper(resource_sq)

        zlo, zhi = _scalar_bounds_q(zeta)
        chat_centre = sum(
            (c * x for c, x in zip(chat, etabar, strict=True)), Q(0)
        )
        chat_err = chat_norm_u * rj
        chi_lo = zlo + chat_centre - chat_err
        chi_hi = zhi + chat_centre + chat_err
        chi_intervals.append((chi_lo, chi_hi))

        phase_lo = chi_lo - Q(2) * beta_hi
        phase_hi = chi_hi - Q(2) * beta_lo
        quotient_phase_intervals.append((phase_lo, phase_hi))
        phase_abs = max(abs(phase_lo), abs(phase_hi))
        # 1/sqrt(2) < 5/7, A=u/9.
        Z = Q(5) * u_hi * phase_abs / Q(63)

        blocks.append((X, Y, Z, B))

    w_lo, w_hi = _scalar_bounds_q(state.w)
    if w_lo < 0:
        raise AssertionError("survival weight became negative")

    return {
        "sum": blocks[0],
        "diff": blocks[1],
        "w_upper": w_hi,
        "inertia_interval": (inertia_lo, inertia_hi),
        "beta_intervals": tuple(beta_intervals),
        "chi_intervals": tuple(chi_intervals),
        "quotient_phase_intervals": tuple(quotient_phase_intervals),
        "chat_norm_upper": chat_norm_u,
        "u_interval": (u_lo, u_hi),
    }


def actual_m3_prefix_infinite_response(
    fx: Hex7FeedbackFixture,
    proof_state: ActualM3PrefixProofState,
) -> dict[str, object]:
    """THEORY §§40.39/40.41 strict infinite-lifetime Schur enclosure.

    Returns exact-rational bounds in accumulator order (A00,A01,A10,A11).
    The finite prefix is read from the four accumulator intervals; the future
    is bounded by the already-certified four-block positive resolvent.
    """

    block_info = actual_m3_prefix_tail_blocks(fx, proof_state)
    zsum = block_info["sum"]
    zdiff = block_info["diff"]
    w = block_info["w_upper"]
    if not isinstance(zsum, tuple) or not isinstance(zdiff, tuple):
        raise TypeError("unexpected §40.41 block readout type")
    if not isinstance(w, Q):
        raise TypeError("unexpected §40.41 survival-bound type")

    # Exact rows certified in
    # reports/a124_hex7_actual_m3_tail_comparison_certificate.json (§40.40).
    ksum_R = (
        Q(4220262000, 7191439),
        Q(459410625, 7191439),
        Q(2433199500, 7191439),
        Q(67992772500, 7191439),
    )
    kdiff_R = (
        Q(203272613433, 14382878),
        Q(26339970327, 28765756),
        Q(84812907249, 7191439),
        Q(3909901016625, 28765756),
    )
    w_coeff = (
        Q(41029360485, 28765756),
        Q(39303415125, 28765756),
        Q(3849054104531, 115063024),
        Q(3836397171891, 115063024),
    )

    def dot(row: Sequence[Q], col: Sequence[Q]) -> Q:
        return sum((a * b for a, b in zip(row, col, strict=True)), Q(0))

    tails = (
        dot(ksum_R, zsum) + w_coeff[0] * w,
        dot(ksum_R, zdiff) + w_coeff[1] * w,
        dot(kdiff_R, zsum) + w_coeff[2] * w,
        dot(kdiff_R, zdiff) + w_coeff[3] * w,
    )
    if any(x < 0 for x in tails):
        raise AssertionError("quantitative tail radius must be non-negative")

    prefix_bounds: list[tuple[Q, Q]] = []
    response_bounds: list[tuple[Q, Q]] = []
    for acc, tail in zip(proof_state.state.accumulators, tails, strict=True):
        lo, hi = _scalar_bounds_q(acc)
        prefix_bounds.append((lo, hi))
        response_bounds.append((lo - tail, hi + tail))

    return {
        "tail_blocks": block_info,
        "tail_radii": tails,
        "prefix_bounds": tuple(prefix_bounds),
        "response_bounds": tuple(response_bounds),
    }


def owner_q(state: ActualM3State) -> D2:
    """Exact §40.18.2 q=e_owner(t)-e_owner(0+)."""
    return state.fast[20 + 1] - state.owner_e_initial


def owner_probe_tensor(state: ActualM3State):
    return _tensor_from_tdo(state.probe_T, state.probe_D, state.probe_O)


def point_interval(x: Fraction | int) -> RI:
    return RI.point(Q(x))
