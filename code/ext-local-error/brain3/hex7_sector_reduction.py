"""Exact/outward D6 reflection-even sector coordinates for the HEX7 proof.

This module introduces no dynamics.  It only reconstructs/project the existing
28-dimensional zero-structure fast tangent state into the real reflection-even
D6 sectors pre-registered in THEORY.md §§37 and 39.10.

All irrational geometry enters through the already validated outward interval
sqrt(3) carried by ``Hex7FeedbackFixture``.  The runtime still uses the full
local material state; these are proof coordinates only.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from brain3.validated_response import Q
from brain3.validated_mixed_response import RI
from brain3.validated_hex7_feedback import (
    Hex7FeedbackFixture,
    _zero_tensor,
    _outer,
    _scale_tensor,
    _spin_commutator_tensor,
)


IMatrix = list[list[RI]]
IVector = list[RI]


def _izero(r: int, c: int) -> IMatrix:
    return [[RI.point(0) for _ in range(c)] for _ in range(r)]


def _vzero(n: int) -> IVector:
    return [RI.point(0) for _ in range(n)]


def _imatvec(a: Sequence[Sequence[RI]], x: Sequence[RI]) -> IVector:
    out: IVector = []
    for row in a:
        s = RI.point(0)
        for c, z in zip(row, x, strict=True):
            s = s + c * z
        out.append(s)
    return out


def _imatmul(a: Sequence[Sequence[RI]], b: Sequence[Sequence[RI]]) -> IMatrix:
    if not a or not b:
        return []
    bt = list(zip(*b, strict=True))
    out: IMatrix = []
    for row in a:
        rr = []
        for col in bt:
            s = RI.point(0)
            for x, y in zip(row, col, strict=True):
                s = s + x * y
            rr.append(s)
        out.append(rr)
    return out


def _identity_interval(n: int) -> IMatrix:
    return [[RI.point(1 if i == j else 0) for j in range(n)] for i in range(n)]


def _max_zero_miss(v: Sequence[RI]) -> Q:
    out = Q(0)
    for z in v:
        if z.lo <= 0 <= z.hi:
            continue
        out = max(out, min(abs(z.lo), abs(z.hi)))
    return out


def _max_identity_miss(a: Sequence[Sequence[RI]]) -> Q:
    out = Q(0)
    for i, row in enumerate(a):
        for j, z in enumerate(row):
            target = Q(1 if i == j else 0)
            if z.lo <= target <= z.hi:
                continue
            out = max(out, min(abs(z.lo - target), abs(z.hi - target)))
    return out


def _max_radius_matrix(a: Sequence[Sequence[RI]]) -> Q:
    return max((z.rad() for row in a for z in row), default=Q(0))


def _max_radius_vector(v: Sequence[RI]) -> Q:
    return max((z.rad() for z in v), default=Q(0))


def boundary_cos(fx: Hex7FeedbackFixture, m: int) -> tuple[RI, ...]:
    m %= 6
    h = RI.point(Q(1, 2))
    nh = RI.point(Q(-1, 2))
    one, zero, none = RI.point(1), RI.point(0), RI.point(-1)
    if m == 0:
        return (one,) * 6
    if m in (1, 5):
        return (one, h, nh, none, nh, h)
    if m in (2, 4):
        return (one, nh, nh, one, nh, nh)
    return (one, none, one, none, one, none)


def boundary_sin(fx: Hex7FeedbackFixture, m: int) -> tuple[RI, ...]:
    m %= 6
    z = RI.point(0)
    hs = fx.positions[2][1]  # sqrt(3)/2 outward interval.
    if m == 0 or m == 3:
        return (z,) * 6
    if m == 1:
        return (z, hs, hs, z, -hs, -hs)
    if m == 2:
        return (z, hs, -hs, z, hs, -hs)
    if m == 4:
        s = boundary_sin(fx, 2)
        return tuple(-x for x in s)
    s = boundary_sin(fx, 1)
    return tuple(-x for x in s)


def environment_cos(fx: Hex7FeedbackFixture, m: int) -> tuple[RI, ...]:
    m %= 6
    z = RI.point(0)
    h = RI.point(Q(1, 2))
    nh = RI.point(Q(-1, 2))
    one, none = RI.point(1), RI.point(-1)
    hs = fx.positions[2][1]
    if m == 0:
        return (one,) * 6
    if m == 1:
        return (hs, z, -hs, -hs, z, hs)
    if m == 2:
        return (h, none, h, h, none, h)
    if m == 3:
        return (z,) * 6
    if m == 4:
        return (nh, one, nh, nh, one, nh)
    return (-hs, z, hs, hs, z, -hs)


def _cos_norm(m: int) -> Q:
    return Q(6 if (m % 3) == 0 else 3)


def _sin_norm(m: int) -> Q:
    if (m % 3) == 0:
        raise ValueError("m=0,3 have no reflection-even tangential sine coordinate")
    return Q(3)


def _env_norm(m: int) -> Q:
    m %= 6
    if m == 3:
        raise ValueError("m=3 reflection-even environment coordinate vanishes")
    return Q(6 if m == 0 else 3)


@dataclass(frozen=True)
class SectorBasis:
    m: int
    names: tuple[str, ...]
    n_mechanical: int
    reconstruct: IMatrix  # full28 <- reduced
    project: IMatrix      # reduced <- full28

    @property
    def dim(self) -> int:
        return len(self.names)

    def lift(self, reduced: Sequence[RI]) -> IVector:
        if len(reduced) != self.dim:
            raise ValueError("wrong reduced sector dimension")
        return _imatvec(self.reconstruct, reduced)

    def reduce(self, full: Sequence[RI]) -> IVector:
        if len(full) != 28:
            raise ValueError("HEX7 full fast tangent must have dimension 28")
        return _imatvec(self.project, full)

    def reduce_matrix(self, full_matrix: Sequence[Sequence[RI]]) -> IMatrix:
        return _imatmul(_imatmul(self.project, full_matrix), self.reconstruct)

    def closure_residual(self, full_matrix: Sequence[Sequence[RI]]) -> IMatrix:
        left = _imatmul(full_matrix, self.reconstruct)
        red = self.reduce_matrix(full_matrix)
        right = _imatmul(self.reconstruct, red)
        return [[left[i][j] - right[i][j] for j in range(self.dim)] for i in range(28)]


def sector_basis(fx: Hex7FeedbackFixture, m: int) -> SectorBasis:
    m %= 6
    if m not in range(6):
        raise ValueError("D6 sector index must be 0..5")
    if m == 0:
        names = ("u_R", "C", "e_C", "e_B")
        nmech = 1
    elif m in (1, 5):
        names = ("u_center_x", "u_R", "u_T", "C", "e_B")
        nmech = 3
    elif m in (2, 4):
        names = ("u_R", "u_T", "C", "e_B")
        nmech = 2
    else:
        names = ("u_R", "e_B")
        nmech = 1

    d = len(names)
    R = _izero(28, d)
    P = _izero(d, 28)
    col = {name: i for i, name in enumerate(names)}
    c = boundary_cos(fx, m)
    s = boundary_sin(fx, m)
    ec = environment_cos(fx, m)
    nc = _cos_norm(m)

    if "u_center_x" in col:
        j = col["u_center_x"]
        R[0][j] = RI.point(1)
        P[j][0] = RI.point(1)

    # Boundary radial vector amplitude.
    j = col["u_R"]
    for k in range(6):
        i = 1 + k
        n = fx.positions[i]
        for a in range(2):
            R[2 * i + a][j] = c[k] * n[a]
            P[j][2 * i + a] = c[k] * n[a] / nc

    if "u_T" in col:
        j = col["u_T"]
        ns = _sin_norm(m)
        for k in range(6):
            i = 1 + k
            n = fx.positions[i]
            t = (-n[1], n[0])
            for a in range(2):
                R[2 * i + a][j] = s[k] * t[a]
                P[j][2 * i + a] = s[k] * t[a] / ns

    if "C" in col:
        j = col["C"]
        ne = _env_norm(m)
        for k in range(6):
            R[14 + k][j] = ec[k]
            P[j][14 + k] = ec[k] / ne

    if "e_C" in col:
        j = col["e_C"]
        R[20][j] = RI.point(1)
        P[j][20] = RI.point(1)

    j = col["e_B"]
    for k in range(6):
        R[21 + k][j] = c[k]
        P[j][21 + k] = c[k] / nc

    return SectorBasis(m=m, names=names, n_mechanical=nmech, reconstruct=R, project=P)


def radial_probe_mode(fx: Hex7FeedbackFixture, m: int):
    """Unweighted boundary radial cosine tensor P_m from THEORY §39.9."""
    c = boundary_cos(fx, m)
    out = [_zero_tensor() for _ in range(fx.n_material)]
    for k in range(6):
        out[1 + k] = tuple(
            tuple(c[k] * z for z in row)
            for row in _outer(fx.positions[1 + k])
        )
    return tuple(out)


def orientation_tensor_mode(fx: Hex7FeedbackFixture, m: int):
    """Unit-angle U_S direction for probe sector m and H_3R.

    The boundary first-spin scalar of a reflection-even vector field is the
    reflection-odd sine pattern.  For m=0,3 that pattern is identically zero.
    """
    s = boundary_sin(fx, m)
    out = [_zero_tensor() for _ in range(fx.n_material)]
    for k in range(6):
        i = 1 + k
        out[i] = tuple(
            tuple(s[k] * z for z in row)
            for row in _spin_commutator_tensor(fx.H[i])
        )
    return tuple(out)


def boundary_spin_projector(fx: Hex7FeedbackFixture, m: int) -> tuple[RI, ...] | None:
    """Project boundary local spins to their reflection-odd sine amplitude."""
    m %= 6
    if m in (0, 3):
        return None
    s = boundary_sin(fx, m)
    ns = _sin_norm(m)
    # Material order includes centre at slot0.  Centre spin is irrelevant for
    # U_S because H_3R vanishes there.
    return (RI.point(0),) + tuple(z / ns for z in s)


def probe_initial_reduced(fx: Hex7FeedbackFixture, m: int) -> list[Q]:
    """Exact reduced X(0)=Q P_m for unweighted radial mode."""
    b = sector_basis(fx, m)
    out = [Q(0)] * b.dim
    out[b.names.index("e_B")] = -fx.kappa_s
    return out


def tensor_weight_for_local_probe(m: int) -> Q:
    m %= 6
    return Q(1, 6) if m in (0, 3) else Q(1, 3)


__all__ = [
    "SectorBasis", "sector_basis", "boundary_cos", "boundary_sin",
    "environment_cos", "radial_probe_mode", "orientation_tensor_mode",
    "boundary_spin_projector", "probe_initial_reduced",
    "tensor_weight_for_local_probe", "_imatvec", "_imatmul",
    "_max_zero_miss", "_max_identity_miss", "_max_radius_matrix",
    "_max_radius_vector",
]
