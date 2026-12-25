"""Strict read-only HEX7 m=3 right-limit feedback certificate.

Implements THEORY.md §§38.7--38.10 for the single decisive scalar

    kappa_3 = (D^+_{H_3R} G_tau, boundary0) : P_R.

The physical fixture and tau_p=1 are frozen.  Only proof arithmetic is allowed
here: exact rational resource algebra, dyadic outward intervals for sqrt(3),
validated finite-time tangent propagation, and an analytic exponential tail.
No morphology trajectory, division, learning, training, or parameter scan is
performed.
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from math import factorial
from typing import Sequence

from brain3.validated_response import (
    Q, CertificateControls, sqrt_bounds, sqrt_upper, dyadic_round,
    mat_induced_l1, exp_series_tail_upper, choose_exp_degree,
    exp_neg_interval, exp_pos_upper, affine_taylor_action, sparse_mat_vec, to_sparse_rows,
    _step_error_budget, _dyadic_bits_for_sum_error,
    _q_dump, _q_load,
)
from brain3.validated_mixed_response import RI, Jet, as_ri, as_jet


# ---------------------------------------------------------------------------
# Frozen exact-D6 fixture.  sqrt(3) is never rounded inward: it enters only
# through an outward dyadic interval.  All resource-generator coefficients are
# exact rationals because the relevant squared distances are 1/4, 3/4, or 1.
# ---------------------------------------------------------------------------


def _ri_sqrt(x: RI, *, bits: int = 180) -> RI:
    if x.lo < 0:
        raise ValueError("sqrt interval crosses negative values")
    lo = sqrt_bounds(x.lo, bits=bits)[0]
    hi = sqrt_bounds(x.hi, bits=bits)[1]
    return RI.outward(lo, hi)


def _jet_sqrt(x: Jet) -> Jet:
    r = _ri_sqrt(x.b)
    inv = r.reciprocal()
    inv3 = inv * inv * inv
    return Jet(
        r,
        x.e * inv / 2,
        x.d * inv / 2,
        x.ed * inv / 2 - x.e * x.d * inv3 / 4,
    )


def _dot(a: Sequence[Jet], b: Sequence[Jet]) -> Jet:
    out = Jet.constant(0)
    for x, y in zip(a, b, strict=True):
        out = out + x * y
    return out


def _phi(e: Jet) -> Jet:
    return e / (e + 1)


def _kernel_sq(s: Jet) -> Jet:
    u = Jet.constant(1) - s / Q(25, 16)
    return u * u


def _mat_zero(r: int, c: int):
    return [[Q(0) for _ in range(c)] for _ in range(r)]


def _imat_zero(r: int, c: int):
    return [[RI.point(0) for _ in range(c)] for _ in range(r)]


def _interval_l1_matrix_upper(a: Sequence[Sequence[RI]]) -> Q:
    if not a:
        return Q(0)
    return max(
        sum((a[i][j].abs_upper() for i in range(len(a))), Q(0))
        for j in range(len(a[0]))
    )


def _interval_frobenius_upper(a: Sequence[Sequence[RI]]) -> Q:
    return sqrt_upper(sum((z.abs_upper() ** 2 for row in a for z in row), Q(0)))


def _interval_2_to_1_upper(a: Sequence[Sequence[RI]]) -> Q:
    if not a:
        return Q(0)
    # ||A||_{2->1} <= sqrt(n_rows) ||A||_F.
    return sqrt_upper(Q(len(a))) * _interval_frobenius_upper(a)


def _vec_l1_q(v: Sequence[Q]) -> Q:
    return sum((abs(x) for x in v), Q(0))


def _vec_l2_q(v: Sequence[Q]) -> Q:
    return sqrt_upper(sum((x * x for x in v), Q(0)))


def _ivec_l1_upper(v: Sequence[RI]) -> Q:
    return sum((x.abs_upper() for x in v), Q(0))


def _ivec_l2_upper(v: Sequence[RI]) -> Q:
    return sqrt_upper(sum((x.abs_upper() ** 2 for x in v), Q(0)))


def _ri_intersect_nonnegative(z: RI, upper: Q) -> RI:
    lo = max(Q(0), z.lo)
    hi = min(Q(upper), z.hi)
    if lo > hi:
        raise AssertionError("resource truth interval missed nonnegative physical range")
    return RI(lo, hi)


@dataclass(frozen=True)
class Hex7FeedbackFixture:
    n_material: int
    n_env: int
    n_x: int
    n_y: int
    positions: tuple[tuple[RI, RI], ...]
    env_positions: tuple[tuple[RI, RI], ...]
    mat_edges: tuple[tuple[int, int], ...]
    env_mat_pairs: tuple[tuple[int, int, Q], ...]  # (env,material,distance^2)
    env_edges: tuple[tuple[int, int], ...]
    M: list[list[Q]]
    M_x: tuple[list[list[RI]], ...]
    A_x: list[list[RI]]
    H: tuple[tuple[tuple[RI, RI], tuple[RI, RI]], ...]
    P: tuple[tuple[tuple[RI, RI], tuple[RI, RI]], ...]
    y0: tuple[Q, ...]
    owner: int
    owner_y: int
    kappa_s: Q
    maintenance_rate: Q
    rho: Q
    E0: Q
    m1: Q
    ax_abs: Q
    kM: Q
    k: Q
    alpha_lower: Q


def _outer(v: tuple[RI, RI]):
    return ((v[0] * v[0], v[0] * v[1]), (v[1] * v[0], v[1] * v[1]))


def _scale_tensor(t, s: Q):
    return tuple(tuple(as_ri(s) * t[a][b] for b in range(2)) for a in range(2))


def _zero_tensor():
    z = RI.point(0)
    return ((z, z), (z, z))


def _tensor_add(a, b):
    return tuple(
        tuple(a[i][j] + b[i][j] for j in range(2))
        for i in range(2)
    )


def _tensor_scale_interval(t, s: RI):
    return tuple(
        tuple(s * t[i][j] for j in range(2))
        for i in range(2)
    )


def _spin_commutator_tensor(t):
    """Return J T - T J for J=[[0,-1],[1,0]].

    For symmetric T this is symmetric and exactly trace-free.  The explicit
    formula is used rather than generic interval matrix multiplication so the
    physical algebra is visible to the proof.
    """
    a, b, c = t[0][0], t[0][1], t[1][1]
    return ((-Q(2) * b, a - c), (a - c, Q(2) * b))


def _orientation_tensor_box(
    fx: Hex7FeedbackFixture,
    theta_x_boundary: Sequence[RI],
    theta_y_owner: RI,
):
    """Mixed-order U_S+U_P tensor box from THEORY §39.4.

    ``theta_x_boundary`` integrates the first spin produced by the local probe
    X and therefore transports the persistent H_3R field. ``theta_y_owner``
    integrates the first spin produced by H_3R and transports the owner-local
    P_R probe.  H vanishes at the centre and P vanishes away from the owner, so
    seven scalar angle intervals are sufficient; no 42-coordinate tensor state
    is needed.
    """
    if len(theta_x_boundary) != 6:
        raise ValueError("HEX7 orientation box requires six boundary angles")
    out = [_zero_tensor() for _ in range(fx.n_material)]
    for k in range(6):
        i = 1 + k
        out[i] = _tensor_scale_interval(
            _spin_commutator_tensor(fx.H[i]), theta_x_boundary[k]
        )
    out[fx.owner] = _tensor_add(
        out[fx.owner],
        _tensor_scale_interval(
            _spin_commutator_tensor(fx.P[fx.owner]), theta_y_owner
        ),
    )
    return tuple(out)


def build_hex7_feedback_fixture(*, sqrt_bits: int = 180) -> Hex7FeedbackFixture:
    s3_lo, s3_hi = sqrt_bounds(Q(3), bits=sqrt_bits)
    s3 = RI(s3_lo, s3_hi)
    z = RI.point(0)
    half = RI.point(Q(1, 2))
    one = RI.point(1)
    nhalf = RI.point(Q(-1, 2))
    none = RI.point(-1)
    hs3 = s3 / 2
    positions = (
        (z, z),
        (one, z),
        (half, hs3),
        (nhalf, hs3),
        (none, z),
        (nhalf, -hs3),
        (half, -hs3),
    )
    ring = positions[1:]
    env_positions = tuple(
        ((ring[k][0] + ring[(k + 1) % 6][0]) / 2,
         (ring[k][1] + ring[(k + 1) % 6][1]) / 2)
        for k in range(6)
    )
    mat_edges_set = {(0, k) for k in range(1, 7)}
    mat_edges_set.update(
        tuple(sorted((1 + k, 1 + ((k + 1) % 6)))) for k in range(6)
    )
    mat_edges = tuple(sorted(mat_edges_set))
    env_edges = tuple(sorted({tuple(sorted((k, (k + 1) % 6))) for k in range(6)}))
    env_mat_pairs = []
    for k in range(6):
        env_mat_pairs.append((k, 0, Q(3, 4)))
        env_mat_pairs.append((k, 1 + k, Q(1, 4)))
        env_mat_pairs.append((k, 1 + ((k + 1) % 6), Q(1, 4)))
    env_mat_pairs = tuple(sorted(env_mat_pairs))

    n_env, n_mat = 6, 7
    n_y, n_x = 14, 14
    M = _mat_zero(n_y, n_y)
    # Environment diffusion: G=1/4, volume=1/4.
    for a, b in env_edges:
        M[a][a] -= 1
        M[a][b] += 1
        M[b][a] += 1
        M[b][b] -= 1
    # Environment-material exchange.
    for a, i, d2 in env_mat_pairs:
        w = (Q(1) - Q(16, 25) * d2) ** 2
        ccoef = Q(3, 4) * w
        ecoef = Q(3, 16) * w
        yi = n_env + i
        M[a][a] -= ccoef
        M[a][yi] += ecoef
        M[yi][a] += ccoef
        M[yi][yi] -= ecoef
    # Material diffusion.
    g = Q(81, 1250)
    for i, j in mat_edges:
        ii, jj = n_env + i, n_env + j
        M[ii][ii] -= g
        M[ii][jj] += g
        M[jj][ii] += g
        M[jj][jj] -= g
    # Symmetric source and outflow.
    src = n_y - 1
    for a in range(n_env):
        M[a][src] += Q(1, 48)
        M[a][a] -= Q(1, 8)
    M[src][src] -= Q(1, 8)

    # Position derivatives of the exact resource generator.
    M_x = [_imat_zero(n_y, n_y) for _ in range(n_x)]
    cutoff_sq = Q(25, 16)
    for a, i, d2 in env_mat_pairs:
        # grad w.r.t environment point; material derivative is the negative.
        factor = -Q(4) * (Q(1) - d2 / cutoff_sq) / cutoff_sq
        disp = (env_positions[a][0] - positions[i][0],
                env_positions[a][1] - positions[i][1])
        grad_material = (-as_ri(factor) * disp[0], -as_ri(factor) * disp[1])
        yi = n_env + i
        for c, dw in enumerate(grad_material):
            Mk = M_x[2 * i + c]
            dc = as_ri(Q(3, 4)) * dw
            de = as_ri(Q(3, 16)) * dw
            Mk[a][a] = Mk[a][a] - dc
            Mk[a][yi] = Mk[a][yi] + de
            Mk[yi][a] = Mk[yi][a] + dc
            Mk[yi][yi] = Mk[yi][yi] - de
    for i, j in mat_edges:
        factor = -Q(4) * (Q(1) - Q(1) / cutoff_sq) / cutoff_sq
        disp = (positions[i][0] - positions[j][0],
                positions[i][1] - positions[j][1])
        grad_i = (as_ri(factor) * disp[0], as_ri(factor) * disp[1])
        ii, jj = n_env + i, n_env + j
        for c, dw_i in enumerate(grad_i):
            for owner, dw in ((i, dw_i), (j, -dw_i)):
                Mk = M_x[2 * owner + c]
                dc = as_ri(Q(1, 2)) * dw
                Mk[ii][ii] = Mk[ii][ii] - dc
                Mk[ii][jj] = Mk[ii][jj] + dc
                Mk[jj][ii] = Mk[jj][ii] + dc
                Mk[jj][jj] = Mk[jj][jj] - dc

    # Compression-side mechanical Hessian A_x=-96 R^T R.
    Hmech = _imat_zero(n_x, n_x)
    for i, j in mat_edges:
        n = (positions[j][0] - positions[i][0],
             positions[j][1] - positions[i][1])  # exact unit vector in Q(sqrt3)
        nn = ((n[0] * n[0], n[0] * n[1]),
              (n[1] * n[0], n[1] * n[1]))
        for a in range(2):
            for b in range(2):
                val = as_ri(Q(96)) * nn[a][b]
                ia, ib = 2 * i + a, 2 * i + b
                ja, jb = 2 * j + a, 2 * j + b
                Hmech[ia][ib] = Hmech[ia][ib] + val
                Hmech[ja][jb] = Hmech[ja][jb] + val
                Hmech[ia][jb] = Hmech[ia][jb] - val
                Hmech[ja][ib] = Hmech[ja][ib] - val
    A_x = [[-Hmech[r][c] for c in range(n_x)] for r in range(n_x)]

    # Global alternating radial H_3R and owner-local radial P_R at +x boundary.
    Ht = [_zero_tensor() for _ in range(n_mat)]
    for k in range(6):
        n = positions[1 + k]
        Ht[1 + k] = _scale_tensor(_outer(n), Q(1 if k % 2 == 0 else -1))
    Pt = [_zero_tensor() for _ in range(n_mat)]
    Pt[1] = ((RI.point(1), RI.point(0)), (RI.point(0), RI.point(0)))

    y0 = tuple([Q(1, 4)] * 6 + [Q(1)] * 7 + [Q(2)])
    E0 = _vec_l1_q(y0)
    m1 = mat_induced_l1(M)
    ax_abs = _interval_frobenius_upper(A_x)
    mk = [_interval_l1_matrix_upper(Mk) for Mk in M_x]
    kM = sqrt_upper(sum((v * v for v in mk), Q(0)))
    return Hex7FeedbackFixture(
        n_material=n_mat,
        n_env=n_env,
        n_x=n_x,
        n_y=n_y,
        positions=positions,
        env_positions=env_positions,
        mat_edges=mat_edges,
        env_mat_pairs=env_mat_pairs,
        env_edges=env_edges,
        M=M,
        M_x=tuple(M_x),
        A_x=A_x,
        H=tuple(Ht),
        P=tuple(Pt),
        y0=y0,
        owner=1,
        owner_y=7,
        kappa_s=Q(4),
        maintenance_rate=Q(1, 10),
        rho=Q(1),
        E0=E0,
        m1=m1,
        ax_abs=ax_abs,
        kM=kM,
        k=kM * E0,
        alpha_lower=Q(81),
    )


# ---------------------------------------------------------------------------
# True coefficient enclosures on one segment.
# ---------------------------------------------------------------------------


def _state_positions_jets(fx: Hex7FeedbackFixture, Y, X):
    pos = []
    for i in range(fx.n_material):
        pos.append([
            Jet.variable(fx.positions[i][0], Y[2 * i], X[2 * i], 0),
            Jet.variable(fx.positions[i][1], Y[2 * i + 1], X[2 * i + 1], 0),
        ])
    return pos


def _j_tensor(H, P, i: int):
    return [[Jet.variable(0, H[i][a][b], P[i][a][b], 0)
             for b in range(2)] for a in range(2)]


def _proj(n, T):
    out = Jet.constant(0)
    for a in range(2):
        for b in range(2):
            out = out + n[a] * T[a][b] * n[b]
    return out


def first_fast_forcing_interval(
    fx: Hex7FeedbackFixture,
    baseline_y: Sequence[RI],
    Tdir,
) -> list[RI]:
    """Direct F_S[Tdir] or F_P[Tdir] at zero base structure."""
    if len(baseline_y) != fx.n_y:
        raise ValueError("wrong baseline resource dimension")
    e = [Jet.constant(baseline_y[fx.n_env + i]) for i in range(fx.n_material)]
    forces = [[Jet.constant(0), Jet.constant(0)] for _ in range(fx.n_material)]
    cutoff = RI.point(Q(25, 16))
    for i, j in fx.mat_edges:
        dx = [Jet.constant(fx.positions[j][c] - fx.positions[i][c]) for c in range(2)]
        s = _dot(dx, dx)
        r = _jet_sqrt(s)
        n = [dx[c] / r for c in range(2)]
        W = _kernel_sq(s)
        Ti = _j_tensor(Tdir, tuple(_zero_tensor() for _ in range(fx.n_material)), i)
        Tj = _j_tensor(Tdir, tuple(_zero_tensor() for _ in range(fx.n_material)), j)
        ai = _phi(e[i]) * W * _proj(n, Ti)
        aj = _phi(e[j]) * W * _proj(n, Tj)
        pair = [(ai + aj) * n[c] for c in range(2)]
        for c in range(2):
            forces[i][c] = forces[i][c] + pair[c]
            forces[j][c] = forces[j][c] - pair[c]
    out: list[RI] = []
    for i in range(fx.n_material):
        out.extend((forces[i][0].e, forces[i][1].e))
    out.extend(RI.point(0) for _ in range(fx.n_env))
    for i in range(fx.n_material):
        tr = Tdir[i][0][0] + Tdir[i][1][1]
        # Keep Jet as the left operand.  RI.__mul__ intentionally accepts only
        # scalar intervals, whereas Jet multiplication is the algebra that
        # carries the first-order structure coefficient.
        maint = _phi(e[i]) * Jet.variable(0, tr, 0, 0) * fx.maintenance_rate
        out.append(-maint.e)
    out.append(RI.point(0))
    return out


def mixed_fast_forcing_interval(
    fx: Hex7FeedbackFixture,
    baseline_y: Sequence[RI],
    Y: Sequence[RI],
    X: Sequence[RI],
    H,
    P,
) -> list[RI]:
    """True cross forcing of the compression-side second variational equation."""
    nstate = fx.n_x + fx.n_y
    if len(Y) != nstate or len(X) != nstate or len(baseline_y) != fx.n_y:
        raise ValueError("mixed input dimension mismatch")
    pos = _state_positions_jets(fx, Y, X)
    yj = [Jet.variable(baseline_y[k], Y[fx.n_x + k], X[fx.n_x + k], 0)
          for k in range(fx.n_y)]
    C = yj[:fx.n_env]
    e = yj[fx.n_env:fx.n_env + fx.n_material]
    T = [_j_tensor(H, P, i) for i in range(fx.n_material)]

    forces = [[Jet.constant(0), Jet.constant(0)] for _ in range(fx.n_material)]
    active_pairs = []
    for i, j in fx.mat_edges:
        dx = [pos[j][c] - pos[i][c] for c in range(2)]
        s = _dot(dx, dx)
        r = _jet_sqrt(s)
        n = [dx[c] / r for c in range(2)]
        grad = Q(96) * (r - 1)  # analytic compression-side extension
        W = _kernel_sq(s)
        ai = _phi(e[i]) * W * _proj(n, T[i])
        aj = _phi(e[j]) * W * _proj(n, T[j])
        pair = [grad * n[c] + (ai + aj) * n[c] for c in range(2)]
        for c in range(2):
            forces[i][c] = forces[i][c] + pair[c]
            forces[j][c] = forces[j][c] - pair[c]
        active_pairs.append((i, j, n, ai, aj))
    vel = forces

    env_rate = [Jet.constant(0) for _ in range(fx.n_env)]
    for a, b in fx.env_edges:
        flux = Q(1, 4) * (Q(4) * C[a] - Q(4) * C[b])
        env_rate[a] = env_rate[a] - flux
        env_rate[b] = env_rate[b] + flux

    mat_env = [Jet.constant(0) for _ in range(fx.n_material)]
    pair_d2 = {(a, i): d2 for a, i, d2 in fx.env_mat_pairs}
    for a, i, _d2 in fx.env_mat_pairs:
        disp = [Jet.constant(fx.env_positions[a][c]) - pos[i][c] for c in range(2)]
        s = _dot(disp, disp)
        W = _kernel_sq(s)
        flux = Q(3, 16) * W * (Q(4) * C[a] - e[i])
        env_rate[a] = env_rate[a] - flux
        mat_env[i] = mat_env[i] + flux

    mat_int = [Jet.constant(0) for _ in range(fx.n_material)]
    for i, j in fx.mat_edges:
        disp = [pos[i][c] - pos[j][c] for c in range(2)]
        W = _kernel_sq(_dot(disp, disp))
        flux = Q(1, 2) * W * (e[i] - e[j])
        mat_int[i] = mat_int[i] - flux
        mat_int[j] = mat_int[j] + flux

    work = [Jet.constant(0) for _ in range(fx.n_material)]
    for i, j, n, ai, aj in active_pairs:
        rel = [vel[j][c] - vel[i][c] for c in range(2)]
        rdot = _dot(n, rel)
        work[i] = work[i] + ai * rdot
        work[j] = work[j] + aj * rdot

    maint = []
    for i in range(fx.n_material):
        tr = T[i][0][0] + T[i][1][1]
        maint.append(fx.maintenance_rate * _phi(e[i]) * tr)

    out: list[RI] = []
    for i in range(fx.n_material):
        out.extend((vel[i][0].ed, vel[i][1].ed))
    out.extend(v.ed for v in env_rate)
    for i in range(fx.n_material):
        out.append((mat_env[i] + mat_int[i] + work[i] - maint[i]).ed)
    out.append(RI.point(0))
    return out


def _resource_segment_box(fx, ymid: Sequence[Q], delta: Q) -> list[RI]:
    return [
        _ri_intersect_nonnegative(RI.centred(c, delta), fx.E0)
        for c in ymid
    ]


def state_matrix_interval(fx: Hex7FeedbackFixture, ybox: Sequence[RI]):
    Ay = _imat_zero(fx.n_y, fx.n_x)
    for k, Mk in enumerate(fx.M_x):
        for r in range(fx.n_y):
            s = RI.point(0)
            for c in range(fx.n_y):
                s = s + Mk[r][c] * ybox[c]
            Ay[r][k] = s
    n = fx.n_x + fx.n_y
    A = _imat_zero(n, n)
    for r in range(fx.n_x):
        for c in range(fx.n_x):
            A[r][c] = fx.A_x[r][c]
    for r in range(fx.n_y):
        for c in range(fx.n_x):
            A[fx.n_x + r][c] = Ay[r][c]
        for c in range(fx.n_y):
            A[fx.n_x + r][fx.n_x + c] = RI.point(fx.M[r][c])
    return A


def _round_interval_matrix(A, n_x: int, bits: int):
    rows, cols = len(A), len(A[0])
    C = _mat_zero(rows, cols)
    R = _mat_zero(rows, cols)
    for i in range(rows):
        for j in range(cols):
            mid = A[i][j].mid()
            c, _ = dyadic_round(mid, bits=bits)
            C[i][j] = c
            R[i][j] = max(abs(A[i][j].lo - c), abs(A[i][j].hi - c))
    dxx = sqrt_upper(sum((R[i][j] ** 2 for i in range(n_x) for j in range(n_x)), Q(0)))
    ny = rows - n_x
    dyx = sqrt_upper(Q(max(1, ny))) * sqrt_upper(
        sum((R[n_x + i][j] ** 2 for i in range(ny) for j in range(n_x)), Q(0))
    )
    dyy = max(
        (sum((R[n_x + i][n_x + j] for i in range(ny)), Q(0)) for j in range(ny)),
        default=Q(0),
    )
    return C, (dxx, dyx, dyy)


def _round_interval_vector(v: Sequence[RI], n_x: int, bits: int):
    C = []
    R = []
    for z in v:
        c, _ = dyadic_round(z.mid(), bits=bits)
        C.append(c)
        R.append(max(abs(z.lo - c), abs(z.hi - c)))
    return C, (_vec_l2_q(R[:n_x]), _vec_l1_q(R[n_x:]))


def _state_norm(v: Sequence[Q], n_x: int) -> Q:
    return _vec_l2_q(v[:n_x]) + _vec_l1_q(v[n_x:])


def _round_state(v: Sequence[Q], n_x: int, bits: int):
    out = []
    dx = []
    dy = Q(0)
    for i, x in enumerate(v):
        c, e = dyadic_round(x, bits=bits)
        out.append(c)
        if i < n_x:
            dx.append(e)
        else:
            dy += e
    return out, sqrt_upper(sum((e * e for e in dx), Q(0))) + dy


def _matrix_mixed_norm_upper(A: Sequence[Sequence[Q]], n_x: int) -> Q:
    # Safe via l1 norm and ||x||_1 <= sqrt(n_x)||x||_2.
    return max(Q(1), sqrt_upper(Q(n_x))) * mat_induced_l1(A)


def _projected_affine_taylor_action(
    rows,
    b: Sequence[Q],
    centre: Sequence[Q],
    h: Q,
    degree: int,
    *,
    n_x: int,
    z: Q,
    controls,
    mixed: bool = False,
):
    """Taylor centre with proof-accounted dyadic projection after every term.

    Repeated exact Fraction multiplication by ``h/j`` makes denominators grow
    factorially even though the proof only needs an outward numerical budget.
    Projecting each Taylor term to a dyadic centre is therefore a proof-only
    representation change, not a model approximation.  If the injected term
    errors are ``eps_j``, every error can affect all later recurrence terms;
    the total effect on the final Taylor sum is bounded by

        exp(z) * sum_j ||eps_j||,

    with ``z >= h ||A||``.  The returned projection error is added to the same
    O(h^2) numerical budget used by the existing validated proof.
    """
    amp = exp_pos_upper(z, bits=controls.proof_bits)
    budget = _step_error_budget(h, controls)
    target = budget / 16
    n = max(1, len(centre))
    d = max(1, int(degree))
    bits = max(int(controls.centre_bits), 96)
    # dyadic_round error is <= 2^-bits per component (safe, though nearest
    # rounding is actually half that).  Choose bits before doing any work so
    # the worst possible accumulated projection is already within target.
    while amp * Q(d * n, 1 << bits) > target:
        bits += 8

    total = list(centre)
    term = list(centre)
    injected = Q(0)
    for j in range(1, degree + 1):
        Av = sparse_mat_vec(rows, term)
        if j == 1:
            Av = [x + bi for x, bi in zip(Av, b, strict=True)]
        fac = h / Q(j)
        raw_term = [fac * x for x in Av]
        if mixed:
            term, err = _round_mixed(raw_term, n_x, bits)
        else:
            term, err = _round_state(raw_term, n_x, bits)
        injected += err
        total = [a + t for a, t in zip(total, term, strict=True)]

    projected_error = amp * injected
    if projected_error > target:
        raise AssertionError("HEX7 per-term dyadic Taylor budget not met")
    return total, projected_error, bits


def _affine_centre_step(A, b, centre, h: Q, n_x: int, controls):
    rows = to_sparse_rows(A)
    aop = _matrix_mixed_norm_upper(A, n_x)
    bop = _state_norm(b, n_x)
    z = max(aop, bop) * h
    normaug = _state_norm(centre, n_x) + Q(1)
    budget = _step_error_budget(h, controls)
    target = (budget / 8) / max(Q(1), normaug)
    degree = choose_exp_degree(z, target)
    raw, proj, _ = _projected_affine_taylor_action(
        rows, b, centre, h, degree,
        n_x=n_x, z=z, controls=controls, mixed=False,
    )
    trunc = exp_series_tail_upper(z, degree) * normaug
    if trunc > budget / 8 or proj > budget / 16:
        raise AssertionError("HEX7 state-centre numerical budget not met")
    return raw, trunc + proj, degree


def _baseline_advance(fx, centre, radius, dt: Q, controls):
    # Exact M semigroup in l1; centre Taylor + dyadic projection only.
    z = fx.m1 * dt
    budget = dt * dt / Q(1 << controls.numerical_guard_bits)
    target = (budget / 8) / max(Q(1), _vec_l1_q(centre))
    degree = choose_exp_degree(z, target)
    raw = list(centre)
    term = list(centre)
    rows = to_sparse_rows(fx.M)
    for j in range(1, degree + 1):
        Av = [sum((coef * term[k] for k, coef in row.items()), Q(0)) for row in rows]
        fac = dt / Q(j)
        term = [fac * x for x in Av]
        raw = [a + b for a, b in zip(raw, term, strict=True)]
    trunc = exp_series_tail_upper(z, degree) * _vec_l1_q(centre)
    bits = _dyadic_bits_for_sum_error(budget / 8, len(raw), controls.centre_bits)
    out = []
    rerr = Q(0)
    for x in raw:
        c, e = dyadic_round(x, bits=bits)
        out.append(c)
        rerr += e
    if trunc > budget / 8 or rerr > budget / 8:
        raise AssertionError("HEX7 baseline numerical budget not met")
    return out, radius + trunc + rerr


def _exp_gronwall(delta: Q, h: Q, source: Q, r0: Q, controls) -> Q:
    if delta == 0:
        return r0 + h * source
    eh = exp_pos_upper(delta * h, bits=controls.proof_bits)
    return eh * r0 + h * eh * source


def _true_state_tube(centre, radii, kF: Q, by: Q, ay: Q, h: Q, fx):
    rx, ry = radii
    x0 = _vec_l2_q(centre[:fx.n_x]) + rx
    y0 = _vec_l1_q(centre[fx.n_x:]) + ry
    # Internal H/P forces stay in the non-rigid HEX7 subspace.  THEORY §35
    # gives ||e^{A_x s}|| <= exp(-alpha s), so a constant force bound kF can
    # only approach kF/alpha exponentially; it cannot jump to that equilibrium
    # at the start of a proof segment.
    elo, _ = exp_neg_interval(fx.alpha_lower * h, bits=160)
    rise = (kF / fx.alpha_lower) * (Q(1) - elo)
    xh = x0 + rise
    yh = y0 + (ay * x0 + by) * h + Q(1, 2) * ay * kF * h * h
    return x0, y0, xh, yh


def first_tangent_step(
    fx, Aint, bint, centre, radii, kF, by, ay, h, controls
):
    bits = max(controls.centre_bits, 96)
    A, (dxx, dyx, dyy) = _round_interval_matrix(Aint, fx.n_x, bits)
    b, (dbx, dby) = _round_interval_vector(bint, fx.n_x, bits)
    x0, y0, xh, yh = _true_state_tube(centre, radii, kF, by, ay, h, fx)
    cnew, num, degree = _affine_centre_step(A, b, centre, h, fx.n_x, controls)
    rx, ry = radii
    rxn = _exp_gronwall(dxx, h, dxx * xh + dbx, rx, controls) + num
    source_y = ay * rxn + dyx * (xh + rxn) + dyy * yh + dby
    ryn = _exp_gronwall(dyy, h, source_y, ry, controls) + num
    return cnew, (rxn, ryn), degree


def tangent_segment_box(fx, Aint, bint, centre, radii, kF, by, ay, h):
    """Whole-segment first-tangent box using the proved HEX7 mechanical gap.

    H_3R and the owner-local radial probe generate only internal central pair
    forces.  Their net force and net torque vanish, the probe debit has no
    position component, and the zero-structure position equation has no
    resource->position block.  Hence both first position tangents stay in the
    non-rigid subspace where THEORY §35 gives the uniform contraction gap
    ``alpha_lower``.  Using ``||A_x||`` here would turn that strict contraction
    into a fictitious O(800) growth rate and destroy the proof enclosure.

    The resource generator is Metzler with non-positive column sums, therefore
    its semigroup is l1-contractive for signed tangents.  Only the genuine
    position->resource and direct-structure forcing can increase the l1 norm.
    """
    rx, ry = radii
    x0 = _vec_l2_q(centre[:fx.n_x]) + rx
    y0 = _vec_l1_q(centre[fx.n_x:]) + ry
    elo, _ = exp_neg_interval(fx.alpha_lower * h, bits=160)
    rise = (kF / fx.alpha_lower) * (Q(1) - elo)
    # Safe whole-segment envelope from the same contractive variation-of-
    # constants inequality.  Keeping x0 separately avoids the fictitious
    # instantaneous steady-state jump of the old proof tube.
    xmax = x0 + rise
    ymax = y0 + h * (ay * xmax + by)

    # Preserve the actual coordinate centres.  A block-norm error ball implies
    # at most rx/ry uncertainty in any single coordinate, while the row-wise
    # differential bound below accounts only for genuine propagation during
    # this segment.  In particular a local -kappa_s probe debit is no longer
    # copied to every resource coordinate.
    # Mechanical coordinates keep the spectral-gap ball itself.  Expanding
    # them row-by-row through the stiff A_x would reintroduce the rejected
    # fictitious ||A_x|| growth even though the true non-rigid semigroup is
    # contractive.
    out = [RI.outward(-xmax, xmax) for _ in range(fx.n_x)]
    for rr in range(fx.n_y):
        r = fx.n_x + rr
        rowx2 = sqrt_upper(sum((Aint[r][c].abs_upper() ** 2 for c in range(fx.n_x)), Q(0)))
        maxy = max(
            (Aint[r][fx.n_x + c].abs_upper() for c in range(fx.n_y)),
            default=Q(0),
        )
        dr = rowx2 * xmax + maxy * ymax + bint[r].abs_upper()
        out.append(RI.centred(centre[r], ry + h * dr))
    return out


def _first_velocity_interval(fx, Aint, bint, tangent_box):
    """Whole-segment interval for the first-order material velocity."""
    n = fx.n_x + fx.n_y
    out = []
    for r in range(fx.n_x):
        s = bint[r]
        for c in range(n):
            s = s + Aint[r][c] * tangent_box[c]
        out.append(s)
    return out


def _first_spin_interval(fx, velocity_box):
    """First local-spin tangent on the frozen unit-edge HEX7 geometry."""
    if len(velocity_box) != fx.n_x:
        raise ValueError("wrong HEX7 velocity-box dimension")
    num = [RI.point(0) for _ in range(fx.n_material)]
    degree = [0 for _ in range(fx.n_material)]
    for i, j in fx.mat_edges:
        dx = (
            fx.positions[j][0] - fx.positions[i][0],
            fx.positions[j][1] - fx.positions[i][1],
        )
        dperp = (-dx[1], dx[0])
        dv = (
            velocity_box[2 * j] - velocity_box[2 * i],
            velocity_box[2 * j + 1] - velocity_box[2 * i + 1],
        )
        pair = dperp[0] * dv[0] + dperp[1] * dv[1]
        num[i] = num[i] + pair
        num[j] = num[j] + pair
        degree[i] += 1
        degree[j] += 1
    if any(d <= 0 for d in degree):
        raise AssertionError("HEX7 proof fixture unexpectedly contains an isolated material")
    return [num[i] / Q(degree[i]) for i in range(fx.n_material)]


def spin_operator_norm_upper(fx) -> Q:
    """Certified 2->infinity norm bound of the HEX7 first-spin map."""
    rows = [[RI.point(0) for _ in range(fx.n_x)] for _ in range(fx.n_material)]
    degree = [0 for _ in range(fx.n_material)]
    for i, j in fx.mat_edges:
        dx = (
            fx.positions[j][0] - fx.positions[i][0],
            fx.positions[j][1] - fx.positions[i][1],
        )
        dperp = (-dx[1], dx[0])
        degree[i] += 1
        degree[j] += 1
        # Pair contribution d_perp . (v_j-v_i), added to both endpoint fits.
        for owner in (i, j):
            for c in range(2):
                rows[owner][2 * j + c] = rows[owner][2 * j + c] + dperp[c]
                rows[owner][2 * i + c] = rows[owner][2 * i + c] - dperp[c]
    best = Q(0)
    for i, row in enumerate(rows):
        if degree[i] <= 0:
            raise AssertionError("HEX7 proof fixture unexpectedly contains an isolated material")
        invd = Q(1, degree[i])
        sq = sum(((invd * z.abs_upper()) ** 2 for z in row), Q(0))
        best = max(best, sqrt_upper(sq))
    return best


def _angle_segment_box(theta: RI, omega: RI, h: Q) -> tuple[RI, RI]:
    """Enclose the whole segment and endpoint of theta_dot=omega(t)."""
    step = as_ri(h) * omega
    partial = RI.outward(min(Q(0), step.lo), max(Q(0), step.hi))
    return theta + partial, theta + step


def orientation_fast_forcing_interval(fx, baseline_y, orientation_tensor):
    """Mixed F_S[U_S]+F_P[U_P] from objective corotation.

    Corotation commutators are exactly trace-free, hence have no direct
    maintenance or structure-principal term.  Their only direct fast effect at
    the zero-structure right limit is the active mechanical force.
    """
    raw = first_fast_forcing_interval(fx, baseline_y, orientation_tensor)
    return raw[:fx.n_x] + [RI.point(0) for _ in range(fx.n_y)]


def _mixed_norm(v: Sequence[Q], n_x: int) -> Q:
    return _state_norm(v[:-1], n_x) + abs(v[-1])


def _round_mixed(v: Sequence[Q], n_x: int, bits: int):
    st, er = _round_state(v[:-1], n_x, bits)
    c, e = dyadic_round(v[-1], bits=bits)
    return st + [c], er + e


def mixed_step(fx, Aint, forcing, weight: RI, centre, radii, ay, h, controls):
    rx, ry, rI = radii
    n = fx.n_x + fx.n_y
    bits = max(controls.centre_bits, 96)
    Astate, (dxx, dyx, dyy) = _round_interval_matrix(Aint, fx.n_x, bits)
    f, (dfx, dfy) = _round_interval_vector(forcing, fx.n_x, bits)
    wc, _ = dyadic_round(weight.mid(), bits=bits)
    dw = max(abs(weight.lo - wc), abs(weight.hi - wc))
    A = [row[:] + [Q(0)] for row in Astate]
    A.append([Q(0) for _ in range(n + 1)])
    A[n][fx.n_x + fx.owner_y] = wc
    b = f + [Q(0)]

    fxmax = _ivec_l2_upper(forcing[:fx.n_x])
    fymax = _ivec_l1_upper(forcing[fx.n_x:])
    x0 = _vec_l2_q(centre[:fx.n_x]) + rx
    y0 = _vec_l1_q(centre[fx.n_x:n]) + ry
    xh = x0 + fxmax * h
    yh = y0 + (ay * x0 + fymax) * h + Q(1, 2) * ay * fxmax * h * h

    rows = to_sparse_rows(A)
    aop = max(Q(1), sqrt_upper(Q(fx.n_x))) * mat_induced_l1(A)
    bop = _mixed_norm(b, fx.n_x)
    z = max(aop, bop) * h
    normaug = _mixed_norm(centre, fx.n_x) + Q(1)
    budget = _step_error_budget(h, controls)
    target = (budget / 8) / max(Q(1), normaug)
    degree = choose_exp_degree(z, target)
    raw, proj, _ = _projected_affine_taylor_action(
        rows, b, centre, h, degree,
        n_x=fx.n_x, z=z, controls=controls, mixed=True,
    )
    trunc = exp_series_tail_upper(z, degree) * normaug
    if trunc > budget / 8 or proj > budget / 16:
        raise AssertionError("HEX7 mixed-centre numerical budget not met")
    cnew = raw
    num = trunc + proj

    rxn = _exp_gronwall(dxx, h, dxx * xh + dfx, rx, controls) + num
    source_y = ay * rxn + dyx * (xh + rxn) + dyy * yh + dfy
    ryn = _exp_gronwall(dyy, h, source_y, ry, controls) + num
    wmax = weight.abs_upper()
    source_I = wmax * ryn + dw * (yh + ryn)
    rIn = rI + h * source_I + num
    return cnew, (rxn, ryn, rIn), degree


# ---------------------------------------------------------------------------
# Uniform future bound, used only after a validated checkpoint.  It is a
# proof tail for the same Exp(1) lifetime target, never a physical horizon.
# ---------------------------------------------------------------------------


def _unit_box_state(fx, amp=Q(1)):
    return [RI.outward(-amp, amp) for _ in range(fx.n_x + fx.n_y)]


def _x_unit_box_state(fx, amp=Q(1)):
    z = [RI.point(0) for _ in range(fx.n_x + fx.n_y)]
    u = RI.outward(-amp, amp)
    for i in range(fx.n_x):
        z[i] = u
    return z


def _y_unit_box_state(fx, amp=Q(1)):
    z = [RI.point(0) for _ in range(fx.n_x + fx.n_y)]
    u = RI.outward(-amp, amp)
    for i in range(fx.n_y):
        z[fx.n_x + i] = u
    return z


def _zero_box_state(fx):
    return [RI.point(0) for _ in range(fx.n_x + fx.n_y)]


def _force_norms(v, fx):
    return _ivec_l2_upper(v[:fx.n_x]), _ivec_l1_upper(v[fx.n_x:])


def tail_bilinear_constants(fx):
    base = [RI.outward(Q(0), fx.E0) for _ in range(fx.n_y)]
    Ux = _x_unit_box_state(fx)
    Uy = _y_unit_box_state(fx)
    Z = _zero_box_state(fx)
    zeroT = tuple(_zero_tensor() for _ in range(fx.n_material))
    fxx = mixed_fast_forcing_interval(fx, base, Ux, Ux, zeroT, zeroT)
    fxy = mixed_fast_forcing_interval(fx, base, Ux, Uy, zeroT, zeroT)
    fyx = mixed_fast_forcing_interval(fx, base, Uy, Ux, zeroT, zeroT)
    fyy = mixed_fast_forcing_interval(fx, base, Uy, Uy, zeroT, zeroT)
    fxp = mixed_fast_forcing_interval(fx, base, Ux, Z, zeroT, fx.P)
    fyp = mixed_fast_forcing_interval(fx, base, Uy, Z, zeroT, fx.P)
    fxh = mixed_fast_forcing_interval(fx, base, Z, Ux, fx.H, zeroT)
    fyh = mixed_fast_forcing_interval(fx, base, Z, Uy, fx.H, zeroT)
    ftt = mixed_fast_forcing_interval(fx, base, Z, Z, fx.H, fx.P)
    unit = RI.outward(Q(-1), Q(1))
    zero = RI.point(0)
    U_s = _orientation_tensor_box(fx, [unit] * 6, zero)
    fc_s = orientation_fast_forcing_interval(fx, base, U_s)
    # THEORY §39.8: the zero-structure fast ODE has no yy Hessian block.
    # Keep this as an executable proof invariant so a later physics change
    # cannot silently invalidate the block-aware tail.
    if any(z.abs_upper() != 0 for z in fyy):
        raise AssertionError("HEX7 zero-structure fast ODE unexpectedly has F_yy != 0")
    return tuple(
        _force_norms(v, fx)
        for v in (fxx, fxy, fyx, fxp, fyp, fxh, fyh, ftt, fc_s)
    )


def _poly_add(a, b):
    n = max(len(a), len(b)); out = [Q(0)] * n
    for i in range(n):
        out[i] = (a[i] if i < len(a) else Q(0)) + (b[i] if i < len(b) else Q(0))
    return out


def _poly_scale(a, s):
    return [Q(s) * x for x in a]


def _poly_mul(a, b):
    out = [Q(0)] * (len(a) + len(b) - 1)
    for i, x in enumerate(a):
        for j, y in enumerate(b):
            out[i + j] += x * y
    return out


def _poly_laplace(a, rho=Q(1)):
    return sum((coef * Q(factorial(k)) / rho ** (k + 1) for k, coef in enumerate(a)), Q(0))


def first_future_blocks(fx, centre, radii, kF, by):
    rx, ry = radii
    x0 = _vec_l2_q(centre[:fx.n_x]) + rx
    y0 = _vec_l1_q(centre[fx.n_x:]) + ry
    # Uniformly forced contraction: x(u) never exceeds the larger of its
    # present norm and the forcing equilibrium kF/alpha.
    xbar = max(x0, kF / fx.alpha_lower)
    ypoly = [y0, fx.k * xbar + by]
    return xbar, ypoly


def _spin_matrix(fx):
    """Exact local-spin linear map from the 14 material velocity coords."""
    rows = [[Q(0) for _ in range(fx.n_x)] for _ in range(fx.n_material)]
    degree = [0 for _ in range(fx.n_material)]
    for i, j in fx.mat_edges:
        dx = (
            fx.positions[j][0] - fx.positions[i][0],
            fx.positions[j][1] - fx.positions[i][1],
        )
        dperp = (-dx[1], dx[0])
        degree[i] += 1
        degree[j] += 1
        for owner in (i, j):
            for c in range(2):
                rows[owner][2 * j + c] += dperp[c]
                rows[owner][2 * i + c] -= dperp[c]
    for i in range(fx.n_material):
        invd = Q(1, degree[i])
        rows[i] = [invd * z for z in rows[i]]
    return rows


def spin_mechanical_rate_norm_upper(fx) -> Q:
    """Outward 2->infinity bound of L_omega A_x."""
    L = _spin_matrix(fx)
    best = Q(0)
    for row in L:
        comp = [
            sum((row[k] * fx.A_x[k][j] for k in range(fx.n_x)), RI.point(0))
            for j in range(fx.n_x)
        ]
        best = max(
            best,
            sqrt_upper(sum((z.abs_upper() ** 2 for z in comp), Q(0))),
        )
    return best


def spin_probe_direct_bound(fx) -> Q:
    """Uniform owner-probe contribution to local spin over the resource box."""
    wide = _wide_resource_box(fx)
    bP = first_fast_forcing_interval(fx, wide, fx.P)
    omega = _first_spin_interval(fx, bP[:fx.n_x])
    return max((z.abs_upper() for z in omega[1:]), default=Q(0))


def future_tail_bound(
    fx, Hcentre, Hradii, Pcentre, Pradii,
    Zcentre, Zradii, theta_X_boundary, theta_Y_owner,
    time: Q, constants, controls,
    kFH, byH, kFP, byP,
):
    Yx, Yy = first_future_blocks(fx, Hcentre, Hradii, kFH, byH)
    Xx, Xy = first_future_blocks(fx, Pcentre, Pradii, kFP, byP)
    (
        (cxxx, cxxy), (cxyx, cxyy), (cyxx, cyxy),
        (cxpx, cxpy), (cypx, cypy),
        (cxhx, cxhy), (cyhx, cyhy),
        (cttx, ctty), (cusx, cusy),
    ) = constants
    # THEORY §39.7: U_P is identically zero for the pre-registered H_3R
    # reflection-even witness.  Only probe-induced spin transports H into U_S.
    if theta_Y_owner.lo != 0 or theta_Y_owner.hi != 0:
        raise AssertionError("H_3R orientation angle must remain exactly zero")
    theta_X0 = max((z.abs_upper() for z in theta_X_boundary), default=Q(0))
    spin_rate_P = spin_mechanical_rate_norm_upper(fx) * Xx + spin_probe_direct_bound(fx)
    theta_Xp = [theta_X0, spin_rate_P]

    # Exact block structure from §39.8.  There is no yy term.
    px = [cxxx * Yx * Xx]
    py = [cxxy * Yx * Xx]
    px = _poly_add(px, _poly_scale(Xy, cxyx * Yx))
    py = _poly_add(py, _poly_scale(Xy, cxyy * Yx))
    px = _poly_add(px, _poly_scale(Yy, cyxx * Xx))
    py = _poly_add(py, _poly_scale(Yy, cyxy * Xx))
    px = _poly_add(px, [cxpx * Yx])
    py = _poly_add(py, [cxpy * Yx])
    px = _poly_add(px, _poly_scale(Yy, cypx))
    py = _poly_add(py, _poly_scale(Yy, cypy))
    px = _poly_add(px, [cxhx * Xx])
    py = _poly_add(py, [cxhy * Xx])
    px = _poly_add(px, _poly_scale(Xy, cyhx))
    py = _poly_add(py, _poly_scale(Xy, cyhy))
    px = _poly_add(px, [cttx])
    py = _poly_add(py, [ctty])
    px = _poly_add(px, _poly_scale(theta_Xp, cusx))
    py = _poly_add(py, _poly_scale(theta_Xp, cusy))
    rx, ry, _ = Zradii
    x0 = _vec_l2_q(Zcentre[:fx.n_x]) + rx
    y0 = _vec_l1_q(Zcentre[fx.n_x:fx.n_x + fx.n_y]) + ry
    Jfx = _poly_laplace(px, fx.rho)
    Jfy = _poly_laplace(py, fx.rho)
    Jx = (x0 + Jfx) / (fx.rho + fx.alpha_lower)
    Jy = (y0 + fx.k * Jx + Jfy) / fx.rho
    _, ehi = exp_neg_interval(fx.rho * time, bits=controls.proof_bits)
    return ehi * fx.rho * fx.rho * Jy


# ---------------------------------------------------------------------------
# Checkpointed one-scalar certificate.
# ---------------------------------------------------------------------------


@dataclass
class Hex7Kappa3State:
    next_step: int
    y: list[Q]
    y_radius: Q
    Y: list[Q]
    Y_radii: tuple[Q, Q]
    X: list[Q]
    X_radii: tuple[Q, Q]
    theta_X_boundary: list[RI]
    theta_Y_owner: RI
    ZI: list[Q]
    ZI_radii: tuple[Q, Q, Q]


def _wide_resource_box(fx):
    return [RI.outward(Q(0), fx.E0) for _ in range(fx.n_y)]


def _d6_resource_barrier_point(fx):
    """Exact invariant resource ceiling used by the zero-structure proof.

    The Metzler resource system has the supersolution

        C_a <= 1/3,  e_i <= 4/3,  source <= 2.

    Indeed M*ybar is exactly zero in all environment/material coordinates and
    -1/4 in the source coordinate, while y0<=ybar.  Positivity/comparison then
    proves the box for all future time.  The D6 baseline additionally keeps all
    six boundary resources equal; this is checked below so H_3R forcing may use
    one shared phi(e_B) instead of six unrelated interval values.
    """
    ybar = [Q(1, 3)] * fx.n_env + [Q(4, 3)] * fx.n_material + [Q(2)]
    if any(fx.M[i][j] < 0 for i in range(fx.n_y) for j in range(fx.n_y) if i != j):
        raise AssertionError("HEX7 resource generator is not Metzler")
    if any(fx.y0[i] > ybar[i] for i in range(fx.n_y)):
        raise AssertionError("HEX7 initial resource lies outside invariant barrier")
    rate = [
        sum((fx.M[i][j] * ybar[j] for j in range(fx.n_y)), Q(0))
        for i in range(fx.n_y)
    ]
    if any(z > 0 for z in rate) or any(z != 0 for z in rate[:-1]) or rate[-1] != Q(-1, 4):
        raise AssertionError("HEX7 resource supersolution identity failed")

    # Exact invariance of the D6 scalar resource manifold.  For each canonical
    # group coordinate, applying M must leave all environment slots equal and
    # all six boundary-material slots equal.
    basis = []
    v = [Q(0)] * fx.n_y; [v.__setitem__(a, Q(1)) for a in range(fx.n_env)]; basis.append(v)
    v = [Q(0)] * fx.n_y; v[fx.n_env] = Q(1); basis.append(v)
    v = [Q(0)] * fx.n_y; [v.__setitem__(fx.n_env + 1 + k, Q(1)) for k in range(6)]; basis.append(v)
    v = [Q(0)] * fx.n_y; v[-1] = Q(1); basis.append(v)
    for v in basis:
        r = [sum((fx.M[i][j] * v[j] for j in range(fx.n_y)), Q(0)) for i in range(fx.n_y)]
        if any(r[a] != r[0] for a in range(1, fx.n_env)):
            raise AssertionError("HEX7 D6 environment resource subspace is not invariant")
        if any(r[fx.n_env + 1 + k] != r[fx.n_env + 1] for k in range(1, 6)):
            raise AssertionError("HEX7 D6 boundary resource subspace is not invariant")
    return ybar


def forcing_global_bounds(fx):
    ybar = _d6_resource_barrier_point(fx)
    # Along the exact D6 baseline all six boundary e_i are one scalar e_B.
    # H_3R and the owner-local P_R direct forcing therefore factor exactly by
    # phi(e_B).  Their norm is monotone in 0<=e_B<=4/3, so the endpoint ybar is
    # the true all-future maximum without destroying the D6 cancellations.
    point = [RI.point(x) for x in ybar]
    bH = first_fast_forcing_interval(fx, point, fx.H)
    bP = first_fast_forcing_interval(fx, point, fx.P)
    return (
        _ivec_l2_upper(bH[:fx.n_x]), _ivec_l1_upper(bH[fx.n_x:]),
        _ivec_l2_upper(bP[:fx.n_x]), _ivec_l1_upper(bP[fx.n_x:]),
    )


def initial_state(fx) -> Hex7Kappa3State:
    n = fx.n_x + fx.n_y
    X = [Q(0) for _ in range(n)]
    X[fx.n_x + fx.owner_y] = -fx.kappa_s
    return Hex7Kappa3State(
        next_step=0,
        y=list(fx.y0), y_radius=Q(0),
        Y=[Q(0) for _ in range(n)], Y_radii=(Q(0), Q(0)),
        X=X, X_radii=(Q(0), Q(0)),
        theta_X_boundary=[RI.point(0) for _ in range(6)],
        theta_Y_owner=RI.point(0),
        ZI=[Q(0) for _ in range(n + 1)], ZI_radii=(Q(0), Q(0), Q(0)),
    )


def _segment_weight(t0: Q, t1: Q, controls) -> RI:
    lo0, hi0 = exp_neg_interval(t0, bits=controls.proof_bits)
    lo1, hi1 = exp_neg_interval(t1, bits=controls.proof_bits)
    return RI.outward(lo1, hi0)


def advance_one_segment(fx, state: Hex7Kappa3State, controls, bounds):
    h = controls.step
    # Certified midpoint and whole-segment baseline resource tube.
    ymid, yrmid = _baseline_advance(fx, state.y, state.y_radius, h / 2, controls)
    rate = _vec_l1_q([sum((fx.M[i][j] * state.y[j] for j in range(fx.n_y)), Q(0))
                     for i in range(fx.n_y)]) + fx.m1 * state.y_radius
    delta = yrmid + Q(1, 2) * h * rate
    ybox = _resource_segment_box(fx, ymid, delta)
    Aint = state_matrix_interval(fx, ybox)
    ay = fx.kM * (_vec_l1_q(ymid) + delta)

    bH = first_fast_forcing_interval(fx, ybox, fx.H)
    bP = first_fast_forcing_interval(fx, ybox, fx.P)
    kFH, byH, kFP, byP = bounds
    Ybox = tangent_segment_box(fx, Aint, bH, state.Y, state.Y_radii, kFH, byH, ay, h)
    Xbox = tangent_segment_box(fx, Aint, bP, state.X, state.X_radii, kFP, byP, ay, h)
    fHP = mixed_fast_forcing_interval(fx, ybox, Ybox, Xbox, fx.H, fx.P)

    # THEORY §§39.4/39.7 objective mixed transport.  For the pre-registered
    # reflection-even H_3R witness, Y_x(t) stays exactly in the alternating
    # radial r_3 eigenspace and its fitted local spin is identically zero.
    # Therefore U_P is not merely small: it does not exist in this proof.
    if state.theta_Y_owner.lo != 0 or state.theta_Y_owner.hi != 0:
        raise AssertionError("H_3R orientation angle must remain exactly zero")
    vX = _first_velocity_interval(fx, Aint, bP, Xbox)
    omegaX = _first_spin_interval(fx, vX)
    theta_X_seg = []
    theta_X_next = []
    for k in range(6):
        seg, nxt = _angle_segment_box(
            state.theta_X_boundary[k], omegaX[1 + k], h
        )
        theta_X_seg.append(seg)
        theta_X_next.append(nxt)
    theta_Y_seg = RI.point(0)
    theta_Y_next = RI.point(0)
    Ubox = _orientation_tensor_box(fx, theta_X_seg, theta_Y_seg)
    fCoro = orientation_fast_forcing_interval(fx, ybox, Ubox)
    fHP = [a + b for a, b in zip(fHP, fCoro, strict=True)]

    Ynew, Yr, _ = first_tangent_step(
        fx, Aint, bH, state.Y, state.Y_radii, kFH, byH, ay, h, controls
    )
    Xnew, Xr, _ = first_tangent_step(
        fx, Aint, bP, state.X, state.X_radii, kFP, byP, ay, h, controls
    )
    t0 = Q(state.next_step) * h
    wt = _segment_weight(t0, t0 + h, controls)
    Znew, Zr, _ = mixed_step(
        fx, Aint, fHP, wt, state.ZI, state.ZI_radii, ay, h, controls
    )
    ynew, yrnew = _baseline_advance(fx, state.y, state.y_radius, h, controls)
    return Hex7Kappa3State(
        next_step=state.next_step + 1,
        y=ynew, y_radius=yrnew,
        Y=Ynew, Y_radii=Yr,
        X=Xnew, X_radii=Xr,
        theta_X_boundary=theta_X_next,
        theta_Y_owner=theta_Y_next,
        ZI=Znew, ZI_radii=Zr,
    )


def certificate_bounds(fx, state, controls, constants, force_bounds):
    kFH, byH, kFP, byP = force_bounds
    time = Q(state.next_step) * controls.step
    tail = future_tail_bound(
        fx, state.Y, state.Y_radii, state.X, state.X_radii,
        state.ZI, state.ZI_radii,
        state.theta_X_boundary, state.theta_Y_owner,
        time, constants, controls,
        kFH, byH, kFP, byP,
    )
    Icentre = state.ZI[-1]
    Ifinite = state.ZI_radii[-1]
    return {
        "time": time,
        "centre": Icentre,
        "finite_radius": Ifinite,
        "tail_radius": tail,
        "lower": Icentre - Ifinite - tail,
        "upper": Icentre + Ifinite + tail,
    }


def dump_state(state: Hex7Kappa3State) -> dict:
    def dump_ri(z: RI):
        return {"lo": _q_dump(z.lo), "hi": _q_dump(z.hi)}
    return {
        "next_step": state.next_step,
        "y": [_q_dump(x) for x in state.y], "y_radius": _q_dump(state.y_radius),
        "Y": [_q_dump(x) for x in state.Y], "Y_radii": [_q_dump(x) for x in state.Y_radii],
        "X": [_q_dump(x) for x in state.X], "X_radii": [_q_dump(x) for x in state.X_radii],
        "theta_X_boundary": [dump_ri(x) for x in state.theta_X_boundary],
        "theta_Y_owner": dump_ri(state.theta_Y_owner),
        "ZI": [_q_dump(x) for x in state.ZI], "ZI_radii": [_q_dump(x) for x in state.ZI_radii],
    }


def load_state(raw: dict) -> Hex7Kappa3State:
    def load_ri(z):
        return RI(_q_load(z["lo"]), _q_load(z["hi"]))
    return Hex7Kappa3State(
        next_step=int(raw["next_step"]),
        y=[_q_load(x) for x in raw["y"]], y_radius=_q_load(raw["y_radius"]),
        Y=[_q_load(x) for x in raw["Y"]], Y_radii=tuple(_q_load(x) for x in raw["Y_radii"]),
        X=[_q_load(x) for x in raw["X"]], X_radii=tuple(_q_load(x) for x in raw["X_radii"]),
        theta_X_boundary=[load_ri(x) for x in raw["theta_X_boundary"]],
        theta_Y_owner=load_ri(raw["theta_Y_owner"]),
        ZI=[_q_load(x) for x in raw["ZI"]], ZI_radii=tuple(_q_load(x) for x in raw["ZI_radii"]),
    )
