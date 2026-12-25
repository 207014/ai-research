
from __future__ import annotations
from dataclasses import dataclass
from fractions import Fraction
from math import factorial
from pathlib import Path
from typing import Sequence

from brain3.validated_response import (
    Q, D4ValidatedFixture, GlobalBounds, ProbeBounds, ColumnBounds, LinearProbeBounds,
    CertificateControls, build_d4_symmetric_validated_fixture, build_global_bounds,
    column_bounds, d4_contrast_bounds, assemble_coefficients, assemble_linear_probe,
    centre_coupling_bounds, segment_resource_bounds, _baseline_step,
    _weight_midpoint, _d4_column_causal_indices, _d4_linear_probe_causal_indices,
    dyadic_round, sqrt_upper, mat_induced_l1, to_sparse_rows, affine_taylor_action,
    choose_exp_degree, exp_series_tail_upper, exp_neg_interval, exp_pos_upper,
    _step_error_budget, _dyadic_bits_for_sum_error, _round_matrix_dyadic,
    _q_dump, _q_load,
)

# Exact outward interval arithmetic. Every operation is outward-rounded to a
# dyadic grid so proof denominators cannot grow without bound.
_INTERVAL_BITS = 104

def _floor_dyadic(x: Q, bits: int = _INTERVAL_BITS) -> Q:
    s = 1 << bits
    return Q((x.numerator * s) // x.denominator, s)

def _ceil_dyadic(x: Q, bits: int = _INTERVAL_BITS) -> Q:
    s = 1 << bits
    return Q(-((-x.numerator * s) // x.denominator), s)

@dataclass(frozen=True)
class RI:
    lo: Q
    hi: Q
    def __post_init__(self):
        if self.lo > self.hi:
            raise ValueError("empty rational interval")
    @staticmethod
    def point(x: Q | int) -> "RI":
        q = Q(x)
        return RI(q, q)
    @staticmethod
    def centred(c: Q, r: Q) -> "RI":
        if r < 0:
            raise ValueError("negative radius")
        return RI.outward(c-r, c+r)
    @staticmethod
    def outward(lo: Q, hi: Q) -> "RI":
        lo_q, hi_q = Q(lo), Q(hi)
        if lo_q == hi_q:
            return RI(lo_q, hi_q)
        return RI(_floor_dyadic(lo_q), _ceil_dyadic(hi_q))
    def mid(self) -> Q:
        return (self.lo + self.hi) / 2
    def rad(self) -> Q:
        return (self.hi - self.lo) / 2
    def abs_upper(self) -> Q:
        return max(abs(self.lo), abs(self.hi))
    def __neg__(self) -> "RI":
        return RI.outward(-self.hi, -self.lo)
    def __add__(self, other) -> "RI":
        o = as_ri(other)
        return RI.outward(self.lo+o.lo, self.hi+o.hi)
    __radd__ = __add__
    def __sub__(self, other) -> "RI":
        return self + (-as_ri(other))
    def __rsub__(self, other) -> "RI":
        return as_ri(other) - self
    def __mul__(self, other) -> "RI":
        o = as_ri(other)
        p = (self.lo*o.lo, self.lo*o.hi, self.hi*o.lo, self.hi*o.hi)
        return RI.outward(min(p), max(p))
    __rmul__ = __mul__
    def reciprocal(self) -> "RI":
        if self.lo <= 0 <= self.hi:
            raise ZeroDivisionError("interval reciprocal crosses zero")
        return RI.outward(min(Q(1)/self.lo, Q(1)/self.hi),
                          max(Q(1)/self.lo, Q(1)/self.hi))
    def __truediv__(self, other) -> "RI":
        return self * as_ri(other).reciprocal()
    def __rtruediv__(self, other) -> "RI":
        return as_ri(other) / self

def as_ri(x) -> RI:
    return x if isinstance(x, RI) else RI.point(Q(x))

@dataclass(frozen=True)
class Jet:
    b: RI
    e: RI
    d: RI
    ed: RI
    @staticmethod
    def constant(x) -> "Jet":
        z = RI.point(0)
        return Jet(as_ri(x), z, z, z)
    @staticmethod
    def variable(base, eps, delta, mixed=0) -> "Jet":
        return Jet(as_ri(base), as_ri(eps), as_ri(delta), as_ri(mixed))
    def __neg__(self) -> "Jet":
        return Jet(-self.b, -self.e, -self.d, -self.ed)
    def __add__(self, other) -> "Jet":
        o = as_jet(other)
        return Jet(self.b+o.b, self.e+o.e, self.d+o.d, self.ed+o.ed)
    __radd__ = __add__
    def __sub__(self, other) -> "Jet":
        return self + (-as_jet(other))
    def __rsub__(self, other) -> "Jet":
        return as_jet(other) - self
    def __mul__(self, other) -> "Jet":
        o = as_jet(other)
        return Jet(
            self.b*o.b,
            self.e*o.b + self.b*o.e,
            self.d*o.b + self.b*o.d,
            self.ed*o.b + self.b*o.ed + self.e*o.d + self.d*o.e,
        )
    __rmul__ = __mul__
    def reciprocal(self) -> "Jet":
        inv = self.b.reciprocal()
        inv2 = inv*inv
        inv3 = inv2*inv
        return Jet(
            inv,
            -self.e*inv2,
            -self.d*inv2,
            Q(2)*self.e*self.d*inv3 - self.ed*inv2,
        )
    def __truediv__(self, other) -> "Jet":
        return self * as_jet(other).reciprocal()
    def __rtruediv__(self, other) -> "Jet":
        return as_jet(other) / self

def as_jet(x) -> Jet:
    return x if isinstance(x, Jet) else Jet.constant(x)

def jet_sqrt_at_one(x: Jet) -> Jet:
    if x.b.lo != Q(1) or x.b.hi != Q(1):
        raise ValueError("validated mechanics sqrt is only used at baseline r^2=1")
    return Jet(
        RI.point(1),
        x.e / 2,
        x.d / 2,
        x.ed / 2 - (x.e*x.d) / 4,
    )

def _dot(a: Sequence[Jet], b: Sequence[Jet]) -> Jet:
    out = Jet.constant(0)
    for x,y in zip(a,b,strict=True):
        out = out + x*y
    return out

def _zero_vec(n: int) -> list[Jet]:
    return [Jet.constant(0) for _ in range(n)]

def _add_vec(dst: list[Jet], idx: int, v: Sequence[Jet], sign: int = 1) -> None:
    for c,val in enumerate(v):
        dst[2*idx+c] = dst[2*idx+c] + Q(sign)*val

def _tensor_dirs() -> dict[str, tuple[tuple[tuple[Q,Q],tuple[Q,Q]], ...]]:
    Z=((Q(0),Q(0)),(Q(0),Q(0)))
    I=((Q(1),Q(0)),(Q(0),Q(1)))
    XX=((Q(1),Q(0)),(Q(0),Q(0)))
    YY=((Q(0),Q(0)),(Q(0),Q(1)))
    # material order: center, +x, -x, +y, -y
    return {
        "C": (I,Z,Z,Z,Z),
        "R": (Z,XX,XX,YY,YY),
        "T": (Z,YY,YY,XX,XX),
        "PC": (I,Z,Z,Z,Z),
        "PR": (Z,XX,Z,Z,Z),
        "PT": (Z,YY,Z,Z,Z),
    }

DIRECTIONS = _tensor_dirs()

def _j_tensor(H, P, i: int):
    out=[]
    for a in range(2):
        row=[]
        for b in range(2):
            row.append(Jet.variable(0, H[i][a][b], P[i][a][b], 0))
        out.append(row)
    return out

def _proj(n: Sequence[Jet], T) -> Jet:
    return sum((n[a]*T[a][b]*n[b] for a in range(2) for b in range(2)), Jet.constant(0))

def _phi(e: Jet, e_half: Q) -> Jet:
    return e / (e + e_half)

def _kernel_sq(s: Jet, cutoff_sq: Q) -> Jet:
    u = Jet.constant(1) - s/cutoff_sq
    return u*u

def mixed_fast_forcing_interval(
    fx: D4ValidatedFixture,
    baseline_y: Sequence[RI],
    Y: Sequence[RI],
    X: Sequence[RI],
    H,
    P,
) -> list[RI]:
    """Cross coefficient f_HP of the true fast ODE on the §31 compression side.

    Z itself is set to zero; therefore the returned vector is the inhomogeneous
    second-variational forcing. Inputs may be intervals covering a whole segment.
    """
    nx, ny = fx.n_x, fx.n_y
    if len(baseline_y)!=ny or len(Y)!=nx+ny or len(X)!=nx+ny:
        raise ValueError("mixed jet input dimension mismatch")

    pos=[]
    for i,(x0,y0) in enumerate(fx.positions):
        pos.append([
            Jet.variable(RI.point(x0), Y[2*i], X[2*i], 0),
            Jet.variable(RI.point(y0), Y[2*i+1], X[2*i+1], 0),
        ])
    yj=[
        Jet.variable(baseline_y[k], Y[nx+k], X[nx+k], 0)
        for k in range(ny)
    ]
    C=yj[:fx.n_env]
    e=yj[fx.n_env:fx.n_env+fx.n_material]
    source=yj[-1]
    T=[_j_tensor(H,P,i) for i in range(fx.n_material)]

    # Mechanical forces: only the four center-arm contacts are inside cutoff.
    forces=[_zero_vec(2) for _ in range(fx.n_material)]
    active_pairs=[]
    cutoff_sq=Q(25,16)
    stiffness=Q(96)
    for i in range(fx.n_material):
        for j in range(i+1,fx.n_material):
            dx=[pos[j][c]-pos[i][c] for c in range(2)]
            s=_dot(dx,dx)
            s0=sum((fx.positions[j][c]-fx.positions[i][c])**2 for c in range(2))
            if s0 >= cutoff_sq:
                continue
            if s0 != Q(1):
                raise AssertionError("unexpected validated mechanical contact distance")
            r=jet_sqrt_at_one(s)
            n=[v/r for v in dx]
            grad=stiffness*(r-1)  # one-sided compression branch
            coh=[grad*n[c] for c in range(2)]

            W=_kernel_sq(s,cutoff_sq)
            ai=fx.active_scale*_phi(e[i],fx.e_half)*W*_proj(n,T[i])
            aj=fx.active_scale*_phi(e[j],fx.e_half)*W*_proj(n,T[j])
            act=[(ai+aj)*n[c] for c in range(2)]
            pair=[coh[c]+act[c] for c in range(2)]
            for c in range(2):
                forces[i][c]=forces[i][c]+pair[c]
                forces[j][c]=forces[j][c]-pair[c]
            active_pairs.append((i,j,n,ai,aj))

    vel=forces  # drag=1 in frozen fixture

    # Environment diffusion.
    env_rate=[Jet.constant(0) for _ in range(fx.n_env)]
    env_edges=((0,1),(1,2),(2,3),(3,0))
    for a,b in env_edges:
        ca=Q(4)*C[a]
        cb=Q(4)*C[b]
        flux=Q(1,4)*(ca-cb)
        env_rate[a]=env_rate[a]-flux
        env_rate[b]=env_rate[b]+flux

    # Environment-material exchange.
    mat_env=[Jet.constant(0) for _ in range(fx.n_material)]
    px=Q(3,4)
    vol=Q(1,4)
    for a,ep in enumerate(fx.env_positions):
        for i in range(fx.n_material):
            disp=[Jet.constant(ep[c])-pos[i][c] for c in range(2)]
            s=_dot(disp,disp)
            s0=sum((ep[c]-fx.positions[i][c])**2 for c in range(2))
            if s0 >= cutoff_sq:
                continue
            W=_kernel_sq(s,cutoff_sq)
            flux=px*vol*W*(Q(4)*C[a]-e[i])
            env_rate[a]=env_rate[a]-flux
            mat_env[i]=mat_env[i]+flux

    # Symmetric material diffusion, unique pairs.
    mat_int=[Jet.constant(0) for _ in range(fx.n_material)]
    pm=Q(1,2)
    for i in range(fx.n_material):
        for j in range(i+1,fx.n_material):
            disp=[pos[i][c]-pos[j][c] for c in range(2)]
            s=_dot(disp,disp)
            s0=sum((fx.positions[i][c]-fx.positions[j][c])**2 for c in range(2))
            if s0 >= cutoff_sq:
                continue
            W=_kernel_sq(s,cutoff_sq)
            flux=pm*W*(e[i]-e[j])
            mat_int[i]=mat_int[i]-flux
            mat_int[j]=mat_int[j]+flux

    # Active mechanical work.
    work=[Jet.constant(0) for _ in range(fx.n_material)]
    for i,j,n,ai,aj in active_pairs:
        rel=[vel[j][c]-vel[i][c] for c in range(2)]
        rdot=_dot(n,rel)
        work[i]=work[i]+ai*rdot
        work[j]=work[j]+aj*rdot

    maint=[]
    for i in range(fx.n_material):
        tr=T[i][0][0]+T[i][1][1]
        maint.append(fx.maintenance_rate*_phi(e[i],fx.e_half)*tr)

    out=[]
    for i in range(fx.n_material):
        out.extend([vel[i][0].ed,vel[i][1].ed])
    out.extend(v.ed for v in env_rate)
    for i in range(fx.n_material):
        out.append((mat_env[i]+mat_int[i]+work[i]-maint[i]).ed)
    out.append(RI.point(0))  # source equation is linear -> no cross forcing
    return out

def _state_norm(v: Sequence[Q], fx: D4ValidatedFixture) -> Q:
    return sqrt_upper(sum((x*x for x in v[:fx.n_x]),Q(0))) + sum((abs(x) for x in v[fx.n_x:]),Q(0))

def _interval_state_abs(v: Sequence[RI], fx: D4ValidatedFixture) -> tuple[Q,Q]:
    x=sqrt_upper(sum((z.abs_upper()**2 for z in v[:fx.n_x]),Q(0)))
    y=sum((z.abs_upper() for z in v[fx.n_x:]),Q(0))
    return x,y

def _interval_state_radius(v: Sequence[RI], fx: D4ValidatedFixture) -> Q:
    x=sqrt_upper(sum((z.rad()**2 for z in v[:fx.n_x]),Q(0)))
    y=sum((z.rad() for z in v[fx.n_x:]),Q(0))
    return x+y

def _round_state(v: Sequence[Q], fx: D4ValidatedFixture, bits: int) -> tuple[list[Q],Q]:
    out=[]; dx=[]; dy=Q(0)
    for i,x in enumerate(v):
        c,e=dyadic_round(x,bits=bits); out.append(c)
        if i<fx.n_x: dx.append(e)
        else: dy+=e
    return out, sqrt_upper(sum((e*e for e in dx),Q(0)))+dy

def _state_operator_round(a, fx, bits):
    ar,diff=_round_matrix_dyadic(a,bits=bits)
    conv=max(Q(1),sqrt_upper(Q(fx.n_x)))
    return ar, conv*mat_induced_l1(diff)

def _probe_b_state(fx, cb: ProbeBounds, y, weight=Q(0)):
    if isinstance(cb, ColumnBounds):
        _, bcols, _, _, _=assemble_coefficients(fx,y,weight)
        return bcols[cb.column][:fx.n_x+fx.n_y]
    b,_=assemble_linear_probe(fx,cb,y,weight)
    return b[:fx.n_x+fx.n_y]

def _probe_causal_state(fx, cb):
    inds = (_d4_column_causal_indices(fx,cb)
            if isinstance(cb,ColumnBounds)
            else _d4_linear_probe_causal_indices(fx,cb))
    n=fx.n_x+fx.n_y
    return tuple(i for i in inds if i<n)

def build_first_probes(fx,gb,controls):
    ps=[
        d4_contrast_bounds(fx,gb,0,+1,sqrt_bits=controls.sqrt_bits), # center I
        column_bounds(fx,gb,3,sqrt_bits=controls.sqrt_bits),  # +x radial
        column_bounds(fx,gb,4,sqrt_bits=controls.sqrt_bits),  # +x tangent
        column_bounds(fx,gb,6,sqrt_bits=controls.sqrt_bits),  # -x radial
        column_bounds(fx,gb,7,sqrt_bits=controls.sqrt_bits),  # -x tangent
        column_bounds(fx,gb,10,sqrt_bits=controls.sqrt_bits), # +y radial
        column_bounds(fx,gb,9,sqrt_bits=controls.sqrt_bits),  # +y tangent
        column_bounds(fx,gb,13,sqrt_bits=controls.sqrt_bits), # -y radial
        column_bounds(fx,gb,12,sqrt_bits=controls.sqrt_bits), # -y tangent
    ]
    return ps

def _initial_state_tangent(fx, cb):
    b,q = (assemble_linear_probe(fx,cb,fx.y0,Q(0))
           if isinstance(cb,LinearProbeBounds)
           else (None,None))
    n=fx.n_x+fx.n_y
    if q is not None:
        return q[:n]
    out=[Q(0) for _ in range(n)]
    out[fx.n_x+fx.n_env+cb.owner]=-fx.kappa_s*cb.trace
    return out

def _state_step(
    fx,gb,cb,A_state_exact,b_exact,centre,radius,
    y_mid_radius,segment_rate_bound,ay_centre,controls
):
    h=controls.step
    budget=_step_error_budget(h,controls)
    # dyadic A centre
    bits=max(controls.centre_bits,96)
    while True:
        A,Around=_state_operator_round(A_state_exact,fx,bits)
        if Around<=budget/8: break
        bits+=8
    bbits=max(controls.centre_bits,96)
    while True:
        b,bround=_round_state(b_exact,fx,bbits)
        if bround<=budget/8: break
        bbits+=8

    delta_A=gb.kM*(y_mid_radius+Q(1,2)*h*segment_rate_bound)+Around
    delta_b=(cb.kF+fx.maintenance_rate*cb.kP)*(y_mid_radius+Q(1,2)*h*segment_rate_bound)/fx.e_half+bround

    x0=sqrt_upper(sum((z*z for z in centre[:fx.n_x]),Q(0)))+radius
    y0=sum((abs(z) for z in centre[fx.n_x:]),Q(0))+radius
    ay_tube=ay_centre+gb.kM*(y_mid_radius+Q(1,2)*h*segment_rate_bound)
    xh=x0+cb.kF*h
    yh=y0+(ay_tube*x0+cb.by)*h+Q(1,2)*ay_tube*cb.kF*h*h
    tube=xh+yh

    p=Q(1)+ay_centre*h
    psi=h+Q(1,2)*ay_centre*h*h
    model=psi*(delta_A*tube+delta_b)

    rows=to_sparse_rows(A)
    aop=max(gb.ax2+ay_centre,gb.m1)+Around
    bop=_state_norm(b,fx)
    z=max(aop,bop)*h
    normaug=_state_norm(centre,fx)+Q(1)
    target=(budget/4)/max(Q(1),normaug)
    degree=choose_exp_degree(z,target)
    raw=affine_taylor_action(rows,b,centre,h,degree,active_indices=_probe_causal_state(fx,cb))
    trunc=exp_series_tail_upper(z,degree)*normaug
    cbits=_dyadic_bits_for_sum_error(budget/4,len(raw),controls.centre_bits)
    rounded,rerr=_round_state(raw,fx,cbits)
    if trunc>budget/4 or rerr>budget/4:
        raise AssertionError("state tangent numerical budget not met")
    return rounded,p*radius+model+trunc+rerr

# Canonical block-contractivity proof state for §31.7.  The fast tangent
# system is triangular: mechanical x -> resource y, never y -> x.  A single
# radius therefore creates a fictitious feedback loop and is forbidden for
# the formal mixed certificate.
def _state_step_block(
    fx,gb,cb,A_state_exact,b_exact,centre,radii,
    y_mid_radius,segment_rate_bound,ay_centre,controls
):
    rx,ry=radii
    h=controls.step
    budget=_step_error_budget(h,controls)
    bits=max(controls.centre_bits,96)
    while True:
        A,Around=_state_operator_round(A_state_exact,fx,bits)
        if Around<=budget/8: break
        bits+=8
    bbits=max(controls.centre_bits,96)
    while True:
        b,bround=_round_state(b_exact,fx,bbits)
        if bround<=budget/8: break
        bbits+=8

    delta_y=y_mid_radius+Q(1,2)*h*segment_rate_bound
    ay_tube=ay_centre+gb.kM*delta_y
    x0=sqrt_upper(sum((z*z for z in centre[:fx.n_x]),Q(0)))+rx
    y0=sum((abs(z) for z in centre[fx.n_x:]),Q(0))+ry
    xh=x0+cb.kF*h
    yh=y0+(ay_tube*x0+cb.by)*h+Q(1,2)*ay_tube*cb.kF*h*h
    tube=xh+yh
    common_round=Around*tube+bround
    eps_x=cb.kF*delta_y/fx.e_half+common_round
    eps_y=gb.kM*delta_y*xh + fx.maintenance_rate*cb.kP*delta_y/fx.e_half + common_round

    rows=to_sparse_rows(A)
    aop=max(gb.ax2+ay_centre,gb.m1)+Around
    bop=_state_norm(b,fx)
    z=max(aop,bop)*h
    normaug=_state_norm(centre,fx)+Q(1)
    target=(budget/4)/max(Q(1),normaug)
    degree=choose_exp_degree(z,target)
    raw=affine_taylor_action(rows,b,centre,h,degree,active_indices=_probe_causal_state(fx,cb))
    trunc=exp_series_tail_upper(z,degree)*normaug
    cbits=_dyadic_bits_for_sum_error(budget/4,len(raw),controls.centre_bits)
    rounded,rerr=_round_state(raw,fx,cbits)
    if trunc>budget/4 or rerr>budget/4:
        raise AssertionError("state tangent numerical budget not met")
    num=trunc+rerr

    rx_seg=rx+h*eps_x+num
    rx_new=rx_seg
    ry_new=ry+h*(ay_tube*rx_seg+eps_y)+num
    return rounded,(rx_new,ry_new)

def tangent_segment_intervals_block(
    fx,gb,cb,centre,radii,ay_tube,h
) -> list[RI]:
    rx,ry=radii
    x0=sqrt_upper(sum((z*z for z in centre[:fx.n_x]),Q(0)))+rx
    y0=sum((abs(z) for z in centre[fx.n_x:]),Q(0))+ry
    xh=x0+cb.kF*h
    yh=y0+(ay_tube*x0+cb.by)*h+Q(1,2)*ay_tube*cb.kF*h*h
    dxdt=gb.ax2*xh+cb.kF
    dydt=ay_tube*xh+gb.m1*yh+cb.by
    out=[]
    for i,c in enumerate(centre):
        rr=(rx+h*dxdt) if i<fx.n_x else (ry+h*dydt)
        out.append(RI.centred(c,rr))
    return out

def tangent_segment_intervals(
    fx,gb,cb,centre,radius,ay_tube,h
) -> list[RI]:
    x0=sqrt_upper(sum((z*z for z in centre[:fx.n_x]),Q(0)))+radius
    y0=sum((abs(z) for z in centre[fx.n_x:]),Q(0))+radius
    xh=x0+cb.kF*h
    yh=y0+(ay_tube*x0+cb.by)*h+Q(1,2)*ay_tube*cb.kF*h*h
    dxdt=gb.ax2*xh+cb.kF
    dydt=ay_tube*xh+gb.m1*yh+cb.by
    out=[]
    for i,c in enumerate(centre):
        rr=radius+h*(dxdt if i<fx.n_x else dydt)
        out.append(RI.centred(c,rr))
    return out

def _sum_interval_vectors(vs):
    if not vs: raise ValueError("empty interval vector sum")
    return [sum((v[k] for v in vs),RI.point(0)) for k in range(len(vs[0]))]

def combined_direction_intervals(local_intervals):
    return {
        "C": local_intervals[0],
        "R": _sum_interval_vectors([local_intervals[i] for i in (1,3,5,7)]),
        "T": _sum_interval_vectors([local_intervals[i] for i in (2,4,6,8)]),
        "PC": local_intervals[0],
        "PR": local_intervals[1],
        "PT": local_intervals[2],
    }

def _mixed_norm(v: Sequence[Q],fx) -> Q:
    n=fx.n_x+fx.n_y
    return _state_norm(v[:n],fx)+abs(v[n])

def _round_mixed(v,fx,bits):
    n=fx.n_x+fx.n_y
    st,er=_round_state(v[:n],fx,bits)
    c,e=dyadic_round(v[n],bits=bits)
    return st+[c],er+e

def _mixed_interval_radius(v: Sequence[RI],fx) -> Q:
    return _interval_state_radius(v[:fx.n_x+fx.n_y],fx)+v[-1].rad()

def _mixed_interval_abs(v: Sequence[RI],fx) -> tuple[Q,Q,Q]:
    x,y=_interval_state_abs(v[:fx.n_x+fx.n_y],fx)
    return x,y,v[-1].abs_upper()

def _mixed_operator_round(a,fx,bits):
    ar,diff=_round_matrix_dyadic(a,bits=bits)
    conv=max(Q(1),sqrt_upper(Q(fx.n_x)))
    return ar,conv*mat_induced_l1(diff)

def _mixed_step(
    fx,gb,A_state_exact,ay_centre,
    forcing: Sequence[RI], owner:int,
    centre,radius,
    y_mid_radius,segment_rate_bound,
    weight_centre,weight_radius,
    controls
):
    h=controls.step
    n=fx.n_x+fx.n_y
    if len(forcing)!=n: raise ValueError("mixed forcing dim")
    # exact centre matrix
    A=[row[:] + [Q(0)] for row in A_state_exact]
    A.append([Q(0) for _ in range(n+1)])
    eidx=fx.n_x+fx.n_env+owner
    A[n][eidx]=fx.rho*weight_centre  # rho^2 exp(-rho t); weight=rho exp
    fI=[RI.point(0)]
    fint=list(forcing)+fI
    b_exact=[z.mid() for z in fint]
    b_interval_radius=_mixed_interval_radius(fint,fx)

    budget=_step_error_budget(h,controls)
    bits=max(controls.centre_bits,96)
    while True:
        Ar,Around=_mixed_operator_round(A,fx,bits)
        if Around<=budget/8: break
        bits+=8
    bbits=max(controls.centre_bits,96)
    while True:
        br,bround=_round_mixed(b_exact,fx,bbits)
        if bround<=budget/8: break
        bbits+=8

    delta_y=y_mid_radius+Q(1,2)*h*segment_rate_bound
    delta_A=gb.kM*delta_y + fx.rho*weight_radius + Q(1,2)*h*fx.rho**3 + Around
    delta_b=b_interval_radius+bround

    ay_tube=ay_centre+gb.kM*delta_y
    wtube=abs(fx.rho*weight_centre)+fx.rho*weight_radius+Q(1,2)*h*fx.rho**3
    bx,by,_=_mixed_interval_abs(fint,fx)
    x0=sqrt_upper(sum((z*z for z in centre[:fx.n_x]),Q(0)))+radius
    y0=sum((abs(z) for z in centre[fx.n_x:n]),Q(0))+radius
    I0=abs(centre[n])+radius
    xh=x0+bx*h
    yh=y0+(ay_tube*x0+by)*h+Q(1,2)*ay_tube*bx*h*h
    Ih=I0+wtube*(y0*h+Q(1,2)*(ay_tube*x0+by)*h*h+Q(1,6)*ay_tube*bx*h**3)
    tube=xh+yh+Ih

    p=max(Q(1)+ay_centre*h+Q(1,2)*abs(fx.rho*weight_centre)*ay_centre*h*h,
          Q(1)+abs(fx.rho*weight_centre)*h,Q(1))
    psi=max(h+Q(1,2)*ay_centre*h*h+Q(1,6)*abs(fx.rho*weight_centre)*ay_centre*h**3,
            h+Q(1,2)*abs(fx.rho*weight_centre)*h*h)
    model=psi*(delta_A*tube+delta_b)

    rows=to_sparse_rows(Ar)
    aop=max(gb.ax2+ay_centre+abs(fx.rho*weight_centre),gb.m1+abs(fx.rho*weight_centre))+Around
    bop=_mixed_norm(br,fx)
    z=max(aop,bop)*h
    normaug=_mixed_norm(centre,fx)+Q(1)
    target=(budget/4)/max(Q(1),normaug)
    degree=choose_exp_degree(z,target)
    raw=affine_taylor_action(rows,br,centre,h,degree)
    trunc=exp_series_tail_upper(z,degree)*normaug
    cbits=_dyadic_bits_for_sum_error(budget/4,len(raw),controls.centre_bits)
    rounded,rerr=_round_mixed(raw,fx,cbits)
    if trunc>budget/4 or rerr>budget/4:
        raise AssertionError("mixed numerical budget not met")
    return rounded,p*radius+model+trunc+rerr

def _mixed_step_block(
    fx,gb,A_state_exact,ay_centre,
    forcing: Sequence[RI], owner:int,
    centre,radii,
    y_mid_radius,segment_rate_bound,
    weight_centre,weight_radius,
    controls
):
    """Triangular (r_x,r_y,r_I) enclosure for the §31 mixed tangent."""
    rx,ry,rI=radii
    h=controls.step
    n=fx.n_x+fx.n_y
    if len(forcing)!=n:
        raise ValueError("mixed forcing dim")

    A=[row[:] + [Q(0)] for row in A_state_exact]
    A.append([Q(0) for _ in range(n+1)])
    eidx=fx.n_x+fx.n_env+owner
    A[n][eidx]=fx.rho*weight_centre
    fint=list(forcing)+[RI.point(0)]
    b_exact=[z.mid() for z in fint]

    budget=_step_error_budget(h,controls)
    bits=max(controls.centre_bits,96)
    while True:
        Ar,Around=_mixed_operator_round(A,fx,bits)
        if Around<=budget/8: break
        bits+=8
    bbits=max(controls.centre_bits,96)
    while True:
        br,bround=_round_mixed(b_exact,fx,bbits)
        if bround<=budget/8: break
        bbits+=8

    delta_y=y_mid_radius+Q(1,2)*h*segment_rate_bound
    ay_tube=ay_centre+gb.kM*delta_y
    bx,by,_=_mixed_interval_abs(fint,fx)
    fxrad=sqrt_upper(sum((z.rad()*z.rad() for z in forcing[:fx.n_x]),Q(0)))
    fyrad=sum((z.rad() for z in forcing[fx.n_x:]),Q(0))
    x0=sqrt_upper(sum((z*z for z in centre[:fx.n_x]),Q(0)))+rx
    y0=sum((abs(z) for z in centre[fx.n_x:n]),Q(0))+ry
    xh=x0+bx*h
    yh=y0+(ay_tube*x0+by)*h+Q(1,2)*ay_tube*bx*h*h
    state_tube=xh+yh

    # A_x and M are the exact contractive diagonal blocks.  Only the
    # baseline-dependent x->y block, the mixed forcing, and the I readout
    # create enclosure error.  In particular y/I uncertainty never feeds x.
    common_round=Around*(state_tube+abs(centre[n])+rI)+bround
    eps_x=fxrad+common_round
    eps_y=fyrad+gb.kM*delta_y*xh+common_round
    delta_w=fx.rho*weight_radius+Q(1,2)*h*fx.rho**3+Around
    wtube=abs(fx.rho*weight_centre)+delta_w

    rows=to_sparse_rows(Ar)
    aop=max(gb.ax2+ay_centre+abs(fx.rho*weight_centre),
            gb.m1+abs(fx.rho*weight_centre))+Around
    bop=_mixed_norm(br,fx)
    z=max(aop,bop)*h
    normaug=_mixed_norm(centre,fx)+Q(1)
    target=(budget/4)/max(Q(1),normaug)
    degree=choose_exp_degree(z,target)
    raw=affine_taylor_action(rows,br,centre,h,degree)
    trunc=exp_series_tail_upper(z,degree)*normaug
    cbits=_dyadic_bits_for_sum_error(budget/4,len(raw),controls.centre_bits)
    rounded,rerr=_round_mixed(raw,fx,cbits)
    if trunc>budget/4 or rerr>budget/4:
        raise AssertionError("mixed numerical budget not met")
    num=trunc+rerr

    # Duhamel on the true triangular system.  Semigroup norms of A_x and M
    # are <=1 in their certified l2/l1 norms, so there is no p>1 feedback.
    rx_seg=rx+h*eps_x+num
    rx_new=rx_seg
    ry_seg=ry+h*(ay_tube*rx_seg+eps_y)+num
    ry_new=ry_seg
    rI_new=rI+h*(wtube*ry_seg+delta_w*yh)+num
    return rounded,(rx_new,ry_new,rI_new)

def _unit_box_state(fx,amp=Q(1)):
    return [RI.outward(-amp,amp) for _ in range(fx.n_x+fx.n_y)]

def _zero_box_state(fx):
    return [RI.point(0) for _ in range(fx.n_x+fx.n_y)]

def _force_component_norm(v,fx):
    x,y=_interval_state_abs(v,fx)
    return x,y

def tail_bilinear_constants(fx,H,P):
    """Uniform cross-forcing bounds on baseline y in [0,E0] coordinate box."""
    E0=sum(fx.y0,Q(0))
    base=[RI.outward(Q(0),E0) for _ in range(fx.n_y)]
    U=_unit_box_state(fx)
    Z=_zero_box_state(fx)
    zero=DIRECTIONS["C"]
    ZZ=tuple((((Q(0),Q(0)),(Q(0),Q(0))) for _ in range(fx.n_material)))
    # zz
    fzz=mixed_fast_forcing_interval(fx,base,U,U,ZZ,ZZ)
    # state Y with fixed P
    fzp=mixed_fast_forcing_interval(fx,base,U,Z,ZZ,P)
    # state X with fixed H
    fzh=mixed_fast_forcing_interval(fx,base,Z,U,H,ZZ)
    # fixed H,P
    ftt=mixed_fast_forcing_interval(fx,base,Z,Z,H,P)
    return tuple(_force_component_norm(v,fx) for v in (fzz,fzp,fzh,ftt))

def _future_local_tangent_poly(fx,gb,cb,centre,radius):
    alpha=Q(96)
    x0=sqrt_upper(sum((z*z for z in centre[:fx.n_x]),Q(0)))+radius
    y0=sum((abs(z) for z in centre[fx.n_x:]),Q(0))+radius
    xbar=x0+cb.kF/alpha
    A=max(xbar,y0)
    B=gb.k*xbar+cb.by
    return A,B

def _poly_add(a,b):
    n=max(len(a),len(b)); out=[Q(0)]*n
    for i in range(n):
        out[i]=(a[i] if i<len(a) else 0)+(b[i] if i<len(b) else 0)
    return out
def _poly_scale(a,s): return [Q(s)*x for x in a]
def _poly_mul(a,b):
    out=[Q(0)]*(len(a)+len(b)-1)
    for i,x in enumerate(a):
        for j,y in enumerate(b): out[i+j]+=x*y
    return out
def _poly_integrate(a):
    return [Q(0)]+[x/Q(i+1) for i,x in enumerate(a)]

def mixed_future_tail(
    fx,gb,Hkey,Pkey,local_probes,local_centres,local_radii,
    mixed_centre,mixed_radius,time,controls
):
    # scalar coordinate sup polynomials for H/P first tangents
    AB=[_future_local_tangent_poly(fx,gb,cb,c,r)
        for cb,c,r in zip(local_probes,local_centres,local_radii,strict=True)]
    def sumAB(indices):
        return sum((AB[i][0] for i in indices),Q(0)),sum((AB[i][1] for i in indices),Q(0))
    hm={"C":AB[0],"R":sumAB((1,3,5,7)),"T":sumAB((2,4,6,8))}
    pm={"PC":AB[0],"PR":AB[1],"PT":AB[2]}
    AH,BH=hm[Hkey]; AP,BP=pm[Pkey]
    Yp=[AH,BH]; Xp=[AP,BP]
    (czzx,czzy),(czpx,czpy),(czhx,czhy),(cttx,ctty)=tail_bilinear_constants(
        fx,DIRECTIONS[Hkey],DIRECTIONS[Pkey]
    )
    px=_poly_add(_poly_add(_poly_scale(_poly_mul(Yp,Xp),czzx),_poly_scale(Yp,czpx)),
                 _poly_add(_poly_scale(Xp,czhx),[cttx]))
    py=_poly_add(_poly_add(_poly_scale(_poly_mul(Yp,Xp),czzy),_poly_scale(Yp,czpy)),
                 _poly_add(_poly_scale(Xp,czhy),[ctty]))

    n=fx.n_x+fx.n_y
    x0=sqrt_upper(sum((z*z for z in mixed_centre[:fx.n_x]),Q(0)))+mixed_radius
    y0=sum((abs(z) for z in mixed_centre[fx.n_x:n]),Q(0))+mixed_radius
    xpoly=_poly_add([x0],_poly_integrate(px))
    ydrive=_poly_add(_poly_scale(xpoly,gb.k),py)
    ypoly=_poly_add([y0],_poly_integrate(ydrive))
    _,exp_hi=exp_neg_interval(fx.rho*time,bits=controls.proof_bits)
    total=Q(0)
    for k,a in enumerate(ypoly):
        total += a*Q(factorial(k))*fx.rho**(1-k)
    return exp_hi*total

def _future_local_tangent_poly_block(fx,gb,cb,centre,radii):
    rx,ry=radii
    alpha=Q(96)
    x0=sqrt_upper(sum((z*z for z in centre[:fx.n_x]),Q(0)))+rx
    y0=sum((abs(z) for z in centre[fx.n_x:]),Q(0))+ry
    xbar=x0+cb.kF/alpha
    A=max(xbar,y0)
    B=gb.k*xbar+cb.by
    return A,B

def _poly_laplace(a,rho):
    """Integral_0^inf exp(-rho u) sum_k a_k u^k du."""
    return sum((coef*Q(factorial(k))/rho**(k+1)
                for k,coef in enumerate(a)),Q(0))

def mixed_future_tail_block(
    fx,gb,Hkey,Pkey,local_probes,local_centres,local_radii,
    mixed_centre,mixed_radii,time,controls
):
    """Gap-aware §31 tail for block truth radii.

    Mechanical Z_x is filtered by the proven alpha=96 gap before its effect is
    passed into the l1-contractive resource block.  This is the triangular
    Duhamel bound required by THEORY §31.7.
    """
    AB=[_future_local_tangent_poly_block(fx,gb,cb,c,r)
        for cb,c,r in zip(local_probes,local_centres,local_radii,strict=True)]
    def sumAB(indices):
        return (sum((AB[i][0] for i in indices),Q(0)),
                sum((AB[i][1] for i in indices),Q(0)))
    hm={"C":AB[0],"R":sumAB((1,3,5,7)),"T":sumAB((2,4,6,8))}
    pm={"PC":AB[0],"PR":AB[1],"PT":AB[2]}
    AH,BH=hm[Hkey]; AP,BP=pm[Pkey]
    Yp=[AH,BH]; Xp=[AP,BP]
    (czzx,czzy),(czpx,czpy),(czhx,czhy),(cttx,ctty)=tail_bilinear_constants(
        fx,DIRECTIONS[Hkey],DIRECTIONS[Pkey])
    px=_poly_add(_poly_add(_poly_scale(_poly_mul(Yp,Xp),czzx),_poly_scale(Yp,czpx)),
                 _poly_add(_poly_scale(Xp,czhx),[cttx]))
    py=_poly_add(_poly_add(_poly_scale(_poly_mul(Yp,Xp),czzy),_poly_scale(Yp,czpy)),
                 _poly_add(_poly_scale(Xp,czhy),[ctty]))

    rx,ry,_=mixed_radii
    x0=sqrt_upper(sum((z*z for z in mixed_centre[:fx.n_x]),Q(0)))+rx
    y0=sum((abs(z) for z in mixed_centre[fx.n_x:fx.n_x+fx.n_y]),Q(0))+ry
    Jfx=_poly_laplace(px,fx.rho)
    Jfy=_poly_laplace(py,fx.rho)
    alpha=Q(96)
    Jx=(x0+Jfx)/(fx.rho+alpha)
    Jy=(y0+gb.k*Jx+Jfy)/fx.rho
    _,exp_hi=exp_neg_interval(fx.rho*time,bits=controls.proof_bits)
    return exp_hi*fx.rho**2*Jy

PAIR_KEYS=(("C","PC"),("C","PR"),("C","PT"),
           ("R","PC"),("R","PR"),("R","PT"),
           ("T","PC"),("T","PR"),("T","PT"))
