"""Single frozen A124 §31 validated nine-scalar / cone certificate.

No CLI controls. Physical fixture, tau_p=1, T=20 and h=1/100 are frozen in
THEORY.md §31.9. This runner computes no morphology, division or training.
"""
from __future__ import annotations

import json
import sys
from math import factorial
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import brain3.validated_response as vr
import brain3.validated_mixed_response as vm
from brain3.local_structure import LocalStructureConfig

REPORT = ROOT / "reports" / "a124_validated_mixed_truth_cone.json"
CHECKPOINT = ROOT / "reports" / "a124_validated_mixed_truth_cone.checkpoint.json"
SCHEMA = "A124_D4_31_9_mixed_truth_cone_v1_hex"

Q = vr.Q


def dump_q(x: Q) -> str:
    return vr._q_dump(x)


def load_q(x: str) -> Q:
    return vr._q_load(x)


def dump_iv(x: vm.RI) -> list[str]:
    return [dump_q(x.lo), dump_q(x.hi)]


def load_iv(x) -> vm.RI:
    return vm.RI(load_q(x[0]), load_q(x[1]))


def save_checkpoint(step, y, yr, maxyr, first_c, first_r, mixed_c, mixed_r, g_acc):
    payload = {
        "schema": SCHEMA,
        "step": int(step),
        "y": [dump_q(x) for x in y],
        "yr": dump_q(yr),
        "maxyr": dump_q(maxyr),
        "first_c": [[dump_q(x) for x in row] for row in first_c],
        "first_r": [dump_q(x) for x in first_r],
        "mixed_c": [[dump_q(x) for x in row] for row in mixed_c],
        "mixed_r": [dump_q(x) for x in mixed_r],
        "g_acc": [dump_iv(x) for x in g_acc],
    }
    CHECKPOINT.parent.mkdir(parents=True, exist_ok=True)
    tmp = CHECKPOINT.with_suffix(CHECKPOINT.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
    tmp.replace(CHECKPOINT)


def load_checkpoint(total_steps, n_state):
    p = json.loads(CHECKPOINT.read_text(encoding="utf-8"))
    if p.get("schema") != SCHEMA:
        raise ValueError("mixed truth checkpoint schema mismatch")
    step = int(p["step"])
    if not (0 <= step <= total_steps):
        raise ValueError("mixed truth checkpoint step out of range")
    y = [load_q(x) for x in p["y"]]
    first_c = [[load_q(x) for x in row] for row in p["first_c"]]
    mixed_c = [[load_q(x) for x in row] for row in p["mixed_c"]]
    if any(len(row) != n_state for row in first_c):
        raise ValueError("first checkpoint dimension mismatch")
    if any(len(row) != n_state + 1 for row in mixed_c):
        raise ValueError("mixed checkpoint dimension mismatch")
    return (
        step, y, load_q(p["yr"]), load_q(p["maxyr"]), first_c,
        [load_q(x) for x in p["first_r"]], mixed_c,
        [load_q(x) for x in p["mixed_r"]], [load_iv(x) for x in p["g_acc"]],
    )


def weight2_box(rho: Q, t0: Q, h: Q, bits: int) -> vm.RI:
    lo1, _ = vr.exp_neg_interval(rho * (t0 + h), bits=bits)
    _, hi0 = vr.exp_neg_interval(rho * t0, bits=bits)
    return vm.RI.outward(rho * rho * lo1, rho * rho * hi0)


def positive_baseline_box(y_mid, radius):
    out = []
    for c in y_mid:
        out.append(vm.RI.outward(max(Q(0), c - radius), c + radius))
    return out


def first_tail(fx, gb, cb, centre, radius, T, controls):
    x0 = vr.sqrt_upper(sum((z*z for z in centre[:fx.n_x]), Q(0)), bits=controls.sqrt_bits) + radius
    y0 = sum((abs(z) for z in centre[fx.n_x:]), Q(0)) + radius
    xbar = x0 + cb.kF / Q(96)
    slope = gb.k * xbar + cb.by
    _, exphi = vr.exp_neg_interval(fx.rho * T, bits=controls.proof_bits)
    # rho^2 e^-rhoT int e^-rhou [y0+slope*u] du
    return exphi * (fx.rho * y0 + slope)


def interval_scale(x: vm.RI, s: Q) -> vm.RI:
    return x * s


def interval_div_pos(x: vm.RI, s: Q) -> vm.RI:
    if s <= 0:
        raise ValueError("positive divisor required")
    return x / s


def sq_lower(x: vm.RI) -> Q:
    if x.lo <= 0 <= x.hi:
        return Q(0)
    return min(x.lo*x.lo, x.hi*x.hi)


def sqrt_iv_nonnegative(x: vm.RI, bits=180) -> vm.RI:
    if x.lo < 0:
        raise ValueError("sqrt interval has negative lower bound")
    lo = vr.sqrt_lower(x.lo, bits=bits)
    hi = vr.sqrt_upper(x.hi, bits=bits)
    return vm.RI.outward(lo, hi)


def matmul_interval_exact(A, B):
    rows=len(A); cols=len(B[0]); mid=len(B)
    out=[[vm.RI.point(0) for _ in range(cols)] for _ in range(rows)]
    for i in range(rows):
        for j in range(cols):
            s=vm.RI.point(0)
            for k in range(mid):
                s=s+A[i][k]*B[k][j]
            out[i][j]=s
    return out


def transpose(A):
    return [list(row) for row in zip(*A)]


def addmat(A,B):
    return [[A[i][j]+B[i][j] for j in range(len(A[0]))] for i in range(len(A))]


def copositivity_class(Aiv):
    # M=L A + A^T L; B=-M.  Positive h^T M h means B is non-copositive.
    Lq=[[Q(8),Q(-4),Q(-4)],[Q(-4),Q(6),Q(-2)],[Q(-4),Q(-2),Q(6)]]
    L=[[vm.RI.point(x) for x in row] for row in Lq]
    M=addmat(matmul_interval_exact(L,Aiv), matmul_interval_exact(transpose(Aiv),L))
    B=[[-M[i][j] for j in range(3)] for i in range(3)]

    # Guaranteed non-copositive if one true diagonal is strictly negative.
    for i in range(3):
        if B[i][i].hi < 0:
            return "amplification_proved", B, {"reason":f"B[{i},{i}]<0"}

    # The analytic 3x3 criterion can only be interval-evaluated once every
    # diagonal is itself guaranteed non-negative.
    if not all(B[i][i].lo >= 0 for i in range(3)):
        return "unresolved", B, {"reason":"diagonal interval overlaps zero"}

    bars={}
    for i,j in ((0,1),(0,2),(1,2)):
        root=sqrt_iv_nonnegative(B[i][i]*B[j][j])
        bars[(i,j)]=B[i][j]+root
        if bars[(i,j)].hi < 0:
            return "amplification_proved", B, {"reason":f"bar_B_{i}{j}<0"}

    # If any bar overlaps negative/positive, final F cannot certify all boxes.
    if not all(x.lo >= 0 for x in bars.values()):
        return "unresolved", B, {"reason":"bar_B interval overlaps zero"}

    r0=sqrt_iv_nonnegative(B[0][0]); r1=sqrt_iv_nonnegative(B[1][1]); r2=sqrt_iv_nonnegative(B[2][2])
    F = r0*r1*r2 + B[0][1]*r2 + B[0][2]*r1 + B[1][2]*r0
    prod = bars[(0,1)]*bars[(0,2)]*bars[(1,2)]*Q(2)
    F = F + sqrt_iv_nonnegative(prod)
    if F.hi < 0:
        return "amplification_proved", B, {"reason":"copositivity F<0", "F":F}
    if F.lo >= 0:
        return "damping_no_amplification_proved", B, {"reason":"B copositive", "F":F}
    return "unresolved", B, {"reason":"copositivity F overlaps zero", "F":F}


def dec_iv(x: vm.RI, digits=16):
    return {"lo":vr.fraction_decimal(x.lo,digits),"hi":vr.fraction_decimal(x.hi,digits)}


def main():
    controls=vr.CertificateControls(horizon=Q(20),step=Q(1,100))
    fx=vr.build_d4_symmetric_validated_fixture()
    gb=vr.build_global_bounds(fx,sqrt_bits=controls.sqrt_bits)
    local=vm.build_first_probes(fx,gb,controls)
    n_state=fx.n_x+fx.n_y
    total_steps=int(controls.horizon/controls.step)

    # Three readout probes are local[0]=center I, local[1]=+x radial,
    # local[2]=+x tangential.  The remaining six are exact D4 copies used to
    # build global H_R/H_T first-tangent boxes.
    if CHECKPOINT.exists():
        start,y,yr,maxyr,fc,fr,mc,mr,gacc=load_checkpoint(total_steps,n_state)
    else:
        start=0; y=list(fx.y0); yr=Q(0); maxyr=Q(0)
        fc=[vm._initial_state_tangent(fx,cb) for cb in local]
        fr=[Q(0) for _ in local]
        mc=[[Q(0) for _ in range(n_state+1)] for _ in vm.PAIR_KEYS]
        mr=[Q(0) for _ in vm.PAIR_KEYS]
        owners=(0,1,1)
        gacc=[]
        for idx,owner in enumerate(owners):
            eidx=fx.n_x+fx.n_env+owner
            q=fc[idx][eidx]
            gacc.append(vm.RI.point(-fx.rho*q))

    for ks in range(start,total_steps):
        t0=Q(ks)*controls.step
        _,segment_rate=vr.segment_resource_bounds(fx,gb,y,yr)
        ymid,ymidr=vr._baseline_step(fx,gb,y,yr,controls.step/2,controls)
        maxyr=max(maxyr,ymidr)
        tm=t0+controls.step/2
        wc,wr=vr._weight_midpoint(fx.rho,tm,controls)
        _,bcols,_,Astate,C=vr.assemble_coefficients(fx,ymid,wc)
        ay,_=vr.centre_coupling_bounds(fx,Astate,C,sqrt_bits=controls.sqrt_bits)
        delta_y=ymidr+controls.step*segment_rate/2
        ay_tube=ay+gb.kM*delta_y

        # Whole-segment first-tangent boxes are built from segment-start truth balls.
        local_boxes=[vm.tangent_segment_intervals(fx,gb,cb,c,r,ay_tube,controls.step)
                     for cb,c,r in zip(local,fc,fr,strict=True)]
        dirs=vm.combined_direction_intervals(local_boxes)
        basebox=positive_baseline_box(ymid,delta_y)

        # First-order G magnitudes from the exact integration-by-parts identity.
        w2=weight2_box(fx.rho,t0,controls.step,controls.proof_bits)
        for j,owner in enumerate((0,1,1)):
            eidx=fx.n_x+fx.n_env+owner
            gacc[j]=gacc[j]+w2*local_boxes[j][eidx]*controls.step

        # Nine mixed state+weighted-owner-resource integrals.
        new_mc=[]; new_mr=[]
        for pidx,(hk,pk) in enumerate(vm.PAIR_KEYS):
            forcing=vm.mixed_fast_forcing_interval(
                fx,basebox,dirs[hk],dirs[pk],vm.DIRECTIONS[hk],vm.DIRECTIONS[pk])
            owner=0 if pk=="PC" else 1
            c,r=vm._mixed_step(
                fx,gb,Astate,ay,forcing,owner,mc[pidx],mr[pidx],
                ymidr,segment_rate,wc,wr,controls)
            new_mc.append(c); new_mr.append(r)
        mc,mr=new_mc,new_mr

        # Advance the nine local first tangents with the same certified baseline.
        new_fc=[]; new_fr=[]
        for j,cb in enumerate(local):
            bex=vm._probe_b_state(fx,cb,ymid,Q(0))
            c,r=vm._state_step(fx,gb,cb,Astate,bex,fc[j],fr[j],ymidr,segment_rate,ay,controls)
            new_fc.append(c); new_fr.append(r)
        fc,fr=new_fc,new_fr

        y,yr=vr._baseline_step(fx,gb,y,yr,controls.step,controls)
        maxyr=max(maxyr,yr)
        if (ks+1)%25==0 or (ks+1)==total_steps:
            save_checkpoint(ks+1,y,yr,maxyr,fc,fr,mc,mr,gacc)
            print(f"checkpoint {ks+1}/{total_steps}",flush=True)

    T=controls.horizon
    # Tight first-order magnitude intervals.
    gfinal=[]
    for j,cb in enumerate(local[:3]):
        tail=first_tail(fx,gb,cb,fc[j],fr[j],T,controls)
        iv=vm.RI.outward(gacc[j].lo-tail,gacc[j].hi+tail)
        if j==0:
            iv=interval_div_pos(iv,Q(2))
        gfinal.append(iv)

    # Nine infinite-lifetime one-sided mixed scalars.
    K=[[None for _ in range(3)] for _ in range(3)]
    hindex={"C":0,"R":1,"T":2}; pindex={"PC":0,"PR":1,"PT":2}
    pair_rows=[]
    for idx,(hk,pk) in enumerate(vm.PAIR_KEYS):
        tail=vm.mixed_future_tail(
            fx,gb,hk,pk,local,fc,fr,mc[idx],mr[idx],T,controls)
        c=mc[idx][-1]
        iv=vm.RI.outward(c-mr[idx]-tail,c+mr[idx]+tail)
        scale=Q(1,2) if pk=="PC" else Q(1)
        iv=interval_scale(iv,scale)
        row=pindex[pk]; col=hindex[hk]
        K[row][col]=iv
        pair_rows.append({"H":hk,"P":pk,"interval":dec_iv(iv,18),"strict_positive":iv.lo>0,"strict_negative":iv.hi<0,"excludes_zero":iv.lo>0 or iv.hi<0})

    cfg=LocalStructureConfig()
    mu=Q.from_float(float(cfg.growth_mobility))
    half=Q(1,2)
    # A = mu[(1/2)K + (1/4)diag(g)D_e]
    De=[[Q(-8),Q(0),Q(0)],[Q(0),Q(-4),Q(-4)],[Q(0),Q(-4),Q(-4)]]
    Aiv=[[vm.RI.point(0) for _ in range(3)] for _ in range(3)]
    for i in range(3):
        for j in range(3):
            Aiv[i][j]=mu*(half*K[i][j] + Q(1,4)*gfinal[i]*De[i][j])

    feedback_status,Biv,feedback_detail=copositivity_class(Aiv)

    # Correct affine zero-state onset: b0=mu*phi(1)*g = mu/2*g.
    scale_b=mu*Q(1,2)
    b=[scale_b*x for x in gfinal]
    diffs=(b[0]-b[1],b[0]-b[2],b[1]-b[2])
    onset_lower=Q(2)*(Q(4)*sq_lower(diffs[0])+Q(4)*sq_lower(diffs[1])+Q(2)*sq_lower(diffs[2]))
    affine_onset=onset_lower>0

    offdiag=[]
    for i in range(3):
        for j in range(3):
            if i!=j and (K[i][j].lo>0 or K[i][j].hi<0):
                offdiag.append((i,j))
    coordination=bool(offdiag)

    result={
        "gate":"A124_D4_validated_nine_mixed_and_cone",
        "scope":"single frozen §31 certificate; no scan, morphology, division, learning, or training",
        "controls":{"tau_p":"1","T":"20","h":"1/100"},
        "base_g":{"g_C":dec_iv(gfinal[0],18),"g_R":dec_iv(gfinal[1],18),"g_T":dec_iv(gfinal[2],18)},
        "mixed_K_rows_C_R_T_cols_HC_HR_HT":[[dec_iv(K[i][j],18) for j in range(3)] for i in range(3)],
        "mixed_pairs":pair_rows,
        "A_struct_interval":[[dec_iv(Aiv[i][j],18) for j in range(3)] for i in range(3)],
        "affine_zero_state_organization":{"second_derivative_lower_decimal":vr.fraction_decimal(onset_lower,18),"proved":affine_onset},
        "real_cross_channel_coordination":{"off_diagonal_excluding_zero":offdiag,"proved":coordination},
        "feedback_cone":{"status":feedback_status,"B_interval":[[dec_iv(Biv[i][j],18) for j in range(3)] for i in range(3)],"detail":{k:(dec_iv(v,18) if isinstance(v,vm.RI) else v) for k,v in feedback_detail.items()}},
        "gate_A_affine_onset_proved":affine_onset,
        "gate_B_real_coordination_proved":coordination,
        "computation_completed":True,
    }
    REPORT.write_text(json.dumps(result,indent=2,ensure_ascii=False),encoding="utf-8")
    CHECKPOINT.unlink(missing_ok=True)
    print(json.dumps(result,indent=2,ensure_ascii=False))
    return 0


if __name__=="__main__":
    raise SystemExit(main())
