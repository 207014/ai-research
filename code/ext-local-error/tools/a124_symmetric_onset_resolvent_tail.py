"""Strict infinite-tail certificate for the D4 symmetric affine onset contrast.

Consumes an exact first-order checkpoint and proves the remaining t>=t0 tail
without advancing the Fraction time propagation.  Uses only the exact constant
resource generator, the proven D4 mechanical gap alpha=96, and conservative
resource inventory bounds.  No physical parameter is changed.
"""
from __future__ import annotations
import json, sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT))
import tools.a124_symmetric_onset_contrast as onset
from brain3 import validated_response as v
Q=v.Q
REPORT=ROOT/'reports'/'a124_symmetric_onset_resolvent_tail.json'

def solve_exact_transpose(A,b):
    n=len(A)
    aug=[[Q(A[j][i]) for j in range(n)]+[Q(b[i])] for i in range(n)]
    for col in range(n):
        pivot=next((r for r in range(col,n) if aug[r][col]!=0),None)
        if pivot is None: raise AssertionError('singular exact resolvent matrix')
        if pivot!=col: aug[col],aug[pivot]=aug[pivot],aug[col]
        z=aug[col][col]
        aug[col]=[x/z for x in aug[col]]
        for r in range(n):
            if r==col: continue
            f=aug[r][col]
            if f!=0: aug[r]=[aug[r][k]-f*aug[col][k] for k in range(n+1)]
    return tuple(aug[i][-1] for i in range(n))

def dot(a,b): return sum((Q(x)*Q(y) for x,y in zip(a,b,strict=True)),Q(0))
def maxabs(x): return max((abs(Q(q)) for q in x),default=Q(0))

def resolvent_row(fx,owner):
    rho=fx.rho; n=fx.n_y
    A=[[rho*(Q(1) if i==j else Q(0))-fx.M[i][j] for j in range(n)] for i in range(n)]
    b=[Q(0) for _ in range(n)]; b[fx.n_env+owner]=Q(1)
    # r solves (rho I-M)^T r=e_owner.
    return solve_exact_transpose(A,b)

def mechanical_operator_bound(fx,gb,p,controls):
    # For A_yx[:,k]=M_x[k] y and ||y||_1<=E0,
    # |p A_yx x| <= D ||x||_2 with exact row-infinity bounds.
    d=[]
    for k in range(fx.n_x):
        row=[]
        for ell in range(fx.n_y):
            row.append(sum((p[j]*fx.M_x[k][j][ell] for j in range(fx.n_y)),Q(0)))
        d.append(maxabs(row))
    return gb.E0*v.sqrt_upper(sum((x*x for x in d),Q(0)),bits=controls.sqrt_bits)

def main():
    c=v.CertificateControls(horizon=Q(20),step=Q(1,100))
    fx=v.build_d4_symmetric_validated_fixture(); gb=v.build_global_bounds(fx,sqrt_bits=c.sqrt_bits)
    ps=onset.probes(fx,gb,c); ns=fx.n_x+fx.n_y; nv=ns+fx.n_output; total=int(c.horizon/c.step)
    st,y,yr,myr,vc,vr=v._load_truth_checkpoint(onset.CHECKPOINT,c,n_y=fx.n_y,n_probe=3,n_v=nv,total_steps=total,schema=onset.SCHEMA)
    t=Q(st)*c.step
    # Normalized centre isotropic response is half of the centre trace probe.
    half=Q(1,2)
    pC=resolvent_row(fx,0); pR=resolvent_row(fx,1)
    eC=fx.n_env; eR=fx.n_env+1
    aC=tuple(pC[j]-(Q(1) if j==eC else Q(0)) for j in range(fx.n_y))
    aR=tuple(pR[j]-(Q(1) if j==eR else Q(0)) for j in range(fx.n_y))
    yC=tuple(half*q for q in vc[0][fx.n_x:ns]); yR=tuple(vc[1][fx.n_x:ns])
    state_c=dot(aC,yC)-dot(aR,yR)
    # v_radius bounds ||dx||_2+||dy||_1+||dH||_2, so resource linear
    # functional errors use the infinity norm of the coefficient row.
    state_r=maxabs(aC)*(half*vr[0])+maxabs(aR)*vr[1]
    alpha=Q(96)  # exact reachable D4 mechanical gap, THEORY §28.15
    xC=tuple(half*q for q in vc[0][:fx.n_x]); xR=tuple(vc[1][:fx.n_x])
    x0C=v.vec_l2_upper(xC,bits=c.sqrt_bits)+half*vr[0]
    x0R=v.vec_l2_upper(xR,bits=c.sqrt_bits)+vr[1]
    kFC=half*ps[0].kF; kFR=ps[1].kF
    xssC=kFC/alpha; xssR=kFR/alpha
    # rho=1 here. Integral_0^inf exp(-u)||x(u)||du under the stable gap.
    ixC=xssC+(x0C-xssC)/(fx.rho+alpha)
    ixR=xssR+(x0R-xssR)/(fx.rho+alpha)
    DC=mechanical_operator_bound(fx,gb,pC,c); DR=mechanical_operator_bound(fx,gb,pR,c)
    mech=DC*ixC+DR*ixR
    # Both normalized probes have trace one. phi is in [0,1].
    maint=fx.maintenance_rate*(abs(pC[eC])+abs(pR[eR]))
    bracket_lower=state_c-state_r-mech-maint
    exp_lo,exp_hi=v.exp_neg_interval(fx.rho*t,bits=c.proof_bits)
    tail_lower=(exp_hi if bracket_lower<0 else exp_lo)*fx.rho*bracket_lower
    finite_c=half*vc[0][ns+ps[0].owner]-vc[1][ns+ps[1].owner]
    finite_r=half*vr[0]+vr[1]
    full_lower=finite_c-finite_r+tail_lower
    identities={
        'rho_is_one':fx.rho==Q(1),
        'centre_output_is_material_resource_rate':tuple(fx.C_y[0])==tuple(fx.M[eC]),
        'arm_output_is_material_resource_rate':tuple(fx.C_y[1])==tuple(fx.M[eR]),
        'normalized_traces_equal_one':half*ps[0].trace==Q(1) and ps[1].trace==Q(1),
    }
    if not all(identities.values()): raise AssertionError('tail identity precondition failed')
    result={
        'gate':'A124_D4_symmetric_zero_state_affine_spatial_onset_resolvent_tail',
        'scope':'strict g_C-g_R infinite-horizon contrast; no mixed response, morphology, division, training, or scan',
        'checkpoint_step':st,'checkpoint_time_decimal':v.fraction_decimal(t,8),
        'identities':identities,
        'finite_contrast_centre_decimal':v.fraction_decimal(finite_c,18),
        'finite_contrast_radius_decimal':v.fraction_decimal(finite_r,18),
        'finite_contrast_lower_decimal':v.fraction_decimal(finite_c-finite_r,18),
        'future_state_centre_decimal':v.fraction_decimal(state_c,18),
        'future_state_radius_decimal':v.fraction_decimal(state_r,18),
        'future_mechanical_bracket_bound_decimal':v.fraction_decimal(mech,18),
        'future_maintenance_bracket_bound_decimal':v.fraction_decimal(maint,18),
        'future_bracket_lower_decimal':v.fraction_decimal(bracket_lower,18),
        'future_tail_lower_decimal':v.fraction_decimal(tail_lower,18),
        'full_infinite_contrast_lower_decimal':v.fraction_decimal(full_lower,18),
        'g_C_minus_g_R_strictly_positive_proved':full_lower>0,
        'status':'pass' if full_lower>0 else 'unresolved',
    }
    REPORT.write_text(json.dumps(result,indent=2,ensure_ascii=False),encoding='utf-8')
    print(json.dumps(result,indent=2,ensure_ascii=False))
    return 0 if full_lower>0 else 1
if __name__=='__main__': raise SystemExit(main())
