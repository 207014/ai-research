"""Strict A124 D4-symmetric affine zero-state spatial-onset certificate.

This is a read-only theorem certificate. It does not advance the proof ODE.
It combines the already-certified finite prefix checkpoint with an exact
resource resolvent and the proven D4 mechanical gap alpha=96 to bound the
entire remaining exponential-lifetime tail.
"""
from __future__ import annotations
import json, sys
from fractions import Fraction as Q
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from brain3 import validated_response as v

CHECKPOINT=ROOT/'reports'/'a124_symmetric_onset_contrast.checkpoint.json'
REPORT=ROOT/'reports'/'a124_symmetric_affine_onset_certificate.json'
SCHEMA='A124_D4_31_affine_onset_contrast_v1_hex'

def inv(A):
    n=len(A)
    aug=[[Q(A[i][j]) for j in range(n)]+[Q(int(i==j)) for j in range(n)] for i in range(n)]
    for c in range(n):
        p=next(r for r in range(c,n) if aug[r][c] != 0)
        aug[c],aug[p]=aug[p],aug[c]
        z=aug[c][c]
        aug[c]=[x/z for x in aug[c]]
        for r in range(n):
            if r==c: continue
            z=aug[r][c]
            if z != 0:
                aug[r]=[aug[r][j]-z*aug[c][j] for j in range(2*n)]
    return [row[n:] for row in aug]

def rowmul(row,A):
    return [sum((row[k]*A[k][j] for k in range(len(row))),Q(0)) for j in range(len(A[0]))]

def dot(a,b): return sum((x*y for x,y in zip(a,b,strict=True)),Q(0))
def infnorm(a): return max(abs(x) for x in a)

def probes(fx,gb,c):
    centre=v.d4_contrast_bounds(fx,gb,0,+1,sqrt_bits=c.sqrt_bits)
    radial=v.linear_probe_bounds(
        fx,gb,label='arm_radial',owner=1,trace=fx.probe_trace[3],
        bx_unit=[fx.Bx_unit[k][3] for k in range(fx.n_x)],sqrt_bits=c.sqrt_bits)
    tangent=v.linear_probe_bounds(
        fx,gb,label='arm_tangential',owner=1,trace=fx.probe_trace[4],
        bx_unit=[fx.Bx_unit[k][4] for k in range(fx.n_x)],sqrt_bits=c.sqrt_bits)
    return centre,radial,tangent

def mechanical_output_bound(fx,gb,a):
    coeff=[]
    for k in range(fx.n_x):
        ak=rowmul(a,fx.M_x[k])
        coeff.append(max(abs(x) for x in ak)*gb.E0)
    return v.vec_l2_upper(coeff,bits=192)

def one_future_terms(fx,gb,cb,vc,vr,scale,a,p):
    nx,ny=fx.n_x,fx.n_y; ns=nx+ny
    x=[scale*z for z in vc[:nx]]
    eta=[scale*z for z in vc[nx:ns]]
    rr=scale*vr
    state=dot(p,eta)
    state_radius=infnorm(p)*rr
    x0=v.vec_l2_upper(x,bits=192)+rr
    alpha=Q(96)
    kF=scale*cb.kF
    xss=kF/alpha
    discounted_x=xss+(x0-xss)/(Q(1)+alpha)
    mechanical=mechanical_output_bound(fx,gb,a)*discounted_x
    eidx=fx.n_env+cb.owner
    maintenance=fx.maintenance_rate*abs(a[eidx])*(scale*cb.trace)
    return state,state_radius,mechanical,maintenance

def dec(x,n=18): return v.fraction_decimal(x,n)

def main():
    c=v.CertificateControls(horizon=Q(20),step=Q(1,100))
    fx=v.build_d4_symmetric_validated_fixture()
    gb=v.build_global_bounds(fx,sqrt_bits=c.sqrt_bits)
    ps=probes(fx,gb,c)
    nx,ny=fx.n_x,fx.n_y; ns=nx+ny; nv=ns+fx.n_output
    total=int(c.horizon/c.step)
    step,_y,_yr,_myr,vc,vr=v._load_truth_checkpoint(
        CHECKPOINT,c,n_y=ny,n_probe=3,n_v=nv,total_steps=total,schema=SCHEMA)
    t=Q(step)*c.step

    IminusM=[[Q(int(i==j))-fx.M[i][j] for j in range(ny)] for i in range(ny)]
    R=inv(IminusM)
    rowC=fx.n_env; rowR=fx.n_env+1
    aC=R[rowC]; aR=R[rowR]
    pC=[aC[j]-Q(int(j==rowC)) for j in range(ny)]
    pR=[aR[j]-Q(int(j==rowR)) for j in range(ny)]

    sC,rC,mC,mtC=one_future_terms(fx,gb,ps[0],vc[0],vr[0],Q(1,2),aC,pC)
    sR,rR,mR,mtR=one_future_terms(fx,gb,ps[1],vc[1],vr[1],Q(1),aR,pR)

    finite_centre=vc[0][ns]/2-vc[1][ns+1]
    finite_radius=vr[0]/2+vr[1]
    finite_lower=finite_centre-finite_radius
    shifted_state_centre=sC-sR
    shifted_state_radius=rC+rR
    shifted_tail_lower=(shifted_state_centre-shifted_state_radius-mC-mR-mtC-mtR)
    _exp_lo,exp_hi=v.exp_neg_interval(t,bits=c.proof_bits)
    future_lower=exp_hi*shifted_tail_lower if shifted_tail_lower<0 else Q(0)
    final_lower=finite_lower+future_lower

    # From g_C-g_R >= delta, the D4 gradient quadratic obeys
    # g^T L g >= (16/3) delta^2 after minimizing over g_T and uniform offsets.
    delta=final_lower
    mobility=Q(1,100)  # canonical growth_mobility
    phi1=Q(1,2)        # phi(e=1), e_half=1
    egrad_second_lower=Q(2)*mobility*mobility*phi1*phi1*Q(16,3)*delta*delta
    passed=(finite_lower>0 and final_lower>0 and egrad_second_lower>0)

    result={
        'gate':'A124_D4_symmetric_affine_zero_state_spatial_onset',
        'scope':'strict theorem certificate only; no mixed response, morphology, division, learning, training, or parameter scan',
        'frozen_controls':{'probe_mean_lifetime':'1','horizon_T':'20','proof_step_h':'1/100'},
        'checkpoint_step':step,
        'checkpoint_time_decimal':dec(t,8),
        'contrast':'g_C-g_R',
        'finite_prefix':{
            'centre_decimal':dec(finite_centre),
            'radius_decimal':dec(finite_radius),
            'lower_decimal':dec(finite_lower),
        },
        'infinite_tail_resolvent_bound':{
            'shifted_state_centre_decimal':dec(shifted_state_centre),
            'shifted_state_radius_decimal':dec(shifted_state_radius),
            'mechanical_C_bound_decimal':dec(mC),
            'mechanical_R_bound_decimal':dec(mR),
            'maintenance_C_bound_decimal':dec(mtC),
            'maintenance_R_bound_decimal':dec(mtR),
            'shifted_bracket_lower_decimal':dec(shifted_tail_lower),
            'exp_minus_t_upper_decimal':dec(exp_hi),
            'future_lower_decimal':dec(future_lower),
        },
        'full_infinite_lifetime_contrast_lower_decimal':dec(final_lower),
        'e_gradS_second_derivative_lower_decimal':dec(egrad_second_lower),
        'nonuniform_affine_zero_state_onset_proved':passed,
        'status':'passed' if passed else 'unresolved',
    }
    REPORT.write_text(json.dumps(result,indent=2,ensure_ascii=False),encoding='utf-8')
    print(json.dumps(result,indent=2,ensure_ascii=False))
    return 0 if passed else 1

if __name__=='__main__': raise SystemExit(main())
