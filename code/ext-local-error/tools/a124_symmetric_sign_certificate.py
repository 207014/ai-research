"""Single pre-registered §30/§31 D4-symmetric first-order sign certificate.

Strictly proves only g_C, g_R, g_T before any mixed coupling is read.
Frozen physical/proof controls: tau_p=1, T=20, h=1/100.
"""
from __future__ import annotations
import json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from brain3.validated_response import (
    Q, CertificateControls, _baseline_step,
    _contrast_future_radius_from_state_gap, _d4_linear_probe_causal_indices,
    _load_truth_checkpoint, _one_column_step, _round_coefficients_with_budget,
    _save_truth_checkpoint, _weight_midpoint, assemble_coefficients,
    assemble_linear_probe, build_d4_symmetric_validated_fixture,
    build_global_bounds, centre_coupling_bounds, d4_contrast_bounds,
    fraction_decimal, linear_probe_bounds, segment_resource_bounds,
    to_sparse_rows,
)
REPORT=ROOT/'reports'/'a124_symmetric_sign_certificate.json'
CHECKPOINT=ROOT/'reports'/'a124_symmetric_sign_certificate.checkpoint.json'
SCHEMA='A124_D4_31_symmetric_three_signs_v1_hex'

def probes(fx,gb,c):
    centre=d4_contrast_bounds(fx,gb,0,+1,sqrt_bits=c.sqrt_bits)
    out=[]
    for label,col in [('arm_radial',3),('arm_tangential',4)]:
        out.append(linear_probe_bounds(fx,gb,label=label,owner=1,
            trace=fx.probe_trace[col],
            bx_unit=[fx.Bx_unit[r][col] for r in range(fx.n_x)],
            sqrt_bits=c.sqrt_bits))
    return (centre,*out)

def decision(fx,gb,c,ps,next_step,vc,vr):
    ns=fx.n_x+fx.n_y; t=Q(next_step)*c.step; rows=[]
    for label,cb,v,r in zip(('g_C','g_R','g_T'),ps,vc,vr,strict=True):
        centre=v[ns+cb.owner]
        future=_contrast_future_radius_from_state_gap(fx,gb,cb,v,r,t,c)
        radius=r+future
        rows.append((label,centre,radius,centre-radius,centre+radius))
    status='all_positive_proved' if all(x[3]>0 for x in rows) else ('negative_direction_proved' if any(x[4]<0 for x in rows) else 'unresolved')
    return t,rows,status

def main():
    c=CertificateControls(horizon=Q(20),step=Q(1,100))
    fx=build_d4_symmetric_validated_fixture(); gb=build_global_bounds(fx,sqrt_bits=c.sqrt_bits)
    ps=probes(fx,gb,c); causal=[_d4_linear_probe_causal_indices(fx,p) for p in ps]
    ns=fx.n_x+fx.n_y; nv=ns+fx.n_output; total=int(c.horizon/c.step)
    if CHECKPOINT.exists():
        start,y,yr,myr,vc,vr=_load_truth_checkpoint(CHECKPOINT,c,n_y=fx.n_y,n_probe=3,n_v=nv,total_steps=total,schema=SCHEMA)
    else:
        start=0; y=list(fx.y0); yr=Q(0); myr=Q(0); vc=[]; vr=[]
        for p in ps:
            _,q=assemble_linear_probe(fx,p,fx.y0,Q(0)); vc.append(q); vr.append(Q(0))
    ft,rows,status=decision(fx,gb,c,ps,start,vc,vr)
    for k in range(start,total):
        tm=Q(k)*c.step+c.step/2
        _,rate=segment_resource_bounds(fx,gb,y,yr)
        ym,ymr=_baseline_step(fx,gb,y,yr,c.step/2,c); myr=max(myr,ymr)
        wc,wr=_weight_midpoint(fx.rho,tm,c)
        Ae,_,_,As,C=assemble_coefficients(fx,ym,wc)
        be=[assemble_linear_probe(fx,p,ym,wc)[0] for p in ps]
        A,bs,Ar,br=_round_coefficients_with_budget(fx,Ae,be,c.step,c)
        rowsA=to_sparse_rows(A); ay,cx=centre_coupling_bounds(fx,As,C,sqrt_bits=c.sqrt_bits)
        for j,p in enumerate(ps):
            vc[j],vr[j]=_one_column_step(fx,gb,p,rowsA,bs[j],vc[j],vr[j],ym,ymr,wc,wr,rate,ay,cx,Ar,br[j],causal[j],c)
        y,yr=_baseline_step(fx,gb,y,yr,c.step,c); myr=max(myr,yr); nxt=k+1
        if nxt%25==0 or nxt==total:
            _save_truth_checkpoint(CHECKPOINT,c,nxt,y,yr,myr,vc,vr,schema=SCHEMA)
            ft,rows,status=decision(fx,gb,c,ps,nxt,vc,vr)
            if status!='unresolved': break
    result={'gate':'A124_D4_symmetric_zero_structure_three_signs','scope':'strict first-order signs only; no mixed coupling, morphology, division, learning, training, or scan','pre_registered_controls':{'probe_mean_lifetime':'1','horizon_T':'20','proof_step_h':'1/100'},'decision_time_decimal':fraction_decimal(ft,8),'directions':[{'label':x[0],'centre_decimal':fraction_decimal(x[1],18),'radius_to_infinity_decimal':fraction_decimal(x[2],18),'lower_decimal':fraction_decimal(x[3],18),'upper_decimal':fraction_decimal(x[4],18),'strictly_positive_proved':x[3]>0,'strictly_negative_proved':x[4]<0} for x in rows],'status':status,'all_three_positive_proved':status=='all_positive_proved'}
    REPORT.parent.mkdir(parents=True,exist_ok=True); REPORT.write_text(json.dumps(result,indent=2,ensure_ascii=False),encoding='utf-8')
    if status!='unresolved': CHECKPOINT.unlink(missing_ok=True)
    print(json.dumps(result,indent=2,ensure_ascii=False)); return 0
if __name__=='__main__': raise SystemExit(main())
