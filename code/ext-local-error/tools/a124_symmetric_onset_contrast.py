"""Strict D4-symmetric zero-state spatial-onset contrast certificate.

Proves that the affine zero-structure flow is not the uniform null direction by
certifying g_C != g_R or g_C != g_T. Frozen controls: tau_p=1,T=20,h=1/100.
No mixed response, morphology, division, training, or parameter scan.
"""
from __future__ import annotations
import json, sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT))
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
REPORT=ROOT/'reports'/'a124_symmetric_onset_contrast.json'
CHECKPOINT=ROOT/'reports'/'a124_symmetric_onset_contrast.checkpoint.json'
SCHEMA='A124_D4_31_affine_onset_contrast_v1_hex'

def probes(fx,gb,c):
    centre=d4_contrast_bounds(fx,gb,0,+1,sqrt_bits=c.sqrt_bits)
    out=[]
    for label,col in [('arm_radial',3),('arm_tangential',4)]:
        out.append(linear_probe_bounds(fx,gb,label=label,owner=1,
            trace=fx.probe_trace[col],
            bx_unit=[fx.Bx_unit[r][col] for r in range(fx.n_x)],
            sqrt_bits=c.sqrt_bits))
    return (centre,*out)

def intervals(fx,gb,c,ps,next_step,vc,vr):
    ns=fx.n_x+fx.n_y; t=Q(next_step)*c.step; raw=[]
    for cb,v,r in zip(ps,vc,vr,strict=True):
        centre=v[ns+cb.owner]
        future=_contrast_future_radius_from_state_gap(fx,gb,cb,v,r,t,c)
        radius=r+future
        raw.append((centre,radius))
    # centre probe is G:I = 2*g_C; normalize both centre and radius by 2.
    cC,rC=raw[0][0]/2,raw[0][1]/2
    cR,rR=raw[1]; cT,rT=raw[2]
    dCR=(cC-cR, rC+rR)
    dCT=(cC-cT, rC+rT)
    return t,(cC,rC),(cR,rR),(cT,rT),dCR,dCT

def classify(dCR,dCT):
    for name,(c,r) in [('gC_minus_gR',dCR),('gC_minus_gT',dCT)]:
        if c-r>0: return 'nonuniform_affine_onset_proved',name,+1
        if c+r<0: return 'nonuniform_affine_onset_proved',name,-1
    return 'unresolved',None,0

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
    vals=intervals(fx,gb,c,ps,start,vc,vr); status,witness,sign=classify(vals[4],vals[5])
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
            vals=intervals(fx,gb,c,ps,nxt,vc,vr); status,witness,sign=classify(vals[4],vals[5])
            if status!='unresolved': break
    t,gC,gR,gT,dCR,dCT=vals
    def row(label,x):
        cc,rr=x
        return {'label':label,'centre_decimal':fraction_decimal(cc,18),'radius_to_infinity_decimal':fraction_decimal(rr,18),'lower_decimal':fraction_decimal(cc-rr,18),'upper_decimal':fraction_decimal(cc+rr,18)}
    result={
        'gate':'A124_D4_symmetric_zero_state_affine_spatial_onset',
        'scope':'strict first-order contrast only; no mixed coupling, morphology, division, learning, training, or scan',
        'pre_registered_controls':{'probe_mean_lifetime':'1','horizon_T':'20','proof_step_h':'1/100'},
        'decision_time_decimal':fraction_decimal(t,8),
        'base_scalars':[row('g_C',gC),row('g_R',gR),row('g_T',gT)],
        'contrasts':[row('g_C-g_R',dCR),row('g_C-g_T',dCT)],
        'status':status,'witness':witness,'witness_sign':sign,
        'nonuniform_affine_onset_proved':status=='nonuniform_affine_onset_proved',
    }
    REPORT.parent.mkdir(parents=True,exist_ok=True); REPORT.write_text(json.dumps(result,indent=2,ensure_ascii=False),encoding='utf-8')
    if status!='unresolved': CHECKPOINT.unlink(missing_ok=True)
    print(json.dumps(result,indent=2,ensure_ascii=False)); return 0
if __name__=='__main__': raise SystemExit(main())
