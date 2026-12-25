"""Canonical §31 block-contractivity nine-mixed / feedback certificate.

Frozen physics/proof controls: D4 symmetric fixture, tau_p=1,T=20,h=1/100.
This supersedes the legacy scalar-radius proof arithmetic only; no physical
parameter, fixture, or decision criterion is changed.
"""
from __future__ import annotations
import json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT))
import brain3.validated_response as vr
import brain3.validated_mixed_response as vm
import tools.a124_validated_mixed_truth_cone as legacy_helpers
from brain3.local_structure import LocalStructureConfig
Q=vr.Q
REPORT=ROOT/'reports'/'a124_validated_mixed_truth_cone_block.json'
CHECKPOINT=ROOT/'reports'/'a124_validated_mixed_truth_cone_block.checkpoint.json'
SCHEMA='A124_D4_31_9_mixed_truth_cone_block_v2_hex'

def dq(x): return vr._q_dump(x)
def lq(x): return vr._q_load(x)
def div(x,s): return vm.RI.outward(x.lo/s,x.hi/s)
def dec(x,d=18): return {'lo':vr.fraction_decimal(x.lo,d),'hi':vr.fraction_decimal(x.hi,d)}

def save(step,y,yr,maxyr,fc,fr,mc,mr,gacc):
    p={'schema':SCHEMA,'step':step,'y':[dq(x) for x in y],'yr':dq(yr),'maxyr':dq(maxyr),
       'fc':[[dq(x) for x in z] for z in fc],
       'fr':[[dq(a),dq(b)] for a,b in fr],
       'mc':[[dq(x) for x in z] for z in mc],
       'mr':[[dq(a),dq(b),dq(c)] for a,b,c in mr],
       'gacc':[[dq(x.lo),dq(x.hi)] for x in gacc]}
    CHECKPOINT.parent.mkdir(parents=True,exist_ok=True)
    t=CHECKPOINT.with_suffix('.json.tmp'); t.write_text(json.dumps(p,separators=(',',':')),encoding='utf-8'); t.replace(CHECKPOINT)

def load(total,n):
    p=json.loads(CHECKPOINT.read_text(encoding='utf-8'))
    if p.get('schema')!=SCHEMA: raise ValueError('block checkpoint schema mismatch')
    st=int(p['step']);
    if not 0<=st<=total: raise ValueError('checkpoint step out of range')
    fc=[[lq(x) for x in z] for z in p['fc']]; mc=[[lq(x) for x in z] for z in p['mc']]
    if any(len(z)!=n for z in fc) or any(len(z)!=n+1 for z in mc): raise ValueError('checkpoint dimensions')
    return st,[lq(x) for x in p['y']],lq(p['yr']),lq(p['maxyr']),fc,[(lq(a),lq(b)) for a,b in p['fr']],mc,[(lq(a),lq(b),lq(c)) for a,b,c in p['mr']],[vm.RI(lq(a),lq(b)) for a,b in p['gacc']]

def weight2_box(rho,t0,h,bits):
    lo,_=vr.exp_neg_interval(rho*(t0+h),bits=bits); _,hi=vr.exp_neg_interval(rho*t0,bits=bits)
    return vm.RI.outward(rho*rho*lo,rho*rho*hi)

def first_tail_block(fx,gb,cb,centre,radii,T,c):
    rx,ry=radii
    x0=vr.sqrt_upper(sum((z*z for z in centre[:fx.n_x]),Q(0)),bits=c.sqrt_bits)+rx
    y0=sum((abs(z) for z in centre[fx.n_x:]),Q(0))+ry
    xbar=x0+cb.kF/Q(96); slope=gb.k*xbar+cb.by
    _,exphi=vr.exp_neg_interval(fx.rho*T,bits=c.proof_bits)
    return exphi*(fx.rho*y0+slope)

def current_intervals(fx,gb,c,local,fc,fr,mc,mr,gacc,T):
    g=[]
    for j,cb in enumerate(local[:3]):
        tail=first_tail_block(fx,gb,cb,fc[j],fr[j],T,c)
        iv=vm.RI.outward(gacc[j].lo-tail,gacc[j].hi+tail)
        if j==0: iv=div(iv,Q(2))
        g.append(iv)
    K=[[None]*3 for _ in range(3)]; rows=[]
    hi={'C':0,'R':1,'T':2}; pi={'PC':0,'PR':1,'PT':2}
    for idx,(hk,pk) in enumerate(vm.PAIR_KEYS):
        tail=vm.mixed_future_tail_block(fx,gb,hk,pk,local,fc,fr,mc[idx],mr[idx],T,c)
        cc=mc[idx][-1]; rI=mr[idx][2]
        iv=vm.RI.outward(cc-rI-tail,cc+rI+tail)
        if pk=='PC': iv=div(iv,Q(2))
        K[pi[pk]][hi[hk]]=iv
        rows.append((hk,pk,iv))
    cfg=LocalStructureConfig(); mu=Q.from_float(float(cfg.growth_mobility)); half=Q(1,2)
    De=[[Q(-8),0,0],[0,Q(-4),Q(-4)],[0,Q(-4),Q(-4)]]
    A=[[vm.RI.point(0) for _ in range(3)] for _ in range(3)]
    for i in range(3):
        for j in range(3): A[i][j]=mu*(half*K[i][j]+Q(1,4)*g[i]*De[i][j])
    status,B,detail=legacy_helpers.copositivity_class(A)
    off=[(i,j) for i in range(3) for j in range(3) if i!=j and (K[i][j].lo>0 or K[i][j].hi<0)]
    return g,K,rows,A,status,B,detail,off

def result_payload(fx,gb,c,local,fc,fr,mc,mr,gacc,step):
    T=Q(step)*c.step
    g,K,pairs,A,status,B,detail,off=current_intervals(fx,gb,c,local,fc,fr,mc,mr,gacc,T)
    return {
      'gate':'A124_D4_validated_nine_mixed_feedback_block_v2',
      'scope':'frozen §31 feedback/persistence local certificate only; affine onset already independently passed; no morphology/division/training/scan',
      'controls':{'tau_p':'1','T_max':'20','h':'1/100'},'decision_step':step,'decision_time_decimal':vr.fraction_decimal(T,8),
      'base_g':{'g_C':dec(g[0]),'g_R':dec(g[1]),'g_T':dec(g[2])},
      'mixed_K_rows_C_R_T_cols_HC_HR_HT':[[dec(K[i][j]) for j in range(3)] for i in range(3)],
      'mixed_pairs':[{'H':h,'P':p,'interval':dec(iv),'excludes_zero':iv.lo>0 or iv.hi<0} for h,p,iv in pairs],
      'A_struct_interval':[[dec(A[i][j]) for j in range(3)] for i in range(3)],
      'real_cross_channel_coordination':{'off_diagonal_excluding_zero':off,'proved':bool(off)},
      'feedback_cone':{'status':status,'B_interval':[[dec(B[i][j]) for j in range(3)] for i in range(3)],'detail':{k:(dec(v) if isinstance(v,vm.RI) else v) for k,v in detail.items()}},
      'gate_B_real_coordination_proved':bool(off),'feedback_decided':status!='unresolved',
    }

def main():
    c=vr.CertificateControls(horizon=Q(20),step=Q(1,100)); fx=vr.build_d4_symmetric_validated_fixture(); gb=vr.build_global_bounds(fx,sqrt_bits=c.sqrt_bits)
    local=vm.build_first_probes(fx,gb,c); n=fx.n_x+fx.n_y; total=int(c.horizon/c.step)
    if CHECKPOINT.exists(): st,y,yr,maxyr,fc,fr,mc,mr,gacc=load(total,n)
    else:
        st=0; y=list(fx.y0); yr=maxyr=Q(0); fc=[vm._initial_state_tangent(fx,cb) for cb in local]; fr=[(Q(0),Q(0)) for _ in local]
        mc=[[Q(0) for _ in range(n+1)] for _ in vm.PAIR_KEYS]; mr=[(Q(0),Q(0),Q(0)) for _ in vm.PAIR_KEYS]
        gacc=[]
        for j,owner in enumerate((0,1,1)):
            eidx=fx.n_x+fx.n_env+owner; gacc.append(vm.RI.point(-fx.rho*fc[j][eidx]))
    decision=None
    for ks in range(st,total):
        t0=Q(ks)*c.step; _,rate=vr.segment_resource_bounds(fx,gb,y,yr); ym,ymr=vr._baseline_step(fx,gb,y,yr,c.step/2,c); maxyr=max(maxyr,ymr)
        wc,wr=vr._weight_midpoint(fx.rho,t0+c.step/2,c); _,_,_,Astate,C=vr.assemble_coefficients(fx,ym,wc); ay,_=vr.centre_coupling_bounds(fx,Astate,C,sqrt_bits=c.sqrt_bits)
        dy=ymr+c.step*rate/2; aytube=ay+gb.kM*dy
        boxes=[vm.tangent_segment_intervals_block(fx,gb,cb,cc,rr,aytube,c.step) for cb,cc,rr in zip(local,fc,fr,strict=True)]
        dirs=vm.combined_direction_intervals(boxes); base=[vm.RI.outward(max(Q(0),vv-dy),vv+dy) for vv in ym]
        w2=weight2_box(fx.rho,t0,c.step,c.proof_bits)
        for j,owner in enumerate((0,1,1)):
            eidx=fx.n_x+fx.n_env+owner; gacc[j]=gacc[j]+w2*boxes[j][eidx]*c.step
        nmc=[]; nmr=[]
        for idx,(hk,pk) in enumerate(vm.PAIR_KEYS):
            forcing=vm.mixed_fast_forcing_interval(fx,base,dirs[hk],dirs[pk],vm.DIRECTIONS[hk],vm.DIRECTIONS[pk]); owner=0 if pk=='PC' else 1
            cc,rr=vm._mixed_step_block(fx,gb,Astate,ay,forcing,owner,mc[idx],mr[idx],ymr,rate,wc,wr,c); nmc.append(cc); nmr.append(rr)
        mc,mr=nmc,nmr
        nfc=[]; nfr=[]
        for j,cb in enumerate(local):
            bex=vm._probe_b_state(fx,cb,ym,Q(0)); cc,rr=vm._state_step_block(fx,gb,cb,Astate,bex,fc[j],fr[j],ymr,rate,ay,c); nfc.append(cc); nfr.append(rr)
        fc,fr=nfc,nfr; y,yr=vr._baseline_step(fx,gb,y,yr,c.step,c); maxyr=max(maxyr,yr); nxt=ks+1
        if nxt%25==0 or nxt==total:
            save(nxt,y,yr,maxyr,fc,fr,mc,mr,gacc); print(f'checkpoint {nxt}/{total}',flush=True)
            decision=result_payload(fx,gb,c,local,fc,fr,mc,mr,gacc,nxt)
            if decision['gate_B_real_coordination_proved'] and decision['feedback_decided']: break
    if decision is None: decision=result_payload(fx,gb,c,local,fc,fr,mc,mr,gacc,st)
    decision['computation_completed']=True; REPORT.write_text(json.dumps(decision,indent=2,ensure_ascii=False),encoding='utf-8')
    if decision['feedback_decided']: CHECKPOINT.unlink(missing_ok=True)
    print(json.dumps(decision,indent=2,ensure_ascii=False)); return 0
if __name__=='__main__': raise SystemExit(main())
