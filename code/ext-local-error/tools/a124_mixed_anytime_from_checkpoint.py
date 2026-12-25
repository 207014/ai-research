"""Read-only §31 infinite-horizon decision from the latest exact checkpoint."""
from __future__ import annotations
import json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT))
import brain3.validated_response as vr
import brain3.validated_mixed_response as vm
import tools.a124_validated_mixed_truth_cone as r
from brain3.local_structure import LocalStructureConfig
Q=vr.Q
OUT=ROOT/"reports"/"a124_validated_mixed_anytime.json"

def main():
    c=vr.CertificateControls(horizon=Q(20),step=Q(1,100))
    fx=vr.build_d4_symmetric_validated_fixture(); gb=vr.build_global_bounds(fx,sqrt_bits=c.sqrt_bits)
    local=vm.build_first_probes(fx,gb,c); n=fx.n_x+fx.n_y; total=int(c.horizon/c.step)
    step,y,yr,maxyr,fc,fr,mc,mr,gacc=r.load_checkpoint(total,n)
    T=Q(step)*c.step
    g=[]
    for j,cb in enumerate(local[:3]):
        tail=r.first_tail(fx,gb,cb,fc[j],fr[j],T,c)
        iv=vm.RI.outward(gacc[j].lo-tail,gacc[j].hi+tail)
        if j==0: iv=r.interval_div_pos(iv,Q(2))
        g.append(iv)
    K=[[None]*3 for _ in range(3)]
    hi={"C":0,"R":1,"T":2}; pi={"PC":0,"PR":1,"PT":2}
    pairs=[]
    for idx,(hk,pk) in enumerate(vm.PAIR_KEYS):
        tail=vm.mixed_future_tail(fx,gb,hk,pk,local,fc,fr,mc[idx],mr[idx],T,c)
        iv=vm.RI.outward(mc[idx][-1]-mr[idx]-tail,mc[idx][-1]+mr[idx]+tail)
        if pk=="PC": iv=iv/Q(2)
        K[pi[pk]][hi[hk]]=iv
        pairs.append({"H":hk,"P":pk,"iv":r.dec_iv(iv,12),"excludes_zero":iv.lo>0 or iv.hi<0})
    cfg=LocalStructureConfig(); mu=Q.from_float(float(cfg.growth_mobility))
    De=[[Q(-8),Q(0),Q(0)],[Q(0),Q(-4),Q(-4)],[Q(0),Q(-4),Q(-4)]]
    A=[[mu*(Q(1,2)*K[i][j]+Q(1,4)*g[i]*De[i][j]) for j in range(3)] for i in range(3)]
    fb,B,detail=r.copositivity_class(A)
    b=[mu*Q(1,2)*x for x in g]
    diffs=(b[0]-b[1],b[0]-b[2],b[1]-b[2])
    onset=Q(2)*(Q(4)*r.sq_lower(diffs[0])+Q(4)*r.sq_lower(diffs[1])+Q(2)*r.sq_lower(diffs[2]))
    coord=any(K[i][j].lo>0 or K[i][j].hi<0 for i in range(3) for j in range(3) if i!=j)
    result={"checkpoint_step":step,"time":vr.fraction_decimal(T,8),
            "base_g":[r.dec_iv(x,12) for x in g],
            "affine_second_derivative_lower":vr.fraction_decimal(onset,18),
            "affine_onset_proved":onset>0,
            "cross_channel_coordination_proved":coord,
            "feedback_status":fb,
            "feedback_reason":detail["reason"],
            "pairs":pairs,
            "all_three_layers_decided":(onset>0 and coord and fb!="unresolved")}
    OUT.write_text(json.dumps(result,indent=2,ensure_ascii=False),encoding="utf-8")
    print(json.dumps(result,indent=2,ensure_ascii=False))
if __name__=="__main__": main()
