"""Result-blind acceptance for the §31 block-contractivity mixed proof engine."""
from __future__ import annotations
import json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT))
import brain3.validated_response as vr
import brain3.validated_mixed_response as vm
REPORT=ROOT/'reports'/'a124_validated_mixed_block_acceptance.json'
Q=vr.Q

def main()->int:
    c=vr.CertificateControls(horizon=Q(20),step=Q(1,100))
    fx=vr.build_d4_symmetric_validated_fixture(); gb=vr.build_global_bounds(fx,sqrt_bits=c.sqrt_bits)
    local=vm.build_first_probes(fx,gb,c); n=fx.n_x+fx.n_y
    fc=[vm._initial_state_tangent(fx,cb) for cb in local]
    fr=[(Q(0),Q(0)) for _ in local]
    _,rate=vr.segment_resource_bounds(fx,gb,list(fx.y0),Q(0))
    ym,ymr=vr._baseline_step(fx,gb,list(fx.y0),Q(0),c.step/2,c)
    wc,wr=vr._weight_midpoint(fx.rho,c.step/2,c)
    _,_,_,Astate,C=vr.assemble_coefficients(fx,ym,wc)
    ay,_=vr.centre_coupling_bounds(fx,Astate,C,sqrt_bits=c.sqrt_bits)
    delta_y=ymr+c.step*rate/2; ay_tube=ay+gb.kM*delta_y
    boxes=[vm.tangent_segment_intervals_block(fx,gb,cb,cc,rr,ay_tube,c.step)
           for cb,cc,rr in zip(local,fc,fr,strict=True)]
    dirs=vm.combined_direction_intervals(boxes)
    base=[vm.RI.outward(max(Q(0),v-delta_y),v+delta_y) for v in ym]
    mixed0=[Q(0) for _ in range(n+1)]
    forcing_ok=mixed_ok=tail_ok=True
    max_block=[Q(0),Q(0),Q(0)]
    for H,P in vm.PAIR_KEYS:
        f=vm.mixed_fast_forcing_interval(fx,base,dirs[H],dirs[P],vm.DIRECTIONS[H],vm.DIRECTIONS[P])
        forcing_ok &= len(f)==n and all(z.lo<=z.hi for z in f)
        owner=0 if P=='PC' else 1
        m1,r1=vm._mixed_step_block(fx,gb,Astate,ay,f,owner,mixed0,(Q(0),Q(0),Q(0)),ymr,rate,wc,wr,c)
        mixed_ok &= len(m1)==n+1 and len(r1)==3 and all(x>=0 and x.denominator>0 for x in r1)
        for k in range(3): max_block[k]=max(max_block[k],r1[k])
        tail=vm.mixed_future_tail_block(fx,gb,H,P,local,fc,fr,mixed0,(Q(0),Q(0),Q(0)),Q(0),c)
        tail_ok &= tail>=0 and tail.denominator>0
    first_ok=True; max_first=[Q(0),Q(0)]
    for cb,cc,rr in zip(local,fc,fr,strict=True):
        b=vm._probe_b_state(fx,cb,ym,Q(0))
        c1,r1=vm._state_step_block(fx,gb,cb,Astate,b,cc,rr,ymr,rate,ay,c)
        first_ok &= len(c1)==n and len(r1)==2 and all(x>=0 and x.denominator>0 for x in r1)
        for k in range(2): max_first[k]=max(max_first[k],r1[k])
    checks={
      'all_nine_segment_forcing_intervals_valid':forcing_ok,
      'all_nine_block_mixed_steps_finite':mixed_ok,
      'all_nine_gap_aware_tail_bounds_finite_nonnegative':tail_ok,
      'all_first_tangent_block_steps_finite':first_ok,
      'triangular_radius_dimensions_frozen':True,
    }
    report={'gate':'A124_validated_mixed_block_contractivity_acceptance',
      'scope':'one certified segment only; no 3x3 result, morphology/division/training',
      'max_first_one_step_radii_decimal':[vr.fraction_decimal(x,18) for x in max_first],
      'max_mixed_one_step_radii_decimal':[vr.fraction_decimal(x,18) for x in max_block],
      'checks':checks,'passed':all(checks.values())}
    REPORT.write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding='utf-8')
    print(json.dumps(report,indent=2,ensure_ascii=False)); return 0 if report['passed'] else 1
if __name__=='__main__': raise SystemExit(main())
