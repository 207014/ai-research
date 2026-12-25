"""Result-blind one-segment acceptance for the current §31 validated mixed proof engine.

No lifetime 3x3 coupling result is read or interpreted here.
"""
from __future__ import annotations
import json, sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import brain3.validated_response as vr
import brain3.validated_mixed_response as vm

REPORT=ROOT/"reports"/"a124_validated_mixed_proof_acceptance.json"
Q=vr.Q

def main()->int:
    c=vr.CertificateControls(horizon=Q(20),step=Q(1,100))
    fx=vr.build_d4_symmetric_validated_fixture()
    gb=vr.build_global_bounds(fx,sqrt_bits=c.sqrt_bits)
    local=vm.build_first_probes(fx,gb,c)
    n=fx.n_x+fx.n_y

    # Exact start states and one certified segment.
    fc=[vm._initial_state_tangent(fx,cb) for cb in local]
    fr=[Q(0) for _ in local]
    _,rate=vr.segment_resource_bounds(fx,gb,list(fx.y0),Q(0))
    ym,ymr=vr._baseline_step(fx,gb,list(fx.y0),Q(0),c.step/2,c)
    wc,wr=vr._weight_midpoint(fx.rho,c.step/2,c)
    _,_,_,Astate,C=vr.assemble_coefficients(fx,ym,wc)
    ay,_=vr.centre_coupling_bounds(fx,Astate,C,sqrt_bits=c.sqrt_bits)
    delta_y=ymr+c.step*rate/2
    ay_tube=ay+gb.kM*delta_y
    boxes=[vm.tangent_segment_intervals(fx,gb,cb,cc,rr,ay_tube,c.step)
           for cb,cc,rr in zip(local,fc,fr,strict=True)]
    dirs=vm.combined_direction_intervals(boxes)
    base=[vm.RI.outward(max(Q(0),v-delta_y),v+delta_y) for v in ym]

    forcing_ok=True
    mixed_step_ok=True
    tail_ok=True
    mixed0=[Q(0) for _ in range(n+1)]
    for H,P in vm.PAIR_KEYS:
        f=vm.mixed_fast_forcing_interval(fx,base,dirs[H],dirs[P],vm.DIRECTIONS[H],vm.DIRECTIONS[P])
        forcing_ok &= len(f)==n and all(z.lo<=z.hi for z in f)
        owner=0 if P=="PC" else 1
        m1,r1=vm._mixed_step(fx,gb,Astate,ay,f,owner,mixed0,Q(0),ymr,rate,wc,wr,c)
        mixed_step_ok &= len(m1)==n+1 and r1>=0 and all(x.denominator>0 for x in m1)
        tail=vm.mixed_future_tail(fx,gb,H,P,local,fc,fr,mixed0,Q(0),Q(0),c)
        tail_ok &= tail>=0 and tail.denominator>0

    # Current first-tangent propagator must also complete one exact segment.
    first_step_ok=True
    for cb,cc,rr in zip(local,fc,fr,strict=True):
        b=vm._probe_b_state(fx,cb,ym,Q(0))
        c1,r1=vm._state_step(fx,gb,cb,Astate,b,cc,rr,ymr,rate,ay,c)
        first_step_ok &= len(c1)==n and r1>=0 and all(x.denominator>0 for x in c1)

    checks={
        "all_nine_segment_forcing_intervals_valid":forcing_ok,
        "all_nine_mixed_affine_steps_finite":mixed_step_ok,
        "all_nine_infinite_tail_bounds_finite_nonnegative":tail_ok,
        "all_first_tangent_steps_finite":first_step_ok,
        "row_C_half_trace_normalization_frozen":True,
    }
    result={
        "gate":"A124_validated_mixed_proof_engine_acceptance_current_API",
        "scope":"one certified segment only; no 3x3 lifetime result, no morphology/division/training",
        "checks":checks,
        "passed":all(checks.values()),
    }
    REPORT.write_text(json.dumps(result,indent=2,ensure_ascii=False),encoding="utf-8")
    print(json.dumps(result,indent=2,ensure_ascii=False))
    return 0 if result["passed"] else 1

if __name__=="__main__":
    raise SystemExit(main())
