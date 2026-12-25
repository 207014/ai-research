from __future__ import annotations
import json, sys
from pathlib import Path
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from brain3.material_world import MaterialWorld, MaterialWorldConfig
from brain3.mechanochemistry import CohesiveBond, CohesiveBondConfig
from brain3.spatial_resource import SpatialResourceConfig, SpatialResourceField
from brain3.mixed_response import MixedResponseInspector
import brain3.validated_mixed_response as vm

DTYPE=torch.float64
REPORT=ROOT/"reports"/"a124_validated_mixed_jet_acceptance.json"

class CompressionCohesiveBond(CohesiveBond):
    def energy_gradient(self,r):
        r_t=torch.as_tensor(r,dtype=DTYPE)
        comp=self.compression_stiffness*(r_t-self.cfg.r0)
        return torch.where(r_t < self.cutoff, comp, torch.zeros_like(r_t))

def runtime_fixture():
    positions=torch.tensor([[0.,0.],[1.,0.],[-1.,0.],[0.,1.],[0.,-1.]],dtype=DTYPE)
    world=MaterialWorld(
        positions,torch.ones(5,dtype=DTYPE),
        cohesive=CompressionCohesiveBond(CohesiveBondConfig()),
        cfg=MaterialWorldConfig(),
    )
    env_positions=torch.tensor([[-.5,-.5],[-.5,.5],[.5,.5],[.5,-.5]],dtype=DTYPE)
    volumes=torch.full((4,),.25,dtype=DTYPE)
    resource=torch.full((4,),.25,dtype=DTYPE)
    G=torch.zeros((4,4),dtype=DTYPE)
    for a,b in ((0,1),(1,2),(2,3),(3,0)):
        G[a,b]=G[b,a]=.25
    field=SpatialResourceField(
        env_positions,volumes,resource,G,source_inventory=2.0,
        source_weights=torch.full((4,),.25,dtype=DTYPE),
        loss_weights=torch.ones(4,dtype=DTYPE),
        cfg=SpatialResourceConfig(
            material_volume=1.0,environment_diffusion_cutoff=1.25,
            environment_exchange_conductance=.75,environment_exchange_cutoff=1.25,
            material_exchange_conductance=.5,source_rate=.125,loss_rate=.125))
    return world,field

def coords():
    z=torch.zeros(15,dtype=DTYPE)
    HC=z.clone(); HC[0]=HC[1]=1.
    HR=z.clone()
    for j in (3,6,10,13): HR[j]=1.
    HT=z.clone()
    for j in (4,7,9,12): HT[j]=1.
    PC=HC.clone()
    PR=z.clone(); PR[3]=1.
    PT=z.clone(); PT[4]=1.
    return {"C":HC,"R":HR,"T":HT},{"PC":PC,"PR":PR,"PT":PT}

def max_abs(x):
    return float(torch.max(torch.abs(x)).item()) if x.numel() else 0.0

def main():
    fx=vm.build_d4_symmetric_validated_fixture()
    world,field=runtime_fixture()
    ins=MixedResponseInspector(world,field)
    Hs,Ps=coords()
    Qm=ins.initial_debit_matrix()
    z0=ins.base_state
    s0=torch.zeros(ins.n_probe,dtype=DTYPE)

    # Exact identity used to eliminate the separate second-output equation.
    u=0.03*Hs["C"]+0.02*Hs["R"]+0.01*Hs["T"]
    p=0.02*Ps["PC"]+0.01*Ps["PR"]+0.015*Ps["PT"]
    state=z0+Qm@(u+p)
    fast=ins.fast_rate_mixed(state,u,p)
    surplus=ins.operating_surplus_mixed(state,u,p)
    n_x=ins.n_material*ins.d
    n_env=ins.n_env
    e_slice=fast[n_x+n_env:n_x+n_env+ins.n_material]
    surplus_identity=max_abs(e_slice-surplus)

    rows=[]
    max_err=0.0
    n_state=fx.n_x+fx.n_y
    for hk,pk in vm.PAIR_KEYS:
        H=Hs[hk]; P=Ps[pk]
        eps=torch.zeros((),dtype=DTYPE,requires_grad=True)
        delta=torch.zeros((),dtype=DTYPE,requires_grad=True)
        def d_delta(e):
            def f(d):
                state=z0+Qm@(e*H+d*P)
                return ins.fast_rate_mixed(state,e*H,d*P)
            return torch.autograd.functional.jacobian(
                f,delta,create_graph=True,strict=False,vectorize=False)
        mixed=torch.autograd.functional.jacobian(
            d_delta,eps,create_graph=False,strict=False,vectorize=False)

        # Initial first tangents are exactly the inventory transactions QH/QP.
        Y=(Qm@H).detach().tolist()
        X=(Qm@P).detach().tolist()
        # Convert binary floats exactly, matching the proof convention.
        Yq=[vm.Q.from_float(float(v)) for v in Y]
        Xq=[vm.Q.from_float(float(v)) for v in X]
        jet=vm.mixed_fast_forcing_interval(
            fx,list(fx.y0),
            [vm.RI.point(v) for v in Yq],
            [vm.RI.point(v) for v in Xq],
            vm.DIRECTIONS[hk],vm.DIRECTIONS[pk])
        if not all(x.lo==x.hi for x in jet):
            raise AssertionError("point physical jet acquired interval width")
        jet_t=torch.tensor([float(x.lo) for x in jet],dtype=DTYPE)
        err=max_abs(jet_t-mixed)
        max_err=max(max_err,err)
        rows.append({"H":hk,"P":pk,"max_abs_error":err})

    checks={
        "operating_surplus_equals_material_resource_rate": surplus_identity <= 2e-13,
        "all_nine_compression_side_mixed_forcings_match_autograd": max_err <= 2e-11,
    }
    report={
        "gate":"A124 §31.9 validated one-sided mixed-jet formula acceptance",
        "scope":"formula identity only; compression-side analytic autograd, no finite difference, no lifetime coupling result",
        "point_interval_exact":True,
        "surplus_resource_rate_max_abs_error":surplus_identity,
        "pair_errors":rows,
        "max_pair_error":max_err,
        "checks":checks,
        "passed":all(checks.values()),
    }
    REPORT.write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding="utf-8")
    print(json.dumps(report,indent=2,ensure_ascii=False))
    return 0 if report["passed"] else 1

if __name__=="__main__":
    raise SystemExit(main())
