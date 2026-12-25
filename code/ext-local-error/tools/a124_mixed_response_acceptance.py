from __future__ import annotations
import json, sys
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from brain3.material_world import MaterialWorld, MaterialWorldConfig
from brain3.mechanochemistry import CohesiveBond, CohesiveBondConfig
from brain3.spatial_resource import SpatialResourceConfig, SpatialResourceField
from brain3.mixed_response import MixedResponseInspector

DTYPE=torch.float64

def runtime_fixture():
    positions=torch.tensor([[0.,0.],[1.,0.],[-1.,0.],[0.,1.],[0.,-1.]],dtype=DTYPE)
    world=MaterialWorld(positions,torch.ones(5,dtype=DTYPE),
        cohesive=CohesiveBond(CohesiveBondConfig()),cfg=MaterialWorldConfig())
    env_positions=torch.tensor([[-.5,-.5],[-.5,.5],[.5,.5],[.5,-.5]],dtype=DTYPE)
    volumes=torch.full((4,),.25,dtype=DTYPE)
    resource=torch.tensor([9/32,9/32,7/32,7/32],dtype=DTYPE)
    G=torch.zeros((4,4),dtype=DTYPE)
    for a,b in ((0,1),(1,2),(2,3),(3,0)):
        G[a,b]=G[b,a]=.25
    field=SpatialResourceField(
        env_positions,volumes,resource,G,source_inventory=2.0,
        source_weights=torch.tensor([1.,1.,0.,0.],dtype=DTYPE),
        loss_weights=torch.tensor([0.,0.,1.,1.],dtype=DTYPE),
        cfg=SpatialResourceConfig(material_volume=1.0,
            environment_diffusion_cutoff=1.25,
            environment_exchange_conductance=.75,
            environment_exchange_cutoff=1.25,
            material_exchange_conductance=.5,
            source_rate=.125,loss_rate=.125))
    return world,field

def ma(x):
    return float(torch.max(torch.abs(x)).item()) if x.numel() else 0.0

def main():
    world,field=runtime_fixture()
    ins=MixedResponseInspector(world,field)
    first=ins.first_jacobians()
    fs_fp=ma(first.F_S-first.F_P)
    hs_hp=ma(first.h_S-first.h_P)

    dS_dP,dP_dS=ins.direct_mixed_output_derivatives()
    mixed_sym=ma(dS_dP-dP_dS.transpose(-1,-2))

    J,K0,Kphys=ins.instantaneous_response_derivatives()
    z=ins.base_state
    s=ins.base_structure_coordinates
    Q=ins.initial_debit_matrix()
    u0=torch.zeros(ins.n_probe,dtype=ins.dtype,device=ins.device)
    Kdirect=torch.autograd.functional.jacobian(
        lambda u: ins.instantaneous_probe_response_mixed(
            z+Q@u,s+u,create_graph=True),
        u0,create_graph=False,strict=False,vectorize=False)
    physical_identity=ma(Kphys-Kdirect)
    decomposition=ma(Kphys-(K0+torch.einsum("opz,zq->opq",J,Q)))

    tol=2e-10
    checks={
        "same_fast_physics_F_S_eq_F_P": fs_fp<=tol,
        "same_output_physics_h_S_eq_h_P": hs_hp<=tol,
        "C2_mixed_partial_symmetry": mixed_sym<=tol,
        "physical_structure_derivative_identity": physical_identity<=tol,
        "Kphys_decomposition_identity": decomposition<=tol,
    }
    report={
        "gate":"A124 §29 read-only mixed-response formula acceptance",
        "fixture":"frozen §28.9 D4 runtime realization",
        "no_coupling_result_read":True,
        "max_abs":{"F_S_minus_F_P":fs_fp,"h_S_minus_h_P":hs_hp,
                   "mixed_partial_symmetry":mixed_sym,
                   "Kphys_minus_direct":physical_identity,
                   "Kphys_decomposition":decomposition},
        "checks":checks,"passed":all(checks.values())
    }
    out=ROOT/"reports"/"a124_mixed_response_acceptance.json"
    out.write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding="utf-8")
    print(json.dumps(report,indent=2,ensure_ascii=False))
    return 0 if report["passed"] else 1

if __name__=="__main__":
    raise SystemExit(main())

