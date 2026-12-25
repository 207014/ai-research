from __future__ import annotations
import sys, math
from pathlib import Path
import numpy as np
import torch
from scipy.integrate import solve_ivp
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0,str(ROOT))
from brain3.hex7_fixture import build_hex7_fixture
from brain3.hex7_reduced import d6_tensor_field
from brain3.material_world import MaterialWorld
from brain3.mixed_response import MixedResponseInspector
from brain3.spatial_resource import SpatialResourceField
DTYPE=torch.float64
bw,bf=build_hex7_fixture(dtype=DTYPE)
# compression-side interior witness tending to zero
rad=1.0-1e-7
pos=bw.positions.detach().clone(); pos[1:]*=rad
world=MaterialWorld(pos,torch.ones(7,dtype=DTYPE),cohesive=bw.cohesive,cfg=bw.cfg,structure_cfg=bw.structure.cfg,structure=torch.zeros_like(bw.structure.S))
field=SpatialResourceField(bf.positions,bf.volumes,bf.C.detach().clone(),bf.G,source_inventory=bf.source.detach().clone(),source_weights=bf.source_weights,loss_weights=bf.loss_weights,cfg=bf.cfg)
ins=MixedResponseInspector(world,field)
owner=1; eidx=ins._e_start+owner

def h3():
    H=torch.zeros((7,2,2),dtype=DTYPE)
    for k in range(6):
        th=k*math.pi/3; n=torch.tensor([math.cos(th),math.sin(th)],dtype=DTYPE)
        H[1+k]=((-1.)**k)*torch.outer(n,n)
    return ins.probe_coordinates(H)
H=h3()
P=torch.zeros((7,2,2),dtype=DTYPE); P[owner,0,0]=1.0
Pc=ins.probe_coordinates(P)

def base_s(delta):
    return ins.probe_coordinates(d6_tensor_field(torch.tensor(delta,dtype=DTYPE),torch.tensor(delta,dtype=DTYPE),torch.tensor(delta,dtype=DTYPE)))

def value(delta,hamp,pamp,horizon=10.0):
    s=base_s(delta)+hamp*H
    p=pamp*Pc
    z=ins.base_state.detach().clone()
    # base structure inventory is a physical interior witness; H derivative itself is fixed-z K0.
    z[ins._e_start+0]-=8.0*delta
    z[ins._e_start+1:ins._e_start+7]-=8.0*delta
    z[eidx]-=4.0*pamp
    y0=torch.cat([z,s,p,torch.zeros(1,dtype=DTYPE)]).numpy()
    nz,ns=ins.n_state,ins.n_probe
    def rhs(t,y):
        q=torch.from_numpy(y).to(dtype=DTYPE)
        zz=q[:nz]; ss=q[nz:nz+ns]; pp=q[nz+ns:nz+2*ns]
        fast,sd,pd=ins.objective_causal_rates(zz,ss,pp)
        Id=math.exp(-t)*fast[eidx]
        return torch.cat([fast,sd,pd,Id.reshape(1)]).detach().numpy()
    sol=solve_ivp(rhs,(0,horizon),y0,method='DOP853',rtol=2e-7,atol=2e-9)
    return float(sol.y[-1,-1]),sol.nfev

def run(delta):
    heps=delta/8; peps=min(delta/16,2e-5)
    vals={}; total=0
    for hs in (+1,-1):
        for ps in (0,1):
            v,n=value(delta,hs*heps,ps*peps); vals[(hs,ps)]=v; total+=n
    gp=(vals[(1,1)]-vals[(1,0)])/peps
    gm=(vals[(-1,1)]-vals[(-1,0)])/peps
    kap=(gp-gm)/(2*heps)
    print({'delta':delta,'heps':heps,'peps':peps,'g_plus':gp,'g_minus':gm,'kappa3':kap,'nfev_total':total},flush=True)
if __name__=='__main__': run(float(sys.argv[1]) if len(sys.argv)>1 else 1e-3)
