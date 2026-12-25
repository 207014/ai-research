from __future__ import annotations
import math, sys, torch
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0,str(ROOT))
import tools.a124_hex7_kappa3_corotation_diagnostic as d
from brain3.hex7_fixture import build_hex7_fixture
from brain3.mixed_response import MixedResponseInspector

w,f=build_hex7_fixture(dtype=d.DTYPE); w.cohesive=d.CompressionChartBond(w.cohesive.cfg)
ins=MixedResponseInspector(w,f); H,Plocal=d.directions(ins)
z=torch.zeros(ins.n_probe,dtype=d.DTYPE)
j=ins.first_jacobians(state=ins.base_state,structure_coordinates=z)
Ax=j.F_z[:ins._x_size,:ins._x_size].detach(); xr=ins.base_state[:ins._x_size].detach()
positions=ins.unpack_state(ins.base_state)[0]

def radial_mode(m:int):
    T=torch.zeros((7,2,2),dtype=d.DTYPE)
    for k in range(6):
        n=positions[1+k]/torch.linalg.vector_norm(positions[1+k])
        T[1+k]=math.cos(m*k*math.pi/3.0)*torch.outer(n,n)
    return ins.probe_coordinates(T)

def K(P):
    e=torch.zeros((),dtype=d.DTYPE,requires_grad=True); q=torch.zeros((),dtype=d.DTYPE,requires_grad=True)
    V=d.lifetime_value(ins,e,q,H,P,Ax,xr)
    g=torch.autograd.grad(V,q,create_graph=True)[0]
    return torch.autograd.grad(g,e)[0].detach()

weights=[1/6,1/3,1/3,1/6]
parts=[]
for m,wgt in enumerate(weights):
    val=K(radial_mode(m)*wgt)
    parts.append(float(val))
    print('m',m,'weighted',float(val),flush=True)
local=float(K(Plocal))
print('sum',sum(parts),'local',local,'diff',sum(parts)-local,flush=True)
