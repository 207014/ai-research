from __future__ import annotations
import sys, math
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0,str(ROOT))
from brain3.hex7_fixture import build_hex7_fixture
from brain3.mechanochemistry import CohesiveBond
from brain3.material_world import MaterialWorld
from brain3.spatial_resource import SpatialResourceField
from brain3.mixed_response import MixedResponseInspector

DTYPE=torch.float64

class CompressionSideBond(CohesiveBond):
    def energy_gradient(self,r):
        r_t = r if isinstance(r,torch.Tensor) else torch.as_tensor(r,dtype=DTYPE)
        grad=self.compression_stiffness*(r_t-float(self.cfg.r0))
        return torch.where(r_t < float(self.cutoff),grad,torch.zeros_like(r_t))

base_w,base_f=build_hex7_fixture(dtype=DTYPE)
coh=CompressionSideBond(base_w.cohesive.cfg)
world=MaterialWorld(base_w.positions.detach().clone(),base_w.resources.detach().clone(),cohesive=coh,cfg=base_w.cfg,structure_cfg=base_w.structure.cfg,structure=torch.zeros_like(base_w.structure.S))
field=SpatialResourceField(base_f.positions,base_f.volumes,base_f.C,base_f.G,source_inventory=base_f.source.detach().clone(),source_weights=base_f.source_weights,loss_weights=base_f.loss_weights,cfg=base_f.cfg)
ins=MixedResponseInspector(world,field)
z0=ins.base_state.detach().clone(); s0=ins.base_structure_coordinates.detach().clone()
Q=ins.initial_debit_matrix()

def local_credit(z,s):
    j=ins.first_jacobians(z,s,create_graph=True)
    R=torch.eye(ins.n_state,dtype=DTYPE)-j.F_z
    rb=torch.linalg.solve(R,j.F_P)
    rq=torch.linalg.solve(R,Q)
    gain=j.h_P+j.h_z@rb+j.h_z@rq
    out=[]
    for i in range(ins.n_material):
        out.append(gain[i,i*ins.n_sym:(i+1)*ins.n_sym])
    return torch.cat(out)

def make_dir(m,kind):
    T=torch.zeros((7,2,2),dtype=DTYPE)
    if kind=='center_aniso':
        T[0,0,0]=1; T[0,1,1]=-1
    else:
        for k in range(6):
            th=k*math.pi/3
            n=torch.tensor([math.cos(th),math.sin(th)],dtype=DTYPE)
            t=torch.tensor([-math.sin(th),math.cos(th)],dtype=DTYPE)
            amp=math.cos(m*th)
            if kind=='shear': T[1+k]=amp*(torch.outer(n,t)+torch.outer(t,n))
            elif kind=='radial': T[1+k]=amp*torch.outer(n,n)
            elif kind=='tangent': T[1+k]=amp*torch.outer(t,t)
    return ins.probe_coordinates(T)

base=local_credit(z0,s0).detach()
print('base center',base[:3].tolist(),'boundary0',base[3:6].tolist(),flush=True)
for name,H in [
    ('m1_shear',make_dir(1,'shear')),
    ('m2_center_aniso',make_dir(2,'center_aniso')),
    ('m3_radial',make_dir(3,'radial')),
]:
    _,dg=torch.autograd.functional.jvp(lambda zz,ss: local_credit(zz,ss),(z0,s0),(torch.zeros_like(z0),H),create_graph=False,strict=False)
    coeff=float(torch.dot(H,dg)/torch.dot(H,H))
    print(name,'self_dG=',coeff,'norm_dG=',float(torch.linalg.vector_norm(dg)),flush=True)

# Full frozen m=3 closed-loop diagnostic in the exact real alternating sector.
j0=ins.first_jacobians(z0,s0,create_graph=False)
mu=float(world.structure.cfg.growth_mobility)
phi=0.5; phip=0.25

def m3_full(ampl):
    # amplitudes = [uR,uT,c_env,eB,R,T,Xn], Xn uses local Frobenius-normalized shear.
    uR,uT,cenv,eb,Rv,Tv,Xn=ampl
    dz=torch.zeros(ins.n_state,dtype=DTYPE)
    dsT=torch.zeros((7,2,2),dtype=DTYPE)
    x,C,e,src=ins.unpack_state(dz)
    for k in range(6):
        th=k*math.pi/3; sg=(-1.0)**k
        n=torch.tensor([math.cos(th),math.sin(th)],dtype=DTYPE)
        t=torch.tensor([-math.sin(th),math.cos(th)],dtype=DTYPE)
        x[1+k]=sg*(uR*n+uT*t)
        C[k]=sg*cenv; e[1+k]=sg*eb
        shear=(torch.outer(n,t)+torch.outer(t,n))/math.sqrt(2.0)
        dsT[1+k]=sg*(Rv*torch.outer(n,n)+Tv*torch.outer(t,t)+Xn*shear)
    return ins.pack_state(x,C,e,src),ins.probe_coordinates(dsT)

def m3_read(dz,ds):
    x,C,e,src=ins.unpack_state(dz)
    TT=ins.structure_tensor(ds)
    # boundary k=0 has n=x,t=y and normalized shear equals global basis[2].
    sc=ins.probe_coordinates(TT)[3:6]
    return torch.stack([x[1,0],x[1,1],C[0],e[1],sc[0],sc[1],sc[2]])

L=torch.zeros((7,7),dtype=DTYPE)
for col in range(7):
    a=torch.zeros(7,dtype=DTYPE); a[col]=1.0
    dz,ds=m3_full(a)
    _,dg=torch.autograd.functional.jvp(lambda zz,ss: local_credit(zz,ss),(z0,s0),(dz,ds),create_graph=False,strict=False)
    _,_,de,_=ins.unpack_state(dz)
    sdot=torch.empty_like(ds)
    for i in range(7):
        sl=slice(3*i,3*i+3)
        sdot[sl]=mu*(phi*dg[sl]+phip*de[i]*base[sl])
    zdot=j0.F_z@dz+j0.F_S@ds+Q@sdot
    L[:,col]=m3_read(zdot,sdot)
ev=torch.linalg.eigvals(L)
print('m3_L=',L.tolist(),flush=True)
print('m3_eigs=',[(float(v.real),float(v.imag)) for v in ev],flush=True)
print('m3_max_real=',float(ev.real.max()),flush=True)

# Physical m=3 R/T structure block: persistent H carries the same local
# principal debit QH.  This is the legal tangent from THEORY §29.2.
Hs_rt=[make_dir(3,'radial'),make_dir(3,'tangent')]
Kphys=torch.zeros((2,2),dtype=DTYPE)
for j,H in enumerate(Hs_rt):
    dz=Q@H
    _,dg=torch.autograd.functional.jvp(
        lambda zz,ss: local_credit(zz,ss),(z0,s0),(dz,H),
        create_graph=False,strict=False)
    for i,O in enumerate(Hs_rt):
        Kphys[i,j]=torch.dot(O,dg)/torch.dot(O,O)
gR=float(base[3]); gT=float(base[4])
# At boundary k=0 both R,T have trace +1, hence debit de=-4 per unit amplitude.
Bphys=0.01*(0.5*Kphys + 0.25*torch.tensor([[gR,gR],[gT,gT]],dtype=DTYPE)*(-4.0))
print('m3_Kphys_RT=',Kphys.tolist(),flush=True)
print('m3_Bphys_RT=',Bphys.tolist(),flush=True)
print('m3_Bphys_sym_eigs=',torch.linalg.eigvalsh(0.5*(Bphys+Bphys.T)).tolist(),flush=True)
