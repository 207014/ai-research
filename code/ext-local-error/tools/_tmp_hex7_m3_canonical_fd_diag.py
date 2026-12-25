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
from brain3.spatial_resource import SpatialResourceField

DTYPE=torch.float64
bw,bf=build_hex7_fixture(dtype=DTYPE)
scfg=bw.structure.cfg
rho=1.0

ring=bw.positions.detach().numpy()[1:]

def m3_fields(kind):
    dx=np.zeros((7,2)); dS=np.zeros((7,2,2)); de=np.zeros(7)
    for k in range(6):
        th=k*math.pi/3; sg=(-1.0)**k
        n=np.array([math.cos(th),math.sin(th)]); t=np.array([-math.sin(th),math.cos(th)])
        if kind=='uR': dx[1+k]=sg*n
        elif kind=='eB': de[1+k]=sg
        elif kind=='R': dS[1+k]=sg*np.outer(n,n)
        elif kind=='T': dS[1+k]=sg*np.outer(t,t)
    return dx,de,dS
DIR={k:m3_fields(k) for k in ('uR','eB','R','T')}

PROBE={
 'R':np.array([[1.,0.],[0.,0.]]),
 'T':np.array([[0.,0.],[0.,1.]]),
}

def make_objects(delta, amp=0.0, kind=None):
    pos=bw.positions.detach().numpy().copy(); pos[1:] *= (1.0-1e-8)
    S=d6_tensor_field(torch.tensor(delta,dtype=DTYPE),torch.tensor(delta,dtype=DTYPE),torch.tensor(delta,dtype=DTYPE)).detach().numpy()
    e=np.ones(7); e[0]-=8*delta; e[1:]-=8*delta
    if kind is not None:
        dx,de,dS=DIR[kind]; pos += amp*dx; e += amp*de; S += amp*dS
    return pos,e,S

def integrate_credit(delta,amp=0.0,kind=None,probe=None,probe_eps=2e-6,horizon=10.0):
    pos,e,S=make_objects(delta,amp,kind)
    P=np.zeros_like(S)
    if probe is not None:
        P[1]=probe_eps*PROBE[probe]
        e[1]-=float(scfg.kappa_s)*probe_eps
    z0=np.concatenate([pos.reshape(-1),bf.C.detach().numpy(),e,np.array([float(bf.source.item())]),np.array([0.0])])
    S_t=torch.tensor(S,dtype=DTYPE); P_t=torch.tensor(P,dtype=DTYPE)
    def rhs(t,y):
        pos_t=torch.tensor(y[:14].reshape(7,2),dtype=DTYPE)
        C_t=torch.tensor(y[14:20],dtype=DTYPE)
        e_t=torch.tensor(y[20:27],dtype=DTYPE)
        src_t=torch.tensor(y[27],dtype=DTYPE)
        w=MaterialWorld(pos_t,e_t,cohesive=bw.cohesive,cfg=bw.cfg,structure_cfg=scfg,structure=S_t)
        w.structure.P=P_t
        f=SpatialResourceField(bf.positions,bf.volumes,C_t,bf.G,source_inventory=src_t,source_weights=bf.source_weights,loss_weights=bf.loss_weights,cfg=bf.cfg)
        mech=w.mechanical_rates(); tr=w.spatial_resource_rates(f)
        F=np.concatenate([mech['velocity'].detach().numpy().reshape(-1),tr['environment_rate'].detach().numpy(),(tr['material_rate']+mech['resource_rate']).detach().numpy(),np.array([float(tr['source_rate'].item())])])
        h=float(w.operating_metabolic_surplus(f)['surplus'][1].item())
        return np.concatenate([F,np.array([math.exp(-t)*h])])
    sol=solve_ivp(rhs,(0,horizon),z0,rtol=3e-8,atol=3e-10,method='DOP853')
    return float(sol.y[-1,-1])

def credits(delta,amp=0.0,kind=None,peps=2e-6):
    base=integrate_credit(delta,amp,kind,None,peps)
    out=[]
    for p in ('R','T'):
        val=integrate_credit(delta,amp,kind,p,peps)
        out.append((val-base)/peps)
    return np.array(out)

def fast_columns(delta):
    pos,e,S=make_objects(delta)
    w=MaterialWorld(torch.tensor(pos,dtype=DTYPE),torch.tensor(e,dtype=DTYPE),cohesive=bw.cohesive,cfg=bw.cfg,structure_cfg=scfg,structure=torch.tensor(S,dtype=DTYPE))
    f=SpatialResourceField(bf.positions,bf.volumes,bf.C.detach().clone(),bf.G,source_inventory=bf.source.detach().clone(),source_weights=bf.source_weights,loss_weights=bf.loss_weights,cfg=bf.cfg)
    # direct finite Jacobian of current fast rate only, cheap and no lifetime nesting
    def rate(amp,kind):
        pp,ee,SS=make_objects(delta,amp,kind)
        ww=MaterialWorld(torch.tensor(pp,dtype=DTYPE),torch.tensor(ee,dtype=DTYPE),cohesive=bw.cohesive,cfg=bw.cfg,structure_cfg=scfg,structure=torch.tensor(SS,dtype=DTYPE))
        ff=SpatialResourceField(bf.positions,bf.volumes,bf.C.detach().clone(),bf.G,source_inventory=bf.source.detach().clone(),source_weights=bf.source_weights,loss_weights=bf.loss_weights,cfg=bf.cfg)
        m=ww.mechanical_rates(); tr=ww.spatial_resource_rates(ff)
        return np.array([float(m['velocity'][1,0]),float((tr['material_rate']+m['resource_rate'])[1])])
    return rate

def run(delta):
    peps=min(2e-6,delta/20)
    base=credits(delta,peps=peps)
    DG=np.zeros((2,4))
    for j,k in enumerate(('uR','eB','R','T')):
        eps=delta/8 if k in ('R','T') else 2e-5
        gp=credits(delta,+eps,k,peps); gm=credits(delta,-eps,k,peps)
        DG[:,j]=(gp-gm)/(2*eps)
    # current fast block by finite differences (uR,eB,R,T -> uRdot,eBdot)
    rate=fast_columns(delta); F=np.zeros((2,4))
    for j,k in enumerate(('uR','eB','R','T')):
        eps=delta/8 if k in ('R','T') else 2e-6
        F[:,j]=(rate(+eps,k)-rate(-eps,k))/(2*eps)
    mu=0.01; eB=1-8*delta; ph=eB/(eB+1); php=1/(eB+1)**2
    C=mu*ph*DG
    C[:,1]+=mu*php*base
    L=np.zeros((4,4)); L[:2]=F
    # structure principal debit modifies boundary resource rate: -4(Rdot+Tdot)
    L[1]-=4*(C[0]+C[1])
    L[2:]=C
    ev,vec=np.linalg.eig(L); idx=np.argmax(ev.real)
    print('delta',delta,'base',base.tolist())
    print('DG',DG.tolist())
    print('F',F.tolist())
    print('L',L.tolist())
    print('eig',[(float(x.real),float(x.imag)) for x in ev],'max',float(ev[idx].real),'struct',vec[2:,idx].tolist(),flush=True)

if __name__=='__main__':
    run(float(sys.argv[1]) if len(sys.argv)>1 else 1e-4)
