from __future__ import annotations
import sys, math
from dataclasses import dataclass
from pathlib import Path
import numpy as np
import torch
from scipy.integrate import solve_ivp
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0,str(ROOT))
from brain3.hex7_fixture import build_hex7_fixture
from brain3.mixed_response import MixedResponseInspector
DTYPE=torch.float64

@dataclass
class J:
    b: float; e: float=0.0; d: float=0.0; ed: float=0.0
    def __add__(self,o):
        o=jj(o); return J(self.b+o.b,self.e+o.e,self.d+o.d,self.ed+o.ed)
    __radd__=__add__
    def __neg__(self): return J(-self.b,-self.e,-self.d,-self.ed)
    def __sub__(self,o): return self+(-jj(o))
    def __rsub__(self,o): return jj(o)-self
    def __mul__(self,o):
        o=jj(o); return J(self.b*o.b,self.e*o.b+self.b*o.e,self.d*o.b+self.b*o.d,self.ed*o.b+self.b*o.ed+self.e*o.d+self.d*o.e)
    __rmul__=__mul__
    def inv(self):
        ib=1.0/self.b; return J(ib,-self.e*ib*ib,-self.d*ib*ib,2*self.e*self.d*ib**3-self.ed*ib*ib)
    def __truediv__(self,o): return self*jj(o).inv()
    def __rtruediv__(self,o): return jj(o)/self
def jj(x): return x if isinstance(x,J) else J(float(x))
def jsqrt1(x): return J(1.0,x.e/2,x.d/2,x.ed/2-x.e*x.d/4)
def dot(a,b): return sum((x*y for x,y in zip(a,b)),J(0.0))
def phi(e): return e/(e+1.0)
def kern(s): return (1.0-s/(1.25**2))*(1.0-s/(1.25**2))

bw,bf=build_hex7_fixture(dtype=DTYPE); ins=MixedResponseInspector(bw,bf)
z0=ins.base_state.detach(); s0=ins.base_structure_coordinates.detach(); Qm=ins.initial_debit_matrix().detach().numpy()
j0=ins.first_jacobians(z0,s0,create_graph=False); nx=14; ny=14
Ax=j0.F_z[:nx,:nx].detach().numpy(); M=j0.F_z[nx:,nx:].detach().numpy(); pos=bw.positions.detach().numpy(); env=bf.positions.detach().numpy(); cutoff2=1.25**2
T=np.zeros((ny,nx,ny))
for q in range(ny):
    y=torch.zeros(ny,dtype=DTYPE); y[q]=1.0
    z=ins.pack_state(bw.positions, y[:6], y[6:13], y[13])
    jq=ins.first_jacobians(z,s0,create_graph=False)
    T[:,:,q]=jq.F_z[nx:,:nx].detach().numpy()
mat_edges=[(i,k) for i in range(7) for k in range(i+1,7) if np.sum((pos[i]-pos[k])**2)<cutoff2-1e-12]
env_mat=[(a,i) for a in range(6) for i in range(7) if np.sum((env[a]-pos[i])**2)<cutoff2-1e-12]
y_init=np.concatenate([np.full(6,0.25),np.ones(7),np.array([2.0])])

def glob(kind):
    H=np.zeros((7,2,2))
    for k in range(6):
        th=k*math.pi/3; sg=(-1.)**k; n=np.array([math.cos(th),math.sin(th)]); t=np.array([-math.sin(th),math.cos(th)])
        H[1+k]=sg*(np.outer(n,n) if kind=='R' else np.outer(t,t))
    return H
def loc(kind):
    P=np.zeros((7,2,2)); P[1]=np.diag([1.,0.]) if kind=='R' else np.diag([0.,1.]); return P
def coords(TT):
    o=np.zeros(21)
    for i in range(7): o[3*i:3*i+3]=[TT[i,0,0],TT[i,1,1],math.sqrt(2)*TT[i,0,1]]
    return o
Hs=[glob('R'),glob('T')]; Ps=[loc('R'),loc('T')]; Hc=[coords(h) for h in Hs]; Pc=[coords(p) for p in Ps]
BH0=[j0.F_S.detach().numpy()@h for h in Hc]; BP0=[j0.F_P.detach().numpy()@p for p in Pc]

def mixed_force(y,Y,X,H,P):
    pp=[[J(pos[i,c],Y[2*i+c],X[2*i+c]) for c in range(2)] for i in range(7)]
    yy=[J(y[k],Y[nx+k],X[nx+k]) for k in range(ny)]; C=yy[:6]; e=yy[6:13]
    TT=[[[J(0,H[i,a,b],P[i,a,b]) for b in range(2)] for a in range(2)] for i in range(7)]
    F=[[J(0),J(0)] for _ in range(7)]; acts=[]
    for i,k in mat_edges:
        dx=[pp[k][c]-pp[i][c] for c in range(2)]; s=dot(dx,dx); r=jsqrt1(s); n=[v/r for v in dx]; W=kern(s)
        proj=lambda Z: sum((n[a]*Z[a][b]*n[b] for a in range(2) for b in range(2)),J(0))
        ai=phi(e[i])*W*proj(TT[i]); ak=phi(e[k])*W*proj(TT[k]); grad=96*(r-1)
        pair=[(grad+ai+ak)*n[c] for c in range(2)]
        for c in range(2): F[i][c]=F[i][c]+pair[c]; F[k][c]=F[k][c]-pair[c]
        acts.append((i,k,n,ai,ak))
    envr=[J(0) for _ in range(6)]; menv=[J(0) for _ in range(7)]
    for a,i in env_mat:
        dd=[J(env[a,c])-pp[i][c] for c in range(2)]; W=kern(dot(dd,dd)); fl=.1875*W*(4*C[a]-e[i]); envr[a]-=fl; menv[i]+=fl
    mint=[J(0) for _ in range(7)]
    for i,k in mat_edges:
        dd=[pp[i][c]-pp[k][c] for c in range(2)]; fl=.5*kern(dot(dd,dd))*(e[i]-e[k]); mint[i]-=fl; mint[k]+=fl
    work=[J(0) for _ in range(7)]
    for i,k,n,ai,ak in acts:
        rd=dot(n,[F[k][c]-F[i][c] for c in range(2)]); work[i]+=ai*rd; work[k]+=ak*rd
    maint=[.1*phi(e[i])*(TT[i][0][0]+TT[i][1][1]) for i in range(7)]
    out=[]
    for i in range(7): out += [F[i][0].ed,F[i][1].ed]
    out += [v.ed for v in envr]
    out += [(menv[i]+mint[i]+work[i]-maint[i]).ed for i in range(7)]; out += [0.]
    return np.asarray(out)
def Aof(y):
    A=np.zeros((28,28)); A[:nx,:nx]=Ax; A[nx:,nx:]=M; A[nx:,:nx]=np.tensordot(T,y,axes=(2,0)); return A
def scale(y):
    eb=y[7]; return (eb/(eb+1.0))/.5

def fast_dir(kind):
    dz=np.zeros(28); X=dz[:14].reshape(7,2); C=dz[14:20]; e=dz[20:27]
    for k in range(6):
        sg=(-1.)**k; th=k*math.pi/3; n=np.array([math.cos(th),math.sin(th)])
        if kind=='uR': X[1+k]=sg*n
        elif kind=='C': C[k]=sg
        elif kind=='e': e[1+k]=sg
    return dz
fast_dirs=[fast_dir('uR'),fast_dir('C'),fast_dir('e')]
zeroH=np.zeros((7,2,2))
Y0=np.stack(fast_dirs+[Qm@h for h in Hc])
X0=np.stack([Qm@p for p in Pc]); Z0=np.zeros((5,2,28)); I0=np.zeros((5,2)); Ib0=np.zeros(2)
u0=np.concatenate([y_init,Y0.ravel(),X0.ravel(),Z0.ravel(),I0.ravel(),Ib0])
def rhs(t,u):
    off=0; y=u[:ny]; off+=ny; Y=u[off:off+140].reshape(5,28); off+=140; X=u[off:off+56].reshape(2,28); off+=56; Z=u[off:off+280].reshape(5,2,28); off+=280; I=u[off:off+10].reshape(5,2); off+=10; Ib=u[off:off+2]
    A=Aof(y); sc=scale(y); yd=M@y
    Yd=np.stack([A@Y[j] + (sc*BH0[j-3] if j>=3 else 0.0) for j in range(5)]); Xd=np.stack([A@X[p]+sc*BP0[p] for p in range(2)])
    Zd=np.empty_like(Z)
    for j in range(5):
        HH=Hs[j-3] if j>=3 else zeroH
        for p in range(2): Zd[j,p]=A@Z[j,p]+mixed_force(y,Y[j],X[p],HH,Ps[p])
    Id=math.exp(-t)*Z[:,:,21]
    Ibd=math.exp(-t)*X[:,21]
    return np.concatenate([yd,Yd.ravel(),Xd.ravel(),Zd.ravel(),Id.ravel(),Ibd])
sol=solve_ivp(rhs,(0,7),u0,rtol=5e-7,atol=5e-9,method='BDF')
uf=sol.y[:,-1]; I=uf[-12:-2].reshape(5,2); Ib=uf[-2:]
print('success',sol.success,'nfev',sol.nfev,'message',sol.message,flush=True)
g=-X0[:,21]+Ib
Jz=I[:3].T; Kphys=I[3:].T
K0=Kphys + 4.0*Jz[:,2:3]
print('g_RT_canonical_diag',g.tolist(),flush=True)
print('Jz_RT_by_uR_C_e',Jz.tolist(),flush=True)
print('Kphys_RT_canonical_diag',Kphys.tolist(),flush=True)
print('K0_RT_canonical_diag',K0.tolist(),flush=True)

# Assemble the exact m=3 reflection-even closed-loop coordinates
# (uR,C3,eB3,R3,T3) using the same principal matrix Q.
mu=.01; ph=.5; php=.25
Cfast=mu*ph*Jz
Cfast[:,2]+=mu*php*g
Cstruct=mu*ph*K0
Cclosed=np.concatenate([Cfast,Cstruct],axis=1)
Hmat=np.stack(Hc,axis=1)
def read_fast(v):
    xx=v[:14].reshape(7,2); cc=v[14:20]; ee=v[20:27]
    return np.array([xx[1,0],cc[0],ee[1]])
Fz=j0.F_z.detach().numpy(); FS=j0.F_S.detach().numpy()
L=np.zeros((5,5))
for col in range(5):
    dz=fast_dirs[col] if col<3 else np.zeros(28)
    ds=Hc[col-3] if col>=3 else np.zeros(21)
    sdot=Cclosed[:,col]
    zdot=Fz@dz+FS@ds+Qm@(Hmat@sdot)
    L[:3,col]=read_fast(zdot); L[3:,col]=sdot
ev,vec=np.linalg.eig(L); imax=int(np.argmax(ev.real))
print('m3_even_L_canonical_diag',L.tolist(),flush=True)
print('m3_even_eigs',[(float(x.real),float(x.imag)) for x in ev],flush=True)
print('m3_even_max_real',float(ev[imax].real),'eigvec',[(float(x.real),float(x.imag)) for x in vec[:,imax]],flush=True)
