from __future__ import annotations
# Diagnostic only: canonical nonstationary t->0+ m=3 reflection-even block.
import sys, math
from dataclasses import dataclass
from pathlib import Path
import numpy as np, torch
from scipy.integrate import solve_ivp
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0,str(ROOT))
from brain3.hex7_fixture import build_hex7_fixture
from brain3.mixed_response import MixedResponseInspector
DTYPE=torch.float64
@dataclass
class J:
    b:float; e:float=0.; d:float=0.; ed:float=0.
    def __add__(self,o): o=jj(o); return J(self.b+o.b,self.e+o.e,self.d+o.d,self.ed+o.ed)
    __radd__=__add__
    def __neg__(self): return J(-self.b,-self.e,-self.d,-self.ed)
    def __sub__(self,o): return self+(-jj(o))
    def __rsub__(self,o): return jj(o)-self
    def __mul__(self,o):
        o=jj(o); return J(self.b*o.b,self.e*o.b+self.b*o.e,self.d*o.b+self.b*o.d,self.ed*o.b+self.b*o.ed+self.e*o.d+self.d*o.e)
    __rmul__=__mul__
    def inv(self):
        q=1/self.b; return J(q,-self.e*q*q,-self.d*q*q,2*self.e*self.d*q**3-self.ed*q*q)
    def __truediv__(self,o): return self*jj(o).inv()
    def __rtruediv__(self,o): return jj(o)/self
def jj(x): return x if isinstance(x,J) else J(float(x))
def dot(a,b): return sum((x*y for x,y in zip(a,b)),J(0.))
def sqrt1(x): return J(1.,x.e/2,x.d/2,x.ed/2-x.e*x.d/4)
def phi(x): return x/(x+1.)
def ker(s): u=1.-s/(1.25**2); return u*u
bw,bf=build_hex7_fixture(dtype=DTYPE); ins=MixedResponseInspector(bw,bf)
z0=ins.base_state.detach(); s0=ins.base_structure_coordinates.detach(); j0=ins.first_jacobians(z0,s0); Q=ins.initial_debit_matrix().detach().numpy()
nx,ny=14,14; pos=bw.positions.detach().numpy(); env=bf.positions.detach().numpy(); cut2=1.25**2
Ax=j0.F_z[:nx,:nx].detach().numpy(); M=j0.F_z[nx:,nx:].detach().numpy()
# A_yx(y)=sum_q y_q T_q exactly at zero structure/fixed geometry.
T=np.zeros((ny,nx,ny))
for q in range(ny):
    y=torch.zeros(ny,dtype=DTYPE); y[q]=1; z=ins.pack_state(bw.positions,y[:6],y[6:13],y[13]); jq=ins.first_jacobians(z,s0)
    T[:,:,q]=jq.F_z[nx:,:nx].detach().numpy()
mat=[]; em=[]
for i in range(7):
 for k in range(i+1,7):
  if np.sum((pos[i]-pos[k])**2)<cut2-1e-12: mat.append((i,k))
for a in range(6):
 for i in range(7):
  if np.sum((env[a]-pos[i])**2)<cut2-1e-12: em.append((a,i))
y0=np.r_[np.full(6,.25),np.ones(7),2.]
def tcoord(TT):
 o=np.zeros(21)
 for i in range(7): o[3*i]=TT[i,0,0]; o[3*i+1]=TT[i,1,1]; o[3*i+2]=math.sqrt(2)*TT[i,0,1]
 return o
def H(kind):
 A=np.zeros((7,2,2))
 for k in range(6):
  th=k*math.pi/3; sg=(-1.)**k; n=np.array([math.cos(th),math.sin(th)]); t=np.array([-math.sin(th),math.cos(th)])
  A[1+k]=sg*(np.outer(n,n) if kind=='R' else np.outer(t,t))
 return A
Hs=[H('R'),H('T')]; Hc=[tcoord(x) for x in Hs]
Ps=[]
for q in range(2):
 A=np.zeros((7,2,2)); A[1,q,q]=1.; Ps.append(A)
Pc=[tcoord(x) for x in Ps]
BH=[j0.F_S.detach().numpy()@x for x in Hc]; BP=[j0.F_P.detach().numpy()@x for x in Pc]
def fast(kind):
 v=np.zeros(28); xx=v[:14].reshape(7,2); ee=v[20:27]
 for k in range(6):
  th=k*math.pi/3; sg=(-1.)**k; n=np.array([math.cos(th),math.sin(th)])
  if kind=='uR': xx[1+k]=sg*n
  elif kind=='eB': ee[1+k]=sg
 return v
F0=[fast('uR'),fast('eB')]
def mixed(y,Y,X,HH,PP):
 p=[[J(pos[i,c],Y[2*i+c],X[2*i+c]) for c in range(2)] for i in range(7)]
 yy=[J(y[k],Y[nx+k],X[nx+k]) for k in range(ny)]; C=yy[:6]; e=yy[6:13]
 TT=[[[J(0,HH[i,a,b],PP[i,a,b]) for b in range(2)] for a in range(2)] for i in range(7)]
 f=[[J(0),J(0)] for _ in range(7)]; active=[]
 for i,k in mat:
  dx=[p[k][c]-p[i][c] for c in range(2)]; s=dot(dx,dx); r=sqrt1(s); n=[x/r for x in dx]; W=ker(s)
  pr=lambda U: sum((n[a]*U[a][b]*n[b] for a in range(2) for b in range(2)),J(0))
  ai=phi(e[i])*W*pr(TT[i]); ak=phi(e[k])*W*pr(TT[k]); pair=[96*(r-1)*n[c]+(ai+ak)*n[c] for c in range(2)]
  for c in range(2): f[i][c]=f[i][c]+pair[c]; f[k][c]=f[k][c]-pair[c]
  active.append((i,k,n,ai,ak))
 v=f; er=[J(0) for _ in range(6)]; me=[J(0) for _ in range(7)]
 for a,i in em:
  d=[J(env[a,c])-p[i][c] for c in range(2)]; fl=.75*.25*ker(dot(d,d))*(4*C[a]-e[i]); er[a]=er[a]-fl; me[i]=me[i]+fl
 mi=[J(0) for _ in range(7)]
 for i,k in mat:
  d=[p[i][c]-p[k][c] for c in range(2)]; fl=.5*ker(dot(d,d))*(e[i]-e[k]); mi[i]=mi[i]-fl; mi[k]=mi[k]+fl
 work=[J(0) for _ in range(7)]
 for i,k,n,ai,ak in active:
  rd=dot(n,[v[k][c]-v[i][c] for c in range(2)]); work[i]=work[i]+ai*rd; work[k]=work[k]+ak*rd
 out=[]
 for i in range(7): out += [v[i][0].ed,v[i][1].ed]
 out += [x.ed for x in er]
 for i in range(7):
  tr=TT[i][0][0]+TT[i][1][1]; out.append((me[i]+mi[i]+work[i]-.1*phi(e[i])*tr).ed)
 out += [0.]
 return np.array(out)
def A(y):
 o=np.zeros((28,28)); o[:nx,:nx]=Ax; o[nx:,nx:]=M; o[nx:,:nx]=np.tensordot(T,y,axes=(2,0)); return o
def phib(y): return y[7]/(y[7]+1)
# Y columns: uR,eB,R,T; X local probes R,T
Y0=np.stack(F0+[np.zeros(28),np.zeros(28)]); X0=np.stack([Q@p for p in Pc]); Z0=np.zeros((4,2,28))
def rhs(t,u):
 off=0; y=u[:ny]; off=ny; Y=u[off:off+112].reshape(4,28); off+=112; X=u[off:off+56].reshape(2,28); off+=56; Z=u[off:off+224].reshape(4,2,28); off+=224; Ib=u[off:off+2]; off+=2
 AA=A(y); scale=phib(y)/.5; yd=M@y
 Yd=np.empty_like(Y); Yd[0]=AA@Y[0]; Yd[1]=AA@Y[1]; Yd[2]=AA@Y[2]+scale*BH[0]; Yd[3]=AA@Y[3]+scale*BH[1]
 Xd=np.stack([AA@X[p]+scale*BP[p] for p in range(2)]); Zd=np.empty_like(Z)
 for j in range(4):
  HH=Hs[j-2] if j>=2 else np.zeros((7,2,2))
  for p in range(2): Zd[j,p]=AA@Z[j,p]+mixed(y,Y[j],X[p],HH,Ps[p])
 owner=21; w=math.exp(-t); Ibd=w*X[:,owner]; Imd=w*Z[:,:,owner]
 return np.r_[yd,Yd.ravel(),Xd.ravel(),Zd.ravel(),Ibd,Imd.ravel()]
u0=np.r_[y0,Y0.ravel(),X0.ravel(),Z0.ravel(),np.zeros(2),np.zeros(8)]
sol=solve_ivp(rhs,(0,9),u0,rtol=1e-7,atol=1e-9,method='DOP853')
f=sol.y[:,-1]; off=ny+112+56+224; Ib=f[off:off+2]; Im=f[off+2:off+10].reshape(4,2); g=-X0[:,21]+Ib; DG=Im.T
print('nfev',sol.nfev,'g',g.tolist(),'DG',DG.tolist(),flush=True)
# closed 4x4 [uR,eB,R,T]
mu=.01; C=.005*DG; C[:,1]+=.0025*g
HC=np.stack(Hc,axis=1); Fz=j0.F_z.detach().numpy(); FS=j0.F_S.detach().numpy()
def read(v): return np.array([v[:14].reshape(7,2)[1,0],v[20:27][1]])
L=np.zeros((4,4))
for c in range(4):
 dz=F0[c] if c<2 else np.zeros(28); ds=Hc[c-2] if c>=2 else np.zeros(21); sd=C[:,c]; zd=Fz@dz+FS@ds+Q@(HC@sd); L[:2,c]=read(zd); L[2:,c]=sd
ev,vec=np.linalg.eig(L); k=np.argmax(ev.real)
print('L',L.tolist(),'eigs',[(float(x.real),float(x.imag)) for x in ev],flush=True)
print('max',float(ev[k].real),'struct',vec[2:,k].tolist(),'mechR',float(abs(vec[2,k])),flush=True)
