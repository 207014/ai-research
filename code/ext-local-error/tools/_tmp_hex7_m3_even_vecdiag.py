from __future__ import annotations
# Diagnostic only. Vectorized hyper-dual evaluation of canonical nonstationary
# t->0+ HEX7 m=3 reflection-even lifetime-credit feedback.
import sys, math
from pathlib import Path
import numpy as np, torch
from scipy.linalg import expm
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0,str(ROOT))
from brain3.hex7_fixture import build_hex7_fixture
from brain3.mixed_response import MixedResponseInspector
DTYPE=torch.float64

def add(a,b): return a+b
def neg(a): return -a
def mul(a,b):
    o=np.empty_like(a)
    o[...,0]=a[...,0]*b[...,0]
    o[...,1]=a[...,1]*b[...,0]+a[...,0]*b[...,1]
    o[...,2]=a[...,2]*b[...,0]+a[...,0]*b[...,2]
    o[...,3]=a[...,3]*b[...,0]+a[...,0]*b[...,3]+a[...,1]*b[...,2]+a[...,2]*b[...,1]
    return o
def inv(a):
    o=np.empty_like(a); q=1.0/a[...,0]
    o[...,0]=q; o[...,1]=-a[...,1]*q*q; o[...,2]=-a[...,2]*q*q
    o[...,3]=2*a[...,1]*a[...,2]*q**3-a[...,3]*q*q
    return o
def div(a,b): return mul(a,inv(b))
def const(x,K):
    o=np.zeros((K,4),float); o[:,0]=x; return o
def variable(base,e,d,K):
    o=np.zeros((K,4),float); o[:,0]=base; o[:,1]=e; o[:,2]=d; return o
def sqrt1(a):
    o=np.empty_like(a); o[:,0]=1.; o[:,1]=a[:,1]/2; o[:,2]=a[:,2]/2; o[:,3]=a[:,3]/2-a[:,1]*a[:,2]/4; return o
def phi(a,K): return div(a,add(a,const(1.,K)))
def kernel(s,K):
    u=add(const(1.,K),-s/(1.25**2)); return mul(u,u)
def dotv(a,b,K):
    o=const(0.,K)
    for c in range(len(a)): o=add(o,mul(a[c],b[c]))
    return o

bw,bf=build_hex7_fixture(dtype=DTYPE); ins=MixedResponseInspector(bw,bf)
z0=ins.base_state.detach(); s0=ins.base_structure_coordinates.detach(); j0=ins.first_jacobians(z0,s0); Q=ins.initial_debit_matrix().detach().numpy()
nx,ny=14,14; pos=bw.positions.detach().numpy(); env=bf.positions.detach().numpy(); cut2=1.25**2
Ax=j0.F_z[:nx,:nx].detach().numpy(); M=j0.F_z[nx:,nx:].detach().numpy()
T=np.zeros((ny,nx,ny))
for q in range(ny):
    y=torch.zeros(ny,dtype=DTYPE); y[q]=1.; z=ins.pack_state(bw.positions,y[:6],y[6:13],y[13]); jq=ins.first_jacobians(z,s0)
    T[:,:,q]=jq.F_z[nx:,:nx].detach().numpy()
mat=[(i,k) for i in range(7) for k in range(i+1,7) if np.sum((pos[i]-pos[k])**2)<cut2-1e-12]
em=[(a,i) for a in range(6) for i in range(7) if np.sum((env[a]-pos[i])**2)<cut2-1e-12]
yinit=np.r_[np.full(6,.25),np.ones(7),2.]
def tcoord(A):
    o=np.zeros(21)
    for i in range(7): o[3*i]=A[i,0,0]; o[3*i+1]=A[i,1,1]; o[3*i+2]=math.sqrt(2)*A[i,0,1]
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
    v=np.zeros(28); x=v[:14].reshape(7,2); e=v[20:27]
    for k in range(6):
        th=k*math.pi/3; sg=(-1.)**k; n=np.array([math.cos(th),math.sin(th)])
        if kind=='uR': x[1+k]=sg*n
        else: e[1+k]=sg
    return v
F0=[fast('uR'),fast('eB')]
# batch maps eight (Y_j, local P_p) pairs
K=8; ji=np.repeat(np.arange(4),2); pi=np.tile(np.arange(2),4)
HH=np.stack([Hs[j-2] if j>=2 else np.zeros((7,2,2)) for j in ji])
PP=np.stack([Ps[p] for p in pi])
def batch_mixed(y,Y,X):
    # Y [4,28], X [2,28] -> [4,2,28]
    Ppos=np.zeros((7,2,K,4)); YY=np.zeros((ny,K,4)); TT=np.zeros((7,2,2,K,4))
    for i in range(7):
        for c in range(2): Ppos[i,c]=variable(pos[i,c],Y[ji,2*i+c],X[pi,2*i+c],K)
    for r in range(ny): YY[r]=variable(y[r],Y[ji,nx+r],X[pi,nx+r],K)
    for i in range(7):
        for a in range(2):
            for b in range(2): TT[i,a,b]=variable(0.,HH[:,i,a,b],PP[:,i,a,b],K)
    C=YY[:6]; e=YY[6:13]; force=np.zeros((7,2,K,4)); active=[]
    for i,k in mat:
        dx=[Ppos[k,c]-Ppos[i,c] for c in range(2)]; s=dotv(dx,dx,K); r=sqrt1(s); n=[div(dx[c],r) for c in range(2)]; W=kernel(s,K)
        def proj(i0):
            o=const(0.,K)
            for a in range(2):
                for b in range(2): o=add(o,mul(mul(n[a],TT[i0,a,b]),n[b]))
            return o
        ai=mul(mul(phi(e[i],K),W),proj(i)); ak=mul(mul(phi(e[k],K),W),proj(k)); amp=ai+ak
        for c in range(2):
            pair=96.*mul(r-const(1.,K),n[c])+mul(amp,n[c]); force[i,c]+=pair; force[k,c]-=pair
        active.append((i,k,n,ai,ak))
    er=np.zeros((6,K,4)); me=np.zeros((7,K,4))
    for a,i in em:
        d=[const(env[a,c],K)-Ppos[i,c] for c in range(2)]; fl=.75*.25*mul(kernel(dotv(d,d,K),K),4.*C[a]-e[i]); er[a]-=fl; me[i]+=fl
    mi=np.zeros((7,K,4))
    for i,k in mat:
        d=[Ppos[i,c]-Ppos[k,c] for c in range(2)]; fl=.5*mul(kernel(dotv(d,d,K),K),e[i]-e[k]); mi[i]-=fl; mi[k]+=fl
    work=np.zeros((7,K,4))
    for i,k,n,ai,ak in active:
        rd=dotv(n,[force[k,c]-force[i,c] for c in range(2)],K); work[i]+=mul(ai,rd); work[k]+=mul(ak,rd)
    out=np.zeros((K,28))
    for i in range(7):
        out[:,2*i]=force[i,0,:,3]; out[:,2*i+1]=force[i,1,:,3]
    for a in range(6): out[:,14+a]=er[a,:,3]
    for i in range(7):
        tr=TT[i,0,0]+TT[i,1,1]; maint=.1*mul(phi(e[i],K),tr)
        out[:,20+i]=(me[i]+mi[i]+work[i]-maint)[:,3]
    return out.reshape(4,2,28)
def AA(y):
    A=np.zeros((28,28)); A[:nx,:nx]=Ax; A[nx:,nx:]=M; A[nx:,:nx]=np.tensordot(T,y,axes=(2,0)); return A
def phib(y): return y[7]/(y[7]+1.)
Y=np.stack(F0+[np.zeros(28),np.zeros(28)]); X0=np.stack([Q@p for p in Pc]); X=X0.copy(); Z=np.zeros((4,2,28))
y=yinit.copy(); Ib=np.zeros(2); Im=np.zeros((4,2)); owner=21
h=.01; steps=900; EM=expm(M*h); EMh=expm(M*(h/2)); eye=np.eye(28)
for nstep in range(steps):
    tm=(nstep+.5)*h; ym=EMh@y; A=AA(ym); scale=phib(ym)/.5
    Km=eye-(h/2)*A; Kp=eye+(h/2)*A
    BY=np.stack([np.zeros(28),np.zeros(28),scale*BH[0],scale*BH[1]])
    BX=np.stack([scale*BP[0],scale*BP[1]])
    Yn=np.linalg.solve(Km,(Kp@Y.T+h*BY.T)).T
    Xn=np.linalg.solve(Km,(Kp@X.T+h*BX.T)).T
    Ymid=.5*(Y+Yn); Xmid=.5*(X+Xn)
    fm=batch_mixed(ym,Ymid,Xmid)
    Zn=np.linalg.solve(Km,(np.einsum('ab,jpb->ajp',Kp,Z)+h*np.transpose(fm,(2,0,1))).reshape(28,8)).reshape(28,4,2).transpose(1,2,0)
    Zmid=.5*(Z+Zn); w=math.exp(-tm)
    Ib += h*w*Xmid[:,owner]; Im += h*w*Zmid[:,:,owner]
    y=EM@y; Y=Yn; X=Xn; Z=Zn
    if nstep+1 in (10,25,50,100,200,300,500,700,900):
        print('trace', (nstep+1)*h, 'z_e', float(Z[2,0,owner]), 'cum', float(Im[2,0]), flush=True)
g=-X0[:,owner]+Ib; DG=Im.T
print('steps',steps,'g',g.tolist(),'DG',DG.tolist(),flush=True)
# canonical right-limit even block [uR,eB,R,T]
C=.005*DG; C[:,1]+=.0025*g
HC=np.stack(Hc,axis=1); Fz=j0.F_z.detach().numpy(); FS=j0.F_S.detach().numpy()
def read(v): return np.array([v[:14].reshape(7,2)[1,0],v[20:27][1]])
L=np.zeros((4,4))
for c in range(4):
    dz=F0[c] if c<2 else np.zeros(28); ds=Hc[c-2] if c>=2 else np.zeros(21); sd=C[:,c]; zd=Fz@dz+FS@ds+Q@(HC@sd); L[:2,c]=read(zd); L[2:,c]=sd
ev,vec=np.linalg.eig(L); k=np.argmax(ev.real)
print('L',L.tolist(),flush=True); print('eigs',[(float(x.real),float(x.imag)) for x in ev],flush=True)
print('max',float(ev[k].real),'struct',vec[2:,k].tolist(),'mechanical_R',float(abs(vec[2,k])),flush=True)
