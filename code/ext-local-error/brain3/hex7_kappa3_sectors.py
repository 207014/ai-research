from __future__ import annotations
import math, sys
from dataclasses import dataclass
from pathlib import Path
import sympy as sp
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0,str(ROOT))

q=sp.Rational; rt3=sp.sqrt(3); I=sp.I
C0,eC,eB,Sig=sp.symbols('C eC eB Sig', real=True)
BASE=(C0,eC,eB,Sig)
cut2=q(25,16); W1=q(81,625)

@dataclass
class J:
    b: object; e: object=0; d: object=0; ed: object=0
    def __post_init__(self):
        self.b=sp.sympify(self.b); self.e=sp.sympify(self.e); self.d=sp.sympify(self.d); self.ed=sp.sympify(self.ed)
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
        ib=1/self.b
        return J(ib,-self.e*ib**2,-self.d*ib**2,2*self.e*self.d*ib**3-self.ed*ib**2)
    def __truediv__(self,o): return self*jj(o).inv()
    def __rtruediv__(self,o): return jj(o)/self

def jj(x): return x if isinstance(x,J) else J(x)
def dot(a,b): return sum((x*y for x,y in zip(a,b)),J(0))
def sqrt1(x):
    assert sp.simplify(x.b-1)==0
    return J(1,x.e/2,x.d/2,x.ed/2-x.e*x.d/4)
def phi(x): return x/(x+1)
def kern_s(s): return (1-s/cut2)*(1-s/cut2)

def matmul2(A,B):
    return [[sum((A[i][k]*B[k][j] for k in range(2)),J(0)) for j in range(2)] for i in range(2)]
def transpose(A): return [[A[j][i] for j in range(2)] for i in range(2)]
def proj(n,T): return sum((n[a]*T[a][b]*n[b] for a in range(2) for b in range(2)),J(0))

# Exact geometry.
center=(q(0),q(0)); ring=[(sp.cos(k*sp.pi/3),sp.sin(k*sp.pi/3)) for k in range(6)]
pos0=[center]+ring
env=[((ring[k][0]+ring[(k+1)%6][0])/2,(ring[k][1]+ring[(k+1)%6][1])/2) for k in range(6)]
def d2(a,b): return sp.expand((a[0]-b[0])**2+(a[1]-b[1])**2)
mat_edges=[(i,j) for i in range(7) for j in range(i+1,7) if bool(d2(pos0[i],pos0[j])<cut2)]
env_mat=[(a,i) for a in range(6) for i in range(7) if bool(d2(env[a],pos0[i])<cut2)]
env_edges=[(a,b) for a in range(6) for b in range(a+1,6) if bool(d2(env[a],env[b])<cut2)]
assert len(mat_edges)==12 and len(env_mat)==18 and len(env_edges)==6

def nvec(k): return sp.Matrix(ring[k])
def tvec(k):
    n=nvec(k); return sp.Matrix([-n[1],n[0]])
def outer(a,b): return [[a[i]*b[j] for j in range(2)] for i in range(2)]
def addT(A,B): return [[A[i][j]+B[i][j] for j in range(2)] for i in range(2)]
def scaleT(c,A): return [[c*A[i][j] for j in range(2)] for i in range(2)]
ZERO_T=[[sp.Integer(0),sp.Integer(0)],[sp.Integer(0),sp.Integer(0)]]

def H3_field():
    out=[ZERO_T]
    for k in range(6): out.append(scaleT((-1)**k,outer(nvec(k),nvec(k))))
    return out
H3=H3_field()

def Pm_field(m):
    out=[ZERO_T]
    for k in range(6): out.append(scaleT(sp.cos(m*k*sp.pi/3),outer(nvec(k),nvec(k))))
    return out

def Us_basis(m):
    # exact field [Omega_m,H3] with omega_k=sin(m theta_k), center=0.
    out=[ZERO_T]
    Jm=sp.Matrix([[0,-1],[1,0]])
    for k in range(6):
        H=sp.Matrix(H3[1+k]); Om=sp.sin(m*k*sp.pi/3)*Jm
        U=sp.simplify(Om*H-H*Om)
        out.append([[U[i,j] for j in range(2)] for i in range(2)])
    return out

# Reflection-even fast basis fields.
def fast_basis(m):
    out=[]
    if m==0:
        # boundary radial position; env scalar; center resource; boundary resource
        dx=[sp.Matrix([0,0])]+[nvec(k) for k in range(6)]; out.append(('uR',dx,[0]*6,[0]*7,0))
        out.append(('C', [sp.Matrix([0,0]) for _ in range(7)],[1]*6,[0]*7,0))
        out.append(('eC',[sp.Matrix([0,0]) for _ in range(7)],[0]*6,[1]+[0]*6,0))
        out.append(('eB',[sp.Matrix([0,0]) for _ in range(7)],[0]*6,[0]+[1]*6,0))
    elif m==1:
        dx=[sp.Matrix([1,0])]+[sp.Matrix([0,0]) for _ in range(6)]; out.append(('cx',dx,[0]*6,[0]*7,0))
        dx=[sp.Matrix([0,0])]+[sp.cos(k*sp.pi/3)*nvec(k) for k in range(6)]; out.append(('uR',dx,[0]*6,[0]*7,0))
        dx=[sp.Matrix([0,0])]+[sp.sin(k*sp.pi/3)*tvec(k) for k in range(6)]; out.append(('uT',dx,[0]*6,[0]*7,0))
        out.append(('C',[sp.Matrix([0,0]) for _ in range(7)],[sp.cos((k+q(1,2))*sp.pi/3) for k in range(6)],[0]*7,0))
        out.append(('eB',[sp.Matrix([0,0]) for _ in range(7)],[0]*6,[0]+[sp.cos(k*sp.pi/3) for k in range(6)],0))
    elif m==2:
        dx=[sp.Matrix([0,0])]+[sp.cos(2*k*sp.pi/3)*nvec(k) for k in range(6)]; out.append(('uR',dx,[0]*6,[0]*7,0))
        dx=[sp.Matrix([0,0])]+[sp.sin(2*k*sp.pi/3)*tvec(k) for k in range(6)]; out.append(('uT',dx,[0]*6,[0]*7,0))
        out.append(('C',[sp.Matrix([0,0]) for _ in range(7)],[sp.cos(2*(k+q(1,2))*sp.pi/3) for k in range(6)],[0]*7,0))
        out.append(('eB',[sp.Matrix([0,0]) for _ in range(7)],[0]*6,[0]+[sp.cos(2*k*sp.pi/3) for k in range(6)],0))
    elif m==3:
        dx=[sp.Matrix([0,0])]+[((-1)**k)*nvec(k) for k in range(6)]; out.append(('uR',dx,[0]*6,[0]*7,0))
        out.append(('eB',[sp.Matrix([0,0]) for _ in range(7)],[0]*6,[0]+[(-1)**k for k in range(6)],0))
    else: raise ValueError(m)
    return out

BASIS={m:fast_basis(m) for m in range(4)}

def combine_fast(m, syms):
    dx=[sp.Matrix([0,0]) for _ in range(7)]; C=[0]*6; e=[0]*7; src=0
    for a,(_,bx,bC,be,bs) in zip(syms,BASIS[m],strict=True):
        for i in range(7): dx[i]+=a*bx[i]
        C=[C[k]+a*bC[k] for k in range(6)]
        e=[e[k]+a*be[k] for k in range(7)]
        src+=a*bs
    return dx,C,e,src

def proj_fast(m, posv, Cv, ev, srcv):
    vals=[]
    for _,bx,bC,be,bs in BASIS[m]:
        num=0; den=0
        for i in range(7): num += bx[i].dot(posv[i]); den += bx[i].dot(bx[i])
        for k in range(6): num += bC[k]*Cv[k]; den += bC[k]*bC[k]
        for k in range(7): num += be[k]*ev[k]; den += be[k]*be[k]
        num += bs*srcv; den += bs*bs
        assert den!=0
        vals.append(sp.cancel(num/den))
    return vals

def proj_tensor(field,basis):
    num=0; den=0
    for i in range(7):
        for a in range(2):
            for b in range(2):
                num += basis[i][a][b]*field[i][a][b]
                den += basis[i][a][b]*basis[i][a][b]
    return sp.cancel(num/den), sp.simplify(den)

def full_fast_jet(m):
    qsec=(m+3)%6
    if qsec>3: qsec=6-qsec
    ys=sp.symbols('y0:2', real=True)
    xs=sp.symbols(f'x0:{len(BASIS[m])}', real=True)
    zs=sp.symbols(f'z0:{len(BASIS[qsec])}', real=True)
    usym=sp.symbols('u', real=True) if m in (1,2) else sp.Integer(0)
    Yx,YC,Ye,Ysrc=combine_fast(3,ys)
    Xx,XC,Xe,Xsrc=combine_fast(m,xs)
    Zx,ZC,Ze,Zsrc=combine_fast(qsec,zs)
    Ub=Us_basis(m) if m in (1,2) else [ZERO_T for _ in range(7)]
    Pm=Pm_field(m)
    # Build jet state.
    pos=[]
    for i in range(7):
        pos.append([J(pos0[i][c],Yx[i][c],Xx[i][c],Zx[i][c]) for c in range(2)])
    CC=[J(C0,YC[k],XC[k],ZC[k]) for k in range(6)]
    ee=[]
    for i in range(7):
        base=eC if i==0 else eB
        ee.append(J(base,Ye[i],Xe[i],Ze[i]))
    source=J(Sig,Ysrc,Xsrc,Zsrc)
    TT=[]
    for i in range(7):
        TT.append([[J(0,H3[i][a][b],Pm[i][a][b],usym*Ub[i][a][b]) for b in range(2)] for a in range(2)])
    # mechanics compression-side on 12 support edges.
    force=[ [J(0),J(0)] for _ in range(7) ]; active=[]
    for i,j in mat_edges:
        dd=[pos[j][c]-pos[i][c] for c in range(2)]; s=dot(dd,dd); r=sqrt1(s); n=[v/r for v in dd]
        grad=96*(r-1); W=kern_s(s)
        ai=phi(ee[i])*W*proj(n,TT[i]); aj=phi(ee[j])*W*proj(n,TT[j])
        pair=[grad*n[c]+(ai+aj)*n[c] for c in range(2)]
        for c in range(2): force[i][c]+=pair[c]; force[j][c]-=pair[c]
        active.append((i,j,n,ai,aj))
    vel=force
    # environment diffusion
    envr=[J(0) for _ in range(6)]
    for a,b in env_edges:
        flux=q(1,4)*(4*CC[a]-4*CC[b])
        envr[a]-=flux; envr[b]+=flux
    # env-material
    menv=[J(0) for _ in range(7)]
    for a,i in env_mat:
        dd=[J(env[a][c])-pos[i][c] for c in range(2)]; s=dot(dd,dd); W=kern_s(s)
        flux=q(3,16)*W*(4*CC[a]-ee[i])
        envr[a]-=flux; menv[i]+=flux
    # material diffusion
    mint=[J(0) for _ in range(7)]
    for i,j in mat_edges:
        dd=[pos[i][c]-pos[j][c] for c in range(2)]; W=kern_s(dot(dd,dd)); flux=q(1,2)*W*(ee[i]-ee[j])
        mint[i]-=flux; mint[j]+=flux
    # source/outflow
    for a in range(6): envr[a]+=source/q(48)-CC[a]/8
    source_dot=-source/8
    # active work / maintenance
    work=[J(0) for _ in range(7)]
    for i,j,n,ai,aj in active:
        rd=dot(n,[vel[j][c]-vel[i][c] for c in range(2)])
        work[i]+=ai*rd; work[j]+=aj*rd
    maint=[]
    for i in range(7): maint.append(q(1,10)*phi(ee[i])*(TT[i][0][0]+TT[i][1][1]))
    er=[menv[i]+mint[i]+work[i]-maint[i] for i in range(7)]
    # project first/mixed derivatives
    Ydot=proj_fast(3,[sp.Matrix([vel[i][c].e for c in range(2)]) for i in range(7)],[v.e for v in envr],[v.e for v in er],source_dot.e)
    Xdot=proj_fast(m,[sp.Matrix([vel[i][c].d for c in range(2)]) for i in range(7)],[v.d for v in envr],[v.d for v in er],source_dot.d)
    Zdot=proj_fast(qsec,[sp.Matrix([vel[i][c].ed for c in range(2)]) for i in range(7)],[v.ed for v in envr],[v.ed for v in er],source_dot.ed)
    # first-spin tangent generated by X velocity, then U_Sdot=[Omega_X,H3].
    Udot=None; spin_residual=[]
    if m in (1,2):
        omega=[]
        for ii in range(7):
            num=0; den=0
            for a,b in mat_edges:
                if ii not in (a,b): continue
                # orient from ii to the other endpoint.
                jjidx=b if ii==a else a
                d=sp.Matrix(pos0[jjidx])-sp.Matrix(pos0[ii])
                dv=sp.Matrix([vel[jjidx][c].d-vel[ii][c].d for c in range(2)])
                dp=sp.Matrix([-d[1],d[0]])
                num += W1*dp.dot(dv); den += W1*d.dot(d)
            omega.append(sp.cancel(num/den))
        Ufield=[ZERO_T]
        Jm=sp.Matrix([[0,-1],[1,0]])
        for k in range(6):
            Om=omega[1+k]*Jm; H=sp.Matrix(H3[1+k]); U=sp.expand(Om*H-H*Om)
            Ufield.append([[U[a,b] for b in range(2)] for a in range(2)])
        Udot,_=proj_tensor(Ufield,Ub)
        # residual against one-dimensional U basis
        for i in range(7):
            for a in range(2):
                for b in range(2): spin_residual.append(sp.simplify(Ufield[i][a][b]-Udot*Ub[i][a][b]))
    else:
        # verify probe-sector spin vanishes for m=0,3 radial fields.
        omega=[]
        for ii in range(7):
            num=0; den=0
            for a,b in mat_edges:
                if ii not in (a,b): continue
                jjidx=b if ii==a else a
                d=sp.Matrix(pos0[jjidx])-sp.Matrix(pos0[ii])
                dv=sp.Matrix([vel[jjidx][c].d-vel[ii][c].d for c in range(2)])
                dp=sp.Matrix([-d[1],d[0]])
                num += W1*dp.dot(dv); den += W1*d.dot(d)
            omega.append(sp.cancel(num/den))
        spin_residual=[sp.simplify(x) for x in omega]
    return {'m':m,'q':qsec,'ys':ys,'xs':xs,'zs':zs,'u':usym,'Ydot':Ydot,'Xdot':Xdot,'Zdot':Zdot,'Udot':Udot,'spin_residual':spin_residual}

def baseline_rate():
    # exact §36 with a=1,S=0
    kC=q(169,625); kB=q(441,625); w=q(81,625)
    JC=q(3,16)*kC*(4*C0-eC); JB=q(3,16)*kB*(4*C0-eB)
    return [sp.cancel(-JC-2*JB+Sig/48-C0/8),sp.cancel(6*JC-3*w*(eC-eB)),sp.cancel(2*JB+q(1,2)*w*(eC-eB)),sp.cancel(-Sig/8)]

if __name__=='__main__':
    print('BASE',baseline_rate())
    for m in range(4):
        print('DERIVING',m,flush=True)
        d=full_fast_jet(m)
        print('m',m,'q',d['q'],'Ydot',[sp.factor(x) for x in d['Ydot']])
        print('Xdot',[sp.factor(x) for x in d['Xdot']])
        print('Udot',None if d['Udot'] is None else sp.factor(d['Udot']))
        print('Zdot',[sp.factor(x) for x in d['Zdot']])
        print('spin_residual_nonzero',[x for x in d['spin_residual'] if x!=0])
