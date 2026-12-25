from __future__ import annotations
import sys, math
from pathlib import Path
import numpy as np
import sympy as sp
from scipy.integrate import solve_ivp
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0,str(ROOT))
import tools._tmp_derive_kappa3_sectors as D

B0=np.array([0.25,1.0,1.0,2.0],dtype=float)
base_expr=D.baseline_rate()
base_fun=sp.lambdify(D.BASE,base_expr,'numpy')

def build(m):
    d=D.full_fast_jet(m)
    vars=list(D.BASE)+list(d['ys'])+list(d['xs'])
    if m in (1,2): vars += [d['u']]
    vars += list(d['zs'])
    expr=list(base_expr)+list(d['Ydot'])+list(d['Xdot'])
    if m in (1,2): expr += [d['Udot']]
    expr += list(d['Zdot'])
    fun=sp.lambdify(vars,expr,'numpy')
    nb=4; ny=2; nx=len(d['xs']); nu=1 if m in (1,2) else 0; nz=len(d['zs'])
    def rhs(t,w):
        core=w[:-1]
        vals=np.asarray(fun(*core),dtype=float).reshape(-1)
        zstart=nb+ny+nx+nu
        zstate=core[zstart:zstart+nz]
        # eB coordinate in each q-sector is always the final fast coordinate.
        return np.concatenate([vals,[math.exp(-t)*zstate[-1]]])
    init=np.zeros(nb+ny+nx+nu+nz+1,dtype=float)
    init[:4]=B0
    # X probe principal: radial P_m has trace cos pattern -> eB amplitude -4.
    xstart=nb+ny
    init[xstart+nx-1]=-4.0
    return d,rhs,init

def main():
    horizons=[float(x) for x in sys.argv[1].split(',')] if len(sys.argv)>1 else [20.0]
    built=[build(m) for m in range(4)]
    for horizon in horizons:
        vals=[]
        for m,(d,rhs,init) in enumerate(built):
            sol=solve_ivp(rhs,(0,horizon),init,rtol=2e-10,atol=2e-12,method='DOP853')
            K=float(sol.y[-1,-1]); vals.append(K)
            print('horizon',horizon,'m',m,'K',K,'nfev',sol.nfev,flush=True)
        kap=vals[0]/6+vals[1]/3+vals[2]/3+vals[3]/6
        print('horizon',horizon,'K',vals,'kappa3',kap,flush=True)
if __name__=='__main__': main()
