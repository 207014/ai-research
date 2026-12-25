from __future__ import annotations
import sys
import numpy as np
from scipy.integrate import solve_ivp
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0,str(ROOT))
from tools._tmp_integrate_kappa3_exact_sectors import build
for m in range(4):
    d,rhs,init=build(m); n=len(init)-1
    ts=np.linspace(0,10,201)
    sol=solve_ivp(rhs,(0,10),init,t_eval=ts,rtol=2e-10,atol=2e-12,method='DOP853')
    names=['C','eC','eB','Sig','Y0','Y1']+[f'X{i}' for i in range(len(d['xs']))]
    if m in (1,2): names+=['U']
    names += [f'Z{i}' for i in range(len(d['zs']))]
    print('\nm',m)
    for i,name in enumerate(names):
        a=sol.y[i]
        print(name, float(a.min()), float(a.max()), 'last',float(a[-1]))
