from __future__ import annotations
import sys
import numpy as np
from scipy.integrate import solve_ivp
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0,str(ROOT))
from tools._tmp_integrate_kappa3_exact_sectors import build
for m in range(4):
    d,rhs,init=build(m)
    nb,ny,nx,nu=4,2,len(d['xs']),1 if m in (1,2) else 0
    nz=len(d['zs']); zidx=nb+ny+nx+nu+nz-1
    ts=np.linspace(0,20,401)
    sol=solve_ivp(rhs,(0,20),init,t_eval=ts,rtol=2e-10,atol=2e-12,method='DOP853')
    z=sol.y[zidx]
    print(m,'minZ',float(z.min()),'maxZ',float(z.max()),'atmin',float(ts[z.argmin()]),'last',float(z[-1]),flush=True)
