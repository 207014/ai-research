from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
from scipy.integrate import solve_ivp
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0,str(ROOT))
from brain3.validated_kappa3 import *
from tools._tmp_integrate_kappa3_exact_sectors import build
m=0; h=1024; N=256
w=weight_integrals(N,h); s=initial_prefix_state(m); s=advance_prefix(s,m=m,steps=N,h_den=h,weights=w)
b=compile_block(m)
d,rhs,init=build(m)
sol=solve_ivp(rhs,(0,N/h),init,rtol=2e-11,atol=2e-13,method='DOP853')
truth=sol.y[:,-1][:-1]
print('dim',b.dim,'target',b.target_index)
for i,(sym,c,r,t) in enumerate(zip(b.variables,s.center,s.radius,truth,strict=True)):
 print(i,sym,'validated',c/SCALE,'rad',r/SCALE,'truth',float(t),'diff',c/SCALE-float(t))
print('I validated',s.integral.to_float_pair(),'truth',float(sol.y[-1,-1]))
