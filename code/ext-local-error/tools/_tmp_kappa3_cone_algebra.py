from __future__ import annotations
import sys
from pathlib import Path
import sympy as sp
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0,str(ROOT))
import brain3.hex7_kappa3_sectors as D
signs={0:[-1,-1,-1,-1],1:[1,-1,-1,-1,-1],2:[-1,1,-1,-1],3:[-1,-1]}
zsigns={0:[1,1],1:[1,-1,1,1],2:[-1,1,1,1,1],3:[1,1,0,1]}
for m in range(4):
 d=D.full_fast_jet(m); x=sp.Matrix(d['xs']); F=sp.Matrix(d['Xdot']); A=F.jacobian(x); b=sp.simplify(F-A*x)
 s=signs[m]; S=sp.diag(*s); At=sp.simplify(S*A*S); bt=sp.simplify(S*b)
 print('\nX m',m)
 print('forcing',*[sp.factor(v) for v in bt])
 for i in range(A.rows):
  for j in range(A.cols):
   if i!=j and At[i,j]!=0: print('off',i,j,sp.factor(At[i,j]))
 q=d['q']; z=sp.Matrix(d['zs']); Z=sp.Matrix(d['Zdot']); Az=Z.jacobian(z); forc=sp.simplify(Z-Az*z)
 print('Z q',q,'A offdiag raw')
 for i in range(Az.rows):
  for j in range(Az.cols):
   if i!=j and Az[i,j]!=0: print('off',i,j,sp.factor(Az[i,j]))
 print('target forcing',sp.factor(forc[-1]))
