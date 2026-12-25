import sympy as s
q=s.Rational; rt=s.sqrt(3)
# resource ordering env0..5, mat0..6, source
n=14; M=s.zeros(n,n)
# env ring exact geometry adjacency
for a in range(6):
 b=(a+1)%6
 if a<b or (a==5 and b==0):
  pass
# use set
for a,b in {(0,1),(1,2),(2,3),(3,4),(4,5),(0,5)}:
 G=q(1,4); va=q(1,4); vb=q(1,4)
 # flux = G*(Ca/va-Cb/vb)=Ca-Cb
 M[a,a]-=1; M[a,b]+=1;M[b,a]+=1;M[b,b]-=1
# exact env-mat support from hex geometry: env a sees center mat0 and ring a+1, ring next
Kc=q(169,625); Ke=q(441,625); ge=q(3,4); V=q(1,4)
for a in range(6):
 mats=[(0,Kc),(a+1,Ke),(((a+1)%6)+1,Ke)]
 for mi,K in mats:
  m=6+mi
  # F=ge*V*K*(4Ca-em)
  cC=ge*V*K*4; ce=-ge*V*K
  M[a,a]-=cC; M[a,m]-=ce
  M[m,a]+=cC; M[m,m]+=ce
# material diffusion on 12 edges K=81/625 gm=1/2
edges={(0,i) for i in range(1,7)}|{(i,1 if i==6 else i+1) if i<(1 if i==6 else i+1) else (1 if i==6 else i+1,i) for i in range(1,7)}
# normalize tuple set
edges={tuple(sorted(x)) for x in edges}
g=q(81,1250)
for i,j in edges:
 ii=6+i;jj=6+j
 M[ii,ii]-=g;M[ii,jj]+=g;M[jj,ii]+=g;M[jj,jj]-=g
# source/loss
for a in range(6): M[a,13]+=q(1,48); M[a,a]-=q(1,8)
M[13,13]-=q(1,8)
R=(s.eye(n)-M).inv()
E0=q(21,2); grad05=q(672,625); grad086=q(416,625)*rt; grad1=q(576,625)
# supports exact pair distances: env a-center sqrt3/2, env a-two ring .5
# D bound per target owner row a
for label,owner,tr,kF in [('Ctr',0,2,q(81,625)*s.sqrt(6)),('R',1,1,None),('T',1,1,None)]:
 a=list(R.row(6+owner)); L=[s.Integer(0)]*7
 for env in range(6):
  for mi,grad in [(0,grad086),(env+1,grad05),(((env+1)%6)+1,grad05)]:
   coeff=abs(a[6+mi]-a[env])*q(3,4)*q(1,4)*grad*4*E0
   L[mi]+=coeff
 for i,j in edges:
  coeff=abs(a[6+j]-a[6+i])*q(1,2)*grad1*E0
  L[i]+=coeff;L[j]+=coeff
 D=s.sqrt(sum(x*x for x in L))
 if label!='Ctr':
  # exact active-force vector using geometry
  pts=[(0,0),(1,0),(q(1,2),rt/2),(-q(1,2),rt/2),(-1,0),(-q(1,2),-rt/2),(q(1,2),-rt/2)]
  P=s.Matrix([[1,0],[0,0]]) if label=='R' else s.Matrix([[0,0],[0,1]])
  F=[s.Matrix([0,0]) for _ in range(7)]; owner_m=1; w=q(81,625)
  for i,j in edges:
   if owner_m not in (i,j): continue
   other=j if i==owner_m else i
   d=s.Matrix([pts[other][0]-pts[owner_m][0],pts[other][1]-pts[owner_m][1]])
   nn=d # length1
   amp=w*(nn.T*P*nn)[0]
   F[owner_m]+=amp*nn;F[other]-=amp*nn
  kF=s.sqrt(sum((v.dot(v) for v in F),s.Integer(0)))
 init=4*tr*(1-a[6+owner]);maint=q(1,10)*tr*a[6+owner]; geom=D*kF/q(82); lower=s.simplify(init-maint-geom)
 print(label,'a',float(a[6+owner]),'D',float(D),'kF',float(kF),'init',float(init),'maint',float(maint),'geom',float(geom),'lower',float(lower),'normalized',float(lower/(2 if label=='Ctr' else 1)))
 print('kF exact',s.simplify(kF))
