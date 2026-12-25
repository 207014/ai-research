import numpy as np, glob, re
A=r"C:\权重研究\reverse_35b\activations"
files=glob.glob(A+"/*_l_last_*.f32")
bylayer={}
for f in files:
    m=re.search(r"_l_last_(\d+)\.f32",f)
    if not m: continue
    L=int(m.group(1)); a=np.fromfile(f,dtype=np.float32)
    if a.size%2048==0 and a.size>0: bylayer.setdefault(L,[]).append(a.reshape(-1,2048).astype(np.float64))
layers=sorted(bylayer)
print(f"可用层{len(layers)}: {layers[:5]}...{layers[-5:]}")
# 每层归一化堆叠(早层不被晚层大范数淹没)
allX=[]; layeridx=[]
for L in layers:
    X=np.vstack(bylayer[L]); Xn=X/(np.linalg.norm(X,axis=1,keepdims=True)+1e-9)
    allX.append(Xn); layeridx += [L]*len(Xn)
allX=np.vstack(allX); layeridx=np.array(layeridx)
_,s,Vt=np.linalg.svd(allX-allX.mean(0),full_matrices=False)
cum=np.cumsum(s**2)/np.sum(s**2)
print(f"全轨迹联合混合秩90%={int(np.searchsorted(cum,0.9)+1)} 99%={int(np.searchsorted(cum,0.99)+1)} 99.9%={int(np.searchsorted(cum,0.999)+1)}")
for r in [64,128,256,512]:
    P=Vt[:r].T  # (2048,r)
    recon=(allX@P)@P.T
    cos=np.sum(allX*recon,axis=1)/(np.linalg.norm(allX,axis=1)*np.linalg.norm(recon,axis=1)+1e-9)
    # 按层平均cos
    lc=[float(cos[layeridx==L].mean()) for L in layers]
    print(f"P秩{r}: 全轨迹cos均值{cos.mean():.4f} 早层(L<10){np.mean([c for L,c in zip(layers,lc) if L<10]):.3f} 中层{np.mean([c for L,c in zip(layers,lc) if 10<=L<30]):.3f} 晚层(L>=30){np.mean([c for L,c in zip(layers,lc) if L>=30]):.3f}")