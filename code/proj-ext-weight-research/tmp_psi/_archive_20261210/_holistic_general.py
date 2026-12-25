import numpy as np, glob, re
def load(d):
    bylayer={}
    for f in glob.glob(d+"/**/*_l_last_*.f32",recursive=True):
        m=re.search(r"_l_last_(\d+)\.f32",f)
        if not m or "__reshaped" in f: continue
        L=int(m.group(1)); a=np.fromfile(f,dtype=np.float32)
        if a.size%2048==0 and a.size>0: bylayer.setdefault(L,[]).append(a.reshape(-1,2048).astype(np.float64))
    return bylayer
fit=load(r"C:\权重研究\reverse_35b\activations_diverse")  # 多样8prompt拟合
test=load(r"C:\权重研究\reverse_35b\activations")  # 原4prompt测试
layers=sorted(set(fit)&set(test))
print(f"拟合{len(fit)}层 测试{len(test)}层 公共{len(layers)}层")
def stack(bylayer):
    X=[]; idx=[]
    for L in layers:
        x=np.vstack(bylayer[L]); xn=x/(np.linalg.norm(x,axis=1,keepdims=True)+1e-9)
        X.append(xn); idx+=[L]*len(xn)
    return np.vstack(X),np.array(idx)
Xf,idf=stack(fit); Xt,idt=stack(test)
_,_,Vt=np.linalg.svd(Xf-Xf.mean(0),full_matrices=False)
print(f"拟合全轨迹联合秩99%={int(np.searchsorted(np.cumsum(np.linalg.svd(Xf-Xf.mean(0),compute_uv=False)**2)/np.sum(np.linalg.svd(Xf-Xf.mean(0),compute_uv=False)**2),0.99)+1)}")
for r in [128,256,512]:
    P=Vt[:r].T
    def cos(X):
        rec=(X@P)@P.T; return np.sum(X*rec,axis=1)/(np.linalg.norm(X,axis=1)*np.linalg.norm(rec,axis=1)+1e-9)
    cf=cos(Xf); ct=cos(Xt)
    early=np.mean([ct[idt==L].mean() for L in layers if L<10]); late=np.mean([ct[idt==L].mean() for L in layers if L>=30])
    print(f"P{r}: 拟合内cos{cf.mean():.4f} | held-out多样cos{ct.mean():.4f} 早层{early:.3f} 晚层{late:.3f} 最小{ct.min():.3f}")