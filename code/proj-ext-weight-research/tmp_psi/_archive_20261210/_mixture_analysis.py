import numpy as np, glob
def load(d):
    out=[]
    for f in sorted(glob.glob(d+"/*_l_last_39.f32")):
        a=np.fromfile(f,dtype=np.float32)
        if a.size==8192: out.append(a.reshape(4,2048).astype(np.float64))
    return out
div=load(r"C:\权重研究\reverse_35b\activations_diverse")
old=load(r"C:\权重研究\reverse_35b\activations")
print(f"多样已dump {len(div)}prompt, 旧{len(old)}prompt")
if len(div)>=1:
    A=np.vstack(div[:1]); B=np.vstack(old)
    # 各自主子空间(top6)
    _,_,Va=np.linalg.svd(A-A.mean(0),full_matrices=False); Ua=Va[:6].T
    _,_,Vb=np.linalg.svd(B-B.mean(0),full_matrices=False); Ub=Vb[:6].T
    # 主角cos
    s=np.linalg.svd(Ua.T@Ub,compute_uv=False)
    print(f"prompt1 vs 旧4prompt 残差子空间主角cos={np.round(s,3)} (1=同子空间,0=正交不同)")
    # 并集秩
    U=np.vstack([A,B]); _,su,_=np.linalg.svd(U-U.mean(0),full_matrices=False)
    cum=np.cumsum(su**2)/np.sum(su**2)
    print(f"并集({len(U)}样本)混合秩90%={int(np.searchsorted(cum,0.9)+1)} 99%={int(np.searchsorted(cum,0.99)+1)}")
    # 各prompt内部秩
    for i,p in enumerate(div[:1]+old):
        _,sp,_=np.linalg.svd(p-p.mean(0),full_matrices=False); cp=np.cumsum(sp**2)/np.sum(sp**2)
        print(f"  prompt{i} 内部秩99%={int(np.searchsorted(cp,0.99)+1)}")