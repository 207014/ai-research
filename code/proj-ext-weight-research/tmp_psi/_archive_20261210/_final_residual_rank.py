import numpy as np, glob
def load(d,layer):
    out=[]
    for f in sorted(glob.glob(d+f"/**/*_l_last_{layer}.f32",recursive=True)):
        a=np.fromfile(f,dtype=np.float32)
        if a.size==8192: out.append(a.reshape(4,2048).astype(np.float64))
    return out
div=r"C:\权重研究\reverse_35b\activations_diverse"; old=r"C:\权重研究\reverse_35b\activations"
for layer in [10,20,30,39,40]:
    A=load(div,layer)+load(old,layer)
    if not A: print(f"L{layer}无dump"); continue
    U=np.vstack(A); _,s,_=np.linalg.svd(U-U.mean(0),full_matrices=False)
    cum=np.cumsum(s**2)/np.sum(s**2)
    print(f"L{layer}最终残差 {len(A)}prompt{len(U)}样本 范数{np.linalg.norm(U,axis=1).mean():.1f} 混合秩90%={int(np.searchsorted(cum,0.9)+1)} 99%={int(np.searchsorted(cum,0.99)+1)} 99.9%={int(np.searchsorted(cum,0.999)+1)}")