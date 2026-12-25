import numpy as np, glob
def load(d):
    out=[]
    for f in sorted(glob.glob(d+"/*_l_last_39.f32")):
        a=np.fromfile(f,dtype=np.float32)
        if a.size==8192: out.append(a.reshape(4,2048).astype(np.float64))
    return out
div=load(r"C:\权重研究\reverse_35b\activations_diverse"); old=load(r"C:\权重研究\reverse_35b\activations")
allp=div+old
print(f"可用{len(allp)}prompt(多样{len(div)}+旧{len(old)})")
print("累积prompt数 | 并集样本 | 混合秩90% | 99% | 99.9%")
for n in range(1,len(allp)+1):
    U=np.vstack(allp[:n]); _,s,_=np.linalg.svd(U-U.mean(0),full_matrices=False)
    cum=np.cumsum(s**2)/np.sum(s**2)
    r90=int(np.searchsorted(cum,0.9)+1); r99=int(np.searchsorted(cum,0.99)+1); r999=int(np.searchsorted(cum,0.999)+1)
    print(f"{n} | {len(U)} | {r90} | {r99} | {r999}")