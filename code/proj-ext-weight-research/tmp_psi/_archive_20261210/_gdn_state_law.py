import numpy as np, glob
A=r"C:\权重研究\reverse_35b\activations"
def load(name):
    fs=glob.glob(f"{A}/*_{name}_0.f32")
    return np.fromfile(fs[0],dtype=np.float32).astype(np.float64) if fs else None
for nm in ["state_predelta","beta_sigmoid","a_softplus","conv_output"]:
    a=load(nm)
    print(f"{nm}: {None if a is None else a.shape} norm{0 if a is None else round(np.linalg.norm(a),2)}")
sp=load("state_predelta")
if sp is not None:
    # GDN态S (H,dk,dv) 或 (T,H,dk,dv); 看主语存储结构
    print(f"state_predelta size={sp.size} = {sp.size/128/128}×128×128 (H?)")
    H=sp.size//128//128
    S=sp.reshape(H,128,128)
    # 每头S秩(存储容量)
    for h in range(min(H,4)):
        s=np.linalg.svd(S[h],compute_uv=False); c=np.cumsum(s**2)/np.sum(s**2)
        print(f"头{h} S秩90%={int(np.searchsorted(c,0.9)+1)} 99%={int(np.searchsorted(c,0.99)+1)} norm{np.linalg.norm(S[h]):.2f}")