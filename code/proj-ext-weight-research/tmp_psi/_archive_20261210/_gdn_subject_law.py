import numpy as np, glob
A=r"C:\权重研究\reverse_35b\activations"
def load(name):
    fs=glob.glob(f"{A}/*_{name}_0.f32")
    if not fs: return None
    return np.fromfile(fs[0],dtype=np.float32).astype(np.float64)
q=load("q_conv"); k=load("k_conv"); v=load("v_conv")
print("q_conv",None if q is None else q.shape,"k_conv",None if k is None else k.shape)
if q is not None and k is not None:
    # GDN头维128, q/k (T, H*128)
    T=q.shape[0] if q.ndim==2 else q.size//2048
    print(f"T={T} q.size={q.size} k.size={k.size}")
    # 假设q/k (T,32头*128)=4096 或 (T,2048)
    for hd in [128,256]:
        if q.size%hd==0:
            H=q.size//T//hd if q.ndim==2 else q.size//hd//T
            break
    qm=q.reshape(T,-1); km=k.reshape(T,-1)
    qn=qm/(np.linalg.norm(qm,axis=1,keepdims=True)+1e-9); kn=km/(np.linalg.norm(km,axis=1,keepdims=True)+1e-9)
    att=qn@kn.T  # (T,T) q@k匹配
    np.set_printoptions(precision=2,suppress=True)
    print("q@k.T注意力pattern (行query列key):")
    print(att[:8,:8])
    # 每query attend的key位置(argmax)
    print("每query最匹配key位置:",att.argmax(1)[:12])