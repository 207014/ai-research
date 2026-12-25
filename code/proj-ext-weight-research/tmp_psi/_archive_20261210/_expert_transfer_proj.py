import numpy as np
W=r"C:\权重研究\psi_compiler_real\qwen4_35b_tensors"
P=np.load(r"C:\权重研究\transfer_35b_9b\procrustes_P_str.npy").astype(np.float64)  # (512,2048)行正交
down=np.load(f"{W}/blk_39_ffn_down_exps_weight.npy").astype(np.float64)
gate=np.load(f"{W}/blk_39_ffn_gate_exps_weight.npy").astype(np.float64)
up=np.load(f"{W}/blk_39_ffn_up_exps_weight.npy").astype(np.float64)
def silu(g): return np.maximum(g,0)*(1/(1+np.exp(-g)))
rng=np.random.RandomState(2)
X=rng.randn(30,2048); X=X/np.linalg.norm(X,axis=1,keepdims=True)*146.0
print("专家 | 投影lifeFFN回2048 cos | 输入投影保真cos | 输出在P空间能量占比")
for e in [235,17,98,148,222,244]:
    d=down[e]; g=gate[e]; u=up[e]
    gl=g@P.T; ul=u@P.T; dl=P@d  # life512 gate/up/down
    cs=[]; cx=[]; energy=[]
    for x in X:
        full=d@(silu(g@x)*(u@x))
        xl=P@x; yl=dl@(silu(gl@xl)*(ul@xl)); yb=P.T@yl
        cs.append(float(full@yb/(np.linalg.norm(full)*np.linalg.norm(yb)+1e-9)))
        cx.append(float(x@(P.T@xl)/(np.linalg.norm(x)*np.linalg.norm(P.T@xl)+1e-9)))
        energy.append(float(np.linalg.norm(P@full)/np.linalg.norm(full)))
    print(f"{e:3d} | FFN转移cos{np.mean(cs):.3f} | 输入投影cos{np.mean(cx):.3f} | 输出P空间能量{np.mean(energy):.3f}")