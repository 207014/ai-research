import numpy as np
W=r"C:\权重研究\psi_compiler_real\qwen4_35b_tensors"
down=np.load(f"{W}/blk_39_ffn_down_exps_weight.npy").astype(np.float64)
gate=np.load(f"{W}/blk_39_ffn_gate_exps_weight.npy").astype(np.float64)
up=np.load(f"{W}/blk_39_ffn_up_exps_weight.npy").astype(np.float64)
def silu(g): return np.maximum(g,0)*(1/(1+np.exp(-g)))
rng=np.random.RandomState(2)
X=rng.randn(30,2048); X=X/np.linalg.norm(X,axis=1,keepdims=True)*146.0
def transfer(e,Pin,Pout):
    d=down[e]; g=gate[e]; u=up[e]
    gl=g@Pin.T; ul=u@Pin.T; dl=Pout@d
    cs=[]
    for x in X:
        full=d@(silu(g@x)*(u@x))
        xl=Pin@x; yl=dl@(silu(gl@xl)*(ul@xl)); yb=Pout.T@yl
        cs.append(float(full@yb/(np.linalg.norm(full)*np.linalg.norm(yb)+1e-9)))
    return np.mean(cs)
print("专家 | [gate;up]组合输入基有效秩99% | 组合基转移cos | gate-only基cos")
for e in [235,17,98,148,222,244]:
    g=gate[e]; u=up[e]; d=down[e]
    gu=np.vstack([g,u])  # (1024,2048)
    _,sg,Vgu=np.linalg.svd(gu,full_matrices=False)
    cum=np.cumsum(sg**2)/np.sum(sg**2); r99=int(np.searchsorted(cum,0.99)+1)
    Pin=Vgu[:512]  # 组合输入基top512
    Ud,_,_=np.linalg.svd(d,full_matrices=False); Pout=Ud[:,:512].T
    _,_,Vg=np.linalg.svd(g,full_matrices=False); Ping=Vg[:512]
    c_comb=transfer(e,Pin,Pout); c_gate=transfer(e,Ping,Pout)
    print(f"{e:3d} | 组合秩99%={r99} | 组合基{c_comb:.3f} | gate-only{c_gate:.3f}")