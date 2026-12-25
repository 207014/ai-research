import numpy as np
W=r"C:\权重研究\psi_compiler_real\qwen4_35b_tensors"
Pstr=np.load(r"C:\权重研究\transfer_35b_9b\procrustes_P_str.npy").astype(np.float64)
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
print("专家 | P_str转移cos | 专家自然基底(gate行SVD输入+down列SVD输出)转移cos")
for e in [235,17,98,148,222,244]:
    g=gate[e]; d=down[e]
    _,_,Vg=np.linalg.svd(g,full_matrices=False); Pin=Vg[:512]  # gate行空间(512,2048)
    Ud,_,_=np.linalg.svd(d,full_matrices=False); Pout=Ud[:,:512].T  # down列空间(512,2048)
    c1=transfer(e,Pstr,Pstr); c2=transfer(e,Pin,Pout)
    print(f"{e:3d} | P_str{c1:.3f} | 自然基底{c2:.3f}")