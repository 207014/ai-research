import numpy as np, glob
W=r"C:\权重研究\psi_compiler_real\qwen4_35b_tensors"
down=np.load(f"{W}/blk_39_ffn_down_exps_weight.npy").astype(np.float64)
gate=np.load(f"{W}/blk_39_ffn_gate_exps_weight.npy").astype(np.float64)
up=np.load(f"{W}/blk_39_ffn_up_exps_weight.npy").astype(np.float64)
O=np.load(f"{W}/output_weight.npy").astype(np.float64)  # (vocab,2048)
def silu(g): return np.maximum(g,0)*(1/(1+np.exp(-g)))
def load(d):
    out=[]
    for f in sorted(glob.glob(d+"/**/*_l_last_39.f32",recursive=True)):
        a=np.fromfile(f,dtype=np.float32)
        if a.size%2048==0 and a.size>0: out.append(a.reshape(-1,2048).astype(np.float64))
    return np.vstack(out)
X=load(r"C:\权重研究\reverse_35b\activations_diverse")
# 行为对齐输出基:O.T@O主方向(logit相关)
G=O.T@O; ev,ec=np.linalg.eigh(G); PoutO=ec[:,-512:].T  # (512,2048) O主方向
print(f"多样{len(X)}样本 专家235 行为对齐投影对照")
e=235; g=gate[e]; u=up[e]; d=down[e]
gu=np.vstack([g,u]); _,_,Vgu=np.linalg.svd(gu,full_matrices=False); Pin=Vgu[:512]
gl=g@Pin.T; ul=u@Pin.T
for name,Pout in [("down列基",np.linalg.svd(d,full_matrices=False)[0][:,:512].T),("O行为基",PoutO)]:
    dl=Pout@d; cs=[]; tm=0; logitcos=[]
    for x in X:
        full=d@(silu(g@x)*(u@x)); xl=Pin@x
        yl=dl@(silu(gl@xl)*(ul@xl)); yb=Pout.T@yl
        cs.append(float(full@yb/(np.linalg.norm(full)*np.linalg.norm(yb)+1e-9)))
        lf=O@full; ll=O@yb
        logitcos.append(float(lf@ll/(np.linalg.norm(lf)*np.linalg.norm(ll)+1e-9)))
        tm+=(int(np.argmax(ll))==int(np.argmax(lf)))
    print(f"{name}: 方向cos{np.mean(cs):.4f} logit_cos{np.mean(logitcos):.4f} 行为token{tm}/{len(X)}={tm/len(X)*100:.0f}%",flush=True)