import numpy as np, glob
W=r"C:\权重研究\psi_compiler_real\qwen4_35b_tensors"
down=np.load(f"{W}/blk_39_ffn_down_exps_weight.npy").astype(np.float64)
gate=np.load(f"{W}/blk_39_ffn_gate_exps_weight.npy").astype(np.float64)
up=np.load(f"{W}/blk_39_ffn_up_exps_weight.npy").astype(np.float64)
def silu(g): return np.maximum(g,0)*(1/(1+np.exp(-g)))
def load(d):
    out=[]
    for f in sorted(glob.glob(d+"/**/*_l_last_39.f32",recursive=True)):
        a=np.fromfile(f,dtype=np.float32)
        if a.size%2048==0 and a.size>0: out.append(a.reshape(-1,2048).astype(np.float64))
    return np.vstack(out) if out else np.zeros((0,2048))
X=load(r"C:\权重研究\reverse_35b\activations_diverse")  # 多样8prompt真实残差(非拟合)
print(f"多样真实残差{len(X)}样本")
print("专家 | 权重自然基底([gate;up]SVD输入+down列输出)cos均值/最小 | 行为token匹配")
O=np.load(f"{W}/output_weight.npy").astype(np.float64)
for e in [235,17,98,148,222]:
    g=gate[e]; u=up[e]; d=down[e]
    gu=np.vstack([g,u]); _,_,Vgu=np.linalg.svd(gu,full_matrices=False); Pin=Vgu[:512]  # 权重导出输入基
    Ud,_,_=np.linalg.svd(d,full_matrices=False); Pout=Ud[:,:512].T  # 权重导出输出基
    gl=g@Pin.T; ul=u@Pin.T; dl=Pout@d
    cs=[]; tm=0
    for x in X:
        full=d@(silu(g@x)*(u@x))
        xl=Pin@x; yl=dl@(silu(gl@xl)*(ul@xl)); yb=Pout.T@yl
        cs.append(float(full@yb/(np.linalg.norm(full)*np.linalg.norm(yb)+1e-9)))
        tm+=(int(np.argmax(O@yb))==int(np.argmax(O@full)))
    print(f"{e:3d} | {np.mean(cs):.4f}/{np.min(cs):.4f} | {tm}/{len(X)}={tm/len(X)*100:.0f}%",flush=True)