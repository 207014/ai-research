# 正路递归MoE(时间换容量):top-8专家逐个应用各用专属自然基底全保真,累加vs真实MoE.验递归破公共基底容量限
import numpy as np, glob, time
t0=time.time()
W=r"C:\权重研究\psi_compiler_real\qwen4_35b_tensors"
down=np.load(f"{W}/blk_39_ffn_down_exps_weight.npy").astype(np.float64)
gate=np.load(f"{W}/blk_39_ffn_gate_exps_weight.npy").astype(np.float64)
up=np.load(f"{W}/blk_39_ffn_up_exps_weight.npy").astype(np.float64)
gi=np.load(f"{W}/blk_39_ffn_gate_inp_weight.npy").astype(np.float64)
def silu(g): return np.maximum(g,0)*(1/(1+np.exp(-np.clip(g,-30,30))))
X=[]
for d in [r"C:\权重研究\reverse_35b\activations_diverse2",r"D:\权重研究_dump\old_activations_archive\activations_diverse"]:  # diverse已移D(49号§5.3)
    for f in sorted(glob.glob(d+"/**/*_l_last_*.f32",recursive=True)):
        if "__reshaped_" in f: continue
        a=np.fromfile(f,dtype=np.float32)
        if a.size%2048==0 and a.size>0: X.append(a.reshape(-1,2048).astype(np.float64))
X=np.vstack(X)
if len(X)>400: X=X[np.random.RandomState(1).choice(len(X),400,replace=False)]
n=len(X); print(f"残差{n}样本",flush=True)
# 每专家专属自然基底(input-independent):[gate;up]组合SVD平衡保真(gate-only0.66丢up更差,组合0.88最佳)
basis={}
for e in range(256):
    gu=np.vstack([gate[e],up[e]]); _,_,Vgu=np.linalg.svd(gu,full_matrices=False); Pin=Vgu[:512]
    Ud,_,_=np.linalg.svd(down[e],full_matrices=False); Pout=Ud[:,:512].T
    basis[e]=(Pin, gate[e]@Pin.T, up[e]@Pin.T, Pout@down[e], Pout)
def real_moe(x):
    s=gi@x; idx=np.argsort(-s)[:8]; w=np.exp(s[idx]-s[idx].max()); w/=w.sum()
    out=np.zeros(2048)
    for wi,e in zip(w,idx): out+=wi*(down[e]@(silu(gate[e]@x)*(up[e]@x)))
    return out,out
def recursive_moe(x):
    # 递归:每专家用专属基底全保真计算,映回2048累加(时间换容量,每步全512输入)
    s=gi@x; idx=np.argsort(-s)[:8]; w=np.exp(s[idx]-s[idx].max()); w/=w.sum()
    out=np.zeros(2048)
    for wi,e in zip(w,idx):
        Pin,gl,ul,dl,Pout=basis[e]
        xl=Pin@x; yl=dl@(silu(gl@xl)*(ul@xl)); out+=wi*(Pout.T@yl)
    return out
cos=[]; 
for x in X:
    full,_=real_moe(x); rec=recursive_moe(x)
    cos.append(float(full@rec/(np.linalg.norm(full)*np.linalg.norm(rec)+1e-9)))
print(f"[递归MoE专属基底] cos均值{np.mean(cos):.4f}/min{np.min(cos):.4f} (对照公共静态基底0.37) {time.time()-t0:.1f}s",flush=True)
print("解读:递归每专家专属基底全保真→cos应≈单专家0.97水平,破公共基底容量限",flush=True)