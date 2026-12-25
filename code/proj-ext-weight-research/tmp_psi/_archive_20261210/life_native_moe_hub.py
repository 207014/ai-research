# 杠杆:公共Pin用高频路由专家构建(捕获常路由专家输入子空间),测life原生cos能否升
import numpy as np, glob, time
t0=time.time()
W=r"C:\权重研究\psi_compiler_real\qwen4_35b_tensors"
down=np.load(f"{W}/blk_39_ffn_down_exps_weight.npy").astype(np.float64)
gate=np.load(f"{W}/blk_39_ffn_gate_exps_weight.npy").astype(np.float64)
up=np.load(f"{W}/blk_39_ffn_up_exps_weight.npy").astype(np.float64)
gi=np.load(f"{W}/blk_39_ffn_gate_inp_weight.npy").astype(np.float64)
def silu(g): return np.maximum(g,0)*(1/(1+np.exp(-np.clip(g,-30,30))))
X=[]
for d in [r"C:\权重研究\reverse_35b\activations_diverse2",r"C:\权重研究\reverse_35b\activations_diverse"]:
    for f in sorted(glob.glob(d+"/**/*_l_last_*.f32",recursive=True)):
        if "__reshaped_" in f: continue
        a=np.fromfile(f,dtype=np.float32)
        if a.size%2048==0 and a.size>0: X.append(a.reshape(-1,2048).astype(np.float64))
X=np.vstack(X)
if len(X)>400: X=X[np.random.RandomState(1).choice(len(X),400,replace=False)]
n=len(X)
# 统计高频路由专家
S=X@gi.T; top8=np.argsort(-S,axis=1)[:,:8]
freq=np.bincount(top8.ravel(),minlength=256); hot=np.argsort(-freq)
print(f"残差{n} 高频专家top16:{hot[:16].tolist()}",flush=True)
def moe_real(x):
    s=gi@x; idx=np.argsort(-s)[:8]; w=np.exp(s[idx]-s[idx].max()); w/=w.sum()
    out=np.zeros(2048)
    for wi,e in zip(w,idx): out+=wi*(down[e]@(silu(gate[e]@x)*(up[e]@x)))
    return out
MO=np.stack([moe_real(x) for x in X])
_,_,Vgi=np.linalg.svd(gi,full_matrices=False); Qgi=Vgi[:256]
def build_pin(nhot):
    rows=[]
    for e in hot[:nhot]: rows+=[gate[e],up[e]]
    Ue=np.vstack(rows); Uo=Ue-(Ue@Qgi.T)@Qgi; _,_,Vuo=np.linalg.svd(Uo,full_matrices=False)
    return np.vstack([Qgi,Vuo[:256]])
def build_trans(Pin):
    tr={}
    for e in range(256):
        Ud,_,_=np.linalg.svd(down[e],full_matrices=False); Pout=Ud[:,:512].T
        tr[e]=(gate[e]@Pin.T,up[e]@Pin.T,Pout@down[e],Pout)
    return tr
def moe_life(x,Pin,tr):
    xl=Pin@x; s=gi@x; idx=np.argsort(-s)[:8]; w=np.exp(s[idx]-s[idx].max()); w/=w.sum()
    out=np.zeros(2048)
    for wi,e in zip(w,idx):
        gl,ul,dl,Pout=tr[e]; out+=wi*(Pout.T@(dl@(silu(gl@xl)*(ul@xl))))
    return out
print("高频专家数 | life原生cos均值/min",flush=True)
for nhot in [8,16,32,64]:
    Pin=build_pin(nhot); tr=build_trans(Pin); cos=[]
    for x in X:
        full=moe_real(x); yl=moe_life(x,Pin,tr)
        cos.append(float(full@yl/(np.linalg.norm(full)*np.linalg.norm(yl)+1e-9)))
    print(f"{nhot:3d} | {np.mean(cos):.4f}/{np.min(cos):.4f} | {time.time()-t0:.1f}s",flush=True)
print("[高频专家公共Pin杠杆完成] 对照8代表0.46/递归harness0.88",flush=True)