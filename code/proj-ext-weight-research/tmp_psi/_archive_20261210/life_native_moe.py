# life原生递归MoE:公共P_str轨迹对齐基,共享512残差递归应用专家(非每专家重投2048),测life原生cos
import numpy as np, glob, time
t0=time.time()
W=r"C:\权重研究\psi_compiler_real\qwen4_35b_tensors"
down=np.load(f"{W}/blk_39_ffn_down_exps_weight.npy").astype(np.float64)
gate=np.load(f"{W}/blk_39_ffn_gate_exps_weight.npy").astype(np.float64)
up=np.load(f"{W}/blk_39_ffn_up_exps_weight.npy").astype(np.float64)
gi=np.load(f"{W}/blk_39_ffn_gate_inp_weight.npy").astype(np.float64)
Pstr=np.load(r"C:\权重研究\transfer_35b_9b\procrustes_P_str.npy").astype(np.float64)  # (512,2048)轨迹对齐
def silu(g): return np.maximum(g,0)*(1/(1+np.exp(-np.clip(g,-30,30))))
X=[]
for d in [r"C:\权重研究\reverse_35b\activations_diverse2",r"C:\权重研究\reverse_35b\activations_diverse"]:
    for f in sorted(glob.glob(d+"/**/*_l_last_*.f32",recursive=True)):
        if "__reshaped_" in f: continue
        a=np.fromfile(f,dtype=np.float32)
        if a.size%2048==0 and a.size>0: X.append(a.reshape(-1,2048).astype(np.float64))
X=np.vstack(X)
if len(X)>400: X=X[np.random.RandomState(1).choice(len(X),400,replace=False)]
n=len(X); print(f"残差{n}",flush=True)
# 公共输入基:P_str轨迹对齐 vs 路由保留自然基 对照
_,_,Vgi=np.linalg.svd(gi,full_matrices=False); Qgi=Vgi[:256]
rows=[]
for e in [244,235,148,222,141,17,229,98]: rows+=[gate[e],up[e]]
Ue=np.vstack(rows); Uo=Ue-(Ue@Qgi.T)@Qgi; _,_,Vuo=np.linalg.svd(Uo,full_matrices=False)
Pin_nat=np.vstack([Qgi,Vuo[:256]])
def moe_real(x):
    s=gi@x; idx=np.argsort(-s)[:8]; w=np.exp(s[idx]-s[idx].max()); w/=w.sum()
    out=np.zeros(2048)
    for wi,e in zip(w,idx): out+=wi*(down[e]@(silu(gate[e]@x)*(up[e]@x)))
    return out
def moe_life(x,Pin,trans):
    xl=Pin@x; s=gi@x; idx=np.argsort(-s)[:8]; w=np.exp(s[idx]-s[idx].max()); w/=w.sum()
    out=np.zeros(2048)
    for wi,e in zip(w,idx):
        gl,ul,dl,Pout=trans[e]
        yl=dl@(silu(gl@xl)*(ul@xl)); out+=wi*(Pout.T@yl)
    return out
def build_trans(Pin):
    tr={}
    for e in range(256):
        Ud,_,_=np.linalg.svd(down[e],full_matrices=False); Pout=Ud[:,:512].T
        tr[e]=(gate[e]@Pin.T, up[e]@Pin.T, Pout@down[e], Pout)
    return tr
# 输出公共基
MO=np.stack([moe_real(x) for x in X]); _,_,Vm=np.linalg.svd(MO-MO.mean(0),full_matrices=False); Pout_m=Vm[:512]
for name,Pin in [("P_str轨迹对齐",Pstr),("路由保留自然基",Pin_nat)]:
    tr=build_trans(Pin); cos=[]
    for x in X:
        full=moe_real(x); yl=moe_life(x,Pin,tr)
        cos.append(float(full@yl/(np.linalg.norm(full)*np.linalg.norm(yl)+1e-9)))
    print(f"[{name}] life原生共享512递归 cos{np.mean(cos):.4f}/min{np.min(cos):.4f}",flush=True)
print(f"对照:递归harness每专家重投2048=0.88 / 公共静态0.37 {time.time()-t0:.1f}s",flush=True)