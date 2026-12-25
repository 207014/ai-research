import numpy as np, glob
W=r"C:\权重研究\psi_compiler_real\qwen4_35b_tensors"; A=r"C:\权重研究\reverse_35b\activations"
down=np.load(f"{W}/blk_39_ffn_down_exps_weight.npy").astype(np.float64)
gate=np.load(f"{W}/blk_39_ffn_gate_exps_weight.npy").astype(np.float64)
up=np.load(f"{W}/blk_39_ffn_up_exps_weight.npy").astype(np.float64)
def silu(g): return np.maximum(g,0)*(1/(1+np.exp(-g)))
real=[]
for f in sorted(glob.glob(f"{A}/*_l_last_39.f32")):
    a=np.fromfile(f,dtype=np.float32)
    if a.size==8192: real.append(a.reshape(4,2048).astype(np.float64))
real=np.vstack(real)
rc=real-real.mean(0); _,_,Vr=np.linalg.svd(rc,full_matrices=False)
rb=Vr[:6]  # 真实残差6维流形基
e=235; g=gate[e]; u=up[e]; d=down[e]
gu=np.vstack([g,u])
# gate/up投影到rb正交补
gu_orth=gu-(gu@rb.T)@rb
_,_,Vgo=np.linalg.svd(gu_orth,full_matrices=False)
Pin=np.vstack([rb,Vgo[:506]])  # (512,2048)含真实流形
Ud,_,_=np.linalg.svd(d,full_matrices=False); Pout=Ud[:,:512].T
def fidelity(X):
    cs=[]
    for x in X:
        full=d@(silu(g@x)*(u@x))
        xl=Pin@x; yl=(Pout@d)@(silu((g@Pin.T)@xl)*((u@Pin.T)@xl)); yb=Pout.T@yl
        cs.append(float(full@yb/(np.linalg.norm(full)*np.linalg.norm(yb)+1e-9)))
    return np.mean(cs),np.min(cs)
cm,cmin=fidelity(real)
print(f"专家235 流形对齐投影 真实残差转移cos均值{cm:.4f} 最小{cmin:.4f}")
# 输入捕获保真
xc=np.mean([float(x@(Pin.T@(Pin@x))/(np.linalg.norm(x)*np.linalg.norm(Pin.T@(Pin@x))+1e-9)) for x in real])
print(f"真实残差输入捕获cos={xc:.4f} (1.0=全捕获)")
# 对照:不含流形的组合基
_,_,Vgu=np.linalg.svd(gu,full_matrices=False); Pin0=Vgu[:512]
def fid0(X):
    cs=[]
    for x in X:
        full=d@(silu(g@x)*(u@x)); xl=Pin0@x
        yl=(Pout@d)@(silu((g@Pin0.T)@xl)*((u@Pin0.T)@xl)); yb=Pout.T@yl
        cs.append(float(full@yb/(np.linalg.norm(full)*np.linalg.norm(yb)+1e-9)))
    return np.mean(cs)
print(f"对照组合基(不含流形)真实残差cos={fid0(real):.4f}")