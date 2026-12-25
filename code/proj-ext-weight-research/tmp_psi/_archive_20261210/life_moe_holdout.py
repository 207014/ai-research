# MoE转移held-out泛化验证:前8残差拟合输入/输出流形,后8测试. 破16样本过拟合caveat
import numpy as np, glob
W=r"C:\权重研究\psi_compiler_real\qwen4_35b_tensors"; A=r"C:\权重研究\reverse_35b\activations"
gi=np.load(f"{W}/blk_39_ffn_gate_inp_weight.npy").astype(np.float64)
down=np.load(f"{W}/blk_39_ffn_down_exps_weight.npy").astype(np.float64)
gate=np.load(f"{W}/blk_39_ffn_gate_exps_weight.npy").astype(np.float64)
up=np.load(f"{W}/blk_39_ffn_up_exps_weight.npy").astype(np.float64)
def silu(g): return np.maximum(g,0)*(1/(1+np.exp(-g)))
def softmax(x): e=np.exp(x-x.max()); return e/e.sum()
real=[]
for f in sorted(glob.glob(f"{A}/*_l_last_39.f32")):
    a=np.fromfile(f,dtype=np.float32)
    if a.size==8192: real.append(a.reshape(4,2048).astype(np.float64))
real=np.vstack(real)
fit=real[:8]; test=real[8:]
def moe_true(x):
    st=gi@x; top=np.argsort(-st)[:8]; wt=softmax(st[top]); to=np.zeros(2048)
    for k in range(8):
        et=top[k]; to+=wt[k]*(down[et]@(silu(gate[et]@x)*(up[et]@x)))
    return to
# 拟合流形(仅fit)
_,_,Vr=np.linalg.svd(fit,full_matrices=False); rb=Vr[:8]
gu_full=np.vstack([gi,gate[235],up[235]]); gu_orth=gu_full-(gu_full@rb.T)@rb; _,_,Vgo=np.linalg.svd(gu_orth,full_matrices=False)
Pin=np.vstack([rb,Vgo[:504]])
fo=np.array([moe_true(x) for x in fit]); _,_,Vo=np.linalg.svd(fo,full_matrices=False)
nv=min(512,len(Vo)); Pout=np.vstack([Vo[:nv],np.zeros((512-nv,2048))])
router_life=gi@Pin.T; W1=gate@Pin.T; W2=up@Pin.T; W3=np.einsum('ij,ejk->eik',Pout,down)
def transfer(x):
    xl=Pin@x; sl=router_life@xl; top=np.argsort(-sl)[:8]; wl=softmax(sl[top])
    lo=np.zeros(512)
    for k in range(8):
        el=top[k]; hl=silu(W1[el]@xl)*(W2[el]@xl); lo+=wl[k]*(W3[el]@hl)
    return Pout.T@lo
for name,data in [("拟合内",fit),("held-out",test)]:
    cs=[]; sm=0
    for x in data:
        yb=transfer(x); to=moe_true(x)
        cs.append(float(to@yb/(np.linalg.norm(to)*np.linalg.norm(yb)+1e-9)))
        sm+=(set(np.argsort(-(router_life@(Pin@x)))[:8])==set(np.argsort(-(gi@x))[:8]))
    print(f"[{name}] {len(data)}样本 MoE转移cos均值{np.mean(cs):.4f}最小{np.min(cs):.4f} top8选择{sm}/{len(data)}",flush=True)