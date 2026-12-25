# 混合流形MoE转移:训练随机长出=混合非干净低维. 扫rb维数量混合并集需多少维,held-out验泛化
import numpy as np, glob
W=r"C:\权重研究\psi_compiler_real\qwen4_35b_tensors"
gi=np.load(f"{W}/blk_39_ffn_gate_inp_weight.npy").astype(np.float64)
down=np.load(f"{W}/blk_39_ffn_down_exps_weight.npy").astype(np.float64)
gate=np.load(f"{W}/blk_39_ffn_gate_exps_weight.npy").astype(np.float64)
up=np.load(f"{W}/blk_39_ffn_up_exps_weight.npy").astype(np.float64)
def silu(g): return np.maximum(g,0)*(1/(1+np.exp(-g)))
def softmax(x): e=np.exp(x-x.max()); return e/e.sum()
def load(d):
    out=[]
    for f in sorted(glob.glob(d+"/**/*_l_last_39.f32",recursive=True)):
        a=np.fromfile(f,dtype=np.float32)
        if a.size==8192: out.append(a.reshape(4,2048).astype(np.float64))
    return out
div=load(r"C:\权重研究\reverse_35b\activations_diverse"); old=load(r"C:\权重研究\reverse_35b\activations")
print(f"多样残差{len(div)}prompt 旧{len(old)}prompt",flush=True)
if len(div)<6: print("多样残差不足6prompt,dump未完成?",flush=True); raise SystemExit
fit=np.vstack(div[:8]+old[:2]); test=np.vstack(div[8:]+old[2:])
def moe_true(x):
    st=gi@x; top=np.argsort(-st)[:8]; wt=softmax(st[top]); to=np.zeros(2048)
    for k in range(8):
        et=top[k]; to+=wt[k]*(down[et]@(silu(gate[et]@x)*(up[et]@x)))
    return to
# 混合流形真实秩
sf=np.linalg.svd(fit,compute_uv=False); cum=np.cumsum(sf**2)/np.sum(sf**2)
print(f"通用输入残差混合秩90%={int(np.searchsorted(cum,0.9)+1)} 99%={int(np.searchsorted(cum,0.99)+1)} 99.9%={int(np.searchsorted(cum,0.999)+1)}",flush=True)
fo=np.array([moe_true(x) for x in fit]); so=np.linalg.svd(fo,compute_uv=False); cumo=np.cumsum(so**2)/np.sum(so**2)
print(f"通用MoE输出混合秩90%={int(np.searchsorted(cumo,0.9)+1)} 99%={int(np.searchsorted(cumo,0.99)+1)} 99.9%={int(np.searchsorted(cumo,0.999)+1)}",flush=True)
_,_,Vr=np.linalg.svd(fit,full_matrices=False); _,_,Vo=np.linalg.svd(fo,full_matrices=False)
gu_full=np.vstack([gi,gate[235],up[235]])
def fit_test(rbd):
    rb=Vr[:rbd]; gu_orth=gu_full-(gu_full@rb.T)@rb; _,_,Vgo=np.linalg.svd(gu_orth,full_matrices=False)
    Pin=np.vstack([rb,Vgo[:512-rbd]])
    nv=min(512,len(Vo)); Pout=np.vstack([Vo[:nv],np.zeros((512-nv,2048))])
    rl=gi@Pin.T; W1=gate@Pin.T; W2=up@Pin.T; W3=np.einsum('ij,ejk->eik',Pout,down)
    def transfer(x):
        xl=Pin@x; sl=rl@xl; top=np.argsort(-sl)[:8]; wl=softmax(sl[top]); lo=np.zeros(512)
        for k in range(8):
            el=top[k]; hl=silu(W1[el]@xl)*(W2[el]@xl); lo+=wl[k]*(W3[el]@hl)
        return Pout.T@lo
    cs=[]; sm=0
    for x in test:
        yb=transfer(x); to=moe_true(x)
        cs.append(float(to@yb/(np.linalg.norm(to)*np.linalg.norm(yb)+1e-9)))
        sm+=(set(np.argsort(-(rl@(Pin@x)))[:8])==set(np.argsort(-(gi@x))[:8]))
    return np.mean(cs),np.min(cs),sm
print("rb维数 | held-out cos均值/最小 | top8选择(共%d)"%len(test),flush=True)
for rbd in [16,32,64,128,256]:
    cm,cmin,sm=fit_test(rbd)
    print(f"rb{rbd:3d} | {cm:.4f}/{cmin:.4f} | {sm}/{len(test)}={sm/len(test)*100:.0f}%",flush=True)