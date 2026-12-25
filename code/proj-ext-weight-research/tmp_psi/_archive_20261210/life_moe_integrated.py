# 完整MoE整合转移:life路由选8+8专家投影FFN加权和 vs 35B MoE完整输出. 整团海量知识层验证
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
_,_,Vr=np.linalg.svd(real,full_matrices=False); rb=Vr[:8]
gu_full=np.vstack([gi,gate[235],up[235]]); gu_orth=gu_full-(gu_full@rb.T)@rb; _,_,Vgo=np.linalg.svd(gu_orth,full_matrices=False)
Pin=np.vstack([rb,Vgo[:504]])
# 输出流形Pout:真实MoE输出SVD(输出自适应)
true_outs=[]
for x in real:
    st=gi@x; top=np.argsort(-st)[:8]; wt=softmax(st[top]); to=np.zeros(2048)
    for k in range(8):
        et=top[k]; to+=wt[k]*(down[et]@(silu(gate[et]@x)*(up[et]@x)))
    true_outs.append(to)
true_outs=np.array(true_outs); _,_,Vo=np.linalg.svd(true_outs,full_matrices=False)
nv=min(512,len(Vo)); Pout=np.vstack([Vo[:nv],np.zeros((512-nv,2048))])
print(f"真实MoE输出有效秩99%={int(np.searchsorted(np.cumsum(np.linalg.svd(true_outs,compute_uv=False)**2)/np.sum(np.linalg.svd(true_outs,compute_uv=False)**2),0.99)+1)}",flush=True)
router_life=gi@Pin.T
# 预投影256专家life权重
W1=gate@Pin.T; W2=up@Pin.T  # (256,512,512)
W3=np.einsum('ij,ejk->eik',Pout,down)  # (256,512,512) Pout@down_e
print("shapes gate",gate.shape,"up",up.shape,"down",down.shape,"Pin",Pin.shape,"W1",W1.shape,"W2",W2.shape,"W3",W3.shape,flush=True)
cos=[]; selmatch=0
for x in real:
    xl=Pin@x
    sl=router_life@xl; st=gi@x
    top_l=np.argsort(-sl)[:8]; top_t=np.argsort(-st)[:8]
    selmatch+=(set(top_l)==set(top_t))
    wl=softmax(sl[top_l]); wt=softmax(st[top_t])
    life_out=np.zeros(512); true_out=np.zeros(2048)
    for k in range(8):
        el=top_l[k]; et=top_t[k]
        hl=silu(W1[el]@xl)*(W2[el]@xl); life_out+=wl[k]*(W3[el]@hl)
        ht=silu(gate[et]@x)*(up[et]@x); true_out+=wt[k]*(down[et]@ht)
    yb=Pout.T@life_out
    cos.append(float(true_out@yb/(np.linalg.norm(true_out)*np.linalg.norm(yb)+1e-9)))
print(f"[完整MoE整合转移] 真实残差{len(real)}个 top8选择匹配{selmatch}/{len(real)} MoE输出cos均值{np.mean(cos):.4f}最小{np.min(cos):.4f}",flush=True)