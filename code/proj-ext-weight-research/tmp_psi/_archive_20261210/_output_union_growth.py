import numpy as np, glob
W=r"C:\权重研究\psi_compiler_real\qwen4_35b_tensors"
gi=np.load(f"{W}/blk_39_ffn_gate_inp_weight.npy").astype(np.float64)
down=np.load(f"{W}/blk_39_ffn_down_exps_weight.npy").astype(np.float64)
gate=np.load(f"{W}/blk_39_ffn_gate_exps_weight.npy").astype(np.float64)
up=np.load(f"{W}/blk_39_ffn_up_exps_weight.npy").astype(np.float64)
def silu(g): return np.maximum(g,0)*(1/(1+np.exp(-g)))
def softmax(x): e=np.exp(x-x.max()); return e/e.sum()
def moe_true(x):
    st=gi@x; top=np.argsort(-st)[:8]; wt=softmax(st[top]); to=np.zeros(2048)
    for k in range(8):
        et=top[k]; to+=wt[k]*(down[et]@(silu(gate[et]@x)*(up[et]@x)))
    return to
def load(d):
    out=[]
    for f in sorted(glob.glob(d+"/**/*_l_last_39.f32",recursive=True)):
        a=np.fromfile(f,dtype=np.float32)
        if a.size==8192: out.append(a.reshape(4,2048).astype(np.float64))
    return out
div=load(r"C:\权重研究\reverse_35b\activations_diverse"); old=load(r"C:\权重研究\reverse_35b\activations")
allp=div+old
print(f"可用{len(allp)}prompt(多样{len(div)}+旧{len(old)})")
outs=[np.array([moe_true(x) for x in p]) for p in allp]
print("累积prompt | MoE输出并集秩90% | 99% | 99.9%")
for n in range(1,len(allp)+1):
    U=np.vstack(outs[:n]); _,s,_=np.linalg.svd(U-U.mean(0),full_matrices=False)
    cum=np.cumsum(s**2)/np.sum(s**2)
    print(f"{n} | {int(np.searchsorted(cum,0.9)+1)} | {int(np.searchsorted(cum,0.99)+1)} | {int(np.searchsorted(cum,0.999)+1)}")