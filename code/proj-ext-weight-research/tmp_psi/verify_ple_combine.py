# PLE门控 + hc_combine 验证
import json, numpy as np
D=r"C:\权重研究\reverse_35b\activations"; W=r"C:\权重研究\psi_compiler_real\qwen4_35b_tensors"
import os as _os
if not _os.path.exists(D + "\\manifest.jsonl"): D = r"D:\权重研究_dump\old_activations_archive\activations"  # 旧转储已移D(49号§5.3)
rows=[json.loads(l) for l in open(f"{D}/manifest.jsonl",encoding="utf-8") if l.strip()]
def ri(i):
    r=rows[i]; ne=r["ne"]; return np.fromfile(f"{D}/{r['file']}",dtype=np.float32).reshape(ne[3],ne[2],ne[1],ne[0])
def fa(n): return [i for i,r in enumerate(rows) if r["name"]==n]
def sig(x): return 1/(1+np.exp(-x))
def cmp(n,a,b):
    a=a.reshape(-1);b=b.reshape(-1);print(f"{n}: err{np.abs(a-b).max():.3e} rel{np.abs(a-b).max()/(np.abs(b).max()+1e-9):.3e} corr{np.corrcoef(a,b)[0,1]:.6f}")
hc=4;d=2048;eps=1e-6
# PLE layer1
emb=ri(fa("ple_embd")[0])[0,0]            # (3,2048)
hidden=ri(fa("l_last-0")[0])[0]           # (3,4,2048)
pk=np.load(f"{W}/blk_1_ple_key_weight.npy")     # (8192,2048)
pv=np.load(f"{W}/blk_1_ple_value_weight.npy")   # (2048,2048)
nk=np.load(f"{W}/blk_1_ple_norm_key_weight.npy")
nq=np.load(f"{W}/blk_1_ple_norm_query_weight.npy")
key=(pk@emb.T).T.reshape(3,hc,d)          # (3,4,2048)
def gnorm(x,w):
    rms=np.sqrt((x**2).mean(-1,keepdims=True)+eps)
    return x/rms*w.reshape(hc,d)[None,:,:]
key=gnorm(key,nk)
query=gnorm(hidden,nq)
s=(key*query).sum(-1)/np.sqrt(d)          # (3,4)
gate=sig(np.sign(s)*np.sqrt(np.abs(s).clip(1e-6)))
g_real=ri(fa("ple_gate-1")[0])[0]         # (3,4,1)?
g_real=g_real.reshape(3,4)
cmp("ple_gate",gate,g_real)
# value gated
value=(pv@emb.T).T                        # (3,2048)
gated=value[:,None,:]*gate[:,:,None]      # (3,4,2048)
gv=ri(fa("ple_gated_value-1")[0])[0]      # (3,4,2048)
cmp("ple_gated_value",gated,gv)
# hc_combine layer2 (GDN): res=l_last-1, block=linear_attn_out-2, inject=计算
L=2
res=ri(fa("l_last-1")[0])[0]              # (3,4,2048)
bo=ri(fa(f"linear_attn_out-{L}")[0])[0,0] # (3,2048)
# inject从hc_mix计算: 用l_last-1做mix得inject
norm=np.load(f"{W}/blk_{L}_hc_attn_norm_weight.npy")
di=np.load(f"{W}/blk_{L}_hc_attn_down_inject_weight.npy")
rms=np.sqrt((res**2).mean(-1,keepdims=True)+eps)
xn=res/rms*norm.reshape(hc,d)[None,:,:]
xn_flat=xn.reshape(3,hc*d)
lo_inject=(di@xn_flat.T)/hc
inject=lo_inject[256:].T                  # (3,4)
w=2*sig(inject)
cur=res+bo[:,None,:]*w[:,:,None]
hc_real=ri(fa(f"hc_combine-{L}")[0])[0]
cmp("hc_combine",cur,hc_real)