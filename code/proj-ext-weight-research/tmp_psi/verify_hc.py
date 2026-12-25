# 组装验证：超连接hc_mix前向 vs 原版真实hc_mixed（地面真值）
import json, numpy as np
D=r"C:\权重研究\reverse_35b\activations"; W=r"C:\权重研究\psi_compiler_real\qwen4_35b_tensors"
import os as _os
if not _os.path.exists(D + "\\manifest.jsonl"): D = r"D:\权重研究_dump\old_activations_archive\activations"  # 旧转储已移D(49号§5.3)
rows=[json.loads(l) for l in open(f"{D}/manifest.jsonl",encoding="utf-8") if l.strip()]
def raw_idx(idx):
    r=rows[idx]; ne=r["ne"]
    return np.fromfile(f"{D}/{r['file']}",dtype=np.float32).reshape(ne[3],ne[2],ne[1],ne[0])
def find_all(n): return [i for i,r in enumerate(rows) if r["name"]==n]
def silu(x): return x/(1+np.exp(-x))
def sigmoid(x): return 1/(1+np.exp(-x))

eps=1e-6
hc=4; d=2048
L=2
# layer2 attn mix: 输入=l_last-0（层1后残差）
x=raw_idx(find_all("l_last-1")[0])      # (1,3,4,2048)
x=x[0]                                  # (3,4,2048) T,hc,d
norm=np.load(f"{W}/blk_{L}_hc_attn_norm_weight.npy")      # (8192,)
di=np.load(f"{W}/blk_{L}_hc_attn_down_inject_weight.npy") # (260,8192)
up=np.load(f"{W}/blk_{L}_hc_attn_up_weight.npy")          # (8192,256)

# grouped RMSNorm over d (one stream), gamma reshape (hc,d)
rms=np.sqrt((x**2).mean(axis=-1,keepdims=True)+eps)     # (3,4,1)
gamma=norm.reshape(hc,d)                                 # (4,2048)
xn=x/rms*gamma[None,:,:]                                 # (3,4,2048)
xn_flat=xn.reshape(3, hc*d)                              # (3,8192)
lo_inject=(di@xn_flat.T)/hc                              # (260,3)
lo=lo_inject[:256]; inject=lo_inject[256:]               # (256,3),(4,3)
lo=silu(lo)
gate=up@lo                                               # (8192,3)
gated=xn_flat.T*sigmoid(gate)                            # (8192,3)
gated=gated.reshape(hc,d,3)
mixed=gated.mean(axis=0)                                 # (2048,3)

# 原版真实 hc_mixed-0 第一个=attn mix
hm_idx=find_all(f"hc_mixed-{L}")[0]
hm=raw_idx(hm_idx)                                       # (1,1,3,2048)?
hm=hm.reshape(3,2048).T                                  # (2048,3)
err=np.abs(mixed-hm).max()
rel=err/(np.abs(hm).max()+1e-9)
print(f"hc_mix L0 attn: 最大误差{err:.3e} 相对{rel:.3e}")
print(f"  预测mixed norm{np.linalg.norm(mixed):.3f} 真实{np.linalg.norm(hm):.3f}")
print(f"  corr{np.corrcoef(mixed.reshape(-1),hm.reshape(-1))[0,1]:.6f}")
# inject验证
hi_idx=find_all(f"hc_inject-{L}")
if hi_idx:
    hi=raw_idx(hi_idx[0]).reshape(3,4).T
    print(f"  inject误差{np.abs(inject-hi).max():.3e}")
print("若误差~1e-3内=超连接原语前向保真（量化精度内）")