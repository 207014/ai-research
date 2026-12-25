import numpy as np
W=r"C:\权重研究\psi_compiler_real\qwen4_35b_tensors"
q=np.load(f"{W}/blk_3_attn_q_weight.npy").astype(np.float64)
k=np.load(f"{W}/blk_3_attn_k_weight.npy").astype(np.float64)
v=np.load(f"{W}/blk_3_attn_v_weight.npy").astype(np.float64)
o=np.load(f"{W}/blk_3_attn_output_weight.npy").astype(np.float64)
print(f"L3注意力 q{q.shape} k{k.shape} v{v.shape} o{o.shape}")
def rank99(M):
    s=np.linalg.svd(M,compute_uv=False); c=np.cumsum(s**2)/np.sum(s**2)
    return int(np.searchsorted(c,0.99)+1),int(np.searchsorted(c,0.9)+1)
print(f"q秩99%/90%={rank99(q)} k={rank99(k)} v={rank99(v)} o={rank99(o)}")
# OV电路=o@v (输出值), 每头
nh=q.shape[0]//128 if q.shape[0]>=128 else 1
print(f"头数估计{nh} (q行{q.shape[0]}/128)")
# QK匹配电路 q@k.T 秩(归纳匹配模式)
# GQA: k是2KV头, q16头. 每KV头对应8q头
OV=o@v.T if o.shape[1]==v.shape[0] else None
if OV is not None:
    print(f"OV电路(o@v.T){OV.shape} 秩99%/90%={rank99(OV)}")