import numpy as np
W=r"C:\权重研究\psi_compiler_real\qwen4_35b_tensors"
qkv=np.load(f"{W}/blk_0_attn_qkv_gate_weight.npy").astype(np.float64)  # (12288,2048)
print(f"GDN qkv_gate形状{qkv.shape} = {qkv.shape[0]//2048}×2048")
# 12288=6×2048: q,k,v,gate,beta,alpha? 分块分析
parts=qkv.reshape(6,2048,2048)
names=["p0","p1","p2","p3","p4","p5"]
for i,nm in enumerate(names):
    P=parts[i]; s=np.linalg.svd(P,compute_uv=False); c=np.cumsum(s**2)/np.sum(s**2)
    print(f"{nm}: 秩90%={int(np.searchsorted(c,0.9)+1)} 99%={int(np.searchsorted(c,0.99)+1)} norm{np.linalg.norm(P):.1f}")
# q/k匹配电路: 假设p0=q p1=k, QK=p0@p1.T内容匹配度
q=parts[0]; k=parts[1]
qn=q/(np.linalg.norm(q,axis=1,keepdims=True)+1e-9); kn=k/(np.linalg.norm(k,axis=1,keepdims=True)+1e-9)
QK=qn@kn.T
print(f"p0@p1.T内容匹配cosI={np.sum(QK*np.eye(2048))/np.linalg.norm(QK):.3f} (高=内容匹配归纳)")
# q/k行相似度结构(主语检索?)
print(f"q行自相似均值{(qn@qn.T).mean():.3f} k行自相似均值{(kn@kn.T).mean():.3f}")