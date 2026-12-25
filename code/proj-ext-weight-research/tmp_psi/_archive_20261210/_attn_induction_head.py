import numpy as np
W=r"C:\权重研究\psi_compiler_real\qwen4_35b_tensors"
q=np.load(f"{W}/blk_3_attn_q_weight.npy").astype(np.float64)  # (8192,2048)
k=np.load(f"{W}/blk_3_attn_k_weight.npy").astype(np.float64)  # (512,2048)
nh=q.shape[0]//128; nkv=k.shape[0]//128; gqa=nh//nkv
print(f"L3注意力 {nh}q头 {nkv}KV头 GQA{gqa}q/KV head_dim128")
qh=q.reshape(nh,128,2048); kh=k.reshape(nkv,128,2048)
I=np.eye(128)
rows=[]
for h in range(nh):
    kv=h//gqa
    QK=qh[h]@kh[kv].T  # (128,128)匹配电路
    qn=qh[h]/(np.linalg.norm(qh[h],axis=1,keepdims=True)+1e-9)
    kn=kh[kv]/(np.linalg.norm(kh[kv],axis=1,keepdims=True)+1e-9)
    QKn=qn@kn.T
    cosI=float(np.sum(QKn*I)/np.linalg.norm(QKn))  # 内容匹配(≈单位阵)
    # 反对角(位移匹配induction prev)
    shift=float(np.sum(QKn*np.eye(128,k=1))/np.linalg.norm(QKn))
    rows.append((h,cosI,shift,np.linalg.norm(QK)))
rows.sort(key=lambda r:-r[1])
print("内容匹配cosI top10头(归纳候选):")
for h,ci,sh,nm in rows[:10]: print(f"  头{h} cosI={ci:.3f} shift1={sh:.3f} QKnorm={nm:.1f}")
print(f"全头cosI均值{np.mean([r[1] for r in rows]):.3f} 最大{rows[0][1]:.3f}")