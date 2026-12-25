import numpy as np
A=(r"C:\权重研究\reverse_35b\activations" if __import__("os").path.exists(r"C:\权重研究\reverse_35b\activations\manifest.jsonl") else r"D:\权重研究_dump\old_activations_archive\activations"); W=r"C:\权重研究\psi_compiler_real\qwen4_35b_tensors"
topk=np.fromfile(f"{A}/01072_ffn_moe_topk_39.f32",dtype=np.float32).astype(int)
swiglu=np.fromfile(f"{A}/01081_ffn_moe_swiglu_39.f32",dtype=np.float32).reshape(8,512).astype(np.float64)
down_all=np.load(f"{W}/blk_39_ffn_down_exps_weight.npy").astype(np.float64)  # (256,2048,512)
gate_all=np.load(f"{W}/blk_39_ffn_gate_exps_weight.npy").astype(np.float64)
print("真实L39选中8专家:",topk.tolist())
print("专家 | 真实firing(>0.1max) | top-k重构cos(k=32/64/100/150/200) | rank2-SVD重构cos")
for i,e in enumerate(topk):
    down=down_all[e]; act=swiglu[i]  # 真实silu(gate)*up
    full=down@act; nf=int((np.abs(act)>0.1*np.abs(act).max()).sum())
    idx=np.argsort(-np.abs(act))
    cs=[]
    for k in [32,64,100,150,200]:
        ap=down[:,idx[:k]]@act[idx[:k]]
        cs.append(float(full@ap/(np.linalg.norm(full)*np.linalg.norm(ap)+1e-9)))
    # rank-2 SVD of down (旧提取法)
    Gd=down.T@down; ev,ec=np.linalg.eigh(Gd); V2=ec[:,-2:][:,::-1]
    coef=V2.T@act; ap2=down@V2@coef
    c2=float(full@ap2/(np.linalg.norm(full)*np.linalg.norm(ap2)+1e-9))
    print(f"{e:3d} | firing{nf:3d}/512 | "+" ".join(f"{c:.3f}" for c in cs)+f" | rank2={c2:.3f}")