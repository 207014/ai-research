import numpy as np
W=r"C:\权重研究\psi_compiler_real\qwen4_35b_tensors"
down=np.load(f"{W}/blk_39_ffn_down_exps_weight.npy").astype(np.float64)  # (256,2048,512)
gate=np.load(f"{W}/blk_39_ffn_gate_exps_weight.npy").astype(np.float64)  # (256,512,2048)
# 输出混合并集:256专家down列空间span
D=down.reshape(256*512,2048)  # 所有down列向量(131072,2048)
# 用Gram(2048,2048)特征谱算有效秩
G=D.T@D; ev=np.linalg.eigvalsh(G)[::-1].clip(0); cum=np.cumsum(ev)/ev.sum()
print(f"256专家down输出列空间并集: 90%秩={int(np.searchsorted(cum,0.9)+1)} 99%={int(np.searchsorted(cum,0.99)+1)} 99.9%={int(np.searchsorted(cum,0.999)+1)} (满2048)")
# 输入混合并集:gate行空间span
Gg=gate.reshape(256*512,2048); G2=Gg.T@Gg; ev2=np.linalg.eigvalsh(G2)[::-1].clip(0); cum2=np.cumsum(ev2)/ev2.sum()
print(f"256专家gate输入行空间并集: 90%秩={int(np.searchsorted(cum2,0.9)+1)} 99%={int(np.searchsorted(cum2,0.99)+1)} 99.9%={int(np.searchsorted(cum2,0.999)+1)}")
print(f"life d512 {'能' if int(np.searchsorted(cum,0.99)+1)<=512 else '不能'}装下输出混合并集99%")