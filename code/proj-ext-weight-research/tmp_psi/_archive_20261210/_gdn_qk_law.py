import numpy as np
W=r"C:\权重研究\psi_compiler_real\qwen4_35b_tensors"
qkv=np.load(f"{W}/blk_0_attn_qkv_gate_weight.npy").astype(np.float64)
q35=qkv[0:2048]; k35=qkv[2048:4096]
Uq,Sq,Vq=np.linalg.svd(q35,full_matrices=False)
Uk,Sk,Vk=np.linalg.svd(k35,full_matrices=False)
# q/k输入方向匹配 Vq.T@Vk (q输入方向i匹配k输入方向j)
M=Vq@Vk.T  # (2048,2048)
np.set_printoptions(precision=2,suppress=True)
print("q/k输入方向匹配M=Vq@Vk.T top块:")
print(M[:8,:8])
# 每q输入方向最匹配k输入方向
print("q方向0-7最匹配k方向:",M[:8].argmax(1))
print("M对角均值(自匹配)=",np.diag(M).mean(),"M全局均值=",M.mean())
# 主语检索:q方向匹配k方向是否单位阵(内容匹配)或位移
cosI=np.sum(M*np.eye(2048))/np.linalg.norm(M)
print(f"M内容匹配cosI={cosI:.3f}")
# top奇异值匹配强度
print(f"q top5 sv={Sq[:5].round(1)} k top5 sv={Sk[:5].round(1)}")