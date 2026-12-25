# GPU幂迭代提取专家顶OV输出方向(免重eigh): down.T@(down@v)迭代→顶右奇异v, value=down@v
# gpu_env跑. 存ov_directions.npy[40,256,512](life空间,P映射). 多模态专家全保留(非垃圾)
import sys, numpy as np, torch
import torch_directml
DEV=torch_directml.device()
W=r"C:\权重研究\psi_compiler_real\qwen4_35b_tensors"
Pm=np.load(r"C:\权重研究\transfer_35b_9b\procrustes_P_str.npy").astype(np.float32)
Pt=torch.from_numpy(Pm).to(DEV)  # [512,2048]
OV=np.zeros((40,256,512),dtype=np.float32)
for L in range(40):
    down=torch.from_numpy(np.load(f"{W}/blk_{L}_ffn_down_exps_weight.npy").astype(np.float32)).to(DEV)  # [256,2048,512]
    v=torch.randn(256,512,1,device=DEV)
    v=v/v.norm(dim=1,keepdim=True)
    for _ in range(30):  # 幂迭代收敛顶右奇异
        u=down@v  # [256,2048,1]
        v=down.transpose(1,2)@u  # [256,512,1]
        v=v/v.norm(dim=1,keepdim=True).clamp(min=1e-9)
    val35=(down@v).squeeze(-1)  # [256,2048] = S*U_top
    vallife=val35@Pt.T  # [256,512]
    OV[L]=vallife.cpu().numpy()
    del down,v,u,val35,vallife
    if L%5==0: print(f"L{L} OV GPU幂迭代完成",flush=True)
np.save(r"C:\权重研究\transfer_35b_9b\ov_directions.npy",OV)
print(f"保存 ov_directions.npy {OV.shape} (40层×256专家×512 life空间, 多模态全保留)",flush=True)