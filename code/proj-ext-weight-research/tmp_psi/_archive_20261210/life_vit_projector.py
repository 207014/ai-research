# 多模态ViT projector转移:deepstack fc2(5120×4608视觉→LLM)→life512对齐权重(纯权重写律)
import numpy as np, glob
V=r"C:\权重研究\psi_compiler_real\qwen3vl_mmproj_tensors"
T=r"C:\权重研究\transfer_35b_9b"
# deepstack projector:视觉融合特征4608→LLM5120
fc2=np.load(f"{V}/v_deepstack_24_fc2_weight.npy").astype(np.float64)  # (5120,4608)
fc2b=np.load(f"{V}/v_deepstack_24_fc2_bias.npy").astype(np.float64)  # (5120,)
fc1=np.load(f"{V}/v_deepstack_24_fc1_weight.npy").astype(np.float64)  # (4608,4608)
print(f"deepstack projector fc1{fc1.shape} fc2{fc2.shape} (视觉4608→LLM5120)",flush=True)
# life投影基P_life:5120→512 (LLM残差→life),用35B output_weight SVD或P_str扩展
# Qwen3-VL LLM5120 vs Qwen4-35B 2048不同;life512须从VL LLM空间投
# 用fc2输出空间SVD建P_life(视觉投影到的LLM空间主方向)
Uc,Sc,Vc=np.linalg.svd(fc2,full_matrices=False)  # fc2 (5120,4608)
P_life=Uc[:,:512].T  # (512,5120)视觉→LLM主方向
# 视觉→life projector: W = P_life @ fc2 (512,4608), bias=P_life@fc2b
W_proj=P_life@fc2  # (512,4608)
b_proj=P_life@fc2b
print(f"视觉→life projector W_proj{W_proj.shape} (视觉融合4608→life512)",flush=True)
# ViT patch embed + blocks形状核
pe=np.load(f"{V}/v_patch_embd_weight.npy"); print("patch_embd",pe.shape,flush=True)
pos=np.load(f"{V}/v_position_embd_weight.npy"); print("position_embd",pos.shape,flush=True)
nblk=len(glob.glob(f"{V}/v_blk_*_attn_qkv_weight.npy")); print(f"ViT blocks {nblk}",flush=True)
np.savez(f"{T}/vit_life_projector.npz",W_proj=W_proj,b_proj=b_proj,P_life=P_life,fc1=fc1,fc2=fc2)
print("已存 vit_life_projector.npz (视觉→life projector转移权重)",flush=True)
print("多模态链:图像→patch_embd→28 ViT blocks→deepstack融合4608→W_proj→life512→life前向理解",flush=True)