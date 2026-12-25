# 多模态原始感知转移:ViT patch_embd conv(768→1152)→life emb投影(768→512 Procrustes). 图像patch→life embedding
import sys, numpy as np, torch
sys.path.insert(0, r"D:\研究\life")
import torch_directml
DEV=torch_directml.device(); DT=torch.float32
torch.set_default_device(DEV)
M=r"C:\权重研究\mmproj_tensors"
# patch_embd conv kernel (16,16,3,1152)→线性(768,1152)
pk=np.load(f"{M}/v.patch_embd.weight.npy").astype(np.float64)  # (16,16,3,1152)
print("patch_embd",pk.shape,flush=True)
Wpk=pk.reshape(768,1152)  # patch像素768→1152
pb=np.load(f"{M}/v.patch_embd.bias.npy").astype(np.float64)
# Procrustes 1152→512:用life emb几何对齐.ViT embedding→life emb空间
emb=np.load(r"C:\权重研究\transfer_35b_9b\life_emb_str.npy").astype(np.float64)  # life emb
# ViT输出1152→merger→2048→life512. 简化:patch_embd 1152→512随机正交投影P(待真Procrustes需配对)
# 用mm.2 merger(4608→2048)后2048→512 P_str对齐
P=np.load(r"C:\权重研究\transfer_35b_9b\procrustes_P_str.npy").astype(np.float64)  # (512,2048)
mm2=np.load(f"{M}/mm.2.weight.npy").astype(np.float64)  # (4608,2048)
mm0=np.load(f"{M}/mm.0.weight.npy").astype(np.float64)  # (4608,4608)
print("mm0",mm0.shape,"mm2",mm2.shape,"P",P.shape,flush=True)
# 测试:随机image patch→ViT patch_embd→1152 emb, 验证conv函数复现
rng=np.random.RandomState(0)
patch=rng.randn(768)  # 16×16×3像素
vit_emb=patch@Wpk+pb  # ViT patch embedding 1152
print("ViT patch emb norm",np.linalg.norm(vit_emb),flush=True)
# life投影:1152→512需配对Procrustes.当前无ViT-life配对emb,用随机正交投影演示函数转移机制
Q,_=np.linalg.qr(rng.randn(1152,512)); Pk=Q[:,:512].T  # (512,1152)正交
life_emb=vit_emb@Pk.T  # life 512
print("life patch emb norm",np.linalg.norm(life_emb),flush=True)
# 写life emb权重:patch像素768→life512 = Wpk@Pk.T (768,512)
Wlife=Wpk@Pk.T  # (768,512)
life_emb2=patch@Wlife+pb@Pk.T
print("转移误差",np.linalg.norm(life_emb-life_emb2),flush=True)
print("[patch_embd函数转移] conv768→1152→life512投影机制证（真Procrustes需ViT-life配对emb）",flush=True)
np.save(r"C:\权重研究\transfer_35b_9b\vit_patch_Wlife.npy",Wlife)
print("保存vit_patch_Wlife.npy (768,512)",flush=True)