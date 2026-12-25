# 完整ViT前向GPU跑猫图→视觉token→W_proj→life512(多模态完整链)
import sys, numpy as np, torch, torch.nn.functional as F
from PIL import Image
V=r"C:\权重研究\psi_compiler_real\qwen3vl_mmproj_tensors"; T=r"C:\权重研究\transfer_35b_9b"
DEV=torch.device("cuda" if torch.cuda.is_available() else "cpu")
import torch_directml
DEV=torch_directml.device(); DT=torch.float32
def ld(nm): return torch.tensor(np.load(f"{V}/{nm}.npy").astype(np.float32),device=DEV)
img=Image.open(r"C:\Users\<user>\Documents\Qoder\2026-12-04\4229c57c\vibe_images\test_cat_1796532419088_87f41906.png").convert("RGB")
# resize到16倍数(Qwen3-VL patch16),取448×448=28×28patch
img=img.resize((448,448))
x=torch.tensor(np.array(img).astype(np.float32)/255.0,device=DEV).permute(2,0,1)[None]  # (1,3,448,448)
x=(x-0.5)/0.5
pe=ld("v_patch_embd_weight"); peb=ld("v_patch_embd_bias")  # (1152,3,16,16)
h=F.conv2d(x,pe,peb,stride=16)  # (1,1152,28,28)
h=h.flatten(2).transpose(1,2)[0]  # (784,1152)
pos=ld("v_position_embd_weight")  # (2304,1152)
# position插值到784
posf=F.interpolate(pos.T[None],size=784,mode="linear",align_corners=False)[0].T
h=h+posf
print(f"patch embed后视觉token {h.shape}",flush=True)
nh=16; hd=1152//nh  # 72
def ln(x,w,b): return F.layer_norm(x,(x.shape[-1],),w,b,1e-6)
feats={}
for bi in range(27):
    p=f"v_blk_{bi}_"
    xn=ln(h,ld(p+"ln1_weight"),ld(p+"ln1_bias"))
    qkv=F.linear(xn,ld(p+"attn_qkv_weight"),ld(p+"attn_qkv_bias"))
    q,k,v=qkv.chunk(3,-1)
    q=q.view(-1,nh,hd).transpose(0,1); k=k.view(-1,nh,hd).transpose(0,1); v=v.view(-1,nh,hd).transpose(0,1)
    att=F.scaled_dot_product_attention(q,k,v)
    att=att.transpose(0,1).reshape(-1,1152)
    h=h+F.linear(att,ld(p+"attn_out_weight"),ld(p+"attn_out_bias"))
    xn=ln(h,ld(p+"ln2_weight"),ld(p+"ln2_bias"))
    h=h+F.linear(F.gelu(F.linear(xn,ld(p+"ffn_up_weight"),ld(p+"ffn_up_bias"))),ld(p+"ffn_down_weight"),ld(p+"ffn_down_bias"))
    if bi in (7,15,23): feats[bi]=h
    if bi%9==0: print(f"  ViT block{bi} done norm{h.norm().item():.1f}",flush=True)
# deepstack融合:blocks 8/16/24特征+final拼接4608
merge=torch.cat([feats[7],feats[15],feats[23],h],-1)  # (784,4608)
ds=F.linear(F.gelu(F.linear(merge,ld("v_deepstack_24_fc1_weight"),ld("v_deepstack_24_fc1_bias"))),ld("v_deepstack_24_fc2_weight"),ld("v_deepstack_24_fc2_bias"))  # (784,5120)
print(f"deepstack视觉特征 {ds.shape}",flush=True)
proj=np.load(f"{T}/vit_life_projector.npz")
Pl=torch.tensor(proj["P_life"].astype(np.float32),device=DEV)  # (512,5120)
vis_life=F.linear(ds,Pl)  # (784,512) ds已post-fc2 5120
vis_life=vis_life/(vis_life.norm(dim=-1,keepdim=True)+1e-9)
print(f"视觉→life投影 {vis_life.shape} 秩{torch.linalg.matrix_rank(vis_life).item()} (猫图视觉life表示)",flush=True)
np.save(f"{T}/cat_vis_life.npy",vis_life.cpu().numpy())
print("已存 cat_vis_life.npy (猫图视觉life向量,多模态完整链通)",flush=True)