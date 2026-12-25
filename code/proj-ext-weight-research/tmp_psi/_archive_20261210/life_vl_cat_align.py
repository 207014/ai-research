# 视觉-文本同空间对齐:猫ViT ds(5120)@P_vl→life,cos(猫视觉,emb_vl_life[猫id100472])验语义对齐
import sys, numpy as np, torch, torch.nn.functional as F
from PIL import Image
V=r"C:\权重研究\psi_compiler_real\qwen3vl_mmproj_tensors"; T=r"C:\权重研究\transfer_35b_9b"
import torch_directml
DEV=torch_directml.device()
def ld(nm): return torch.tensor(np.load(f"{V}/{nm}.npy").astype(np.float32),device=DEV)
img=Image.open(r"C:\Users\<user>\Documents\Qoder\2026-12-04\4229c57c\vibe_images\test_cat_1796532419088_87f41906.png").convert("RGB").resize((448,448))
x=torch.tensor(np.array(img).astype(np.float32)/255.0,device=DEV).permute(2,0,1)[None]; x=(x-0.5)/0.5
h=F.conv2d(x,ld("v_patch_embd_weight"),ld("v_patch_embd_bias"),stride=16).flatten(2).transpose(1,2)[0]
pos=ld("v_position_embd_weight"); h=h+F.interpolate(pos.T[None],size=784,mode="linear",align_corners=False)[0].T
nh=16; hd=72
def ln(x,w,b): return F.layer_norm(x,(x.shape[-1],),w,b,1e-6)
feats={}
for bi in range(27):
    p=f"v_blk_{bi}_"; xn=ln(h,ld(p+"ln1_weight"),ld(p+"ln1_bias"))
    q,k,v=F.linear(xn,ld(p+"attn_qkv_weight"),ld(p+"attn_qkv_bias")).chunk(3,-1)
    q=q.view(-1,nh,hd).transpose(0,1); k=k.view(-1,nh,hd).transpose(0,1); v=v.view(-1,nh,hd).transpose(0,1)
    att=F.scaled_dot_product_attention(q,k,v).transpose(0,1).reshape(-1,1152)
    h=h+F.linear(att,ld(p+"attn_out_weight"),ld(p+"attn_out_bias"))
    xn=ln(h,ld(p+"ln2_weight"),ld(p+"ln2_bias"))
    h=h+F.linear(F.gelu(F.linear(xn,ld(p+"ffn_up_weight"),ld(p+"ffn_up_bias"))),ld(p+"ffn_down_weight"),ld(p+"ffn_down_bias"))
    if bi in (7,15,23): feats[bi]=h
merge=torch.cat([feats[7],feats[15],feats[23],h],-1)
ds=F.linear(F.gelu(F.linear(merge,ld("v_deepstack_24_fc1_weight"),ld("v_deepstack_24_fc1_bias"))),ld("v_deepstack_24_fc2_weight"),ld("v_deepstack_24_fc2_bias"))  # (784,5120)
P_vl=np.load(f"{T}/P_vl.npy").astype(np.float32); emb_vl=np.load(f"{T}/emb_vl_life.npy").astype(np.float32)
cat_vl=(ds.cpu().numpy()@P_vl.T)  # (784,512)同P_vl空间
cat_mean=cat_vl.mean(0); cat_mean=cat_mean/(np.linalg.norm(cat_mean)+1e-9)
def cos(a,b): return float(a@b/(np.linalg.norm(a)*np.linalg.norm(b)+1e-9))
print(f"猫视觉P_vl同空间投影 {cat_vl.shape}",flush=True)
for w,id in [("猫",100472),("鱼",100655),("动物",101239)]:
    e=emb_vl[id]/(np.linalg.norm(emb_vl[id])+1e-9)
    print(f"  cos(猫视觉均值,emb_vl[{w}])={cos(cat_mean,e):.3f}",flush=True)
# 逐patch最大cos猫
e=emb_vl[100472]/(np.linalg.norm(emb_vl[100472])+1e-9)
cn=cat_vl/(np.linalg.norm(cat_vl,axis=1,keepdims=True)+1e-9)
print(f"  逐patch cos猫 最大{np.max(cn@e):.3f} 均值{np.mean(cn@e):.3f}",flush=True)
np.save(f"{T}/cat_vis_vl.npy",cat_vl)
print("已存 cat_vis_vl.npy (猫视觉P_vl同空间,视觉文本对齐验)",flush=True)