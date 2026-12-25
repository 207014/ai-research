# 直接LLM5120空间视觉文本对齐:cos(猫ViT ds均值,token_embd5120[猫])保mm_projector映射非SVD
import sys, numpy as np, torch, torch.nn.functional as F
from PIL import Image
sys.path.insert(0,r"C:\aimodels\llama.cpp\gguf-py")
from gguf import GGUFReader
from gguf.quants import dequantize
V=r"C:\权重研究\psi_compiler_real\qwen3vl_mmproj_tensors"; T=r"C:\权重研究\transfer_35b_9b"
import torch_directml
DEV=torch_directml.device()
# emb5120提取(缓存)
import os
if os.path.exists(f"{T}/emb_vl_5120.npy"):
    emb5=np.load(f"{T}/emb_vl_5120.npy").astype(np.float64)
else:
    r=GGUFReader(r"D:\aimodels\Qwen3-VL-32B-LLM\Qwen3VL-32B-Instruct-Q4_K_M.gguf")
    for t in r.tensors:
        if t.name=="token_embd.weight": emb5=dequantize(t.data,t.tensor_type).astype(np.float64); break
    np.save(f"{T}/emb_vl_5120.npy",emb5.astype(np.float32))
print("emb5120",emb5.shape,flush=True)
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
ds=F.linear(F.gelu(F.linear(merge,ld("v_deepstack_24_fc1_weight"),ld("v_deepstack_24_fc1_bias"))),ld("v_deepstack_24_fc2_weight"),ld("v_deepstack_24_fc2_bias")).cpu().numpy().astype(np.float64)
def cos(a,b): return float(a@b/(np.linalg.norm(a)*np.linalg.norm(b)+1e-9))
cat_mean=ds.mean(0)
print(f"猫ViT ds{ds.shape} 直接LLM5120空间对齐:",flush=True)
for w,id in [("猫",100472),("鱼",100655),("动物",101239),("狗",None)]:
    if id is None: continue
    print(f"  cos(猫ds均值,emb5120[{w}])={cos(cat_mean,emb5[id]):.3f}",flush=True)
en=emb5/(np.linalg.norm(emb5,axis=1,keepdims=True)+1e-9)
top=np.argsort(-(en@cat_mean))[:5]
print(f"  猫ds均值 readout top5 ids{top.tolist()}",flush=True)
np.save(f"{T}/cat_ds_5120.npy",ds.astype(np.float32))