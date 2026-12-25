# 完整ViT前向GPU:image→patch conv→+pos→27 blocks(torch GPU attention)→post_ln→merge→merger→2048 vision tokens
import sys, numpy as np, torch
import torch_directml
import torch.nn.functional as F
DEV=torch_directml.device(); DT=torch.float32
torch.set_default_device(DEV)
M=r"C:\权重研究\mmproj_tensors"
def L(n): return torch.tensor(np.load(f"{M}/{n}.npy").astype(np.float32),device=DEV)
pk=L("v.patch_embd.weight").permute(3,2,0,1).contiguous()  # (1152,3,16,16)
pb=L("v.patch_embd.bias")
pos=L("v.position_embd.weight")
if pos.shape[0]==1152: pos=pos.T  # (2304,1152)
plw=L("v.post_ln.weight"); plb=L("v.post_ln.bias")
mm0=L("mm.0.weight"); mm0b=L("mm.0.bias"); mm2=L("mm.2.weight"); mm2b=L("mm.2.bias")
blocks=[]
for i in range(27):
    blocks.append({k:L(f"v.blk.{i}.{k}") for k in ["ln1.weight","ln1.bias","ln2.weight","ln2.bias","attn_qkv.weight","attn_qkv.bias","attn_out.weight","attn_out.bias","ffn_up.weight","ffn_up.bias","ffn_down.weight","ffn_down.bias"]})
def ln(x,w,b):
    mu=x.mean(-1,keepdim=True); var=x.var(-1,keepdim=True,unbiased=False)
    return (x-mu)/torch.sqrt(var+1e-6)*w+b
def gelu(x): return x*0.5*(1+torch.tanh(torch.sqrt(torch.tensor(2/np.pi,device=DEV))*(x+0.044715*x**3)))
rng=np.random.RandomState(0)
img=torch.tensor(rng.randn(1,3,768,768).astype(np.float32),device=DEV)
patches=F.conv2d(img,pk,pb,stride=16)  # (1,1152,48,48)
x=patches.flatten(2).transpose(1,2)[0]  # (2304,1152)
x=x+pos[:2304]
print("patch emb",tuple(x.shape),flush=True)
nh=16; dh=1152//nh; T=2304
for i,b in enumerate(blocks):
    h=ln(x,b["ln1.weight"],b["ln1.bias"])
    qkv=h@b["attn_qkv.weight"]+b["attn_qkv.bias"]
    q,k,v=qkv.split(1152,dim=-1)
    q=q.view(T,nh,dh).transpose(0,1); k=k.view(T,nh,dh).transpose(0,1); v=v.view(T,nh,dh).transpose(0,1)
    ao=F.scaled_dot_product_attention(q,k,v)  # (nh,T,dh)
    ao=ao.transpose(0,1).reshape(T,1152)
    ao=ao@b["attn_out.weight"]+b["attn_out.bias"]
    x=x+ao
    h=ln(x,b["ln2.weight"],b["ln2.bias"])
    h=gelu(h@b["ffn_up.weight"]+b["ffn_up.bias"])
    h=h@b["ffn_down.weight"]+b["ffn_down.bias"]
    x=x+h
    if i%9==0: print(f"  blk{i} norm{float(x.norm()):.1f}",flush=True)
x=ln(x,plw,plb)
x=x.view(48,48,1152).view(24,2,24,2,1152).permute(0,2,1,3,4).reshape(576,4608)
h=gelu(x@mm0+mm0b)
vit_tokens=h@mm2+mm2b  # (576,2048)
print(f"[完整ViT前向GPU] image768→{vit_tokens.shape[0]} vision tokens×2048 norm{float(vit_tokens[0].norm()):.1f}",flush=True)
np.save(r"C:\权重研究\transfer_35b_9b\vit_full_tokens_demo.npy",vit_tokens.cpu().numpy())
print("保存vit_full_tokens_demo.npy",flush=True)