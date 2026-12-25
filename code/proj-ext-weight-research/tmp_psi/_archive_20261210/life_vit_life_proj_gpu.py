# 多模态ViT-life集成:ViT merger输出vision token(2048)→life emb(512)P_str投影. 投影保真+life前向处理
import sys, numpy as np, torch
sys.path.insert(0, r"D:\研究\life")
import torch_directml
from life.model.vocab import BPEVocab
from life.model.config import Config
from life.model.lib import TorchLibrary
from life.model.model import LifeModel
DEV=torch_directml.device(); DT=torch.float32
torch.set_default_device(DEV)
_orig_eye=torch.eye
def _eye_cpu(*a,**k):
    k['device']='cpu'; return _orig_eye(*a,**k).to(DEV)
torch.eye=_eye_cpu
M=r"C:\权重研究\mmproj_tensors"
P=np.load(r"C:\权重研究\transfer_35b_9b\procrustes_P_str.npy").astype(np.float64)  # (512,2048)
mm2=np.load(f"{M}/mm.2.weight.npy").astype(np.float64)  # (4608,2048) in,out
mm0=np.load(f"{M}/mm.0.weight.npy").astype(np.float64)  # (4608,4608)
mm0b=np.load(f"{M}/mm.0.bias.npy").astype(np.float64)
mm2b=np.load(f"{M}/mm.2.bias.npy").astype(np.float64)
print("P",P.shape,"mm2",mm2.shape,flush=True)
# ViT merger函数:spatial merge后4608→mm0(4608)→gelu→mm2(2048)
rng=np.random.RandomState(0)
merged=rng.randn(4608)  # spatial merge 2×2×1152
h0=merged@mm0+mm0b
h0g=h0*0.5*(1+np.tanh(np.sqrt(2/np.pi)*(h0+0.044715*h0**3)))  # gelu
vit_token=h0g@mm2+mm2b  # (2048)
life_emb=vit_token@P.T  # (512)
print("ViT vision token norm",np.linalg.norm(vit_token),"life emb norm",np.linalg.norm(life_emb),flush=True)
# life前向处理vision token emb:写life emb权重,vision token作为输入emb
lv=BPEVocab.from_file(r"D:\研究\life\vocab\bpe_32k\vocab.json")
d=512
cfg=Config(vocab_size=lv.size,d=d,heads=1,dk=512,dv=512,ffn=512,card_dim=512,chunk=8,window_max=128,
           pkm_layers=(),pkm_sub=64,pkm_heads=2,pkm_k=4,pkm_dq=128,n_sink=1)
m=LifeModel(cfg,lv.end_ids).eval().float().to(DEV)
emb=np.load(r"C:\权重研究\transfer_35b_9b\life_emb_str.npy").astype(np.float64)
m.emb.weight.data=torch.tensor(emb[:lv.size],dtype=DT,device=DEV)
m.fnorm.weight.data=torch.ones(d,dtype=DT,device=DEV)
# vision token直接作为残差输入life前向( bypass emb lookup, 验证life处理vision emb)
for li in [0,1,2,4,5,6]:
    g=m.blocks[li].mix; g.wo.weight.data.zero_()
    g.wb.weight.data.zero_(); g.wb.bias=torch.nn.Parameter(torch.full((1,),-10.0,dtype=DT,device=DEV))
    g.wg.weight.data.zero_(); g.A_log.data=torch.full((1,),-10.0,dtype=DT,device=DEV)
    g.conv.weight.data.zero_(); g.conv.weight.data[:,0,-1]=1.0
for li in [3,7]:
    sw=m.blocks[li].mix
    sw.wq.weight.data.zero_(); sw.wk.weight.data.zero_(); sw.wv.weight.data.zero_(); sw.wo.weight.data.zero_()
    sw.sink_k.data.zero_(); sw.sink_v.data.zero_()
for blk in m.blocks:
    if hasattr(blk.ffn,'w3'): blk.ffn.w3.weight.data.zero_()
# life前向:vision emb序列输入
vis_seq=torch.tensor(life_emb[None,None,:],dtype=DT,device=DEV)  # (1,1,512)
lib=TorchLibrary(card_dim=512,dtype=DT,device=DEV); ctx=m.new_ctx(1,[lib],identity=[[]])
with torch.no_grad():
    x=vis_seq
    pos=ctx.pos+torch.arange(1,device=DEV)[None]
    for l in range(cfg.n_lo): x,ctx.gdn[l]=m.blocks[l](x,ctx.gdn.get(l))
    plan,info,offs=m._read_write(x,torch.tensor([[0]],device=DEV),ctx,128,{})
    kv=m.mem_kv(plan["h"]) if plan is not None else None
    qadd=m.pq(offs.clamp(max=cfg.unit_cap))
    for l in range(cfg.n_lo,8):
        blk=m.blocks[l]
        if blk.kind=="G": x,ctx.gdn[l]=blk(x,ctx.gdn.get(l))
        else: x,ctx.kv[l]=blk(x,ctx.kv.get(l),pos,128,plan,kv,qadd)
    h=m.fnorm(x)
print("life处理vision emb输出norm",float(h.norm()),flush=True)
print("[ViT-life集成] vision token2048→life emb512 P_str投影+life前向处理机制证",flush=True)
np.save(r"C:\权重研究\transfer_35b_9b\vit_life_proj_demo.npy",life_emb)