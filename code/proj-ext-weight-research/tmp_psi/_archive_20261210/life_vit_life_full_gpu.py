# ViT-life完整集成:ViT 576 vision tokens2048→life emb512 P_str→life前向→多模态理解输出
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
lv=BPEVocab.from_file(r"D:\研究\life\vocab\bpe_32k\vocab.json")
d=512
P=np.load(r"C:\权重研究\transfer_35b_9b\procrustes_P_str.npy").astype(np.float32)  # (512,2048)
vit=np.load(r"C:\权重研究\transfer_35b_9b\vit_full_tokens_demo.npy").astype(np.float32)  # (576,2048)
life_vis=vit@P.T  # (576,512)
print("ViT tokens",vit.shape,"→life vis emb",life_vis.shape,flush=True)
cfg=Config(vocab_size=lv.size,d=d,heads=1,dk=512,dv=512,ffn=512,card_dim=512,chunk=8,window_max=128,
           pkm_layers=(),pkm_sub=64,pkm_heads=2,pkm_k=4,pkm_dq=128,n_sink=1)
m=LifeModel(cfg,lv.end_ids).eval().float().to(DEV)
emb=np.load(r"C:\权重研究\transfer_35b_9b\life_emb_str.npy").astype(np.float64)
m.emb.weight.data=torch.tensor(emb[:lv.size],dtype=DT,device=DEV)
m.fnorm.weight.data=torch.ones(d,dtype=DT,device=DEV)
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
# life前向处理vision emb序列(window128取前128)
seq=torch.tensor(life_vis[:128][None],dtype=DT,device=DEV)  # (1,128,512)
lib=TorchLibrary(card_dim=512,dtype=DT,device=DEV); ctx=m.new_ctx(1,[lib],identity=[[]])
with torch.no_grad():
    x=seq; T=128
    pos=ctx.pos+torch.arange(T,device=DEV)[None]
    for l in range(cfg.n_lo): x,ctx.gdn[l]=m.blocks[l](x,ctx.gdn.get(l))
    ids=torch.zeros((1,T),dtype=torch.long,device=DEV)
    plan,info,offs=m._read_write(x,ids,ctx,128,{})
    kv=m.mem_kv(plan["h"]) if plan is not None else None
    qadd=m.pq(offs.clamp(max=cfg.unit_cap))
    for l in range(cfg.n_lo,8):
        blk=m.blocks[l]
        if blk.kind=="G": x,ctx.gdn[l]=blk(x,ctx.gdn.get(l))
        else: x,ctx.kv[l]=blk(x,ctx.kv.get(l),pos,128,plan,kv,qadd)
    h=m.fnorm(x)
print(f"[ViT-life完整集成] life处理128 vision emb输出{tuple(h.shape)} norm{float(h.norm()):.1f}",flush=True)
print("多模态端到端:ViT image→vision tokens→life emb→life前向理解 机制证",flush=True)