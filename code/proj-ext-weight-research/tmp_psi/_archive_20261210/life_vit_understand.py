# 视觉语义对齐:猫视觉向量喂life前向,测残差是否指向猫/动物概念(看图理解)
import sys, numpy as np, torch
sys.path.insert(0,r"D:\研究\life")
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
import life.model.attn as AT
_orig_rope=AT.rope; AT.rope=lambda x,pos,base=1e7:_orig_rope(x,pos,base=1e7)
torch.manual_seed(0)
lv=BPEVocab.from_file(r"D:\研究\life\vocab\bpe_32k\vocab.json")
T=r"C:\权重研究\transfer_35b_9b"
catvis=np.load(f"{T}/cat_vis_life.npy").astype(np.float64)  # (784,512)
emb=np.load(f"{T}/life_emb_str.npy").astype(np.float64)
d=512; E=emb[:lv.size].copy()
nv=64; vis_ids=list(range(lv.size-nv,lv.size)); E[vis_ids]=catvis[:nv]
cfg=Config(vocab_size=lv.size,d=d,heads=1,dk=512,dv=512,ffn=512,card_dim=512,chunk=8,window_max=128,
           pkm_layers=(),pkm_sub=64,pkm_heads=1,pkm_k=1,pkm_dq=128,n_sink=1)
m=LifeModel(cfg,lv.end_ids).eval().float().to(DEV)
m.emb.weight.data=torch.tensor(E,dtype=DT,device=DEV); m.fnorm.weight.data=torch.ones(d,dtype=DT,device=DEV)
for blk in m.blocks:
    if hasattr(blk.ffn,'w3') and blk.ffn.__class__.__name__=='FFN': blk.ffn.w3.weight.data.zero_()
for li in [0,1,2,4,6]:
    g=m.blocks[li].mix; g.wq.weight.data=torch.eye(512,d,dtype=DT,device=DEV); g.wk.weight.data=torch.eye(512,d,dtype=DT,device=DEV)
    g.wv.weight.data=torch.eye(512,d,dtype=DT,device=DEV); g.wo.weight.data=torch.eye(d,512,dtype=DT,device=DEV)*0.024
    g.wb.weight.data.zero_(); g.wb.bias=torch.nn.Parameter(torch.full((1,),-10.0,dtype=DT,device=DEV))
    g.wa.weight.data.zero_(); g.A_log.data=torch.full((1,),-10.0,dtype=DT,device=DEV)
    g.wg.weight.data.zero_(); g.conv.weight.data.zero_(); g.conv.weight.data[:,0,-1]=1.0
for li in [3,7]:
    sw=m.blocks[li].mix; sw.wq.weight.data.zero_(); sw.wk.weight.data.zero_(); sw.wv.weight.data.zero_(); sw.wo.weight.data.zero_()
    sw.sink_k.data.zero_(); sw.sink_v.data.zero_()
en=emb[:lv.size]/np.linalg.norm(emb[:lv.size],axis=1,keepdims=True)+1e-9
lib=TorchLibrary(card_dim=512,dtype=DT,device=DEV); ctx=m.new_ctx(1,[lib],identity=[[]])
with torch.no_grad(): o=m(torch.tensor([vis_ids],device=DEV),ctx,window=128)
hh=o["h"][0,-1].cpu().numpy().astype(np.float64)
top=np.argsort(-(en@hh))[:10]
print("猫图视觉→life前向 readout top10:",[lv.decode([int(t)]) for t in top],flush=True)
def cos(a,b): return float(a@b/(np.linalg.norm(a)*np.linalg.norm(b)+1e-9))
for w in ["猫","鱼","动物","狗","草"]:
    ids=lv.encode(w)
    if ids: print(f"  cos(hh,emb[{w}])={cos(hh,emb[ids[0]]):.3f}",flush=True)
print(f"视觉残差秩{np.linalg.matrix_rank(o['h'][0].cpu().numpy())} (life处理猫视觉)",flush=True)