# 多模态正确视觉基:P_vis视觉token SVD,视觉向量存emb特殊id(纯权重连续输入),life前向原生处理视觉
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
vis=np.load(f"{T}/vit_full_tokens_demo.npy").astype(np.float64)  # (576,2048)
# 视觉专属投影基P_vis:视觉token SVD top512(视觉几何)
vc=vis-vis.mean(0); _,_,Vt=np.linalg.svd(vc,full_matrices=False)
P_vis=Vt[:512]  # (512,2048)
vis_life=vis@P_vis.T  # (576,512)
vis_life=vis_life/(np.linalg.norm(vis_life,axis=1,keepdims=True)+1e-9)
print(f"视觉基P_vis投影 life秩{np.linalg.matrix_rank(vis_life)} (视觉几何保留)",flush=True)
d=512
emb=np.load(f"{T}/life_emb_str.npy").astype(np.float64)
E=emb[:lv.size].copy()
# 视觉token存emb表末尾576特殊id(纯权重连续输入接口)
nv=576; vis_ids=list(range(lv.size-nv,lv.size))
E[vis_ids]=vis_life
cfg=Config(vocab_size=lv.size,d=d,heads=1,dk=512,dv=512,ffn=512,card_dim=512,chunk=8,window_max=128,
           pkm_layers=(),pkm_sub=64,pkm_heads=1,pkm_k=1,pkm_dq=128,n_sink=1)
m=LifeModel(cfg,lv.end_ids).eval().float().to(DEV)
m.emb.weight.data=torch.tensor(E,dtype=DT,device=DEV); m.fnorm.weight.data=torch.ones(d,dtype=DT,device=DEV)
for blk in m.blocks:
    if hasattr(blk.ffn,'w3') and blk.ffn.__class__.__name__=='FFN': blk.ffn.w3.weight.data.zero_()
for li in [0,1,2,4,6]:
    g=m.blocks[li].mix; g.wq.weight.data=torch.eye(512,d,dtype=DT,device=DEV); g.wk.weight.data=torch.eye(512,d,dtype=DT,device=DEV)
    g.wv.weight.data=torch.eye(512,d,dtype=DT,device=DEV); g.wo.weight.data=torch.eye(d,512,dtype=DT,device=DEV)*0.1
    g.wb.weight.data.zero_(); g.wb.bias=torch.nn.Parameter(torch.full((1,),-10.0,dtype=DT,device=DEV))
    g.wa.weight.data.zero_(); g.A_log.data=torch.full((1,),-10.0,dtype=DT,device=DEV)
    g.wg.weight.data.zero_(); g.conv.weight.data.zero_(); g.conv.weight.data[:,0,-1]=1.0
for li in [3,7]:
    sw=m.blocks[li].mix; sw.wq.weight.data.zero_(); sw.wk.weight.data.zero_(); sw.wv.weight.data.zero_(); sw.wo.weight.data.zero_()
    sw.sink_k.data.zero_(); sw.sink_v.data.zero_()
# life前向原生处理视觉序列(视觉id作输入)
seq=vis_ids[:64]
lib=TorchLibrary(card_dim=512,dtype=DT,device=DEV); ctx=m.new_ctx(1,[lib],identity=[[]])
with torch.no_grad(): o=m(torch.tensor([seq],device=DEV),ctx,window=128)
hh=o["h"][0].cpu().numpy().astype(np.float64)  # (64,512)
def cos(a,b): return float(a@b/(np.linalg.norm(a)*np.linalg.norm(b)+1e-9))
cs=[cos(hh[i],vis_life[i]) for i in range(64)]
print(f"life前向处理视觉序列 残差保真cos均值{np.mean(cs):.3f} 最小{np.min(cs):.3f} (视觉输入life原生处理)",flush=True)
print(f"视觉序列残差秩{np.linalg.matrix_rank(hh)} (life变换后视觉信息)",flush=True)
np.save(f"{T}/P_vis.npy",P_vis); np.save(f"{T}/vis_life.npy",vis_life)
print("已存 P_vis.npy/vis_life.npy (视觉专属基+life视觉向量)",flush=True)