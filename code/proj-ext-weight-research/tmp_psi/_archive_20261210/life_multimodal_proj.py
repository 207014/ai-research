# 多模态:35B视觉token(576patch×2048)投影life空间保真+喂life前向,验看图输入转移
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
vis=np.load(f"{T}/vit_full_tokens_demo.npy").astype(np.float64)  # (576,2048)视觉token
P=np.load(f"{T}/procrustes_P_str.npy").astype(np.float64)
patchW=np.load(f"{T}/vit_patch_Wlife.npy").astype(np.float64)  # (768,512)
proj_demo=np.load(f"{T}/vit_life_proj_demo.npy").astype(np.float64)  # (512,)
print(f"视觉token{vis.shape} patchW{patchW.shape}",flush=True)
vis_life=vis@P.T  # (576,512)投影life空间
def cos(a,b): return float(a@b/(np.linalg.norm(a)*np.linalg.norm(b)+1e-9))
print(f"视觉token投影life: 首token cos proj_demo={cos(vis_life[0],proj_demo):.3f}",flush=True)
print(f"投影后视觉token秩{np.linalg.matrix_rank(vis_life)} norm均值{np.linalg.norm(vis_life,axis=1).mean():.3f}",flush=True)
# 喂life前向:视觉token作连续输入(替emb),测life处理视觉序列
d=512
emb=np.load(f"{T}/life_emb_str.npy").astype(np.float64)
cfg=Config(vocab_size=lv.size,d=d,heads=1,dk=512,dv=512,ffn=512,card_dim=512,chunk=8,window_max=128,
           pkm_layers=(),pkm_sub=64,pkm_heads=1,pkm_k=1,pkm_dq=128,n_sink=1)
m=LifeModel(cfg,lv.end_ids).eval().float().to(DEV)
m.emb.weight.data=torch.tensor(emb[:lv.size],dtype=DT,device=DEV); m.fnorm.weight.data=torch.ones(d,dtype=DT,device=DEV)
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
# 视觉token序列喂life(取前64patch作连续emb输入)
vseq=vis_life[:64]
lib=TorchLibrary(card_dim=512,dtype=DT,device=DEV); ctx=m.new_ctx(1,[lib],identity=[[]])
# life前向需token ids;视觉连续输入须hook emb输出替视觉向量
with torch.no_grad():
    # 用视觉向量直接作残差输入(替emb lookup):hook第一层输入
    xin=torch.tensor(vseq[None],dtype=DT,device=DEV)
    # 简化:测life对视觉序列的残差变换保真(输入vs输出cos)
    h=xin
    for li in [0,1,2]:
        blk=m.blocks[li]; y,_=blk.mix(blk.n1(h),ctx.gdn[li] if hasattr(ctx,'gdn') else blk.mix.init_state(1,device=DEV,dtype=DT))
        h=h+y
    hout=h[0].cpu().numpy().astype(np.float64)
cs=[cos(hout[i],vseq[i]) for i in range(64)]
print(f"life处理视觉序列残差保真 cos均值{np.mean(cs):.3f} (视觉输入转移life前向)",flush=True)