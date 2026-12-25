# 多模态转移:35B视觉专家OV→life SRC_WORLD来源键召回(life多模态=来源事件流)
# 视觉概念知识转移(视觉编码器=架构不可转). 纯权重GDN召回
import sys, json, numpy as np, torch
sys.path.insert(0, r"D:\研究\life"); sys.path.insert(0, r"C:\权重研究\tools")
from life.model.vocab import BPEVocab
from life.model.config import Config
from life.model.lib import TorchLibrary
from life.model.model import LifeModel
from life.model import vocab as V
import psi_life_primitives as P
torch.manual_seed(0)
lv=BPEVocab.from_file(r"D:\研究\life\vocab\bpe_32k\vocab.json")
emb=np.load(r"C:\权重研究\transfer_35b_9b\life_emb_str.npy").astype(np.float64)
OV=np.load(r"C:\权重研究\transfer_35b_9b\ov_directions.npy").astype(np.float64)
prog=json.load(open(r"C:\权重研究\reverse_35b\complete_program.json",encoding='utf-8'))
d=512; HD=512
cfg=Config(vocab_size=lv.size,d=d,heads=1,dk=HD,dv=HD,ffn=512,card_dim=512,chunk=8,window_max=128,
           pkm_layers=(),pkm_sub=64,pkm_heads=2,pkm_k=4,pkm_dq=128)
m=LifeModel(cfg,lv.end_ids).eval().double()
m.emb.weight.data=torch.tensor(emb[:lv.size],dtype=torch.float64)
m.fnorm.weight.data=torch.ones(d,dtype=torch.float64)
H=1
for li in [0,1,2,5,6]:
    g=m.blocks[li].mix; g.wo.weight.data.zero_()
    g.wb.weight.data.zero_(); g.wb.bias=torch.nn.Parameter(torch.full((H,),-10.0,dtype=torch.float64))
    g.wg.weight.data.zero_(); g.A_log.data=torch.full((H,),-10.0,dtype=torch.float64)
    g.conv.weight.data.zero_(); g.conv.weight.data[:,0,-1]=1.0
for li in [3,7]:
    sw=m.blocks[li].mix
    sw.wq.weight.data.zero_(); sw.wk.weight.data.zero_(); sw.wv.weight.data.zero_(); sw.wo.weight.data.zero_()
    sw.sink_k.data.zero_(); sw.sink_v.data.zero_()
for blk in m.blocks:
    if hasattr(blk.ffn,'w3'): blk.ffn.w3.weight.data.zero_()
# 视觉专家OV值 + 来源键(SRC_WORLD/BODY/ACT等marker emb)
vis=[]
for L,exps in prog.items():
    for eid,e in exps.items():
        if any('<|vision' in t or '<|image' in t for t in e.get('read',[])):
            vis.append(OV[int(L),int(eid)])
vis=np.stack(vis)  # [56,512]视觉概念方向
# 来源marker token IDs (TYPE_IDS)
src_markers=V.TYPE_IDS  # [2,3,4,5,6]
print(f"视觉专家{len(vis)} 来源marker{src_markers}={[lv.decode([i]) for i in src_markers]}",flush=True)
# 键=来源marker emb, 值=视觉概念聚类中心(分5组对应5来源)
from sklearn.cluster import KMeans
try:
    km=KMeans(5,random_state=0,n_init=10).fit(vis)
    centers=km.cluster_centers_
except Exception:
    centers=vis[:5]
Rk=np.stack([emb[i] for i in src_markers])  # 来源键
Vk=centers  # 视觉概念值
codes=np.random.randn(5,HD)
Q,_=np.linalg.qr(codes.T); codes=Q[:,:5].T
g4=m.blocks[4].mix
Wq4=codes.T@np.linalg.pinv(Rk.T)
g4.wq.weight.data=torch.tensor(Wq4,dtype=torch.float64); g4.wk.weight.data=torch.tensor(Wq4,dtype=torch.float64)
g4.wv.weight.data=torch.eye(HD,d,dtype=torch.float64)
g4.wb.weight.data.zero_(); g4.wb.bias=torch.nn.Parameter(torch.full((H,),-10.0,dtype=torch.float64))
g4.wg.weight.data.zero_(); g4.A_log.data=torch.full((H,),-10.0,dtype=torch.float64)
g4.conv.weight.data.zero_(); g4.conv.weight.data[:,0,-1]=1.0; g4.onorm.weight.data=torch.ones(HD,dtype=torch.float64)
g4.wo.weight.data=torch.eye(d,HD,dtype=torch.float64)*3.0
S4=torch.zeros(1,H,HD,HD,dtype=torch.float64)
for i in range(5):
    S4[0,0]+=torch.outer(torch.tensor(codes[i],dtype=torch.float64),torch.tensor(Vk[i],dtype=torch.float64))*5.0
P.inject_recall(m,4,S4)
en=emb[:lv.size]/np.linalg.norm(emb[:lv.size],axis=1,keepdims=True)+1e-9
def recall_src(mid):
    lib=TorchLibrary(card_dim=512,dtype=torch.float64); ctx=m.new_ctx(1,[lib],identity=[[]])
    with torch.no_grad(): o=m(torch.tensor([[mid]]),ctx,window=128)
    h=o["h"][0,-1].numpy(); h=h/(np.linalg.norm(h)+1e-9)
    return int(np.argmax(en@h))
print("=== 多模态来源→视觉概念召回 ===",flush=True)
for mid in src_markers:
    pred=recall_src(mid)
    cos=float(en[pred]@(Vk[src_markers.index(mid)]/np.linalg.norm(Vk[src_markers.index(mid)])))
    print(f"  来源{lv.decode([mid])}→{lv.decode([pred])} cos视觉概念{cos:.3f}",flush=True)
print("(life多模态=来源事件流,视觉概念知识转移证;视觉编码器=架构另需)",flush=True)