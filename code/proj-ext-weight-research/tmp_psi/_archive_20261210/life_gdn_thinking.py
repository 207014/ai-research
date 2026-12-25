# life GDN归纳召回思考：内容记忆存键→值,查询召回(无RoPE,思考基本动作)
import sys, numpy as np, torch
sys.path.insert(0, r"D:\研究\life")
from life.model import vocab as V
from life.model.config import Config
from life.model.model import LifeModel
torch.manual_seed(0)
voc=V.Vocab.build("abcdefgh。！？",400)
cfg=Config(vocab_size=voc.size,d=64,heads=4,dk=16,dv=16,ffn=128,chunk=8,window_max=16,
           window_train=(8,16),card_dim=64,k_ret=2,ret_rounds=2,cand_m=8,unit_cap=12,
           min_gap=3,fan=3,hl_base=2.0,pkm_layers=(2,5),pkm_sub=8,pkm_heads=2,pkm_k=4,pkm_dq=8)
m=LifeModel(cfg,voc.end_ids).eval().double()
d=64; H=cfg.heads; dk=cfg.dk; dv=cfg.dv
E=np.random.randn(voc.size,d); E=E/np.linalg.norm(E,axis=1,keepdims=True)
m.emb.weight.data=torch.tensor(E,dtype=torch.float64)
g=m.blocks[0].mix  # G层GDN
# wq/wk/wv=embed投影(内容基), 取前H*dk维
g.wq.weight.data=torch.eye(H*dk,d,dtype=torch.float64)
g.wk.weight.data=torch.eye(H*dk,d,dtype=torch.float64)
g.wv.weight.data=torch.eye(H*dv,d,dtype=torch.float64)
# beta=0纯召回(不写), wg门开, wo直通
g.wb.weight.data.zero_(); g.wb.bias=torch.nn.Parameter(torch.full((H,),-10.0,dtype=torch.float64))
g.wg.weight.data.zero_(); g.wg.bias=torch.nn.Parameter(torch.full((H*dv,),10.0,dtype=torch.float64))
g.wo.weight.data=torch.eye(d,H*dv,dtype=torch.float64)
g.A_log.data=torch.full((H,),-10.0,dtype=torch.float64)  # 衰减极慢(记忆保持)
g.conv.weight.data.zero_(); g.conv.weight.data[:,0,-1]=1.0  # conv直通当前tap
# 注入关联: 会→飞 (key=会emb投影, value=飞emb投影), 每头存
c2i=voc.c2i
key=E[c2i['b']][:H*dk].reshape(H,dk)   # b=key
val=E[c2i['c']][:H*dv].reshape(H,dv)   # c=value(召回目标)
S=torch.zeros(1,H,dk,dv,dtype=torch.float64)
for h in range(H):
    S[0,h]=torch.outer(torch.tensor(key[h],dtype=torch.float64),torch.tensor(val[h],dtype=torch.float64))*5.0
# 直接调GDN forward, 注入state, 查询b→应召回c
x=torch.tensor(E[c2i['b']],dtype=torch.float64)[None,None]  # (1,1,64)查询b
st={"S":S,"conv":torch.zeros(1,cfg.conv_k-1,g.C,dtype=torch.float64)}
with torch.no_grad():
    out,newst=g(x,st)
outv=out[0,0]
# 召回方向应接近c
cos_c=float(outv@torch.tensor(E[c2i['c']],dtype=torch.float64)/(outv.norm()*np.linalg.norm(E[c2i['c']])+1e-9))
cos_b=float(outv@torch.tensor(E[c2i['b']],dtype=torch.float64)/(outv.norm()*np.linalg.norm(E[c2i['b']])+1e-9))
print(f"GDN归纳召回: 查询b → 输出与c(目标)相似度{cos_c:.3f}, 与b(查询)相似度{cos_b:.3f}")
print(f"召回正确(c>b): {cos_c>cos_b}")
print("=> life GDN内容记忆归纳召回=思考基本动作(无RoPE,内容基)")