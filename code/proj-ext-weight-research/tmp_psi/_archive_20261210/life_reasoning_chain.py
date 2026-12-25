# life多步推理思考：GDN召回链组合(中国→北京→城市传递推理)
import sys, numpy as np, torch
sys.path.insert(0, r"D:\研究\life")
from life.model import vocab as V
from life.model.config import Config
from life.model.model import LifeModel
from life.model.gdn import gdn_recurrent
torch.manual_seed(0)
voc=V.Vocab.build("abcdefgh。！？",400)
cfg=Config(vocab_size=voc.size,d=64,heads=4,dk=16,dv=16,ffn=128,chunk=8,window_max=16,
           window_train=(8,16),card_dim=64,k_ret=2,ret_rounds=2,cand_m=8,unit_cap=12,
           min_gap=3,fan=3,hl_base=2.0,pkm_layers=(2,5),pkm_sub=8,pkm_heads=2,pkm_k=4,pkm_dq=8)
m=LifeModel(cfg,voc.end_ids).eval().double()
d=64; H=cfg.heads; dk=cfg.dk; dv=cfg.dv
E=np.random.randn(voc.size,d); E=E/np.linalg.norm(E,axis=1,keepdims=True)
m.emb.weight.data=torch.tensor(E,dtype=torch.float64)
g=m.blocks[0].mix
g.wq.weight.data=torch.eye(H*dk,d,dtype=torch.float64)
g.wk.weight.data=torch.eye(H*dk,d,dtype=torch.float64)
g.wv.weight.data=torch.eye(H*dv,d,dtype=torch.float64)
g.wb.weight.data.zero_(); g.wb.bias=torch.nn.Parameter(torch.full((H,),-10.0,dtype=torch.float64))
g.wg.weight.data.zero_(); g.wg.bias=torch.nn.Parameter(torch.full((H*dv,),10.0,dtype=torch.float64))
g.wo.weight.data=torch.eye(d,H*dv,dtype=torch.float64)
g.A_log.data=torch.full((H,),-10.0,dtype=torch.float64)
g.conv.weight.data.zero_(); g.conv.weight.data[:,0,-1]=1.0
c2i=voc.c2i
# 链token正交键(消干涉): a,b,c,d用正交基
for i,ch in enumerate(['a','b','c','d']):
    E[c2i[ch]]=0; E[c2i[ch],i]=1.0
# 存多条关联(传递推理): a→b, b→c (用词a,b,c代中国,北京,城市)
assoc=[('a','b'),('b','c'),('c','d')]
S=torch.zeros(1,H,dk,dv,dtype=torch.float64)
for ka,vb in assoc:
    key=E[c2i[ka]][:H*dk].reshape(H,dk); val=E[c2i[vb]][:H*dv].reshape(H,dv)
    for h in range(H):
        S[0,h]+=torch.outer(torch.tensor(key[h],dtype=torch.float64),torch.tensor(val[h],dtype=torch.float64))*5.0
def recall(xvec):
    x=torch.tensor(xvec,dtype=torch.float64)[None,None]
    st={"S":S,"conv":torch.zeros(1,cfg.conv_k-1,g.C,dtype=torch.float64)}
    with torch.no_grad():
        out,_=g(x,st)
    return out[0,0].numpy()
i2c={v:k for k,v in c2i.items()}
def nearest(v):
    c=E@v/(np.linalg.norm(E,axis=1)*np.linalg.norm(v)+1e-9)
    return i2c.get(int(c.argmax()),str(int(c.argmax())))
# 多步推理: 查询a → 迭代召回
print("=== life多步传递推理 ===")
cur=E[c2i['a']]
chain=['a']
for step in range(3):
    out=recall(cur)
    nxt=nearest(out)
    chain.append(nxt)
    cur=out/np.linalg.norm(out)
print("推理链:", "→".join(chain))
print("目标 a→b→c→d:", chain==['a','b','c','d'])
# 单步精度
for ka,vb in assoc:
    out=recall(E[c2i[ka]])
    cos=float(out@E[c2i[vb]]/(np.linalg.norm(out)*np.linalg.norm(E[c2i[vb]])))
    print(f"  {ka}→{vb} 召回相似度{cos:.3f}")
print("=> life多步推理思考：GDN召回链组合传递推理(思考组合)")