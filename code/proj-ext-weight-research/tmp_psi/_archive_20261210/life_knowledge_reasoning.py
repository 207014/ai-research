# life知识推理组合思考：PKM知识(麻雀是鸟)+GDN推理(鸟会飞)→麻雀会飞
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
c2i=voc.c2i; i2c={v:k for k,v in c2i.items()}
# 概念正交基: a=麻雀 b=鸟 c=飞 d=会
for i,ch in enumerate(['a','b','c','d']):
    E[c2i[ch]]=0; E[c2i[ch],i]=1.0
m.emb.weight.data=torch.tensor(E,dtype=torch.float64)
# GDN推理层: 鸟→飞 (b→c, 鸟会飞)
g=m.blocks[0].mix
for w in [g.wq,g.wk,g.wv]: w.weight.data=torch.eye(H*dk if w!=g.wv else H*dv,d,dtype=torch.float64)
g.wb.weight.data.zero_(); g.wb.bias=torch.nn.Parameter(torch.full((H,),-10.0,dtype=torch.float64))
g.wg.weight.data.zero_(); g.wg.bias=torch.nn.Parameter(torch.full((H*dv,),10.0,dtype=torch.float64))
g.wo.weight.data=torch.eye(d,H*dv,dtype=torch.float64)
g.A_log.data=torch.full((H,),-10.0,dtype=torch.float64)
g.conv.weight.data.zero_(); g.conv.weight.data[:,0,-1]=1.0
Sg=torch.zeros(1,H,dk,dv,dtype=torch.float64)
key=E[c2i['b']][:H*dk].reshape(H,dk); val=E[c2i['c']][:H*dv].reshape(H,dv)  # 鸟→飞
for h in range(H): Sg[0,h]=torch.outer(torch.tensor(key[h],dtype=torch.float64),torch.tensor(val[h],dtype=torch.float64))*5.0
# PKM知识层: 麻雀→鸟 (a→b, 麻雀是鸟)
pkm=[b.ffn for b in m.blocks if hasattr(b.ffn,'k1')][0]
half=cfg.pkm_dq//2; n=cfg.pkm_sub
m.mem_values.weight.data[0]=torch.tensor(E[c2i['b']],dtype=torch.float64)  # 格0=鸟
pkm.k1.data[0,:]=torch.tensor(np.tile(E[c2i['a']][:half]/np.linalg.norm(E[c2i['a']][:half]),(n,1)),dtype=torch.float64)
pkm.k2.data[0,:]=torch.tensor(np.tile(E[c2i['a']][:half]/np.linalg.norm(E[c2i['a']][:half]),(n,1)),dtype=torch.float64)
wq=np.zeros((cfg.pkm_heads*cfg.pkm_dq,d)); wq[0:half]=np.eye(half,d); wq[half:2*half]=np.eye(half,d)
pkm.wq.weight.data=torch.tensor(wq,dtype=torch.float64); pkm.k=1
def gdn_recall(xvec):
    x=torch.tensor(xvec,dtype=torch.float64)[None,None]
    st={"S":Sg,"conv":torch.zeros(1,cfg.conv_k-1,g.C,dtype=torch.float64)}
    with torch.no_grad(): out,_=g(x,st)
    return out[0,0].numpy()
def pkm_recall(xvec):
    x=torch.tensor(xvec,dtype=torch.float64)[None]
    with torch.no_grad():
        idx,w,gg=pkm.lookup(x)
        return m.mem_values.weight[idx[0,0,0]].numpy()
def nearest(v):
    c=E@v/(np.linalg.norm(E,axis=1)*np.linalg.norm(v)+1e-9); return i2c.get(int(c.argmax()),'?')
# 推理: 麻雀(a) →PKM知识→鸟(b) →GDN推理→飞(c)
print("=== life知识推理组合 ===")
step1=pkm_recall(E[c2i['a']])   # 麻雀→鸟
print(f"  麻雀→(PKM知识)→{nearest(step1)} (应鸟b)")
step2=gdn_recall(step1)          # 鸟→飞
print(f"  鸟→(GDN推理)→{nearest(step2)} (应飞c)")
print(f"  完整推理 麻雀→鸟→飞: {nearest(step1)=='b' and nearest(step2)=='c'}")
print("=> life知识+推理组合思考：PKM知识(麻雀是鸟)+GDN推理(鸟会飞)→麻雀会飞")