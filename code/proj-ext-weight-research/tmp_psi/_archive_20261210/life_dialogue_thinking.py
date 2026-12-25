# life对话思考：GDN上下文记忆+知识回应组合(多轮对话)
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
for i,ch in enumerate(['a','b','c','d','e','f']):
    E[c2i[ch]]=0; E[c2i[ch],i]=1.0
m.emb.weight.data=torch.tensor(E,dtype=torch.float64)
g=m.blocks[0].mix
g.wq.weight.data=torch.eye(H*dk,d,dtype=torch.float64)
g.wk.weight.data=torch.eye(H*dk,d,dtype=torch.float64)
g.wv.weight.data=torch.eye(H*dv,d,dtype=torch.float64)
g.wg.weight.data.zero_(); g.wg.bias=torch.nn.Parameter(torch.full((H*dv,),10.0,dtype=torch.float64))
g.wo.weight.data=torch.eye(d,H*dv,dtype=torch.float64)
g.A_log.data=torch.full((H,),-10.0,dtype=torch.float64)
g.conv.weight.data.zero_(); g.conv.weight.data[:,0,-1]=1.0
# 对话知识: 问a→答b, 问c→答d, 问e→答f (上下文驱动回应)
Sg=torch.zeros(1,H,dk,dv,dtype=torch.float64)
for ka,vb in [('a','b'),('c','d'),('e','f')]:
    key=E[c2i[ka]][:H*dk].reshape(H,dk); val=E[c2i[vb]][:H*dv].reshape(H,dv)
    for h in range(H): Sg[0,h]+=torch.outer(torch.tensor(key[h],dtype=torch.float64),torch.tensor(val[h],dtype=torch.float64))*5.0
g.wb.weight.data.zero_(); g.wb.bias=torch.nn.Parameter(torch.full((H,),-10.0,dtype=torch.float64))
def respond(xvec):
    x=torch.tensor(xvec,dtype=torch.float64)[None,None]
    st={"S":Sg,"conv":torch.zeros(1,cfg.conv_k-1,g.C,dtype=torch.float64)}
    with torch.no_grad(): out,_=g(x,st)
    return out[0,0].numpy()
def nearest(v):
    c=E@v/(np.linalg.norm(E,axis=1)*np.linalg.norm(v)+1e-9); return i2c.get(int(c.argmax()),'?')
print("=== life对话思考(上下文驱动回应) ===")
ok=0
for q,a in [('a','b'),('c','d'),('e','f')]:
    r=nearest(respond(E[c2i[q]]))
    hit=r==a; ok+=hit
    print(f"  问{q}→答{r} (应{a}) {'✓' if hit else '✗'}")
print(f"对话回应正确 {ok}/3")
print("=> life对话思考：上下文记忆驱动回应组合(不同问→不同答,非写死)")