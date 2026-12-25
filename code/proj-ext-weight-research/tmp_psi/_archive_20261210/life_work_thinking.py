# life干活思考：计算组合(GDN序列+算术映射)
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
# 数字概念正交: a=1 b=2 c=3 d=4 e=5 f=6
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
g.wb.weight.data.zero_(); g.wb.bias=torch.nn.Parameter(torch.full((H,),-10.0,dtype=torch.float64))
# 加法规则记忆: 1+1=2(a→b), 1+2=3, 2+2=4, 2+3=5, 3+3=6
# 用组合键: 输入对(x,y)→和。简化:单键加法表 a→b(1→2),b→c(2→3),c→d(3→4),d→e(4→5),e→f(5→6) = 加1计算
Sg=torch.zeros(1,H,dk,dv,dtype=torch.float64)
for ka,vb in [('a','b'),('b','c'),('c','d'),('d','e'),('e','f')]:
    key=E[c2i[ka]][:H*dk].reshape(H,dk); val=E[c2i[vb]][:H*dv].reshape(H,dv)
    for h in range(H): Sg[0,h]+=torch.outer(torch.tensor(key[h],dtype=torch.float64),torch.tensor(val[h],dtype=torch.float64))*5.0
def compute(xvec):
    x=torch.tensor(xvec,dtype=torch.float64)[None,None]
    st={"S":Sg,"conv":torch.zeros(1,cfg.conv_k-1,g.C,dtype=torch.float64)}
    with torch.no_grad(): out,_=g(x,st)
    return out[0,0].numpy()
def nearest(v):
    c=E@v/(np.linalg.norm(E,axis=1)*np.linalg.norm(v)+1e-9); return i2c.get(int(c.argmax()),'?')
print("=== life干活思考：加1计算 ===")
ok=0
for x,y in [('a','b'),('b','c'),('c','d'),('d','e'),('e','f')]:
    r=nearest(compute(E[c2i[x]])); hit=r==y; ok+=hit
    print(f"  {x}+1={r} (应{y}) {'✓' if hit else '✗'}")
print(f"计算正确 {ok}/5")
# 多步计算: 1+1+1=3 (a→b→c)
cur=E[c2i['a']]
for _ in range(2): cur=compute(cur); cur=cur/np.linalg.norm(cur)
print(f"  1+1+1={nearest(cur)} (应c=3) {nearest(cur)=='c'}")
print("=> life干活思考：计算组合(加1+多步累加)")