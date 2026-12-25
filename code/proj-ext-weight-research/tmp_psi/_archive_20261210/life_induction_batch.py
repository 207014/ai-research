# 批量归纳泛化验证:多模式A B...A→B,证挑选律鲁棒(非单例). life真实前向零训练
import sys, numpy as np, torch
sys.path.insert(0, r"D:\研究\life")
from life.model.vocab import BPEVocab
from life.model.config import Config
from life.model.lib import TorchLibrary
from life.model.model import LifeModel
import life.model.attn as attn
torch.manual_seed(0)
lv=BPEVocab.from_file(r"D:\研究\life\vocab\bpe_32k\vocab.json")
d=512; HD=512
A=slice(0,128); B=slice(128,256); O=slice(256,384); Ps=slice(384,512)
emb=np.load(r"C:\权重研究\transfer_35b_9b\life_emb_str.npy").astype(np.float64)
E=np.zeros((lv.size,d)); E[:,A]=emb[:,:128]
attn.rope=lambda x,pos,base=10000.0: x
cfg=Config(vocab_size=lv.size,d=d,heads=1,dk=HD,dv=HD,ffn=512,card_dim=512,chunk=8,window_max=128,
           pkm_layers=(),pkm_sub=64,pkm_heads=2,pkm_k=4,pkm_dq=128,n_sink=1)
m=LifeModel(cfg,lv.end_ids).eval().double()
m.emb.weight.data=torch.tensor(E,dtype=torch.float64)
m.fnorm.weight.data=torch.ones(d,dtype=torch.float64)
H=1
for li in [0,1,2,4,5,6]:
    g=m.blocks[li].mix; g.wo.weight.data.zero_()
    g.wb.weight.data.zero_(); g.wb.bias=torch.nn.Parameter(torch.full((H,),-10.0,dtype=torch.float64))
    g.wg.weight.data.zero_(); g.A_log.data=torch.full((H,),-10.0,dtype=torch.float64)
    g.conv.weight.data.zero_(); g.conv.weight.data[:,0,-1]=1.0
for blk in m.blocks:
    if hasattr(blk.ffn,'w3'): blk.ffn.w3.weight.data.zero_()
swa3=m.blocks[3].mix
WQ=np.zeros((HD,d)); WK=np.zeros((HD,d)); WV=np.zeros((HD,d)); WO=np.zeros((d,HD))
WQ[Ps,Ps]=np.eye(128)
for s in range(127): WK[384+s+1, 384+s]=1.0
WV[A,A]=np.eye(128); WO[B,A]=np.eye(128)
swa3.wq.weight.data=torch.tensor(WQ,dtype=torch.float64); swa3.wk.weight.data=torch.tensor(WK,dtype=torch.float64)
swa3.wv.weight.data=torch.tensor(WV,dtype=torch.float64); swa3.wo.weight.data=torch.tensor(WO,dtype=torch.float64)
swa3.sink_k.data.zero_(); swa3.sink_v.data.zero_()
m.blocks[3].n1.weight.data[384:512]=10.0; m.blocks[3].n1.weight.data[0:128]=3.0
swa7=m.blocks[7].mix
WQ7=np.zeros((HD,d)); WK7=np.zeros((HD,d)); WV7=np.zeros((HD,d)); WO7=np.zeros((d,HD))
WQ7[A,A]=np.eye(128); WK7[A,B]=np.eye(128); WV7[A,A]=np.eye(128); WO7[A,A]=np.eye(128)
swa7.wq.weight.data=torch.tensor(WQ7,dtype=torch.float64); swa7.wk.weight.data=torch.tensor(WK7,dtype=torch.float64)
swa7.wv.weight.data=torch.tensor(WV7,dtype=torch.float64); swa7.wo.weight.data=torch.tensor(WO7,dtype=torch.float64)
swa7.sink_k.data.zero_(); swa7.sink_v.data.zero_()
m.blocks[7].n1.weight.data[0:256]=5.0
_orig_emb=m.emb.forward
def emb_pos(ids):
    x=_orig_emb(ids); T=ids.shape[1]
    posoh=torch.zeros(ids.shape[0],T,128,dtype=x.dtype)
    for t in range(min(T,128)): posoh[:,t,t]=1.0
    x[...,Ps]=x[...,Ps]+posoh*3.0
    return x
m.emb.forward=emb_pos
_o=torch.nn.functional.scaled_dot_product_attention
def cs(qq,kk,vv,attn_mask=None,**kw):
    sc=(qq@kk.transpose(-1,-2))*50.0
    if attn_mask is not None: sc=sc.masked_fill(~(attn_mask[:,None] if attn_mask.dim()==3 else attn_mask),-1e9)
    return torch.softmax(sc,-1)@vv
torch.nn.functional.scaled_dot_product_attention=cs
en=E[:lv.size]/np.linalg.norm(E[:lv.size],axis=1,keepdims=True)+1e-9
def predict(ids):
    lib=TorchLibrary(card_dim=512,dtype=torch.float64); ctx=m.new_ctx(1,[lib],identity=[[]])
    with torch.no_grad(): o=m(torch.tensor([ids]),ctx,window=128)
    return int(np.argmax(o["logits"][0,-1].numpy()))
# 批量随机模式: 词表选distinct词, [A][B][填充...][A]→预测B
words=["中国","北京","日本","东京","法国","巴黎","猫","狗","鱼","骨头","太阳","月亮","春天","冬天","学习","实践"]
wids=[lv.encode(w)[0] for w in words if lv.encode(w)]
ok=0; total=0
import random
for trial in range(30):
    a,b=random.sample(wids,2)
    fill=random.sample([w for w in wids if w not in (a,b)],random.randint(1,3))
    seq=[a,b]+fill+[a]
    pred=predict(seq); total+=1; ok+=(pred==b)
    if trial<8: print(f"  {[lv.decode([i]) for i in seq]}→{lv.decode([pred])} {'✓' if pred==b else '✗(应'+lv.decode([b])+')'}",flush=True)
print(f"[批量归纳泛化] {ok}/{total}={ok/total*100:.1f}% (A B...A→B)",flush=True)