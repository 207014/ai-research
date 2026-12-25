# 单变量:语义emb下GDN纯召回是否成立(复用已证机制,换语义emb+真实知识)
import sys, numpy as np, torch
sys.path.insert(0, r"D:\研究\life")
from life.model.vocab import BPEVocab
from life.model.config import Config
from life.model.model import LifeModel
torch.manual_seed(0)
lv=BPEVocab.from_file(r"D:\研究\life\vocab\bpe_32k\vocab.json")
emb=np.load(r"C:\权重研究\transfer_35b_9b\life_emb_out.npy").astype(np.float64)
d=512
cfg=Config(vocab_size=lv.size,d=d,heads=8,dk=64,dv=64,ffn=512,chunk=8,window_max=128,
           card_dim=512,pkm_layers=(),pkm_sub=64,pkm_heads=2,pkm_k=4,pkm_dq=128)
m=LifeModel(cfg,lv.end_ids).eval().double()
m.emb.weight.data=torch.tensor(emb[:lv.size],dtype=torch.float64)
H=cfg.heads; dk=cfg.dk; dv=cfg.dv
def tid(w):
    ids=lv.encode(w); return ids[0] if ids else None
g=m.blocks[0].mix
g.wq.weight.data=torch.eye(H*dk,d,dtype=torch.float64)
g.wk.weight.data=torch.eye(H*dk,d,dtype=torch.float64)
g.wv.weight.data=torch.eye(H*dv,d,dtype=torch.float64)
g.wb.weight.data.zero_(); g.wb.bias=torch.nn.Parameter(torch.full((H,),-10.0,dtype=torch.float64))
g.wg.weight.data.zero_()  # 无bias,gate=0.5
g.wo.weight.data=torch.eye(d,H*dv,dtype=torch.float64)
g.A_log.data=torch.full((H,),-10.0,dtype=torch.float64)
g.conv.weight.data.zero_(); g.conv.weight.data[:,0,-1]=1.0
g.onorm.weight.data=torch.ones(dv,dtype=torch.float64)
facts=[("中国","北京"),("法国","巴黎"),("日本","东京"),("德国","柏林"),("英国","伦敦")]
S=torch.zeros(1,H,dk,dv,dtype=torch.float64)
for ka,vb in facts:
    ia,ib=tid(ka),tid(vb)
    key=emb[ia][:H*dk].reshape(H,dk); val=emb[ib][:H*dv].reshape(H,dv)
    kn=np.linalg.norm(key,axis=1,keepdims=True); kn[kn==0]=1; key=key/kn
    for h in range(H): S[0,h]+=torch.outer(torch.tensor(key[h],dtype=torch.float64),torch.tensor(val[h],dtype=torch.float64))*5.0
st={"S":S,"conv":torch.zeros(1,cfg.conv_k-1,g.C,dtype=torch.float64)}
print("语义emb GDN纯召回(查询国→首都):")
for ka,vb in facts:
    ia,ib=tid(ka),tid(vb)
    x=torch.tensor(emb[ia],dtype=torch.float64)[None,None]
    with torch.no_grad(): out,_=g(x,st)
    outv=out[0,0].numpy()
    # readout: outv与所有词emb余弦,top1应是首都
    en=emb[:lv.size]/np.linalg.norm(emb[:lv.size],axis=1,keepdims=True)
    on=outv/(np.linalg.norm(outv)+1e-9); lg=en@on
    top=int(np.argmax(lg))
    cos_v=float(on@emb[ib]/np.linalg.norm(emb[ib]))
    cos_k=float(on@emb[ia]/np.linalg.norm(emb[ia]))
    print(f"  {ka}→top1={lv.decode([top])} 目标{vb} cos目标{cos_v:.3f} cos查询{cos_k:.3f} {'✓' if lv.decode([top])==vb else '✗'}")