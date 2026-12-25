# 通用写律破干涉:正交码存储键(无干涉)+语义emb值(readout)+wq写律投影语义→码
# W=V·K⁺核心. 多事实干净召回. life真实GDN前向零训练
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
m.fnorm.weight.data=torch.ones(d,dtype=torch.float64)
H=cfg.heads; dk=cfg.dk; dv=cfg.dv
def tid(w):
    ids=lv.encode(w); return ids[0] if ids else None
facts=[("中国","北京"),("法国","巴黎"),("日本","东京"),("德国","柏林"),("英国","伦敦"),
       ("美国","华盛顿"),("俄罗斯","莫斯科"),("韩国","首尔"),("意大利","罗马"),("西班牙","马德里"),
       ("加拿大","渥太华"),("澳大利亚","堪培拉"),("巴西","巴西利亚"),("印度","新德里"),("埃及","开罗")]
N=len(facts)
# 正交码: 每事实一个随机单位码(H,dk),  Gram-Schmidt正交化(每头内)
codes=np.random.randn(N,H,dk)
for h in range(H):
    Q,_=np.linalg.qr(codes[:,h,:].T)  # [dk,N]正交列
    codes[:,h,:]=Q[:,:N].T
# 值=语义emb(capital)投影H*dv
Kemb=np.stack([emb[tid(ka)] for ka,vb in facts])  # [N,d]
Vemb=np.stack([emb[tid(vb)] for ka,vb in facts])  # [N,d]
g=m.blocks[0].mix
# wq写律: 每头 wq[h]@Kemb.T = codes[h].T → wq[h]=codes[h].T@pinv(Kemb.T)
Wq=np.zeros((H*dk,d))
for h in range(H):
    Wq[h*dk:(h+1)*dk]=codes[:,h,:].T@np.linalg.pinv(Kemb.T)  # [dk,d]
g.wq.weight.data=torch.tensor(Wq,dtype=torch.float64)
g.wk.weight.data=torch.tensor(Wq,dtype=torch.float64)
g.wv.weight.data=torch.eye(H*dv,d,dtype=torch.float64)
g.wb.weight.data.zero_(); g.wb.bias=torch.nn.Parameter(torch.full((H,),-10.0,dtype=torch.float64))
g.wg.weight.data.zero_()
g.wo.weight.data=torch.eye(d,H*dv,dtype=torch.float64)
g.A_log.data=torch.full((H,),-10.0,dtype=torch.float64)
g.conv.weight.data.zero_(); g.conv.weight.data[:,0,-1]=1.0
g.onorm.weight.data=torch.ones(dv,dtype=torch.float64)
# S=outer(正交码, 语义值)
S=torch.zeros(1,H,dk,dv,dtype=torch.float64)
for i,(ka,vb) in enumerate(facts):
    val=emb[tid(vb)][:H*dv].reshape(H,dv)
    for h in range(H): S[0,h]+=torch.outer(torch.tensor(codes[i,h],dtype=torch.float64),torch.tensor(val[h],dtype=torch.float64))*5.0
_o=g.forward
def patched(x,st=None,impl="auto"):
    return _o(x,{"S":S.clone(),"conv":torch.zeros(x.shape[0],cfg.conv_k-1,g.C,dtype=x.dtype)},impl)
g.forward=patched
for li in range(1,8): m.blocks[li].mix.wo.weight.data.zero_()
for blk in m.blocks:
    if hasattr(blk.ffn,'w3'): blk.ffn.w3.weight.data.zero_()
en=emb[:lv.size]/np.linalg.norm(emb[:lv.size],axis=1,keepdims=True)
print(f"正交码写律召回 {N}事实:")
ok=0
for ka,vb in facts:
    x=torch.tensor(emb[tid(ka)],dtype=torch.float64)[None,None]
    with torch.no_grad(): out,_=g(x,{"S":S.clone(),"conv":torch.zeros(1,cfg.conv_k-1,g.C,dtype=torch.float64)})
    ov=out[0,0].numpy(); ov=ov/(np.linalg.norm(ov)+1e-9); lg=en@ov; top=int(np.argmax(lg))
    good=lv.decode([top])==vb; ok+=good
    print(f"  {ka}→{lv.decode([top])} {'✓' if good else '✗(应'+vb+')'}")
print(f"干净召回{ok}/{N} (正交码无干涉)",flush=True)