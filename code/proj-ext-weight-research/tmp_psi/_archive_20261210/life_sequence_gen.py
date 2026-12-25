# 破循环:GDN序列转移记忆(key=当前词,val=下一词)→沿转移流非自联想循环
# life真实前向流式生成,语义emb,零训练. 转移来自相干知识语句
import sys, numpy as np, torch
sys.path.insert(0, r"D:\研究\life")
from life.model.vocab import BPEVocab
from life.model.config import Config
from life.model.lib import TorchLibrary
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
# 相干知识语句语料(词序列)
corpus=[
 "中国 的 首都 是 北京 。",
 "法国 的 首都 是 巴黎 。",
 "日本 的 首都 是 东京 。",
 "北京 是 中国 的 政治 中心 。",
 "巴黎 是 法国 的 文化 中心 。",
]
# 构建bigram转移S: key=emb[w_t] val=emb[w_{t+1}]
S=torch.zeros(1,H,dk,dv,dtype=torch.float64)
trans={}
for sent in corpus:
    ws=sent.split()
    for a,b in zip(ws[:-1],ws[1:]):
        ia,ib=tid(a),tid(b)
        if ia is None or ib is None: continue
        trans.setdefault(a,set()).add(b)
        key=emb[ia][:H*dk].reshape(H,dk); val=emb[ib][:H*dv].reshape(H,dv)
        kn=np.linalg.norm(key,axis=1,keepdims=True); kn[kn==0]=1; key=key/kn
        for h in range(H): S[0,h]+=torch.outer(torch.tensor(key[h],dtype=torch.float64),torch.tensor(val[h],dtype=torch.float64))*3.0
print(f"序列转移记忆: {len(trans)}个词转移",flush=True)
# G0召回层:beta=0纯召回,wg开,wo=eye,conv直通
g=m.blocks[0].mix
g.wq.weight.data=torch.eye(H*dk,d,dtype=torch.float64)
g.wk.weight.data=torch.eye(H*dk,d,dtype=torch.float64)
g.wv.weight.data=torch.eye(H*dv,d,dtype=torch.float64)
g.wb.weight.data.zero_(); g.wb.bias=torch.nn.Parameter(torch.full((H,),-10.0,dtype=torch.float64))
g.wg.weight.data.zero_()
g.wo.weight.data=torch.eye(d,H*dv,dtype=torch.float64)
g.A_log.data=torch.full((H,),-10.0,dtype=torch.float64)
g.conv.weight.data.zero_(); g.conv.weight.data[:,0,-1]=1.0
g.onorm.weight.data=torch.ones(dv,dtype=torch.float64)
_o=g.forward
def patched(x,st=None,impl="auto"):
    return _o(x,{"S":S.clone(),"conv":torch.zeros(x.shape[0],cfg.conv_k-1,g.C,dtype=x.dtype)},impl)
g.forward=patched
# 其余层零贡献
for li in range(1,8):
    blk=m.blocks[li]; blk.mix.wo.weight.data.zero_()
    if hasattr(blk.ffn,'w3'): blk.ffn.w3.weight.data.zero_()
for blk in m.blocks:
    if hasattr(blk.ffn,'w3'): blk.ffn.w3.weight.data.zero_()
def gen(prompt,n=10):
    ids=lv.encode(prompt)
    if not ids: return ""
    lib=TorchLibrary(card_dim=cfg.card_dim,dtype=torch.float64)
    ctx=m.new_ctx(1,[lib],identity=[[]])
    seq=torch.tensor([ids]); out=[]
    with torch.no_grad():
        o=m(seq,ctx,window=128); t=int(o["logits"][0,-1].argmax()); out.append(t)
        for _ in range(n-1):
            if t in lv.end_ids: break
            o=m(torch.tensor([[t]]),ctx,window=128); t=int(o["logits"][0,-1].argmax()); out.append(t)
    return lv.decode(out)
for p in ["中国 的 首都 是","法国 的 首都","北京 是","日本"]:
    print(f"  [{p}]→{gen(p)}",flush=True)