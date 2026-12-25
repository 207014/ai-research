# 整团组合v3:多头A3(head0 prev-token写B + head1 subject均值)+G4知识+A7 induction
# heads=2 dk=256. 子空间A[0:128]B[128:256]K[256:384]P[384:512]. head0输出[0:256]head1[256:512]
import sys, numpy as np, torch
sys.path.insert(0, r"D:\研究\life"); sys.path.insert(0, r"C:\权重研究\tools")
from life.model.vocab import BPEVocab
from life.model.config import Config
from life.model.lib import TorchLibrary
from life.model.model import LifeModel
import life.model.attn as attn
import psi_life_primitives as P
torch.manual_seed(0)
lv=BPEVocab.from_file(r"D:\研究\life\vocab\bpe_32k\vocab.json")
d=512; HD=256; H=2
A=slice(0,128); B=slice(128,256); K=slice(256,384); Ps=slice(384,512)
emb=np.load(r"C:\权重研究\transfer_35b_9b\life_emb_str.npy").astype(np.float64)
E=np.zeros((lv.size,d)); E[:,A]=emb[:,:128]
attn.rope=lambda x,pos,base=10000.0: x
cfg=Config(vocab_size=lv.size,d=d,heads=H,dk=HD,dv=HD,ffn=512,card_dim=512,chunk=8,window_max=128,
           pkm_layers=(),pkm_sub=64,pkm_heads=2,pkm_k=4,pkm_dq=128,n_sink=1)
m=LifeModel(cfg,lv.end_ids).eval().double()
m.emb.weight.data=torch.tensor(E,dtype=torch.float64)
m.fnorm.weight.data=torch.ones(d,dtype=torch.float64)
facts=[("中国","北京"),("法国","巴黎"),("日本","东京"),("德国","柏林"),("英国","伦敦")]
def tid(w):
    ids=lv.encode(w); return ids[0] if ids else None
Rk=np.stack([E[lv.encode(f"{ka}的首都是")[0],A] for ka,vb in facts])
Vk=np.stack([emb[tid(vb)][:128] for ka,vb in facts])
codes=np.random.randn(len(facts),HD)
Q,_=np.linalg.qr(codes.T); codes=Q[:,:len(facts)].T
for li in [0,1,2,5,6]:
    g=m.blocks[li].mix; g.wo.weight.data.zero_()
    g.wb.weight.data.zero_(); g.wb.bias=torch.nn.Parameter(torch.full((H,),-10.0,dtype=torch.float64))
    g.wg.weight.data.zero_(); g.A_log.data=torch.full((H,),-10.0,dtype=torch.float64)
    g.conv.weight.data.zero_(); g.conv.weight.data[:,0,-1]=1.0
for blk in m.blocks:
    if hasattr(blk.ffn,'w3'): blk.ffn.w3.weight.data.zero_()
# A3双头: head0 prev-token(位置P读,写B), head1 subject均值(wq=0均匀,wv读A,wo加A)
swa3=m.blocks[3].mix
WQ=np.zeros((H*HD,d)); WK=np.zeros((H*HD,d)); WV=np.zeros((H*HD,d)); WO=np.zeros((d,H*HD))
# head0 [0:256]: prev-token. q读P[384:512]→head0[0:128], k移位P→head0[0:128]
WQ[0:128, Ps]=np.eye(128)
for s in range(127): WK[s+1, 384+s]=1.0  # head0 k[0:128]读P移位
WV[0:128, A]=np.eye(128)  # head0 v读A
WO[B, 0:128]=np.eye(128)  # head0输出→B
# head1 [256:512]: subject均值. wq=0(均匀), wv读A→head1[0:128], wo加A
WV[256:256+128, A]=np.eye(128)
WO[A, 256:256+128]=np.eye(128)*0.5  # head1均值→A
swa3.wq.weight.data=torch.tensor(WQ,dtype=torch.float64); swa3.wk.weight.data=torch.tensor(WK,dtype=torch.float64)
swa3.wv.weight.data=torch.tensor(WV,dtype=torch.float64); swa3.wo.weight.data=torch.tensor(WO,dtype=torch.float64)
swa3.sink_k.data.zero_(); swa3.sink_v.data.zero_()
m.blocks[3].n1.weight.data[384:512]=10.0; m.blocks[3].n1.weight.data[0:128]=3.0
# G4知识:键A(subject均值后),值K. wq读A→codes, wo→K
g4=m.blocks[4].mix
Wq4=np.zeros((H*HD,d)); Wq4[0:HD, A]=codes.T@np.linalg.pinv(Rk.T)  # head0读A
g4.wq.weight.data=torch.tensor(Wq4,dtype=torch.float64); g4.wk.weight.data=torch.tensor(Wq4,dtype=torch.float64)
g4.wv.weight.data=torch.eye(H*HD,d,dtype=torch.float64)
g4.wb.weight.data.zero_(); g4.wb.bias=torch.nn.Parameter(torch.full((H,),-10.0,dtype=torch.float64))
g4.wg.weight.data.zero_(); g4.A_log.data=torch.full((H,),-10.0,dtype=torch.float64)
g4.conv.weight.data.zero_(); g4.conv.weight.data[:,0,-1]=1.0; g4.onorm.weight.data=torch.ones(HD,dtype=torch.float64)
WO4=np.zeros((d,H*HD)); WO4[K,0:128]=np.eye(128)*3.0
g4.wo.weight.data=torch.tensor(WO4,dtype=torch.float64)
S4=torch.zeros(1,H,HD,HD,dtype=torch.float64)
for i,(ka,vb) in enumerate(facts):
    val=np.zeros(HD); val[:128]=Vk[i]
    S4[0,0]+=torch.outer(torch.tensor(codes[i],dtype=torch.float64),torch.tensor(val,dtype=torch.float64))*5.0
P.inject_recall(m,4,S4)
# A7 induction: head0 q读A,k读B(对齐A),v读A,wo→A
swa7=m.blocks[7].mix
WQ7=np.zeros((H*HD,d)); WK7=np.zeros((H*HD,d)); WV7=np.zeros((H*HD,d)); WO7=np.zeros((d,H*HD))
WQ7[0:128, A]=np.eye(128); WK7[0:128, B]=np.eye(128); WV7[0:128, A]=np.eye(128); WO7[A,0:128]=np.eye(128)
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
enA=E[:lv.size,A]/np.linalg.norm(E[:lv.size,A],axis=1,keepdims=True)+1e-9
enK=emb[:lv.size,:128]/np.linalg.norm(emb[:lv.size,:128],axis=1,keepdims=True)+1e-9
def gen(ids,n=4):
    lib=TorchLibrary(card_dim=512,dtype=torch.float64); ctx=m.new_ctx(1,[lib],identity=[[]])
    seq=torch.tensor([ids]); out=[]
    with torch.no_grad():
        for step in range(n):
            o=m(seq,ctx,window=128); h=o["h"][0,-1].numpy()
            ha=h[A]; hk=h[K]
            lg=enA@(ha/(np.linalg.norm(ha)+1e-9))+enK@(hk/(np.linalg.norm(hk)+1e-9))
            t=int(np.argmax(lg)); out.append(t)
            if t in lv.end_ids: break
            seq=torch.tensor([[t]])
    return lv.decode(out)
print("=== 知识QA ===",flush=True)
ok=0
for ka,vb in facts:
    r=gen(lv.encode(f"{ka}的首都是")); good=vb in r; ok+=good
    print(f"  {ka}的首都是→{r} {'✓' if good else '✗'}",flush=True)
print(f"知识{ok}/5",flush=True)
print("=== 归纳泛化 ===",flush=True)
gok=0
for seq in [["中国","北京","日本","中国"],["学习","鱼","猫","学习"],["春天","巴黎","骨头","春天"]]:
    ids=[lv.encode(w)[0] for w in seq]
    lib=TorchLibrary(card_dim=512,dtype=torch.float64); ctx=m.new_ctx(1,[lib],identity=[[]])
    with torch.no_grad(): o=m(torch.tensor([ids]),ctx,window=128)
    h=o["h"][0,-1].numpy(); ha=h[A]
    pred=int(np.argmax(enA@(ha/(np.linalg.norm(ha)+1e-9))))
    good=pred==ids[1]; gok+=good
    print(f"  {seq}→{lv.decode([pred])} {'✓' if good else '✗'}",flush=True)
print(f"归纳{gok}/3",flush=True)