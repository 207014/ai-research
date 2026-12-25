# 整团组合:induction(泛化A3/A7)+知识召回(G4正交写律)同life. 子空间分配避免干涉
# A内容[0:128]/B缓冲[128:256]/K知识[256:384]/P位置[384:512]. 验知识QA+归纳泛化双能力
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
d=512; HD=512
A=slice(0,128); B=slice(128,256); K=slice(256,384); Ps=slice(384,512)
emb=np.load(r"C:\权重研究\transfer_35b_9b\life_emb_str.npy").astype(np.float64)
E=np.zeros((lv.size,d)); E[:,A]=emb[:,:128]  # 词身份A子空间
attn.rope=lambda x,pos,base=10000.0: x
cfg=Config(vocab_size=lv.size,d=d,heads=1,dk=HD,dv=HD,ffn=512,card_dim=512,chunk=8,window_max=128,
           pkm_layers=(),pkm_sub=64,pkm_heads=2,pkm_k=4,pkm_dq=128,n_sink=1)
m=LifeModel(cfg,lv.end_ids).eval().double()
m.emb.weight.data=torch.tensor(E,dtype=torch.float64)
m.fnorm.weight.data=torch.ones(d,dtype=torch.float64)
H=1
# G0,1,2,5,6零; G4知识召回
for li in [0,1,2,5,6]:
    g=m.blocks[li].mix; g.wo.weight.data.zero_()
    g.wb.weight.data.zero_(); g.wb.bias=torch.nn.Parameter(torch.full((H,),-10.0,dtype=torch.float64))
    g.wg.weight.data.zero_(); g.A_log.data=torch.full((H,),-10.0,dtype=torch.float64)
    g.conv.weight.data.zero_(); g.conv.weight.data[:,0,-1]=1.0
for blk in m.blocks:
    if hasattr(blk.ffn,'w3'): blk.ffn.w3.weight.data.zero_()
# A3 prev-token (写B缓冲)
swa3=m.blocks[3].mix
WQ=np.zeros((HD,d)); WK=np.zeros((HD,d)); WV=np.zeros((HD,d)); WO=np.zeros((d,HD))
WQ[Ps,Ps]=np.eye(128)
for s in range(127): WK[384+s+1,384+s]=1.0
WV[A,A]=np.eye(128); WO[B,A]=np.eye(128)
swa3.wq.weight.data=torch.tensor(WQ,dtype=torch.float64); swa3.wk.weight.data=torch.tensor(WK,dtype=torch.float64)
swa3.wv.weight.data=torch.tensor(WV,dtype=torch.float64); swa3.wo.weight.data=torch.tensor(WO,dtype=torch.float64)
swa3.sink_k.data.zero_(); swa3.sink_v.data.zero_()
m.blocks[3].n1.weight.data[384:512]=10.0; m.blocks[3].n1.weight.data[0:128]=3.0
# A7 induction (读B写A)
swa7=m.blocks[7].mix
WQ7=np.zeros((HD,d)); WK7=np.zeros((HD,d)); WV7=np.zeros((HD,d)); WO7=np.zeros((d,HD))
WQ7[A,A]=np.eye(128); WK7[A,B]=np.eye(128); WV7[A,A]=np.eye(128); WO7[A,A]=np.eye(128)
swa7.wq.weight.data=torch.tensor(WQ7,dtype=torch.float64); swa7.wk.weight.data=torch.tensor(WK7,dtype=torch.float64)
swa7.wv.weight.data=torch.tensor(WV7,dtype=torch.float64); swa7.wo.weight.data=torch.tensor(WO7,dtype=torch.float64)
swa7.sink_k.data.zero_(); swa7.sink_v.data.zero_()
m.blocks[7].n1.weight.data[0:256]=5.0
# G4知识召回:键=A子空间词emb,值=K子空间答案emb. 正交写律
facts=[("中国","北京"),("法国","巴黎"),("日本","东京"),("德国","柏林"),("英国","伦敦")]
def tid(w):
    ids=lv.encode(w); return ids[0] if ids else None
Rk=np.stack([E[tid(ka),A] for ka,vb in facts])  # 键A子空间
Vk=np.stack([emb[tid(vb)][:128] for ka,vb in facts])  # 值
g4=m.blocks[4].mix
codes=np.random.randn(len(facts),HD)
Q,_=np.linalg.qr(codes.T); codes=Q[:,:len(facts)].T
Wq4=np.zeros((HD,d)); Wq4[:,A]=codes.T@np.linalg.pinv(Rk.T)  # 键读A子空间
g4.wq.weight.data=torch.tensor(Wq4,dtype=torch.float64); g4.wk.weight.data=torch.tensor(Wq4,dtype=torch.float64)
g4.wv.weight.data=torch.eye(HD,d,dtype=torch.float64)
g4.wo.weight.data=torch.zeros((d,HD),dtype=torch.float64); g4.wo.weight.data[K,:128]=torch.tensor(np.eye(128),dtype=torch.float64)  # 输出→K子空间
g4.wb.weight.data.zero_(); g4.wb.bias=torch.nn.Parameter(torch.full((H,),-10.0,dtype=torch.float64))
g4.wg.weight.data.zero_(); g4.A_log.data=torch.full((H,),-10.0,dtype=torch.float64)
g4.conv.weight.data.zero_(); g4.conv.weight.data[:,0,-1]=1.0; g4.onorm.weight.data=torch.ones(HD,dtype=torch.float64)
S4=torch.zeros(1,H,HD,HD,dtype=torch.float64)
for i,(ka,vb) in enumerate(facts):
    val=np.zeros(HD); val[:128]=Vk[i]
    S4[0,0]+=torch.outer(torch.tensor(codes[i],dtype=torch.float64),torch.tensor(val,dtype=torch.float64))*5.0
P.inject_recall(m,4,S4)
# 位置one-hot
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
# readout: A子空间(归纳输出)+K子空间(知识)→emb匹配. 用A+K合并
enA=E[:lv.size,A]/np.linalg.norm(E[:lv.size,A],axis=1,keepdims=True)+1e-9
enK=emb[:lv.size,:128]/np.linalg.norm(emb[:lv.size,:128],axis=1,keepdims=True)+1e-9
def gen(ids,n=4):
    lib=TorchLibrary(card_dim=512,dtype=torch.float64); ctx=m.new_ctx(1,[lib],identity=[[]])
    seq=torch.tensor([ids]); out=[]
    with torch.no_grad():
        o=m(seq,ctx,window=128); h=o["h"][0,-1].numpy()
        ha=h[A]; hk=h[K]
        lg=enA@(ha/(np.linalg.norm(ha)+1e-9))+enK@(hk/(np.linalg.norm(hk)+1e-9))
        t=int(np.argmax(lg)); out.append(t)
        for _ in range(n-1):
            if t in lv.end_ids: break
            o=m(torch.tensor([[t]]),ctx,window=128); h=o["h"][0,-1].numpy()
            ha=h[A]; hk=h[K]
            lg=enA@(ha/(np.linalg.norm(ha)+1e-9))+enK@(hk/(np.linalg.norm(hk)+1e-9))
            t=int(np.argmax(lg)); out.append(t)
    return lv.decode(out)
print("=== 知识QA ===",flush=True)
for ka,vb in facts:
    r=gen(lv.encode(f"{ka}的首都是")); print(f"  {ka}的首都是→{r} {'✓' if vb in r else '✗'}",flush=True)
print("=== 归纳泛化 ===",flush=True)
for seq in [["中国","北京","日本","中国"],["学习","鱼","猫","学习"],["春天","巴黎","骨头","春天"]]:
    ids=[lv.encode(w)[0] for w in seq]
    lib=TorchLibrary(card_dim=512,dtype=torch.float64); ctx=m.new_ctx(1,[lib],identity=[[]])
    with torch.no_grad(): o=m(torch.tensor([ids]),ctx,window=128)
    h=o["h"][0,-1].numpy(); ha=h[A]
    pred=int(np.argmax(enA@(ha/(np.linalg.norm(ha)+1e-9))))
    print(f"  {seq}→{lv.decode([pred])} {'✓' if pred==ids[1] else '✗'}",flush=True)