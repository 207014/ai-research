# HandInduction式life induction:显式位置子空间P(非RoPE)+prev-token移位+B缓冲+induction匹配
# 子空间A内容[0:128]/B缓冲[128:256]/O输出[256:384]/P位置[384:512]. 验证A B...A→B泛化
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
# RoPE关掉(用显式位置子空间): rope=identity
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
# A3 prev-token: wq读P[t], wk读P[s+1]移位, wv读A, wo写B
swa3=m.blocks[3].mix
WQ=np.zeros((H*HD,d)); WK=np.zeros((H*HD,d)); WV=np.zeros((H*HD,d)); WO=np.zeros((d,H*HD))
WQ[Ps,Ps]=np.eye(128)  # q读位置t
for s in range(127): WK[384+s+1, 384+s]=1.0  # k读位置s+1 (移位→峰s=t-1)
WV[A,A]=np.eye(128); WO[B,A]=np.eye(128)
swa3.wq.weight.data=torch.tensor(WQ,dtype=torch.float64)
swa3.wk.weight.data=torch.tensor(WK,dtype=torch.float64)
swa3.wv.weight.data=torch.tensor(WV,dtype=torch.float64)
swa3.wo.weight.data=torch.tensor(WO,dtype=torch.float64)
swa3.sink_k.data.zero_(); swa3.sink_v.data.zero_()
m.blocks[3].n1.weight.data[384:512]=10.0  # 放大P位置子空间存活RMSNorm
m.blocks[3].n1.weight.data[0:128]=3.0
# A7 induction: q读A(current), wk读B(缓冲对齐A), wv读A, wo写A(readout)
swa7=m.blocks[7].mix
WQ7=np.zeros((H*HD,d)); WK7=np.zeros((H*HD,d)); WV7=np.zeros((H*HD,d)); WO7=np.zeros((d,H*HD))
WQ7[A,A]=np.eye(128); WK7[A,B]=np.eye(128)  # q当前A vs k缓冲B(对齐A坐标)
WV7[A,A]=np.eye(128); WO7[A,A]=np.eye(128)
swa7.wq.weight.data=torch.tensor(WQ7,dtype=torch.float64)
swa7.wk.weight.data=torch.tensor(WK7,dtype=torch.float64)
swa7.wv.weight.data=torch.tensor(WV7,dtype=torch.float64)
swa7.wo.weight.data=torch.tensor(WO7,dtype=torch.float64)
swa7.sink_k.data.zero_(); swa7.sink_v.data.zero_()
m.blocks[7].n1.weight.data[0:256]=5.0  # 放大A内容+B缓冲
# 输入加位置one-hot到P子空间: monkey-patch emb forward
_orig_emb=m.emb.forward
def emb_pos(ids):
    x=_orig_emb(ids)
    T=ids.shape[1]
    posoh=torch.zeros(ids.shape[0],T,128,dtype=x.dtype)
    for t in range(min(T,128)): posoh[:,t,t]=1.0
    x[...,Ps]=x[...,Ps]+posoh*3.0
    return x
m.emb.forward=emb_pos
cap={}; _o=torch.nn.functional.scaled_dot_product_attention
def cs(qq,kk,vv,attn_mask=None,**kw):
    sc=(qq@kk.transpose(-1,-2))*50.0
    if attn_mask is not None: sc=sc.masked_fill(~(attn_mask[:,None] if attn_mask.dim()==3 else attn_mask),-1e9)
    w=torch.softmax(sc,-1); cap.setdefault('w',[]).append(w.detach().clone()); cap.setdefault('qk',[]).append((qq.detach().clone(),kk.detach().clone())); return w@vv
torch.nn.functional.scaled_dot_product_attention=cs
ids=lv.encode("中国北京日本中国")
lib=TorchLibrary(card_dim=512,dtype=torch.float64); ctx=m.new_ctx(1,[lib],identity=[[]])
with torch.no_grad(): o=m(torch.tensor([ids]),ctx,window=128)
torch.nn.functional.scaled_dot_product_attention=_o
print("序列",[lv.decode([i]) for i in ids],flush=True)
for j,w in enumerate(cap['w']):
    last=w[0,0,-1]; ent=-float((last*torch.log(last+1e-9)).sum())
    top=torch.topk(last,3); tops=[(int(p),round(float(wt),3)) for wt,p in zip(top.values,top.indices)]
    print(f"A{3 if j==0 else 7} 熵{ent:.3f} top3{tops}",flush=True)
q0,k0=cap['qk'][0]
print('A3 q[P]norm末位%.3f'%float(q0[0,0,-1,384:512].norm()),flush=True)
en=E[:lv.size]/np.linalg.norm(E[:lv.size],axis=1,keepdims=True)+1e-9
lg=o["logits"][0,-1].numpy(); top=int(np.argmax(lg))
print(f"生成top1={lv.decode([top])} (induction应=北京)",flush=True)