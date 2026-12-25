# 挑选律=归纳电路生长律(HandInduction已证100%):A3 prev-token写B缓冲→A7 induction内容匹配softmax
# 批量手写律进life(非转移度量). partial RoPE位置维+内容子空间A/B/O. 验证induction挑选
import sys, numpy as np, torch
sys.path.insert(0, r"D:\研究\life")
from life.model.vocab import BPEVocab
from life.model.config import Config
from life.model.lib import TorchLibrary
from life.model.model import LifeModel
import life.model.attn as attn
torch.manual_seed(0)
lv=BPEVocab.from_file(r"D:\研究\life\vocab\bpe_32k\vocab.json")
d=512; HD=256; RD=64
# 子空间: A当前[0:128] B前词缓冲[128:256] O输出[256:384] 余[384:512]
A=slice(0,128); B=slice(128,256); O=slice(256,384)
emb=np.load(r"C:\权重研究\transfer_35b_9b\life_emb_str.npy").astype(np.float64)
# 嵌入放A子空间(词身份), 余零
E=np.zeros((lv.size,d)); E[:,A]=emb[:,:128]
def rope_partial(x,pos,base=10000.0):
    half=32; freqs=base**(-torch.arange(half,device=x.device,dtype=torch.float64)/half)
    ang=pos[...,None].double()*freqs
    cos,sin=ang.cos()[:,:,None,:].to(x.dtype),ang.sin()[:,:,None,:].to(x.dtype)
    x1,x2=x[...,:half],x[...,half:64]
    return torch.cat([torch.cat([x1*cos-x2*sin,x1*sin+x2*cos],-1),x[...,64:]],-1)
attn.rope=rope_partial
cfg=Config(vocab_size=lv.size,d=d,heads=2,dk=HD,dv=HD,ffn=512,card_dim=512,chunk=8,window_max=128,
           pkm_layers=(),pkm_sub=64,pkm_heads=2,pkm_k=4,pkm_dq=128,n_sink=1)
m=LifeModel(cfg,lv.end_ids).eval().double()
m.emb.weight.data=torch.tensor(E,dtype=torch.float64)
m.fnorm.weight.data=torch.ones(d,dtype=torch.float64)
H=2
# G层零(隔离挑选律)
for li in [0,1,2,4,5,6]:
    g=m.blocks[li].mix; g.wo.weight.data.zero_()
    g.wb.weight.data.zero_(); g.wb.bias=torch.nn.Parameter(torch.full((H,),-10.0,dtype=torch.float64))
    g.wg.weight.data.zero_(); g.A_log.data=torch.full((H,),-10.0,dtype=torch.float64)
    g.conv.weight.data.zero_(); g.conv.weight.data[:,0,-1]=1.0
for blk in m.blocks:
    if hasattr(blk.ffn,'w3'): blk.ffn.w3.weight.data.zero_()
# A3 prev-token头: wq/wk bias常数方向(纯位置注意), wk.bias=R(+1)c→峰s=t-1, wv读A wo写B
swa3=m.blocks[3].mix
freqs=10000.0**(-np.arange(32)/32)
c=np.ones(64)  # roped常数方向
Rc=np.zeros(64)
for i in range(32):
    co,si=np.cos(freqs[i]),np.sin(freqs[i])
    Rc[i]=co*c[i]+si*c[i+32]; Rc[i+32]=-si*c[i]+co*c[i+32]
swa3.wq=torch.nn.Linear(d,H*HD,bias=True).double()
swa3.wk=torch.nn.Linear(d,H*HD,bias=True).double()
swa3.wq.weight.data.zero_(); swa3.wk.weight.data.zero_()
bq=np.zeros(H*HD); bk=np.zeros(H*HD)
for h in range(H): bq[h*HD:h*HD+64]=c*3.0; bk[h*HD:h*HD+64]=Rc*3.0
swa3.wq.bias.data=torch.tensor(bq,dtype=torch.float64)
swa3.wk.bias.data=torch.tensor(bk,dtype=torch.float64)
WV=np.zeros((H*HD,d)); WO=np.zeros((d,H*HD))
WV[A,A]=np.eye(128); WO[B,A]=np.eye(128)
swa3.wv.weight.data=torch.tensor(WV,dtype=torch.float64)
swa3.wo.weight.data=torch.tensor(WO,dtype=torch.float64)
swa3.sink_k.data.zero_(); swa3.sink_v.data.zero_()
# A7 induction头: q=A(current), k=B(prev缓冲), 匹配→注意前次出现的下一词, wv取A, wo写O
swa7=m.blocks[7].mix
WQ7=np.zeros((H*HD,d)); WK7=np.zeros((H*HD,d)); WV7=np.zeros((H*HD,d)); WO7=np.zeros((d,H*HD))
WQ7[A,A]=np.eye(128); WK7[B,A]=np.eye(128)  # q当前A vs k缓冲B(对齐A坐标)
WV7[A,A]=np.eye(128); WO7[O,A]=np.eye(128)  # 输出→O
swa7.wq.weight.data=torch.tensor(WQ7,dtype=torch.float64)
swa7.wk.weight.data=torch.tensor(WK7,dtype=torch.float64)
swa7.wv.weight.data=torch.tensor(WV7,dtype=torch.float64)
swa7.wo.weight.data=torch.tensor(WO7,dtype=torch.float64)
swa7.sink_k.data.zero_(); swa7.sink_v.data.zero_()
# readout用O子空间: fnorm后取O→emb A比较. 改emb readout? life tied emb全d. O输出在[256:384],emb A在[0:128]不匹配
# 简化:wo写A(输出回A子空间,readout emb A匹配)
WO7[O,A]=0; WO7[A,A]=np.eye(128)
swa7.wo.weight.data=torch.tensor(WO7,dtype=torch.float64)
cap={}; _o=torch.nn.functional.scaled_dot_product_attention
def cs(qq,kk,vv,attn_mask=None,**kw):
    sc=(qq@kk.transpose(-1,-2))/np.sqrt(qq.shape[-1])
    if attn_mask is not None: sc=sc.masked_fill(~(attn_mask[:,None] if attn_mask.dim()==3 else attn_mask),-1e9)
    w=torch.softmax(sc,-1); cap.setdefault('w',[]).append(w.detach().clone()); return w@vv
torch.nn.functional.scaled_dot_product_attention=cs
# induction测试: [A][B]...[A]→预测B
ids=lv.encode("中国 北京 日本 中国")
lib=TorchLibrary(card_dim=512,dtype=torch.float64); ctx=m.new_ctx(1,[lib],identity=[[]])
with torch.no_grad(): o=m(torch.tensor([ids]),ctx,window=128)
torch.nn.functional.scaled_dot_product_attention=_o
print("序列",[lv.decode([i]) for i in ids],flush=True)
for j,w in enumerate(cap['w']):
    last=w[0,0,-1]; ent=-float((last*torch.log(last+1e-9)).sum())
    top=torch.topk(last,3); tops=[(int(p),round(float(wt),3)) for wt,p in zip(top.values,top.indices)]
    print(f"A{3 if j==0 else 7} 熵{ent:.3f} top3{tops}",flush=True)
en=E[:lv.size]/np.linalg.norm(E[:lv.size],axis=1,keepdims=True)+1e-9
lg=o["logits"][0,-1].numpy(); top=int(np.argmax(lg))
print(f"生成top1={lv.decode([top])} (induction应=北京)",flush=True)