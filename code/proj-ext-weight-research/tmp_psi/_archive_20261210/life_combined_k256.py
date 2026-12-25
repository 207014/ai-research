# 整团组合PKM版:PKM非线性知识路由(layer2 top-k)+A3 prev-token+A7归纳(单头512)
# 破跨层blend. 标准RoPE无patch scale吸收. 知识+归纳双能力规模化
import sys, numpy as np, torch
sys.path.insert(0, r"D:\研究\life"); sys.path.insert(0, r"C:\权重研究\tools")
from life.model.vocab import BPEVocab
from life.model.config import Config
from life.model.lib import TorchLibrary
from life.model.model import LifeModel
import psi_life_primitives as P
torch.manual_seed(0)
lv=BPEVocab.from_file(r"D:\研究\life\vocab\bpe_32k\vocab.json")
d=512; HD=512
A=slice(0,128); B=slice(128,256)
emb=np.load(r"C:\权重研究\transfer_35b_9b\life_emb_str.npy").astype(np.float64)
E=emb.copy(); E[:,128:256]=0.0  # B区零隔离归纳缓冲(PKM subject用A区)
cfg=Config(vocab_size=lv.size,d=d,heads=1,dk=HD,dv=HD,ffn=512,card_dim=512,chunk=8,window_max=128,
           pkm_layers=(2,),pkm_sub=64,pkm_heads=1,pkm_k=1,pkm_dq=128,n_sink=1)
m=LifeModel(cfg,lv.end_ids).eval().double()
m.emb.weight.data=torch.tensor(E,dtype=torch.float64)
m.fnorm.weight.data=torch.ones(d,dtype=torch.float64)
H=1
facts=[("中国","北京"),("法国","巴黎"),("日本","东京"),("德国","柏林"),("英国","伦敦"),
 ("美国","华盛顿"),("俄罗斯","莫斯科"),("韩国","首尔"),("意大利","罗马"),("西班牙","马德里"),
 ("加拿大","渥太华"),("澳大利亚","堪培拉"),("巴西","巴西利亚"),("印度","新德里"),("埃及","开罗"),
 ("泰国","曼谷"),("越南","河内"),("希腊","雅典"),("葡萄牙","里斯本"),("荷兰","阿姆斯特丹"),
 ("瑞典","斯德哥尔摩"),("挪威","奥斯陆"),("芬兰","赫尔辛基"),("丹麦","哥本哈根"),("波兰","华沙"),
 ("土耳其","安卡拉"),("伊朗","德黑兰"),("伊拉克","巴格达"),("沙特","利雅得"),("阿根廷","布宜诺斯艾利斯")]
def tid(w):
    ids=lv.encode(w); return ids[0] if ids else None
capemb=np.stack([emb[tid(vb)] for ka,vb in facts])
cc=capemb-capemb.mean(0); _,_,Vt=np.linalg.svd(cc,full_matrices=False)
Pk=np.zeros((256,512)); Pk[:len(Vt)]=Vt  # pad256(rank30)
for li in [0,1,4,5,6]:
    g=m.blocks[li].mix; g.wo.weight.data.zero_()
    g.wb.weight.data.zero_(); g.wb.bias=torch.nn.Parameter(torch.full((H,),-10.0,dtype=torch.float64))
    g.wg.weight.data.zero_(); g.A_log.data=torch.full((H,),-10.0,dtype=torch.float64)
    g.conv.weight.data.zero_(); g.conv.weight.data[:,0,-1]=1.0
for blk in m.blocks:
    if hasattr(blk.ffn,'w3'): blk.ffn.w3.weight.data.zero_()
# A3 prev-token + A7 induction (纯权重标准RoPE)
swa3=m.blocks[3].mix
swa3.wq=torch.nn.Linear(d,HD,bias=True).double(); swa3.wk=torch.nn.Linear(d,HD,bias=True).double()
swa3.wq.weight.data.zero_(); swa3.wk.weight.data.zero_()
half=HD//2; freqs=10000.0**(-np.arange(half)/half)
c=np.ones(HD)*0.5; Rc=np.zeros(HD)
for i in range(half):
    co,si=np.cos(freqs[i]),np.sin(freqs[i])
    Rc[i]=co*c[i]-si*c[i+half]; Rc[i+half]=si*c[i]+co*c[i+half]
swa3.wq.bias.data=torch.tensor(c*3.0,dtype=torch.float64); swa3.wk.bias.data=torch.tensor(Rc*3.0,dtype=torch.float64)
WV=np.zeros((HD,d)); WO=np.zeros((d,HD)); WV[A,A]=np.eye(128); WO[B,A]=np.eye(128)*3.0
swa3.wv.weight.data=torch.tensor(WV,dtype=torch.float64); swa3.wo.weight.data=torch.tensor(WO,dtype=torch.float64)
swa3.sink_k.data.zero_(); swa3.sink_v.data.zero_()
m.blocks[3].n1.weight.data[0:128]=3.0; m.blocks[3].n1.weight.data[256:512]=0.0  # n1零化K归纳只见A/B
swa7=m.blocks[7].mix
WQ7=np.zeros((HD,d)); WK7=np.zeros((HD,d)); WV7=np.zeros((HD,d)); WO7=np.zeros((d,HD))
WQ7[A,A]=np.eye(128); WK7[A,B]=np.eye(128); WV7[A,A]=np.eye(128); WO7[A,A]=np.eye(128)
swa7.wq.weight.data=torch.tensor(WQ7,dtype=torch.float64); swa7.wk.weight.data=torch.tensor(WK7,dtype=torch.float64)
swa7.wv.weight.data=torch.tensor(WV7,dtype=torch.float64); swa7.wo.weight.data=torch.tensor(WO7,dtype=torch.float64)
swa7.sink_k.data.zero_(); swa7.sink_v.data.zero_()
m.blocks[7].n1.weight.data[0:256]=5.0; m.blocks[7].n1.weight.data[256:512]=0.0
# PKM知识layer2: 捕获末token q, 唯一i1精确k1, values capital
pkm=m.blocks[2].ffn
pkm.wq.weight.data=torch.eye(cfg.pkm_heads*cfg.pkm_dq,d,dtype=torch.float64)
pkm.qn.weight.data=torch.ones(cfg.pkm_dq//2,dtype=torch.float64)
cap={}; _pf=pkm.forward
def capf(x):
    xf=x.reshape(-1,d)
    q=pkm.qn(pkm.wq(xf).view(-1,cfg.pkm_heads,2,cfg.pkm_dq//2))
    cap['q']=q.detach().clone(); return _pf(x)
pkm.forward=capf
seqs=[lv.encode(f"{ka}的首都是") for ka,vb in facts]
QQ=[]
with torch.no_grad():
    for sq in seqs:
        lib=TorchLibrary(card_dim=512,dtype=torch.float64); ctx=m.new_ctx(1,[lib],identity=[[]])
        m(torch.tensor([sq]),ctx,window=128); QQ.append(cap['q'][-1].numpy())
QQ=np.stack(QQ); N=len(QQ); pkm.forward=_pf
n=cfg.pkm_sub; dq2=cfg.pkm_dq//2
q1=QQ[:,0,0,:]; q2=QQ[:,0,1,:]
q1n=q1/(np.linalg.norm(q1,axis=1,keepdims=True)+1e-9); q2n=q2/(np.linalg.norm(q2,axis=1,keepdims=True)+1e-9)
k1=np.zeros((cfg.pkm_heads,n,dq2)); k2=np.zeros((cfg.pkm_heads,n,dq2))
k1[0,:N]=q1n; k2[0,0]=q2n.mean(0)
pkm.k1.data=torch.tensor(k1,dtype=torch.float64); pkm.k2.data=torch.tensor(k2,dtype=torch.float64)
V=np.zeros((n*n,d)); cnt=np.zeros(n*n)
for i,(ka,vb) in enumerate(facts):
    g=i*n; V[g]+=emb[tid(vb)]; cnt[g]+=1  # capital全512,w2投影K256
cnt[cnt==0]=1; V/=cnt[:,None]
pkm.values[0].weight.data=torch.tensor(V,dtype=torch.float64)
pkm.w1=torch.nn.Linear(d,d,bias=True).double()
pkm.w1.weight.data.zero_(); pkm.w1.bias.data=torch.full((d,),3.0,dtype=torch.float64)
gv=float(torch.nn.functional.silu(torch.tensor(3.0)))
W2=np.zeros((d,d)); W2[256:512,:]=Pk/gv  # PKM写K256投影
pkm.w2.weight.data=torch.tensor(W2,dtype=torch.float64)
pkm.wg.weight.data.zero_(); pkm.wg.bias.data=torch.full((cfg.pkm_heads,),10.0,dtype=torch.float64)
swa7.wk.weight.data*=3.0  # 强B匹配信号抗RMS稀释
F=50.0*np.sqrt(HD)
for sw in [swa3,swa7]:
    sw.wq.weight.data*=F; sw.wk.weight.data*=F
    if sw.wq.bias is not None: sw.wq.bias.data*=F
    if sw.wk.bias is not None: sw.wk.bias.data*=F
en=emb[:lv.size]/np.linalg.norm(emb[:lv.size],axis=1,keepdims=True)+1e-9
enK=(emb[:lv.size]@Pk.T); enK=enK/(np.linalg.norm(enK,axis=1,keepdims=True)+1e-9)
enA=E[:lv.size,A]/np.linalg.norm(E[:lv.size,A],axis=1,keepdims=True)+1e-9
def gen_k(sq):
    lib=TorchLibrary(card_dim=512,dtype=torch.float64); ctx=m.new_ctx(1,[lib],identity=[[]])
    with torch.no_grad(): o=m(torch.tensor([sq]),ctx,window=128)
    h=o["h"][0,-1].numpy(); hk=h[256:512]
    return int(np.argmax(enK@(hk/(np.linalg.norm(hk)+1e-9))))
ok=0
for i,(ka,vb) in enumerate(facts):
    pred=gen_k(seqs[i]); good=lv.decode([pred])==vb or vb.startswith(lv.decode([pred])); ok+=good
print(f"[PKM知识] {ok}/{len(facts)}",flush=True)
import random
words=["学习","实践","鱼","骨头","太阳","月亮","春天","冬天","猫","狗","巴黎","东京"]
wids=[lv.encode(w)[0] for w in words if lv.encode(w)]
gok=0
for trial in range(20):
    a,b=random.sample(wids,2)
    fill=random.sample([w for w in wids if w not in (a,b)],random.randint(1,3))
    seq=[a,b]+fill+[a]
    lib=TorchLibrary(card_dim=512,dtype=torch.float64); ctx=m.new_ctx(1,[lib],identity=[[]])
    with torch.no_grad(): o=m(torch.tensor([seq]),ctx,window=128)
    h=o["h"][0,-1].numpy(); ha=h[A]
    pred=int(np.argmax(enA@(ha/(np.linalg.norm(ha)+1e-9))))
    gok+=(pred==b)
print(f"[归纳] {gok}/20",flush=True)
# 调试A3/A7注意
capw=[]; _os=torch.nn.functional.scaled_dot_product_attention
def cs(qq,kk,vv,attn_mask=None,**kw):
    sc=(qq@kk.transpose(-1,-2))/np.sqrt(qq.shape[-1])
    if attn_mask is not None: sc=sc.masked_fill(~(attn_mask[:,None] if attn_mask.dim()==3 else attn_mask),-1e9)
    w=torch.softmax(sc,-1); capw.append(w.detach().clone()); return w@vv
torch.nn.functional.scaled_dot_product_attention=cs
seq=[lv.encode(w)[0] for w in ["学习","鱼","猫","学习"]]
lib=TorchLibrary(card_dim=512,dtype=torch.float64); ctx=m.new_ctx(1,[lib],identity=[[]])
with torch.no_grad(): m(torch.tensor([seq]),ctx,window=128)
torch.nn.functional.scaled_dot_product_attention=_os
for j,w in enumerate(capw):
    last=w[0,0,-1]; ent=-float((last*torch.log(last+1e-9)).sum())
    top=torch.topk(last,3); tops=[(int(pp),round(float(wt),3)) for wt,pp in zip(top.values,top.indices)]
    print(f"  A{3 if j==0 else 7} 熵{ent:.3f} top{tops}",flush=True)