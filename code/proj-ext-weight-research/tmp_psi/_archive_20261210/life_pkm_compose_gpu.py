# 整合正路:PKM K区生成式知识(98.1%路)+归纳A3/A7组合(93%路,freq_base1e7)共存. 知识生成+链组合涌现
import sys, numpy as np, torch, random
sys.path.insert(0, r"D:\研究\life")
import torch_directml
from life.model.vocab import BPEVocab
from life.model.config import Config
from life.model.lib import TorchLibrary
from life.model.model import LifeModel
DEV=torch_directml.device(); DT=torch.float32
torch.set_default_device(DEV)
_orig_eye=torch.eye
def _eye_cpu(*a,**k):
    k['device']='cpu'; return _orig_eye(*a,**k).to(DEV)
torch.eye=_eye_cpu
import life.model.attn as AT
_orig_rope=AT.rope
AT.rope=lambda x,pos,base=1e7:_orig_rope(x,pos,base=1e7)
torch.manual_seed(0); random.seed(7)
lv=BPEVocab.from_file(r"D:\研究\life\vocab\bpe_32k\vocab.json")
d=512; HD=512; A=slice(0,128); B=slice(128,256); K=slice(256,512)
emb=np.load(r"C:\权重研究\transfer_35b_9b\life_emb_str.npy").astype(np.float64)
E=np.zeros((lv.size,d)); E[:,A]=emb[:,:128]*2.0
cfg=Config(vocab_size=lv.size,d=d,heads=1,dk=HD,dv=HD,ffn=512,card_dim=512,chunk=8,window_max=128,
           pkm_layers=(5,),pkm_sub=256,pkm_heads=1,pkm_k=1,pkm_dq=128,n_sink=1)
m=LifeModel(cfg,lv.end_ids).eval().float().to(DEV)
m.emb.weight.data=torch.tensor(E,dtype=DT,device=DEV)
m.fnorm.weight.data=torch.ones(d,dtype=DT,device=DEV)
H=1
for li in [0,1,2,4,6]:
    g=m.blocks[li].mix; g.wo.weight.data.zero_()
    g.wb.weight.data.zero_(); g.wb.bias=torch.nn.Parameter(torch.full((H,),-10.0,dtype=DT,device=DEV))
    g.wg.weight.data.zero_(); g.A_log.data=torch.full((H,),-10.0,dtype=DT,device=DEV)
    g.conv.weight.data.zero_(); g.conv.weight.data[:,0,-1]=1.0
for blk in m.blocks:
    if hasattr(blk.ffn,'w3'): blk.ffn.w3.weight.data.zero_()
# 归纳A3/A7 freq_base1e7
swa3=m.blocks[3].mix
swa3.wq=torch.nn.Linear(d,HD,bias=True).float().to(DEV); swa3.wk=torch.nn.Linear(d,HD,bias=True).float().to(DEV)
swa3.wq.weight.data.zero_(); swa3.wk.weight.data.zero_()
half=HD//2; freqs=1e7**(-np.arange(half)/half)
c=np.ones(HD)*0.5; Rc=np.zeros(HD)
for i in range(half):
    co,si=np.cos(freqs[i]),np.sin(freqs[i])
    Rc[i]=co*c[i]-si*c[i+half]; Rc[i+half]=si*c[i]+co*c[i+half]
F=50.0*np.sqrt(HD)
swa3.wq.bias.data=torch.tensor(c*3.0*F,dtype=DT,device=DEV); swa3.wk.bias.data=torch.tensor(Rc*3.0*F,dtype=DT,device=DEV)
WV=np.zeros((HD,d)); WO=np.zeros((d,HD)); md=E[:,A].mean(0); md=md/(np.linalg.norm(md)+1e-9)
WV[A,A]=np.eye(128)-np.outer(md,md); WO[B,A]=np.eye(128)
swa3.wv.weight.data=torch.tensor(WV,dtype=DT,device=DEV); swa3.wo.weight.data=torch.tensor(WO,dtype=DT,device=DEV)
swa3.sink_k.data.zero_(); swa3.sink_v.data.zero_(); m.blocks[3].n1.weight.data[0:128]=1.0
swa7=m.blocks[7].mix
WQ7=np.zeros((HD,d)); WK7=np.zeros((HD,d)); WV7=np.zeros((HD,d)); WO7=np.zeros((d,HD))
WQ7[A,A]=np.eye(128); WK7[A,B]=np.eye(128); WV7[A,A]=np.eye(128); WO7[A,A]=np.eye(128)
swa7.wq.weight.data=torch.tensor(WQ7*F,dtype=DT,device=DEV); swa7.wk.weight.data=torch.tensor(WK7*F,dtype=DT,device=DEV)
swa7.wv.weight.data=torch.tensor(WV7,dtype=DT,device=DEV); swa7.wo.weight.data=torch.tensor(WO7,dtype=DT,device=DEV)
swa7.sink_k.data.zero_(); swa7.sink_v.data.zero_(); m.blocks[7].n1.weight.data[0:256]=2.0; m.blocks[7].n1.weight.data[256:512]=0.0
# PKM G5 K区生成式知识(首都序列转移)
caps=[("小明","老师"),("老师","职业"),("北京","城市"),("中国","北京"),("法国","巴黎"),("日本","东京"),("德国","柏林"),("英国","伦敦"),("波兰","华沙"),("土耳其","安卡拉"),("伊朗","德黑兰"),("伊拉克","巴格达"),("沙特","利雅得"),("阿根廷","布宜诺斯艾利斯"),("瑞典","斯德哥尔摩")]
pkm=m.blocks[5].ffn
WQD=np.zeros((cfg.pkm_heads*cfg.pkm_dq,d)); WQD[:64,:64]=np.eye(64); WQD[64:128,128:192]=np.eye(64)
pkm.wq.weight.data=torch.tensor(WQD,dtype=DT,device=DEV)
pkm.qn.weight.data=torch.ones(cfg.pkm_dq//2,dtype=DT,device=DEV)
capemb=np.stack([emb[lv.encode(b)[0]] for a,b in caps if lv.encode(b)])
cc=capemb-capemb.mean(0); _,_,Vt=np.linalg.svd(cc,full_matrices=False)
Pk=np.zeros((256,512)); Pk[:len(Vt)]=Vt
cap={}; _pf=pkm.forward
def capf(x):
    xf=x.reshape(-1,d)
    q=pkm.qn(pkm.wq(xf).view(-1,cfg.pkm_heads,2,cfg.pkm_dq//2))
    cap['q']=q.detach().clone(); return _pf(x)
pkm.forward=capf
SEQ=[]; VAL=[]
for a,b in caps:
    sent=f"{a}的首都是{b}。"; ids=lv.encode(sent)
    for t in range(len(ids)-1): SEQ.append(ids[:t+1]); VAL.append(emb[ids[t+1]])
QQ=[]
with torch.no_grad():
    for sq in SEQ:
        lib=TorchLibrary(card_dim=512,dtype=DT,device=DEV); ctx=m.new_ctx(1,[lib],identity=[[]])
        m(torch.tensor([sq],device=DEV),ctx,window=128); QQ.append(cap['q'][-1].cpu().numpy())
QQ=np.stack(QQ).astype(np.float64); pkm.forward=_pf; VAL=np.stack(VAL); N=len(QQ)
n=cfg.pkm_sub; dq2=cfg.pkm_dq//2
q1=QQ[:,0,0,:]; q2=QQ[:,0,1,:]
q1n=q1/(np.linalg.norm(q1,axis=1,keepdims=True)+1e-9); q2n=q2/(np.linalg.norm(q2,axis=1,keepdims=True)+1e-9)
def kmeans(X,k,it=40):
    cc=X[np.random.choice(len(X),min(k,len(X)),replace=False)].copy()
    for _ in range(it):
        lab=(X@cc.T).argmax(1)
        for ci in range(k):
            mm=lab==ci
            if mm.sum(): cc[ci]=X[mm].mean(0)
        cc/=np.linalg.norm(cc,axis=1,keepdims=True)+1e-9
    return cc,(X@cc.T).argmax(1)
c1,l1=kmeans(q1n,n); c2,l2=kmeans(q2n,n)
k1=np.zeros((cfg.pkm_heads,n,dq2)); k2=np.zeros((cfg.pkm_heads,n,dq2))
k1[0,:len(c1)]=c1; k2[0,:len(c2)]=c2
pkm.k1.data=torch.tensor(k1,dtype=DT,device=DEV); pkm.k2.data=torch.tensor(k2,dtype=DT,device=DEV)
V=np.zeros((n*n,d)); cnt=np.zeros(n*n)
for i in range(N):
    g=int(l1[i])*n+int(l2[i]); V[g]+=VAL[i]; cnt[g]+=1
cnt[cnt==0]=1; V/=cnt[:,None]
pkm.values[0].weight.data=torch.tensor(V,dtype=DT,device=DEV)
pkm.w1=torch.nn.Linear(d,d,bias=True).float().to(DEV)
pkm.w1.weight.data.zero_(); pkm.w1.bias.data=torch.full((d,),3.0,dtype=DT,device=DEV)
gv=float(torch.nn.functional.silu(torch.tensor(3.0)))
W2=np.zeros((d,d)); W2[256:512,:]=Pk*20/gv
pkm.w2.weight.data=torch.tensor(W2,dtype=DT,device=DEV)
pkm.wg.weight.data.zero_(); pkm.wg.bias.data=torch.full((cfg.pkm_heads,),10.0,dtype=DT,device=DEV)
enK=emb[:lv.size]@Pk.T; enK=enK/(np.linalg.norm(enK,axis=1,keepdims=True)+1e-9)
enA=E[:lv.size,A]/np.linalg.norm(E[:lv.size,A],axis=1,keepdims=True)+1e-9
def genK(prompt,n=10):
    ids=lv.encode(prompt)
    if not ids: return ""
    seq=list(ids); out=[]
    with torch.no_grad():
        for _ in range(n):
            lib=TorchLibrary(card_dim=512,dtype=DT,device=DEV); ctx=m.new_ctx(1,[lib],identity=[[]])
            o=m(torch.tensor([seq],device=DEV),ctx,window=128)
            h=o["h"][0,-1].cpu().numpy().astype(np.float64); hk=h[K]; hn=hk/(np.linalg.norm(hk)+1e-9)
            t=int(np.argmax(enK@hn))
            if t in lv.end_ids: break
            out.append(t); seq.append(t)
    return lv.decode(out)
print("=== PKM K区首都生成 ===",flush=True)
ok=0
for a,b in caps:
    g=genK(f"{a}的首都是"); good=(g==b or b.startswith(g) or g.startswith(b)); ok+=good
    print(f"  [{a}]→{g}(期{b}){'✓' if good else '✗'}",flush=True)
print(f"[首都生成] {ok}/{len(caps)}",flush=True)
# 归纳组合(A区)
def predictA(ids):
    lib=TorchLibrary(card_dim=512,dtype=DT,device=DEV); ctx=m.new_ctx(1,[lib],identity=[[]])
    with torch.no_grad(): o=m(torch.tensor([ids],device=DEV),ctx,window=128)
    h=o["h"][0,-1].cpu().numpy(); ha=h[A]
    return int(np.argmax(enA@(ha/(np.linalg.norm(ha)+1e-9))))
words=[lv.encode(w)[0] for w in ["猫","鱼","太阳","月亮","春天","冬天","学习","实践","森林","河流"] if lv.encode(w) and len(lv.encode(w))==1]
iok=0
for t in range(100):
    ch=random.sample(words,3); seq=[ch[0],ch[1],ch[1],ch[2]]; q=ch[0]; gen=[]
    for step in range(2):
        p=predictA(seq+[q]); gen.append(p); q=p
    iok+=(gen[-1]==ch[-1])
print(f"[归纳2步组合100链] {iok}/100={iok:.0f}%",flush=True)
# 动态多步双readout(enK召回+enA组合)
def genBoth(prompt,n=6):
    ids=lv.encode(prompt)
    if not ids: return ""
    seq=list(ids); out=[]
    with torch.no_grad():
        for _ in range(n):
            lib=TorchLibrary(card_dim=512,dtype=DT,device=DEV); ctx=m.new_ctx(1,[lib],identity=[[]])
            o=m(torch.tensor([seq],device=DEV),ctx,window=128)
            h=o["h"][0,-1].cpu().numpy().astype(np.float64)
            hk=h[K]/(np.linalg.norm(h[K])+1e-9); ha=h[A]/(np.linalg.norm(h[A])+1e-9)
            sc=enK@hk+enA@ha; t=int(np.argmax(sc))
            if t in lv.end_ids: break
            out.append(t); seq.append(t)
    return lv.decode(out)
print("=== 动态多步双readout ===",flush=True)
for prompt,exp in [("小明是老师。老师是职业。小明是","职业"),("中国是北京。北京是城市。中国是","城市")]:
    print(f"  [{prompt}]→{genBoth(prompt)}(期{exp})",flush=True)