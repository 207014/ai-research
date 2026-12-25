# 整团海量新鲜编译:组合配置(E A*2+PKM G5 sub256在A3后+归纳A3/A7)+10240专家OV→K(PCA Pk)+gain+正确度量
# 权重层整团:知识K区(PCA保OV主能量)+归纳A/B正交+A7 n1 K-zero. 知识cos(h[K],Pk@OV)+归纳+传递
import sys, json, os, numpy as np, torch, random
sys.path.insert(0, r"D:\研究\life"); sys.path.insert(0, r"C:\权重研究\tools")
from life.model.vocab import BPEVocab
from life.model.config import Config
from life.model.lib import TorchLibrary
from life.model.model import LifeModel
torch.manual_seed(0); random.seed(3)
lv=BPEVocab.from_file(r"D:\研究\life\vocab\bpe_32k\vocab.json")
d=512; HD=512; A=slice(0,128); B=slice(128,256); K=slice(256,512)
emb=np.load(r"C:\权重研究\transfer_35b_9b\life_emb_str.npy").astype(np.float64)
OV=np.load(r"C:\权重研究\transfer_35b_9b\ov_directions.npy").astype(np.float64)
prog=json.load(open(r"C:\权重研究\reverse_35b\complete_program.json",encoding='utf-8'))
E=np.zeros((lv.size,d)); E[:,A]=emb[:,:128]*2.0  # A*2 RMS≈1归纳证
cfg=Config(vocab_size=lv.size,d=d,heads=1,dk=HD,dv=HD,ffn=512,card_dim=512,chunk=8,window_max=128,
           pkm_layers=(5,),pkm_sub=256,pkm_heads=1,pkm_k=1,pkm_dq=128,n_sink=1)
m=LifeModel(cfg,lv.end_ids).eval().double()
m.emb.weight.data=torch.tensor(E,dtype=torch.float64)
m.fnorm.weight.data=torch.ones(d,dtype=torch.float64)
H=1
for li in [0,1,2,4,6]:
    g=m.blocks[li].mix; g.wo.weight.data.zero_()
    g.wb.weight.data.zero_(); g.wb.bias=torch.nn.Parameter(torch.full((H,),-10.0,dtype=torch.float64))
    g.wg.weight.data.zero_(); g.A_log.data=torch.full((H,),-10.0,dtype=torch.float64)
    g.conv.weight.data.zero_(); g.conv.weight.data[:,0,-1]=1.0
for blk in m.blocks:
    if hasattr(blk.ffn,'w3'): blk.ffn.w3.weight.data.zero_()
# A3 prev-token + A7 induction
swa3=m.blocks[3].mix
swa3.wq=torch.nn.Linear(d,HD,bias=True).double(); swa3.wk=torch.nn.Linear(d,HD,bias=True).double()
swa3.wq.weight.data.zero_(); swa3.wk.weight.data.zero_()
half=HD//2; freqs=10000.0**(-np.arange(half)/half)
c=np.ones(HD)*0.5; Rc=np.zeros(HD)
for i in range(half):
    co,si=np.cos(freqs[i]),np.sin(freqs[i])
    Rc[i]=co*c[i]-si*c[i+half]; Rc[i+half]=si*c[i]+co*c[i+half]
swa3.wq.bias.data=torch.tensor(c*3.0,dtype=torch.float64); swa3.wk.bias.data=torch.tensor(Rc*3.0,dtype=torch.float64)
WV=np.zeros((HD,d)); WO=np.zeros((d,HD))
md=E[:,A].mean(0); md=md/(np.linalg.norm(md)+1e-9)
WV[A,A]=np.eye(128)-np.outer(md,md); WO[B,A]=np.eye(128)
swa3.wv.weight.data=torch.tensor(WV,dtype=torch.float64); swa3.wo.weight.data=torch.tensor(WO,dtype=torch.float64)
swa3.sink_k.data.zero_(); swa3.sink_v.data.zero_(); m.blocks[3].n1.weight.data[0:128]=1.0
swa7=m.blocks[7].mix
WQ7=np.zeros((HD,d)); WK7=np.zeros((HD,d)); WV7=np.zeros((HD,d)); WO7=np.zeros((d,HD))
WQ7[A,A]=np.eye(128); WK7[A,B]=np.eye(128); WV7[A,A]=np.eye(128); WO7[A,A]=np.eye(128)
swa7.wq.weight.data=torch.tensor(WQ7,dtype=torch.float64); swa7.wk.weight.data=torch.tensor(WK7,dtype=torch.float64)
swa7.wv.weight.data=torch.tensor(WV7,dtype=torch.float64); swa7.wo.weight.data=torch.tensor(WO7,dtype=torch.float64)
swa7.sink_k.data.zero_(); swa7.sink_v.data.zero_()
m.blocks[7].n1.weight.data[0:256]=2.0; m.blocks[7].n1.weight.data[256:512]=0.0
F=50.0*np.sqrt(HD)
for sw in [swa3,swa7]:
    sw.wq.weight.data*=F; sw.wk.weight.data*=F
    if sw.wq.bias is not None: sw.wq.bias.data*=F
    if sw.wk.bias is not None: sw.wk.bias.data*=F
# OV PCA→Pk[256,512]保主能量
O=OV.reshape(-1,512); Oc=O-O.mean(0); _,_,Vt=np.linalg.svd(Oc,full_matrices=False)
Pk=np.zeros((256,512)); Pk[:256]=Vt[:256]
OVK=O@Pk.T; OVKn=OVK/(np.linalg.norm(OVK,axis=1,keepdims=True)+1e-9)
# PKM G5知识
pkm=m.blocks[5].ffn
pkm.wq.weight.data=torch.eye(cfg.pkm_heads*cfg.pkm_dq,d,dtype=torch.float64)
pkm.qn.weight.data=torch.ones(cfg.pkm_dq//2,dtype=torch.float64)
cap={}; _pf=pkm.forward
def capf(x):
    xf=x.reshape(-1,d)
    q=pkm.qn(pkm.wq(xf).view(-1,cfg.pkm_heads,2,cfg.pkm_dq//2))
    cap['q']=q.detach().clone(); return _pf(x)
pkm.forward=capf
READ=[]; VAL=[]
for L,exps in prog.items():
    for eid,e in exps.items():
        rids=[]
        for t in e.get('read',[]):
            if not t.startswith('[PAD'):
                ids=lv.encode(t.strip())
                if ids: rids+=ids
        if rids: READ.append(rids[:8]); VAL.append(OV[int(L),int(eid)])
LIMIT=int(os.environ.get("LIMIT","0"))
if LIMIT: READ=READ[:LIMIT]; VAL=VAL[:LIMIT]
VAL=np.stack(VAL); N=len(READ)
print(f"[整团海量] {N}专家 PKM G5 sub256 E A*2",flush=True)
QQ=[]
with torch.no_grad():
    for j,rids in enumerate(READ):
        lib=TorchLibrary(card_dim=512,dtype=torch.float64); ctx=m.new_ctx(1,[lib],identity=[[]])
        m(torch.tensor([rids]),ctx,window=128); QQ.append(cap['q'][-1].numpy())
        if j%2000==0: print(f"  捕获{j}/{N}",flush=True)
QQ=np.stack(QQ); pkm.forward=_pf
n=cfg.pkm_sub; dq2=cfg.pkm_dq//2
q1=QQ[:,0,0,:]; q2=QQ[:,0,1,:]
q1n=q1/(np.linalg.norm(q1,axis=1,keepdims=True)+1e-9); q2n=q2/(np.linalg.norm(q2,axis=1,keepdims=True)+1e-9)
def kmeans(X,k,it=40):
    cc=X[np.random.choice(len(X),min(k,len(X)),replace=False)].copy()
    for _ in range(it):
        lab=(X@cc.T).argmax(1)
        for cidx in range(k):
            mm=lab==cidx
            if mm.sum(): cc[cidx]=X[mm].mean(0)
        cc/=np.linalg.norm(cc,axis=1,keepdims=True)+1e-9
    return cc,(X@cc.T).argmax(1)
print("[k-means sub256]",flush=True)
c1,l1=kmeans(q1n,n); c2,l2=kmeans(q2n,n)
k1=np.zeros((cfg.pkm_heads,n,dq2)); k2=np.zeros((cfg.pkm_heads,n,dq2))
k1[0,:len(c1)]=c1; k2[0,:len(c2)]=c2
pkm.k1.data=torch.tensor(k1,dtype=torch.float64); pkm.k2.data=torch.tensor(k2,dtype=torch.float64)
V=np.zeros((n*n,d)); cnt=np.zeros(n*n)
for i in range(N):
    g=int(l1[i])*n+int(l2[i]); V[g]+=VAL[i]; cnt[g]+=1
occ=int((cnt>0).sum()); cnt[cnt==0]=1; V/=cnt[:,None]
pkm.values[0].weight.data=torch.tensor(V,dtype=torch.float64)
pkm.w1=torch.nn.Linear(d,d,bias=True).double()
pkm.w1.weight.data.zero_(); pkm.w1.bias.data=torch.full((d,),3.0,dtype=torch.float64)
gv=float(torch.nn.functional.silu(torch.tensor(3.0)))
W2=np.zeros((d,d)); W2[256:512,:]=Pk*20/gv  # 知识写K区(PCA投影+gain20)
pkm.w2.weight.data=torch.tensor(W2,dtype=torch.float64)
pkm.wg.weight.data.zero_(); pkm.wg.bias.data=torch.full((cfg.pkm_heads,),10.0,dtype=torch.float64)
print(f"[编译] {N}→{n*n}格 实占{occ} {N/occ:.2f}/格",flush=True)
enA=E[:lv.size,A]/np.linalg.norm(E[:lv.size,A],axis=1,keepdims=True)+1e-9
# 知识cos(h[K],Pk@OV) 全量
kok=0; kcs=0
for i in range(N):
    lib=TorchLibrary(card_dim=512,dtype=torch.float64); ctx=m.new_ctx(1,[lib],identity=[[]])
    with torch.no_grad(): o=m(torch.tensor([READ[i]]),ctx,window=128)
    h=o["h"][0,-1].numpy(); hk=h[K]; hkn=hk/(np.linalg.norm(hk)+1e-9)
    cc=float(hkn@OVKn[i]); kcs+=cc; kok+=(cc>0.5)
    if i%2000==0: print(f"  知识{i}/{N} {kok/(i+1)*100:.1f}% cos{kcs/(i+1):.3f}",flush=True)
print(f"[整团知识K区全量] {kok}/{N}={kok/N*100:.1f}% cos{kcs/N:.3f}",flush=True)
# 归纳30+传递2步20
words=["中国","北京","日本","东京","法国","巴黎","猫","狗","鱼","太阳","月亮","春天","冬天","学习","实践","森林","河流","山脉","海洋","沙漠"]
wids=[lv.encode(w)[0] for w in words if lv.encode(w) and len(lv.encode(w))==1]
gok=0
for t in range(30):
    a,b=random.sample(wids,2); fill=random.sample([w for w in wids if w not in (a,b)],random.randint(1,3))
    seq=[a,b]+fill+[a]
    lib=TorchLibrary(card_dim=512,dtype=torch.float64); ctx=m.new_ctx(1,[lib],identity=[[]])
    with torch.no_grad(): o=m(torch.tensor([seq]),ctx,window=128)
    h=o["h"][0,-1].numpy(); ha=h[A]; pred=int(np.argmax(enA@(ha/(np.linalg.norm(ha)+1e-9)))); gok+=(pred==b)
print(f"[整团归纳] {gok}/30={gok/30*100:.0f}%",flush=True)
tok=0
for t in range(20):
    ch=random.sample(wids,3); cs=[ch[0],ch[1],ch[1],ch[2]]; q=ch[0]; gen=[]
    for step in range(2):
        lib=TorchLibrary(card_dim=512,dtype=torch.float64); ctx=m.new_ctx(1,[lib],identity=[[]])
        with torch.no_grad(): o=m(torch.tensor([cs+[q]]),ctx,window=128)
        h=o["h"][0,-1].numpy(); ha=h[A]; p=int(np.argmax(enA@(ha/(np.linalg.norm(ha)+1e-9)))); gen.append(p); q=p
    tok+=(gen[-1]==ch[-1])
print(f"[整团传递2步] {tok}/20={tok/20*100:.0f}%",flush=True)
torch.save({"state_dict":m.state_dict(),"cfg":cfg,"Pk":Pk},r"C:/权重研究/transfer_35b_9b/life_whole_massive.pt")
print("[交付] life_whole_massive.pt",flush=True)