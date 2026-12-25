# 集成侧边栏真实路由律:替life_two_pkm「是」marker手搓wg hack. router_life_keys[L2]hub方向门控expert/null房
import sys, json, numpy as np, torch, random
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
torch.manual_seed(0); random.seed(13)
lv=BPEVocab.from_file(r"D:\研究\life\vocab\bpe_32k\vocab.json")
d=512; HD=512; A=slice(0,128); B=slice(128,256); KF=slice(256,384); KE=slice(384,512)
emb=np.load(r"C:\权重研究\transfer_35b_9b\life_emb_str.npy").astype(np.float64)
E=np.zeros((lv.size,d)); E[:,A]=emb[:,:128]*2.0
cfg=Config(vocab_size=lv.size,d=d,heads=1,dk=HD,dv=HD,ffn=512,card_dim=512,chunk=8,window_max=128,
           pkm_layers=(2,5),pkm_sub=256,pkm_heads=1,pkm_k=1,pkm_dq=128,n_sink=1)
m=LifeModel(cfg,lv.end_ids).eval().float().to(DEV)
m.emb.weight.data=torch.tensor(E,dtype=DT,device=DEV)
m.fnorm.weight.data=torch.ones(d,dtype=DT,device=DEV)
H=1
for li in [0,1,4,6]:
    g=m.blocks[li].mix; g.wo.weight.data.zero_()
    g.wb.weight.data.zero_(); g.wb.bias=torch.nn.Parameter(torch.full((H,),-10.0,dtype=DT,device=DEV))
    g.wg.weight.data.zero_(); g.A_log.data=torch.full((H,),-10.0,dtype=DT,device=DEV)
    g.conv.weight.data.zero_(); g.conv.weight.data[:,0,-1]=1.0
for blk in m.blocks:
    if hasattr(blk.ffn,'w3') and blk.ffn.__class__.__name__=='FFN': blk.ffn.w3.weight.data.zero_()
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
chains=[("猫","鱼","水"),("太阳","月亮","夜晚"),("中国","北京","城市"),("法国","巴黎","城市"),("春天","冬天","雪"),("学习","实践","知识"),("森林","河流","海洋"),("钢琴","乐器","音乐"),("苹果","水果","食物"),("汽车","交通","工具")]
chains=[(a,b,cc) for a,b,cc in chains if all(lv.encode(w) and len(lv.encode(w))==1 for w in (a,b,cc))]
facts=[(a,b) for a,b,cc in chains]+[(b,cc) for a,b,cc in chains]
prog=json.load(open("C:/权重研究/reverse_35b/complete_program.json",encoding="utf-8"))
EXREAD=[]; EXVAL=[]
for L,exps in prog.items():
    for eid,e in exps.items():
        rids=[]
        for t in e.get("read",[]):
            if not t.startswith("[PAD"):
                ids=lv.encode(t.strip())
                if ids: rids+=ids
        wt=[t for t in e.get("write",[]) if not t.startswith("[PAD")]
        if rids and wt:
            wids=lv.encode(wt[0].strip())
            if wids: EXREAD.append(rids[:8]); EXVAL.append(emb[wids[0]])
EXREAD=EXREAD[:2000]; EXVAL=np.stack(EXVAL[:2000])
def kmeans(X,k,it=40):
    cc=X[np.random.choice(len(X),min(k,len(X)),replace=False)].copy()
    for _ in range(it):
        lab=(X@cc.T).argmax(1)
        for ci in range(k):
            mm=lab==ci
            if mm.sum(): cc[ci]=X[mm].mean(0)
        cc/=np.linalg.norm(cc,axis=1,keepdims=True)+1e-9
    return cc,(X@cc.T).argmax(1)
def build_pkm(li,seqs,vals,Ksl,wsub,gain=20,off=0):
    pkm=m.blocks[li].ffn
    WQD=np.zeros((cfg.pkm_heads*cfg.pkm_dq,d)); WQD[:64,:64]=np.eye(64); WQD[64:128,128:192]=np.eye(64)
    pkm.wq.weight.data=torch.tensor(WQD,dtype=DT,device=DEV)
    pkm.qn.weight.data=torch.ones(cfg.pkm_dq//2,dtype=DT,device=DEV)
    cap={}; _pf=pkm.forward
    def capf(x):
        xf=x.reshape(-1,d)
        q=pkm.qn(pkm.wq(xf).view(-1,cfg.pkm_heads,2,cfg.pkm_dq//2))
        cap['q']=q.detach().clone(); return _pf(x)
    pkm.forward=capf
    QQ=[]
    with torch.no_grad():
        for sq in seqs:
            lib=TorchLibrary(card_dim=512,dtype=DT,device=DEV); ctx=m.new_ctx(1,[lib],identity=[[]])
            m(torch.tensor([sq],device=DEV),ctx,window=128); QQ.append(cap['q'][-1].cpu().numpy())
    QQ=np.stack(QQ).astype(np.float64); pkm.forward=_pf
    n=cfg.pkm_sub; dq2=cfg.pkm_dq//2
    q1=QQ[:,0,0,:]; q2=QQ[:,0,1,:]
    q1n=q1/(np.linalg.norm(q1,axis=1,keepdims=True)+1e-9); q2n=q2/(np.linalg.norm(q2,axis=1,keepdims=True)+1e-9)
    c1,l1=kmeans(q1n,n); c2,l2=kmeans(q2n,n)
    k1=np.zeros((cfg.pkm_heads,n,dq2)); k2=np.zeros((cfg.pkm_heads,n,dq2))
    k1[0,:len(c1)]=c1; k2[0,:len(c2)]=c2
    pkm.k1.data=torch.tensor(k1,dtype=DT,device=DEV); pkm.k2.data=torch.tensor(k2,dtype=DT,device=DEV)
    V=np.zeros((n*n,d)); cnt=np.zeros(n*n)
    for i in range(len(vals)):
        g=(int(l1[i])*n+int(l2[i])+off)%(n*n); V[g]+=vals[i]; cnt[g]+=1
    cnt[cnt==0]=1; V/=cnt[:,None]
    pkm.values[0].weight.data=torch.tensor(V,dtype=DT,device=DEV)
    pkm.w1=torch.nn.Linear(d,d,bias=True).float().to(DEV)
    pkm.w1.weight.data.zero_(); pkm.w1.bias.data=torch.full((d,),3.0,dtype=DT,device=DEV)
    gv=float(torch.nn.functional.silu(torch.tensor(3.0)))
    W2=np.zeros((d,d)); W2[Ksl,:]=wsub*gain/gv
    pkm.w2.weight.data=torch.tensor(W2,dtype=DT,device=DEV)
    pkm.wg.weight.data.zero_(); pkm.wg.bias.data=torch.full((cfg.pkm_heads,),10.0,dtype=DT,device=DEV)
fseq=[]; fval=[]
for a,b in facts:
    ids=lv.encode(f"{a}是{b}。")
    for t in range(len(ids)-1): fseq.append(ids[:t+1]); fval.append(emb[ids[t+1]])
fval=np.stack(fval)
ftok=np.stack([emb[lv.encode(b)[0]] for a,b in facts]); fc=ftok-ftok.mean(0); _,_,fVt=np.linalg.svd(fc,full_matrices=False)
PkF=np.zeros((128,512)); PkF[:len(fVt)]=fVt[:128]
build_pkm(5,fseq,fval,KF,PkF)
etok=EXVAL; ec=etok-etok.mean(0); _,_,eVt=np.linalg.svd(ec,full_matrices=False)
PkE=np.zeros((128,512)); PkE[:128]=eVt[:128]
build_pkm(2,EXREAD,EXVAL,KE,PkE,gain=2,off=1)
pkmE=m.blocks[2].ffn; nE=cfg.pkm_sub; dq2E=cfg.pkm_dq//2
k1o=pkmE.k1.data[0].clone(); k2o=pkmE.k2.data[0].clone(); wqo=pkmE.wq.weight.data.clone()
pkmE.H=2
nullk1=torch.zeros(nE,dq2E,dtype=DT,device=DEV); nullk1[0]=k1o.mean(0)*10
nullk2=torch.zeros(nE,dq2E,dtype=DT,device=DEV); nullk2[0]=k2o.mean(0)*10
pkmE.k1=torch.nn.Parameter(torch.stack([k1o,nullk1])); pkmE.k2=torch.nn.Parameter(torch.stack([k2o,nullk2]))
pkmE.wq=torch.nn.Linear(d,2*cfg.pkm_dq,bias=False).float().to(DEV); pkmE.wq.weight.data=torch.cat([wqo,wqo],0)
# === 真实路由律门控(替「是」hack):router_life_keys[L2]hub方向 ===
z=np.load(r"C:\权重研究\reverse_35b\router_life_keys.npz")
rr=json.load(open(r"C:\权重研究\reverse_35b\router_rule.json",encoding="utf-8"))
K2=z["L2"].astype(np.float64); K2n=K2/(np.linalg.norm(K2,axis=1,keepdims=True)+1e-9)
norms=np.array([rr["2"][str(e)].get("norm",0) for e in range(256)])
hub=np.argsort(norms)[-16:]
selt=[]
for e in hub:
    for t in rr["2"][str(e)].get("select",[]):
        ids=lv.encode(t.strip())
        if ids and np.linalg.norm(emb[ids[0]])>1e-6: selt.append(ids[0])
hub_dir=np.mean([emb[t]/(np.linalg.norm(emb[t])+1e-9) for t in selt],0) if selt else K2n[hub].mean(0)
hub_dir=hub_dir/(np.linalg.norm(hub_dir)+1e-9)
print(f"[select-token路由] hub{len(hub)}专家 select有效life emb {len(selt)}个",flush=True)
# 校准:干净链token vs 专家read token 在hub_dir上的投影分离
def tok(w):
    ids=lv.encode(w); return ids[0] if len(ids)==1 else None
cleant=[tok(w) for w in ["猫","鱼","水","中国","北京","法国","巴黎","春天","冬天","学习","实践","知识"] if tok(w) is not None]
ext=[r[0] for r in EXREAD[:200]]
cp=np.array([ (emb[t]/(np.linalg.norm(emb[t])+1e-9))@hub_dir for t in cleant])
ep=np.array([ (emb[t]/(np.linalg.norm(emb[t])+1e-9))@hub_dir for t in ext])
print(f"[校准] hub_dir投影 clean mean{cp.mean():.3f}±{cp.std():.3f} expert mean{ep.mean():.3f}±{ep.std():.3f}",flush=True)
thr=(cp.mean()+ep.mean())/2
SCALE=40.0
pkmE.wg=torch.nn.Linear(d,2).float().to(DEV)
pkmE.wg.weight.data[0]=torch.tensor(hub_dir*SCALE,dtype=DT,device=DEV)   # expert房:hub输入激活
pkmE.wg.weight.data[1]=torch.tensor(-hub_dir*SCALE,dtype=DT,device=DEV)  # null房:非hub(干净链)激活
pkmE.wg.bias.data=torch.tensor([-thr*SCALE+1.0, thr*SCALE-1.0],dtype=DT,device=DEV)
pkmE.values[0].weight.data[0]=0
# 残差空间Fisher门控:在life真实G2残差空间建判别方向(对齐by construction). held-out拟合防过拟合
capE={}; _pfE=pkmE.forward
def capEf(x):
    capE['x']=x.detach().reshape(-1,d)[-1].cpu().numpy().astype(np.float64); return _pfE(x)
pkmE.forward=capEf
def resid_prompt(prompt):
    ids=lv.encode(prompt)
    if not ids: return None
    lib=TorchLibrary(card_dim=512,dtype=DT,device=DEV); ctx=m.new_ctx(1,[lib],identity=[[]])
    with torch.no_grad(): m(torch.tensor([ids],device=DEV),ctx,window=128)
    x=capE['x']; return x/(np.linalg.norm(x)+1e-9)
# held-out clean拟合集(随机词三元组,非测试10链)+expert-read
_rng=random.Random(99); _pool=[t for t in range(lv.size) if len(lv.decode([t]))==1 and '\u4e00'<=lv.decode([t])<='\u9fff' and np.linalg.norm(E[t,A])>1e-6]
fitclean=[]
for _ in range(40):
    a,b,cc=_rng.sample(_pool,3); fitclean.append(f"{lv.decode([a])}是{lv.decode([b])}。{lv.decode([b])}是{lv.decode([cc])}。{lv.decode([a])}是")
CX=np.array([r for r in [resid_prompt(p) for p in fitclean] if r is not None])
EX=np.array([r for r in [resid_prompt(lv.decode(r)) for r in EXREAD[:150]] if r is not None])
mc=CX.mean(0); me=EX.mean(0)
Sw=(CX-mc).T@(CX-mc)+(EX-me).T@(EX-me)
w=np.linalg.solve(Sw+1e-3*np.eye(d), me-mc); w=w/(np.linalg.norm(w)+1e-9)
cp=CX@w; ep=EX@w
print(f"[Fisher残差门控 held-out] clean {cp.mean():.3f}±{cp.std():.3f} expert {ep.mean():.3f}±{ep.std():.3f} sep={(ep.mean()-cp.mean())/(cp.std()+ep.std()+1e-9):.2f}",flush=True)
thr=(cp.mean()+ep.mean())/2; SCALE=40.0
pkmE.wg.weight.data[0]=torch.tensor(w*SCALE,dtype=DT,device=DEV)
pkmE.wg.weight.data[1]=torch.tensor(-w*SCALE,dtype=DT,device=DEV)
pkmE.wg.bias.data=torch.tensor([-thr*SCALE+1.0, thr*SCALE-1.0],dtype=DT,device=DEV)
pkmE.forward=_pfE
if len(sys.argv)>1 and sys.argv[1]=="off":
    pkmE.w2.weight.data.zero_(); print("[控制]专家PKM输出全零(expert-off对照)",flush=True)
enKF=emb[:lv.size,KF]/np.linalg.norm(emb[:lv.size,KF],axis=1,keepdims=True)+1e-9
enA=E[:lv.size,A]/np.linalg.norm(E[:lv.size,A],axis=1,keepdims=True)+1e-9
def genBoth(prompt,n=4):
    ids=lv.encode(prompt)
    if not ids: return ""
    seq=list(ids); out=[]
    with torch.no_grad():
        for _ in range(n):
            lib=TorchLibrary(card_dim=512,dtype=DT,device=DEV); ctx=m.new_ctx(1,[lib],identity=[[]])
            o=m(torch.tensor([seq],device=DEV),ctx,window=128)
            h=o["h"][0,-1].cpu().numpy().astype(np.float64)
            hk=h[KF]/(np.linalg.norm(h[KF])+1e-9); ha=h[A]/(np.linalg.norm(h[A])+1e-9)
            def _sm(x,T=0.1):
                e=np.exp((x-x.max())/T); return e/e.sum()
            t=int(np.argmax(enKF@hk+enA@ha))
            if t in lv.end_ids: break
            out.append(t); seq.append(t)
    return lv.decode(out)
ok=0
for a,b,cc in chains:
    g=genBoth(f"{a}是{b}。{b}是{cc}。{a}是"); good=(g==cc or cc in g); ok+=good
    print(f"  {a}→{b}→{cc}→{g} {'✓' if good else '✗'}",flush=True)
print(f"[真实路由律集成 海量+动态整合] {ok}/{len(chains)}={ok/len(chains)*100:.0f}% (基线70%)",flush=True)