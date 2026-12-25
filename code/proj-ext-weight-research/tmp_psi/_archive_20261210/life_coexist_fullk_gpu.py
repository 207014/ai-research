# 整团共存决定性测试:精确全K事实组合(dynamic_scale100%)+海量专家背景G2. 事实gain20主导+enA正交→共存?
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
d=512; HD=512; A=slice(0,128); B=slice(128,256); K=slice(256,512); KE=slice(384,512)
emb=np.load(r"C:\权重研究\transfer_35b_9b\life_emb_str.npy").astype(np.float64)
E=np.zeros((lv.size,d)); E[:,A]=emb[:,:128]*2.0
EGAIN=float(sys.argv[1]) if len(sys.argv)>1 else 2.0
cfg=Config(vocab_size=lv.size,d=d,heads=1,dk=HD,dv=HD,ffn=512,card_dim=512,chunk=8,window_max=128,
           pkm_layers=(2,5),pkm_sub=512,pkm_heads=1,pkm_k=1,pkm_dq=128,n_sink=1)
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
swa7.sink_k.data.zero_(); swa7.sink_v.data.zero_(); m.blocks[7].n1.weight.data[0:256]=4.0; m.blocks[7].n1.weight.data[256:512]=0.0
_pairs=[("猫","鱼"),("牛","草"),("羊","草"),("马","草"),("鸟","虫"),("兔","草"),("鱼","水"),("虫","草"),("鸟","天"),("马","地"),("牛","田"),("羊","山"),("猫","兽"),("鸟","禽"),("鱼","鳞"),("日","光"),("月","夜"),("春","花"),("夏","热"),("秋","凉"),("冬","雪"),("风","雨"),("云","雨"),("雷","电"),("雨","水"),("雪","冷"),("火","热"),("冰","冷"),("海","水"),("河","水"),("湖","水"),("山","石"),("花","香"),("草","绿"),("树","木"),("木","材"),("竹","叶"),("花","植"),("学","思"),("思","想"),("读","写"),("听","说"),("问","答"),("学","问"),("思","虑"),("读","书"),("医","药"),("师","书"),("农","田"),("工","器"),("兵","武"),("渔","网"),("药","治"),("木","桌"),("土","陶"),("金","器"),("石","碑"),("皮","革"),("桌","器"),("雨","湿"),("光","明"),("夜","暗"),("水","海"),("水","湿"),("草","原"),("田","农"),("书","读"),("手","拿"),("脚","走"),("眼","看"),("耳","听"),("口","说"),("心","想"),("头","思"),("喜","乐"),("怒","火"),("哀","泪"),("乐","笑"),("悲","哭"),("爱","心"),("红","火"),("蓝","天"),("绿","草"),("白","雪"),("黑","夜"),("黄","土"),("东","日"),("西","月"),("南","热"),("北","冷"),("上","天"),("下","地"),("年","月"),("月","日"),("日","时"),("春","秋"),("朝","暮"),("父","子"),("母","女"),("兄","弟"),("姐","妹"),("夫","妻"),("米","饭"),("麦","面"),("茶","水"),("酒","醉"),("糖","甜"),("盐","咸"),("房","屋"),("门","户"),("窗","光"),("床","睡"),("天","空"),("地","土"),("星","光"),("刀","切"),("笔","写"),("车","行"),("船","渡"),("灯","光"),("甜","糖"),("咸","盐"),("酸","醋"),("辣","椒"),("苦","药"),("字","文"),("词","句"),("句","章"),("数","算"),("算","术"),("文","字"),("拿","手"),("走","脚"),("看","眼"),("笑","乐"),("哭","悲"),("切","刀"),("行","车")]
def _tok(w):
    ids=lv.encode(w); return ids[0] if len(ids)==1 and np.linalg.norm(E[ids[0],A])>1e-6 else None
_assoc={}
for a,b in _pairs:
    ta,tb=_tok(a),_tok(b)
    if ta is not None and tb is not None and ta!=tb: _assoc[ta]=tb
chains=[(x,y,_assoc[y]) for x,y in _assoc.items() if y in _assoc and _assoc[y]!=x and _assoc.get(x)!=_assoc[y]]
chains=[(lv.decode([a]),lv.decode([b]),lv.decode([cc])) for a,b,cc in chains]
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
def build_pkm(li,seqs,vals,Ksl,wsub,gain,off=0):
    pkm=m.blocks[li].ffn
    WQD=np.zeros((cfg.pkm_heads*cfg.pkm_dq,d)); WQD[:64,:64]=np.eye(64); WQD[64:128,128:192]=np.eye(64)
    pkm.wq.weight.data=torch.tensor(WQD,dtype=DT,device=DEV)
    pkm.qn.weight.data=torch.ones(cfg.pkm_dq//2,dtype=DT,device=DEV)
    cap={}; _pf=pkm.forward
    def capf(x):
        xf=x.reshape(-1,d); q=pkm.qn(pkm.wq(xf).view(-1,cfg.pkm_heads,2,cfg.pkm_dq//2))
        cap['q']=q.detach().clone(); return _pf(x)
    pkm.forward=capf; QQ=[]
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
    cnt[cnt==0]=1; V/=cnt[:,None]; pkm.values[0].weight.data=torch.tensor(V,dtype=DT,device=DEV)
    pkm.w1=torch.nn.Linear(d,d,bias=True).float().to(DEV)
    pkm.w1.weight.data.zero_(); pkm.w1.bias.data=torch.full((d,),3.0,dtype=DT,device=DEV)
    gv=float(torch.nn.functional.silu(torch.tensor(3.0)))
    W2=np.zeros((d,d)); W2[Ksl,:]=wsub*gain/gv; pkm.w2.weight.data=torch.tensor(W2,dtype=DT,device=DEV)
    pkm.wg.weight.data.zero_(); pkm.wg.bias.data=torch.full((cfg.pkm_heads,),10.0,dtype=DT,device=DEV)
# 事实G5全K gain20(精确,dominant)
fseq=[]; fval=[]
for a,b in facts:
    ids=lv.encode(f"{a}是{b}。")
    for t in range(len(ids)-1): fseq.append(ids[:t+1]); fval.append(emb[ids[t+1]])
fval=np.stack(fval)
ftok=np.stack([emb[lv.encode(b)[0]] for a,b in facts]); fc=ftok-ftok.mean(0); _,_,fVt=np.linalg.svd(fc,full_matrices=False)
Pk=np.zeros((256,512)); Pk[:min(256,len(fVt))]=fVt[:256]
build_pkm(5,fseq,fval,K,Pk,gain=20)
# 专家G2背景KE gain=EGAIN(海量噪声背景)
etok=EXVAL; ec=etok-etok.mean(0); _,_,eVt=np.linalg.svd(ec,full_matrices=False)
PkE=np.zeros((128,512)); PkE[:128]=eVt[:128]
build_pkm(2,EXREAD,EXVAL,KE,PkE,gain=EGAIN,off=1)
enK=emb[:lv.size,K]/np.linalg.norm(emb[:lv.size,K],axis=1,keepdims=True)+1e-9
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
            hk=h[K]/(np.linalg.norm(h[K])+1e-9); ha=h[A]/(np.linalg.norm(h[A])+1e-9)
            t=int(np.argmax(enK@hk+2.0*enA@ha))
            if t in lv.end_ids: break
            out.append(t); seq.append(t)
    return lv.decode(out)
ok=0
for a,b,cc in chains:
    g=genBoth(f"{a}是{b}。{b}是{cc}。{a}是"); good=(g==cc or cc.startswith(g)); ok+=good
    print(f"  {a}→{b}→{cc}→{g} {'✓' if good else '✗'}",flush=True)
print(f"[整团共存 全K精确事实+专家背景gain{EGAIN}] {ok}/{len(chains)}={ok/len(chains)*100:.0f}%",flush=True)
def diag(prompt):
    ids=lv.encode(prompt); lib=TorchLibrary(card_dim=512,dtype=DT,device=DEV); ctx=m.new_ctx(1,[lib],identity=[[]])
    with torch.no_grad(): o=m(torch.tensor([ids],device=DEV),ctx,window=128)
    h=o["h"][0,-1].cpu().numpy().astype(np.float64)
    hk=h[K]/(np.linalg.norm(h[K])+1e-9); ha=h[A]/(np.linalg.norm(h[A])+1e-9)
    sk=enK@hk; sa=enA@ha; sc=sk+2.0*sa
    print(f"  diag[{prompt}] enK:{[(lv.decode([t]),round(float(sk[t]),2)) for t in np.argsort(-sk)[:3]]} enA:{[(lv.decode([t]),round(float(sa[t]),2)) for t in np.argsort(-sa)[:3]]} 联合:{[(lv.decode([t]),round(float(sc[t]),2)) for t in np.argsort(-sc)[:3]]}",flush=True)
diag("猫是鱼。鱼是水。猫是")
diag("太阳是月亮。月亮是夜晚。太阳是")