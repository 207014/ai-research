# 海量生成式知识纯权重:complete_program read→write token转移+token-Pk K区+归纳A3/A7+解相关q1A/q2B
# 行为通用智能规模化(知识召回+对话干活推理生成). GPU无patch. 对照OV函数保真另一表示
import sys, json, os, numpy as np, torch, random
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
torch.manual_seed(0); random.seed(3)
lv=BPEVocab.from_file(r"D:\研究\life\vocab\bpe_32k\vocab.json")
d=512; HD=512; A=slice(0,128); B=slice(128,256); K=slice(256,512)
emb=np.load(r"C:\权重研究\transfer_35b_9b\life_emb_str.npy").astype(np.float64)
prog=json.load(open(r"C:\权重研究\reverse_35b\complete_program.json",encoding='utf-8'))
E=np.zeros((lv.size,d)); E[:,A]=emb[:,:128]*2.0
cfg=Config(vocab_size=lv.size,d=d,heads=1,dk=HD,dv=HD,ffn=512,card_dim=512,chunk=8,window_max=128,
           pkm_layers=(5,),pkm_sub=384,pkm_heads=1,pkm_k=1,pkm_dq=128,n_sink=1)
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
swa3=m.blocks[3].mix
swa3.wq=torch.nn.Linear(d,HD,bias=True).float().to(DEV); swa3.wk=torch.nn.Linear(d,HD,bias=True).float().to(DEV)
swa3.wq.weight.data.zero_(); swa3.wk.weight.data.zero_()
half=HD//2; freqs=10000.0**(-np.arange(half)/half)
c=np.ones(HD)*0.5; Rc=np.zeros(HD)
for i in range(half):
    co,si=np.cos(freqs[i]),np.sin(freqs[i])
    Rc[i]=co*c[i]-si*c[i+half]; Rc[i+half]=si*c[i]+co*c[i+half]
swa3.wq.bias.data=torch.tensor(c*3.0,dtype=DT,device=DEV); swa3.wk.bias.data=torch.tensor(Rc*3.0,dtype=DT,device=DEV)
WV=np.zeros((HD,d)); WO=np.zeros((d,HD)); md=E[:,A].mean(0); md=md/(np.linalg.norm(md)+1e-9)
WV[A,A]=np.eye(128)-np.outer(md,md); WO[B,A]=np.eye(128)
swa3.wv.weight.data=torch.tensor(WV,dtype=DT,device=DEV); swa3.wo.weight.data=torch.tensor(WO,dtype=DT,device=DEV)
swa3.sink_k.data.zero_(); swa3.sink_v.data.zero_(); m.blocks[3].n1.weight.data[0:128]=1.0
swa7=m.blocks[7].mix
WQ7=np.zeros((HD,d)); WK7=np.zeros((HD,d)); WV7=np.zeros((HD,d)); WO7=np.zeros((d,HD))
WQ7[A,A]=np.eye(128); WK7[A,B]=np.eye(128); WV7[A,A]=np.eye(128); WO7[A,A]=np.eye(128)
swa7.wq.weight.data=torch.tensor(WQ7,dtype=DT,device=DEV); swa7.wk.weight.data=torch.tensor(WK7,dtype=DT,device=DEV)
swa7.wv.weight.data=torch.tensor(WV7,dtype=DT,device=DEV); swa7.wo.weight.data=torch.tensor(WO7,dtype=DT,device=DEV)
swa7.sink_k.data.zero_(); swa7.sink_v.data.zero_()
m.blocks[7].n1.weight.data[0:256]=2.0; m.blocks[7].n1.weight.data[256:512]=0.0
F=50.0*np.sqrt(HD)
for sw in [swa3,swa7]:
    sw.wq.weight.data*=F; sw.wk.weight.data*=F
    if sw.wq.bias is not None: sw.wq.bias.data*=F
    if sw.wk.bias is not None: sw.wk.bias.data*=F
# read→write token转移
READ=[]; WTOK=[]
for L,exps in prog.items():
    for eid,e in exps.items():
        rids=[]
        for t in e.get('read',[]):
            if not t.startswith('[PAD'):
                ids=lv.encode(t.strip())
                if ids: rids+=ids
        wt=[t for t in e.get('write',[]) if not t.startswith('[PAD')]
        if rids and wt:
            wids=lv.encode(wt[0].strip())
            if wids: READ.append(rids[:8]); WTOK.append(wids[0])
# 行为整团:加对话/干活/推理/首都生成转移(全token值兼容token-Pk)
caps=[("中国","北京"),("法国","巴黎"),("日本","东京"),("德国","柏林"),("英国","伦敦"),("波兰","华沙"),("土耳其","安卡拉"),("伊朗","德黑兰"),("伊拉克","巴格达"),("沙特","利雅得"),("阿根廷","布宜诺斯艾利斯"),("瑞典","斯德哥尔摩"),("俄罗斯","莫斯科"),("埃及","开罗"),("葡萄牙","里斯本")]
gen_pairs=[(f"{a}的首都是",b) for a,b in caps]+[("你好呀","很高兴见到你"),("谢谢你的","帮助"),("先打开文件","然后读取内容"),("第一步分析","需求第二步设计方案"),("因为下雨","所以带伞"),("如果努力","就能成功"),("先学习","再实践最后总结"),("先检查错误","再修复问题")]
GEN_SEQ=[]; GEN_VAL=[]; GEN_EXP=[]
for p,e in gen_pairs:
    sent=p+e+"。"; ids=lv.encode(sent)
    for t in range(len(ids)-1): GEN_SEQ.append(ids[:t+1]); GEN_VAL.append(emb[ids[t+1]])
    GEN_EXP.append((p,e))
LIMIT=int(os.environ.get("LIMIT","0"))
if LIMIT: READ=READ[:LIMIT]; WTOK=WTOK[:LIMIT]
N=len(READ); VAL=np.stack([emb[t] for t in WTOK])
# token-Pk:write token emb PCA(生成readout用,非OV)
alltok=np.concatenate([VAL,np.stack(GEN_VAL)],0); vc=alltok-alltok.mean(0); _,_,Vt=np.linalg.svd(vc,full_matrices=False)
Pk=np.zeros((256,512)); Pk[:min(256,len(Vt))]=Vt[:256]
pkm=m.blocks[5].ffn
WQD=np.zeros((cfg.pkm_heads*cfg.pkm_dq,d)); WQD[:64,:64]=np.eye(64); WQD[64:128,128:192]=np.eye(64)
pkm.wq.weight.data=torch.tensor(WQD,dtype=DT,device=DEV)
pkm.qn.weight.data=torch.ones(cfg.pkm_dq//2,dtype=DT,device=DEV)
cap={}; _pf=pkm.forward
def capf(x):
    xf=x.reshape(-1,d)
    q=pkm.qn(pkm.wq(xf).view(-1,cfg.pkm_heads,2,cfg.pkm_dq//2))
    cap['q']=q.detach().clone(); return _pf(x)
pkm.forward=capf
print(f"[海量生成式知识] {N} read→write转移 GPU sub256解相关",flush=True)
QQ=[]
with torch.no_grad():
    for j,rids in enumerate(READ):
        lib=TorchLibrary(card_dim=512,dtype=DT,device=DEV); ctx=m.new_ctx(1,[lib],identity=[[]])
        m(torch.tensor([rids],device=DEV),ctx,window=128); QQ.append(cap['q'][-1].cpu().numpy())
        if j%2000==0: print(f"  捕获{j}/{N}",flush=True)
    for j,sq in enumerate(GEN_SEQ):
        lib=TorchLibrary(card_dim=512,dtype=DT,device=DEV); ctx=m.new_ctx(1,[lib],identity=[[]])
        m(torch.tensor([sq],device=DEV),ctx,window=128); QQ.append(cap['q'][-1].cpu().numpy())
QQ=np.stack(QQ).astype(np.float64); pkm.forward=_pf
VAL=np.concatenate([VAL,np.stack(GEN_VAL)],0)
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
Nexp=len(READ); ne=256; nd=n-ne  # 专家256中心+对话nd中心,分离聚类专用格
c1e,_=kmeans(q1n[:Nexp],ne); c2e,_=kmeans(q2n[:Nexp],ne)
c1d,_=kmeans(q1n[Nexp:],nd); c2d,_=kmeans(q2n[Nexp:],nd)
c1=np.concatenate([c1e,c1d],0); c2=np.concatenate([c2e,c2d],0)  # 专家中心在前,对话在后
l1e=(q1n[:Nexp]@c1e.T).argmax(1); l2e=(q2n[:Nexp]@c2e.T).argmax(1)
l1d=(q1n[Nexp:]@c1d.T).argmax(1)+ne; l2d=(q2n[Nexp:]@c2d.T).argmax(1)+ne  # 对话格偏移ne专属
l1=np.concatenate([l1e,l1d]); l2=np.concatenate([l2e,l2d])
k1=np.zeros((cfg.pkm_heads,n,dq2)); k2=np.zeros((cfg.pkm_heads,n,dq2))
k1[0,:len(c1)]=c1; k2[0,:len(c2)]=c2
pkm.k1.data=torch.tensor(k1,dtype=DT,device=DEV); pkm.k2.data=torch.tensor(k2,dtype=DT,device=DEV)
V=np.zeros((n*n,d)); cnt=np.zeros(n*n)
for i in range(N):
    g=int(l1[i])*n+int(l2[i]); V[g]+=VAL[i]; cnt[g]+=1
occ=int((cnt>0).sum()); cnt[cnt==0]=1; V/=cnt[:,None]
pkm.values[0].weight.data=torch.tensor(V,dtype=DT,device=DEV)
pkm.w1=torch.nn.Linear(d,d,bias=True).float().to(DEV)
pkm.w1.weight.data.zero_(); pkm.w1.bias.data=torch.full((d,),3.0,dtype=DT,device=DEV)
gv=float(torch.nn.functional.silu(torch.tensor(3.0)))
W2=np.zeros((d,d)); W2[256:512,:]=Pk*20/gv
pkm.w2.weight.data=torch.tensor(W2,dtype=DT,device=DEV)
pkm.wg.weight.data.zero_(); pkm.wg.bias.data=torch.full((cfg.pkm_heads,),10.0,dtype=DT,device=DEV)
print(f"[编译] {N}→{n*n}格 实占{occ} {N/occ:.2f}/格",flush=True)
enK=emb[:lv.size]@Pk.T; enK=enK/(np.linalg.norm(enK,axis=1,keepdims=True)+1e-9)
enA=E[:lv.size,A]/np.linalg.norm(E[:lv.size,A],axis=1,keepdims=True)+1e-9
# 生成式知识召回:read→write首token (全量)
ok=0
for i in range(N):
    lib=TorchLibrary(card_dim=512,dtype=DT,device=DEV); ctx=m.new_ctx(1,[lib],identity=[[]])
    with torch.no_grad(): o=m(torch.tensor([READ[i]],device=DEV),ctx,window=128)
    h=o["h"][0,-1].cpu().numpy().astype(np.float64); hk=h[K]; hn=hk/(np.linalg.norm(hk)+1e-9)
    pred=int(np.argmax(enK@hn)); ok+=(pred==WTOK[i])
    if i%2000==0: print(f"  召回{i}/{N} {ok/(i+1)*100:.1f}%",flush=True)
print(f"[专家write召回] {ok}/{N}={ok/N*100:.1f}%",flush=True)
def generate(prompt,n=16):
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
gok=0
for p,e in GEN_EXP:
    g=generate(p); good=(g==e or e.startswith(g) or g.startswith(e)); gok+=good
    if not good: print(f"  ✗[{p}]→{g}(期{e})",flush=True)
print(f"[行为整团生成式] {gok}/{len(GEN_EXP)}={gok/len(GEN_EXP)*100:.1f}%",flush=True)
# 归纳
words=["中国","北京","日本","东京","法国","巴黎","猫","狗","鱼","太阳","月亮","春天","冬天","学习","实践","森林","河流","山脉","海洋","沙漠"]
wids=[lv.encode(w)[0] for w in words if lv.encode(w) and len(lv.encode(w))==1]
iok=0
for t in range(30):
    a,b=random.sample(wids,2); fill=random.sample([w for w in wids if w not in (a,b)],random.randint(1,3))
    seq=[a,b]+fill+[a]
    lib=TorchLibrary(card_dim=512,dtype=DT,device=DEV); ctx=m.new_ctx(1,[lib],identity=[[]])
    with torch.no_grad(): o=m(torch.tensor([seq],device=DEV),ctx,window=128)
    h=o["h"][0,-1].cpu().numpy(); ha=h[A]; pred=int(np.argmax(enA@(ha/(np.linalg.norm(ha)+1e-9)))); iok+=(pred==b)
print(f"[归纳] {iok}/30={iok/30*100:.0f}%",flush=True)
torch.save({"state_dict":{k:v.cpu() for k,v in m.state_dict().items()},"cfg":cfg,"Pk":Pk},r"C:/权重研究/transfer_35b_9b/life_whole_sep.pt")
print("[交付] life_whole_sep.pt",flush=True)