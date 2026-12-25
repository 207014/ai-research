# 整团全能力life前向:知识+对话+干活+归纳+远距联想 一个模型同前向共存涌现(整团非片段,考虑全面耦合)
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
_orig_rope=AT.rope; AT.rope=lambda x,pos,base=1e7:_orig_rope(x,pos,base=1e7)
torch.manual_seed(0); random.seed(7)
lv=BPEVocab.from_file(r"D:\研究\life\vocab\bpe_32k\vocab.json")
d=512; HD=512; A=slice(0,128); B=slice(128,256); K=slice(256,512)
emb=np.load(r"C:\权重研究\transfer_35b_9b\life_emb_str.npy").astype(np.float64)
E=np.zeros((lv.size,d)); E[:,A]=emb[:,:128]*2.0
cfg=Config(vocab_size=lv.size,d=d,heads=1,dk=HD,dv=HD,ffn=512,card_dim=512,chunk=8,window_max=128,
           pkm_layers=(5,),pkm_sub=256,pkm_heads=1,pkm_k=1,pkm_dq=128,n_sink=1)
m=LifeModel(cfg,lv.end_ids).eval().float().to(DEV)
m.emb.weight.data=torch.tensor(E,dtype=DT,device=DEV); m.fnorm.weight.data=torch.ones(d,dtype=DT,device=DEV)
for li in [0,1,2,4,6]:
    g=m.blocks[li].mix; g.wo.weight.data.zero_(); g.wb.weight.data.zero_(); g.wb.bias=torch.nn.Parameter(torch.full((1,),-10.0,dtype=DT,device=DEV))
    g.wg.weight.data.zero_(); g.A_log.data=torch.full((1,),-10.0,dtype=DT,device=DEV); g.conv.weight.data.zero_(); g.conv.weight.data[:,0,-1]=1.0
for blk in m.blocks:
    if hasattr(blk.ffn,'w3') and blk.ffn.__class__.__name__=='FFN': blk.ffn.w3.weight.data.zero_()
# SWA归纳A3/A7
swa3=m.blocks[3].mix
swa3.wq=torch.nn.Linear(d,HD,bias=True).float().to(DEV); swa3.wk=torch.nn.Linear(d,HD,bias=True).float().to(DEV)
swa3.wq.weight.data.zero_(); swa3.wk.weight.data.zero_()
half=HD//2; freqs=1e7**(-np.arange(half)/half); c=np.ones(HD)*0.5; Rc=np.zeros(HD)
for i in range(half):
    co,si=np.cos(freqs[i]),np.sin(freqs[i]); Rc[i]=co*c[i]-si*c[i+half]; Rc[i+half]=si*c[i]+co*c[i+half]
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
# === 整团语料:知识+对话+干活(序列转移) + 远距联想(概念关联) 同PKM分室 ===
caps=[("中国","北京"),("法国","巴黎"),("日本","东京"),("德国","柏林"),("英国","伦敦"),("波兰","华沙")]
dialogue=["你好呀很高兴见到你。","谢谢你的帮助。","先打开文件然后读取内容。","因为下雨所以带伞。"]
corpus=[f"{a}的首都是{b}。" for a,b in caps]+dialogue
chains=[["看书","阅读","文字","符号","语言","思维","意识","时间","开端","宇宙","大爆炸"],
        ["竹子","竹席","夏季","炎热","南方","湿润","气候","中国"],
        ["苹果","水果","植物","树木","森林","自然","地球","宇宙"],
        ["星星","宇宙","太空","探索","科技","未来","希望"],
        ["种子","发芽","生长","开花","结果","收获","粮食"]]
def ce(w):
    ids=lv.encode(w); return emb[ids].mean(0) if ids else None
concepts=sorted(set(c for ch in chains for c in ch)); cemb={c:ce(c) for c in concepts}
cemb={c:v for c,v in cemb.items() if v is not None and np.linalg.norm(v)>1e-6}; concepts=[c for c in concepts if c in cemb]
assoc_edges=[]
for ch in chains:
    for i in range(len(ch)-1):
        if ch[i] in cemb and ch[i+1] in cemb: assoc_edges.append((ch[i],ch[i+1]))
assoc_edges=list(dict.fromkeys(assoc_edges))
pkm=m.blocks[5].ffn
WQD=np.zeros((cfg.pkm_heads*cfg.pkm_dq,d)); WQD[:64,:64]=np.eye(64); WQD[64:128,128:192]=np.eye(64)
pkm.wq.weight.data=torch.tensor(WQD,dtype=DT,device=DEV); pkm.qn.weight.data=torch.ones(cfg.pkm_dq//2,dtype=DT,device=DEV)
# Pk基:token值+概念值联合
allv=[emb[lv.encode(w)[0]] for w in ["北京","巴黎","东京","柏林","伦敦","华沙","很高兴","帮助","然后","所以"] if lv.encode(w)]+[cemb[c] for c in concepts]
allv=np.stack(allv); cc=allv-allv.mean(0); _,_,Vt=np.linalg.svd(cc,full_matrices=False)
Pk=np.zeros((256,512)); Pk[:min(256,len(Vt))]=Vt[:256]
cap={}; _pf=pkm.forward
def capf(x):
    xf=x.reshape(-1,d); q=pkm.qn(pkm.wq(xf).view(-1,cfg.pkm_heads,2,cfg.pkm_dq//2)); cap['q']=q.detach().clone(); return _pf(x)
pkm.forward=capf
# 序列转移语料query
SEQ=[]; VAL=[]
for sent in corpus:
    ids=lv.encode(sent)
    for t in range(len(ids)-1): SEQ.append(ids[:t+1]); VAL.append(emb[ids[t+1]])
QQ=[]
with torch.no_grad():
    for sq in SEQ:
        lib=TorchLibrary(card_dim=512,dtype=DT,device=DEV); ctx=m.new_ctx(1,[lib],identity=[[]])
        m(torch.tensor([sq],device=DEV),ctx,window=128); QQ.append(cap['q'][-1].cpu().numpy())
QQ=np.stack(QQ).astype(np.float64); VAL=np.stack(VAL)
# 概念关联query(feed概念+"是")
def capq(concept):
    ids=lv.encode(concept+"是"); lib=TorchLibrary(card_dim=512,dtype=DT,device=DEV); ctx=m.new_ctx(1,[lib],identity=[[]])
    with torch.no_grad(): m(torch.tensor([ids],device=DEV),ctx,window=128)
    return cap['q'][-1].cpu().numpy().astype(np.float64)
cq={c:capq(c) for c in concepts}; pkm.forward=_pf
n=cfg.pkm_sub; dq2=cfg.pkm_dq//2
# 联合kmeans聚类(序列query+概念query同空间分室)
allq=np.vstack([QQ[:,0,0,:],np.stack([cq[c][0,0] for c in concepts])])
allq2=np.vstack([QQ[:,0,1,:],np.stack([cq[c][0,1] for c in concepts])])
allqn=allq/(np.linalg.norm(allq,axis=1,keepdims=True)+1e-9); allq2n=allq2/(np.linalg.norm(allq2,axis=1,keepdims=True)+1e-9)
def kmeans(X,k,it=50):
    cc=X[np.random.choice(len(X),min(k,len(X)),replace=False)].copy()
    for _ in range(it):
        lab=(X@cc.T).argmax(1)
        for ci in range(k):
            mm=lab==ci
            if mm.sum(): cc[ci]=X[mm].mean(0)
        cc/=np.linalg.norm(cc,axis=1,keepdims=True)+1e-9
    return cc,(X@cc.T).argmax(1)
c1,l1=kmeans(allqn,n); c2,l2=kmeans(allq2n,n)
k1=np.zeros((1,n,dq2)); k2=np.zeros((1,n,dq2)); k1[0,:len(c1)]=c1; k2[0,:len(c2)]=c2
pkm.k1.data=torch.tensor(k1,dtype=DT,device=DEV); pkm.k2.data=torch.tensor(k2,dtype=DT,device=DEV)
V=np.zeros((n*n,d)); cnt=np.zeros(n*n)
for i in range(len(QQ)):
    g=int(l1[i])*n+int(l2[i]); V[g]+=VAL[i]; cnt[g]+=1
off=len(QQ)
for j,(a,b) in enumerate(assoc_edges):
    i=off+concepts.index(a); g=int(l1[i])*n+int(l2[i]); V[g]+=cemb[b]; cnt[g]+=1
cnt[cnt==0]=1; V/=cnt[:,None]; pkm.values[0].weight.data=torch.tensor(V,dtype=DT,device=DEV)
pkm.w1=torch.nn.Linear(d,d,bias=True).float().to(DEV); pkm.w1.weight.data.zero_(); pkm.w1.bias.data=torch.full((d,),3.0,dtype=DT,device=DEV)
gv=float(torch.nn.functional.silu(torch.tensor(3.0))); W2=np.zeros((d,d)); W2[256:512,:]=Pk*20/gv
pkm.w2.weight.data=torch.tensor(W2,dtype=DT,device=DEV); pkm.wg.weight.data.zero_(); pkm.wg.bias.data=torch.full((1,),10.0,dtype=DT,device=DEV)
enK=emb[:lv.size]@Pk.T; enK/=np.linalg.norm(enK,axis=1,keepdims=True)+1e-9
enA=E[:lv.size,A]/np.linalg.norm(E[:lv.size,A],axis=1,keepdims=True)+1e-9
cnames=list(cemb.keys()); cmatn=np.stack([cemb[c] for c in cnames])@Pk.T; cmatn/=np.linalg.norm(cmatn,axis=1,keepdims=True)+1e-9
def genK(prompt,n=8):
    ids=lv.encode(prompt); seq=list(ids); out=[]
    with torch.no_grad():
        for _ in range(n):
            lib=TorchLibrary(card_dim=512,dtype=DT,device=DEV); ctx=m.new_ctx(1,[lib],identity=[[]])
            o=m(torch.tensor([seq],device=DEV),ctx,window=128)
            h=o["h"][0,-1].cpu().numpy().astype(np.float64); hn=h[K]/(np.linalg.norm(h[K])+1e-9)
            t=int(np.argmax(enK@hn))
            if t in lv.end_ids: break
            out.append(t); seq.append(t)
    return lv.decode(out)
def next_concept(concept):
    ids=lv.encode(concept+"是"); lib=TorchLibrary(card_dim=512,dtype=DT,device=DEV); ctx=m.new_ctx(1,[lib],identity=[[]])
    with torch.no_grad(): o=m(torch.tensor([ids],device=DEV),ctx,window=128)
    h=o["h"][0,-1].cpu().numpy().astype(np.float64); hn=h[K]/(np.linalg.norm(h[K])+1e-9)
    return cnames[int(np.argmax(cmatn@hn))]
def predictA(ids):
    lib=TorchLibrary(card_dim=512,dtype=DT,device=DEV); ctx=m.new_ctx(1,[lib],identity=[[]])
    with torch.no_grad(): o=m(torch.tensor([ids],device=DEV),ctx,window=128)
    h=o["h"][0,-1].cpu().numpy(); ha=h[A]; return int(np.argmax(enA@(ha/(np.linalg.norm(ha)+1e-9))))
print("=== 整团全能力同前向 ===",flush=True)
okc=sum((genK(f"{a}的首都是")==b or b.startswith(genK(f"{a}的首都是"))) for a,b in caps)
print(f"[知识召回] {okc}/{len(caps)}",flush=True)
okd=0
for p,e in [("你好呀","很高兴见到你"),("谢谢你的","帮助"),("先打开文件","然后读取内容"),("因为下雨","所以带伞")]:
    g=genK(p); okd+=(g==e or e.startswith(g) or g.startswith(e))
print(f"[对话干活] {okd}/4",flush=True)
okf=0
for ch in chains:
    cur=ch[0]; correct=0
    for i in range(len(ch)-1):
        nxt=next_concept(cur)
        if nxt==ch[i+1]: correct+=1; cur=nxt
        else: break
    okf+=(correct==len(ch)-1)
    print(f"  远距{len(ch)-1}跳 {ch[0]}→{ch[-1]} 正确{correct}/{len(ch)-1}{'✓' if correct==len(ch)-1 else ''}",flush=True)
print(f"[远距联想] {okf}/{len(chains)}链全通",flush=True)
words=[lv.encode(w)[0] for w in ["猫","鱼","太阳","月亮","春天","冬天","学习","实践","森林","河流"] if lv.encode(w) and len(lv.encode(w))==1]
iok=0
for t in range(20):
    ch=random.sample(words,3); seq=[ch[0],ch[1],ch[1],ch[2]]; q=ch[0]; gen=[]
    for step in range(2): p=predictA(seq+[q]); gen.append(p); q=p
    iok+=(gen[-1]==ch[-1])
print(f"[归纳推理] {iok}/20={iok/20*100:.0f}%",flush=True)
print("[整团全能力life前向共存测试完成]",flush=True)