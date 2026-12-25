# 整能力配套:GDN主语程序(6/8)+海量PKM知识(10240 token对齐77.5%)组合,测多样prompt生成
import sys, numpy as np, torch, json
sys.path.insert(0,r"D:\研究\life")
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
torch.manual_seed(0); np.random.seed(13)
lv=BPEVocab.from_file(r"D:\研究\life\vocab\bpe_32k\vocab.json")
T=r"C:\权重研究\transfer_35b_9b"
emb=np.load(f"{T}/life_emb_str.npy").astype(np.float64)
data=np.load(f"{T}/life_knowledge_full.npz"); K=data["K"]; V=data["V"]; N=len(K)
d=512; A=slice(0,128); E=np.zeros((lv.size,d)); E[:,A]=emb[:,:128]*2.0
n=512
cfg=Config(vocab_size=lv.size,d=d,heads=1,dk=512,dv=512,ffn=512,card_dim=512,chunk=8,window_max=128,
           pkm_layers=(5,),pkm_sub=n,pkm_heads=1,pkm_k=1,pkm_dq=128,n_sink=1)
m=LifeModel(cfg,lv.end_ids).eval().float().to(DEV)
m.emb.weight.data=torch.tensor(E,dtype=DT,device=DEV); m.fnorm.weight.data=torch.ones(d,dtype=DT,device=DEV)
# GDN主语程序shift-3
for li in [0,1,2,4,6]:
    g=m.blocks[li].mix
    g.wq.weight.data=torch.eye(512,d,dtype=DT,device=DEV); g.wk.weight.data=torch.eye(512,d,dtype=DT,device=DEV)
    g.wv.weight.data=torch.eye(512,d,dtype=DT,device=DEV)
    C=g.conv.weight.shape[0]; kk=g.conv.weight.shape[2]
    cw=torch.zeros(C,1,kk,dtype=DT,device=DEV); cw[:,0,0]=1.0; g.conv.weight.data=cw
    g.wb.weight.data.zero_(); g.wb.bias=torch.nn.Parameter(torch.full((1,),2.0,dtype=DT,device=DEV))
    g.wa.weight.data.zero_(); g.A_log.data=torch.full((1,),-3.0,dtype=DT,device=DEV)
    g.wg.weight.data.zero_()
    wo=torch.zeros(d,512,dtype=DT,device=DEV); wo[A,:128]=torch.eye(128,dtype=DT,device=DEV)*0.5; g.wo.weight.data=wo
for li in [3,7]:
    sw=m.blocks[li].mix; sw.wq.weight.data.zero_(); sw.wk.weight.data.zero_(); sw.wv.weight.data.zero_(); sw.wo.weight.data.zero_()
    sw.sink_k.data.zero_(); sw.sink_v.data.zero_()
# 海量PKM知识block5(token对齐值+捕获life query kmeans)
pkm=m.blocks[5].ffn
WQD=np.zeros((128,d)); WQD[:64,:64]=np.eye(64); WQD[64:128,128:192]=np.eye(64)
pkm.wq.weight.data=torch.tensor(WQD,dtype=DT,device=DEV); pkm.qn.weight.data=torch.ones(64,dtype=DT,device=DEV)
en=emb[:lv.size]/np.linalg.norm(emb[:lv.size],axis=1,keepdims=True)+1e-9
seqs=[]; vals=[]; vtoks=[]
for i in range(N):
    qtok=int(np.argmax(en@K[i])); seqs.append([qtok])
    vt=int(np.argmax(en@V[i])); vals.append(emb[vt]); vtoks.append(vt)
vals=np.stack(vals)
cap={}; _pf=pkm.forward
def capf(x):
    xf=x.reshape(-1,d); q=pkm.qn(pkm.wq(xf).view(-1,1,2,64)); cap['q']=q.detach().clone(); return _pf(x)
pkm.forward=capf; QQ=[]
with torch.no_grad():
    for sq in seqs:
        lib=TorchLibrary(card_dim=512,dtype=DT,device=DEV); ctx=m.new_ctx(1,[lib],identity=[[]])
        m(torch.tensor([sq],device=DEV),ctx,window=128); QQ.append(cap['q'][-1].cpu().numpy())
QQ=np.stack(QQ).astype(np.float64); pkm.forward=_pf
def kmeans(X,k,it=40):
    cc=X[np.random.choice(len(X),min(k,len(X)),replace=False)].copy()
    for _ in range(it):
        lab=(X@cc.T).argmax(1)
        for ci in range(k):
            mm=lab==ci
            if mm.sum(): cc[ci]=X[mm].mean(0)
        cc/=np.linalg.norm(cc,axis=1,keepdims=True)+1e-9
    return cc,(X@cc.T).argmax(1)
q1=QQ[:,0,0,:]; q2=QQ[:,0,1,:]
q1n=q1/(np.linalg.norm(q1,axis=1,keepdims=True)+1e-9); q2n=q2/(np.linalg.norm(q2,axis=1,keepdims=True)+1e-9)
c1,l1=kmeans(q1n,n); c2,l2=kmeans(q2n,n)
k1=np.zeros((1,n,64)); k2=np.zeros((1,n,64)); k1[0]=c1; k2[0]=c2
pkm.k1.data=torch.tensor(k1,dtype=DT,device=DEV); pkm.k2.data=torch.tensor(k2,dtype=DT,device=DEV)
Vt=np.zeros((n*n,d)); cnt=np.zeros(n*n)
for i in range(len(vals)):
    g=(int(l1[i])*n+int(l2[i]))%(n*n); Vt[g]+=vals[i]; cnt[g]+=1
cnt[cnt==0]=1; Vt/=cnt[:,None]; pkm.values[0].weight.data=torch.tensor(Vt,dtype=DT,device=DEV)
pkm.w1=torch.nn.Linear(d,d,bias=True).float().to(DEV); pkm.w1.weight.data.zero_(); pkm.w1.bias.data=torch.full((d,),3.0,dtype=DT,device=DEV)
gv=float(torch.nn.functional.silu(torch.tensor(3.0)))
pkm.w2.weight.data=torch.eye(d,dtype=DT,device=DEV)*20/gv
pkm.wg.weight.data.zero_(); pkm.wg.bias=torch.nn.Parameter(torch.full((1,),10.0,dtype=DT,device=DEV))
def gen(prompt,n=3):
    ids=lv.encode(prompt); seq=list(ids); out=[]
    for _ in range(n):
        lib=TorchLibrary(card_dim=512,dtype=DT,device=DEV); ctx=m.new_ctx(1,[lib],identity=[[]])
        with torch.no_grad(): o=m(torch.tensor([seq],device=DEV),ctx,window=128)
        hh=o["h"][0,-1].cpu().numpy().astype(np.float64)
        t=int(np.argmax(en@hh))
        if t in lv.end_ids: break
        out.append(t); seq.append(t)
    return lv.decode(out)
tests=[("中国的首都是","北京"),("法国的首都是","巴黎"),("熊猫吃","竹子"),("老虎吃","肉"),
       ("中国的首都是北京。法国的首都是巴黎。中国的首都是","北京"),
       ("熊猫吃竹子。老虎吃肉。熊猫吃","竹子"),
       ("日本的首都是东京。请问日本的首都是哪里？日本的首都是","东京")]
ok=0
for p,exp in tests:
    g=gen(p); good=exp in g or g.startswith(exp); ok+=good
    print(f"[{p}]→'{g}'(期{exp}){'OK' if good else 'XX'}",flush=True)
print(f"[GDN主语+海量PKM整能力配套] {ok}/{len(tests)}",flush=True)