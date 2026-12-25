# 远距联想纯权重N跳遍历:PKM存图边(current-token路由emergence范式),query起点逐跳自回归遍历,测reach衰减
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
_orig_rope=AT.rope; AT.rope=lambda x,pos,base=1e7:_orig_rope(x,pos,base=1e7)
torch.manual_seed(0); random.seed(13)
lv=BPEVocab.from_file(r"D:\研究\life\vocab\bpe_32k\vocab.json")
d=512; HD=512; A=slice(0,128); K=slice(256,512)
emb=np.load(r"C:\权重研究\transfer_35b_9b\life_emb_str.npy").astype(np.float64)
E=np.zeros((lv.size,d)); E[:,A]=emb[:,:128]*2.0
cfg=Config(vocab_size=lv.size,d=d,heads=1,dk=HD,dv=HD,ffn=512,card_dim=512,chunk=8,window_max=128,
           pkm_layers=(5,),pkm_sub=512,pkm_heads=1,pkm_k=1,pkm_dq=128,n_sink=1)
m=LifeModel(cfg,lv.end_ids).eval().float().to(DEV)
m.emb.weight.data=torch.tensor(E,dtype=DT,device=DEV); m.fnorm.weight.data=torch.ones(d,dtype=DT,device=DEV)
H=1
for li in [0,1,2,4,5,6]:
    g=m.blocks[li].mix; g.wo.weight.data.zero_()
    g.wb.weight.data.zero_(); g.wb.bias=torch.nn.Parameter(torch.full((H,),-10.0,dtype=DT,device=DEV))
    g.wg.weight.data.zero_(); g.A_log.data=torch.full((H,),-10.0,dtype=DT,device=DEV)
    g.conv.weight.data.zero_(); g.conv.weight.data[:,0,-1]=1.0
for li in [3,7]:
    sw=m.blocks[li].mix; sw.wo.weight.data.zero_(); sw.wq.weight.data.zero_(); sw.wk.weight.data.zero_(); sw.wv.weight.data.zero_()
    sw.sink_k.data.zero_(); sw.sink_v.data.zero_()
for blk in m.blocks:
    if hasattr(blk.ffn,'w3'): blk.ffn.w3.weight.data.zero_()
# 图边:单token概念过滤(遍历须token级)
data=json.load(open(r"C:\权重研究\reverse_35b\contextual_chains.json",encoding="utf-8"))
def tok(w):
    ids=lv.encode(w); return ids[0] if len(ids)==1 and np.linalg.norm(E[ids[0],A])>1e-6 else None
edges=[]
for a,b,dom in data["relations"]:
    ta,tb=tok(a),tok(b)
    if ta is not None and tb is not None and ta!=tb: edges.append((a,b,ta,tb))
print(f"单token图边 {len(edges)}",flush=True)
# PKM current-token路由(emergence):q1q2都读当前token A
pkm=m.blocks[5].ffn
WQD=np.zeros((cfg.pkm_heads*cfg.pkm_dq,d)); WQD[:64,:64]=np.eye(64); WQD[64:128,:64]=np.eye(64)
pkm.wq.weight.data=torch.tensor(WQD,dtype=DT,device=DEV); pkm.qn.weight.data=torch.ones(cfg.pkm_dq//2,dtype=DT,device=DEV)
# 键=源概念emb全512 SVD,值=目标概念emb
src=np.stack([emb[ta] for a,b,ta,tb in edges]); dst=np.stack([emb[tb] for a,b,ta,tb in edges])
sc=src-src.mean(0); _,_,Vt=np.linalg.svd(sc,full_matrices=False); Pk=np.zeros((256,512)); Pk[:min(256,len(Vt))]=Vt[:256]
cap={}; _pf=pkm.forward
def capf(x):
    xf=x.reshape(-1,d); q=pkm.qn(pkm.wq(xf).view(-1,cfg.pkm_heads,2,cfg.pkm_dq//2)); cap['q']=q.detach().clone(); return _pf(x)
pkm.forward=capf; QQ=[]
with torch.no_grad():
    for a,b,ta,tb in edges:
        lib=TorchLibrary(card_dim=512,dtype=DT,device=DEV); ctx=m.new_ctx(1,[lib],identity=[[]])
        m(torch.tensor([[ta]],device=DEV),ctx,window=128); QQ.append(cap['q'][-1].cpu().numpy())
QQ=np.stack(QQ).astype(np.float64); pkm.forward=_pf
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
k1=np.zeros((cfg.pkm_heads,n,dq2)); k2=np.zeros((cfg.pkm_heads,n,dq2)); k1[0,:len(c1)]=c1; k2[0,:len(c2)]=c2
pkm.k1.data=torch.tensor(k1,dtype=DT,device=DEV); pkm.k2.data=torch.tensor(k2,dtype=DT,device=DEV)
V=np.zeros((n*n,d)); cnt=np.zeros(n*n)
for i in range(len(edges)):
    g=int(l1[i])*n+int(l2[i]); V[g]+=dst[i]; cnt[g]+=1
cnt[cnt==0]=1; V/=cnt[:,None]; pkm.values[0].weight.data=torch.tensor(V,dtype=DT,device=DEV)
pkm.w1=torch.nn.Linear(d,d,bias=True).float().to(DEV); pkm.w1.weight.data.zero_(); pkm.w1.bias.data=torch.full((d,),3.0,dtype=DT,device=DEV)
gv=float(torch.nn.functional.silu(torch.tensor(3.0))); W2=np.zeros((d,d)); W2[256:512,:]=Pk*20/gv
pkm.w2.weight.data=torch.tensor(W2,dtype=DT,device=DEV); pkm.wg.weight.data.zero_(); pkm.wg.bias.data=torch.full((cfg.pkm_heads,),10.0,dtype=DT,device=DEV)
enK=(emb[:lv.size]@Pk.T); enK=enK/np.linalg.norm(enK,axis=1,keepdims=True)+1e-9
def hop(ta):
    lib=TorchLibrary(card_dim=512,dtype=DT,device=DEV); ctx=m.new_ctx(1,[lib],identity=[[]])
    with torch.no_grad(): o=m(torch.tensor([[ta]],device=DEV),ctx,window=128)
    h=o["h"][0,-1].cpu().numpy().astype(np.float64); hk=h[K]/(np.linalg.norm(h[K])+1e-9)
    return int(np.argmax(enK@hk))
# 邻接表(真值)
adj={}
for a,b,ta,tb in edges: adj.setdefault(ta,set()).add(tb)
# 测多跳遍历:从每个源出发,逐跳hop,看能走多远(命中真实边)
print("\n=== 纯权重逐跳遍历reach ===",flush=True)
reach=[]
for a,b,ta,tb in edges[:40]:
    cur=ta; path=[lv.decode([ta])]; correct=0
    for step in range(5):
        nxt=hop(cur)
        if nxt in lv.end_ids or nxt==cur: break
        ok = nxt in adj.get(cur,set())
        path.append(lv.decode([nxt])+("✓" if ok else "✗"))
        if ok: correct+=1; cur=nxt
        else: break
    reach.append(correct)
    if correct>=2: print(f"  {'→'.join(path)} (正确{correct}跳)",flush=True)
import collections
print("reach分布(正确跳数)",dict(collections.Counter(reach)),flush=True)
print(f"[纯权重N跳遍历] 平均正确跳数{np.mean(reach):.2f} >=2跳{sum(r>=2 for r in reach)}/{len(reach)}",flush=True)