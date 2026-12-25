# 全量10240专家→life PKM k-means乘积键sub128+OV值+read token残差键 (海量全量转移)
import sys, json, numpy as np, torch
sys.path.insert(0, r"D:\研究\life"); sys.path.insert(0, r"C:\权重研究\tools")
from life.model.vocab import BPEVocab
from life.model.config import Config
from life.model.lib import TorchLibrary
from life.model.model import LifeModel
torch.manual_seed(0)
lv=BPEVocab.from_file(r"D:\研究\life\vocab\bpe_32k\vocab.json")
d=512
emb=np.load(r"C:\权重研究\transfer_35b_9b\life_emb_str.npy").astype(np.float64)
OV=np.load(r"C:\权重研究\transfer_35b_9b\ov_directions.npy").astype(np.float64)
prog=json.load(open(r"C:\权重研究\reverse_35b\complete_program.json",encoding='utf-8'))
E=emb.copy(); E[:,128:256]=0.0
cfg=Config(vocab_size=lv.size,d=d,heads=1,dk=512,dv=512,ffn=512,card_dim=512,chunk=8,window_max=128,
           pkm_layers=(2,),pkm_sub=128,pkm_heads=1,pkm_k=1,pkm_dq=128)
m=LifeModel(cfg,lv.end_ids).eval().double()
m.emb.weight.data=torch.tensor(E,dtype=torch.float64)
m.fnorm.weight.data=torch.ones(d,dtype=torch.float64)
H=1
for li in [0,1,4,5,6]:
    g=m.blocks[li].mix; g.wo.weight.data.zero_()
    g.wb.weight.data.zero_(); g.wb.bias=torch.nn.Parameter(torch.full((H,),-10.0,dtype=torch.float64))
    g.wg.weight.data.zero_(); g.A_log.data=torch.full((H,),-10.0,dtype=torch.float64)
    g.conv.weight.data.zero_(); g.conv.weight.data[:,0,-1]=1.0
for li in [3,7]:
    sw=m.blocks[li].mix
    sw.wq.weight.data.zero_(); sw.wk.weight.data.zero_(); sw.wv.weight.data.zero_(); sw.wo.weight.data.zero_()
    sw.sink_k.data.zero_(); sw.sink_v.data.zero_()
for blk in m.blocks:
    if hasattr(blk.ffn,'w3'): blk.ffn.w3.weight.data.zero_()
pkm=m.blocks[2].ffn
pkm.wq.weight.data=torch.eye(cfg.pkm_heads*cfg.pkm_dq,d,dtype=torch.float64)
pkm.qn.weight.data=torch.ones(cfg.pkm_dq//2,dtype=torch.float64)
cap={}; _pf=pkm.forward
def capf(x):
    xf=x.reshape(-1,d)
    q=pkm.qn(pkm.wq(xf).view(-1,cfg.pkm_heads,2,cfg.pkm_dq//2))
    cap['q']=q.detach().clone(); return _pf(x)
pkm.forward=capf
# 全量专家read序列+OV值
READ=[]; VAL=[]; META=[]
for L,exps in prog.items():
    for eid,e in exps.items():
        rids=[]
        for t in e.get('read',[]):
            if not t.startswith('[PAD'):
                ids=lv.encode(t.strip())
                if ids: rids+=ids
        if rids:
            READ.append(rids[:8]); VAL.append(OV[int(L),int(eid)]); META.append((L,eid))
VAL=np.stack(VAL); N=len(READ)
print(f"[全量] {N}专家read序列",flush=True)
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
    c=X[np.random.choice(len(X),min(k,len(X)),replace=False)].copy()
    for _ in range(it):
        lab=(X@c.T).argmax(1)
        for cc in range(k):
            mm=lab==cc
            if mm.sum(): c[cc]=X[mm].mean(0)
        c/=np.linalg.norm(c,axis=1,keepdims=True)+1e-9
    return c,(X@c.T).argmax(1)
print("[k-means聚类]",flush=True)
c1,l1=kmeans(q1n,n); c2,l2=kmeans(q2n,n)
k1=np.zeros((cfg.pkm_heads,n,dq2)); k2=np.zeros((cfg.pkm_heads,n,dq2))
k1[0,:len(c1)]=c1; k2[0,:len(c2)]=c2
pkm.k1.data=torch.tensor(k1,dtype=torch.float64); pkm.k2.data=torch.tensor(k2,dtype=torch.float64)
V=np.zeros((n*n,d)); cnt=np.zeros(n*n)
for i in range(N):
    g=int(l1[i])*n+int(l2[i]); V[g]+=VAL[i]; cnt[g]+=1
cnt[cnt==0]=1; V/=cnt[:,None]
pkm.values[0].weight.data=torch.tensor(V,dtype=torch.float64)
pkm.w1=torch.nn.Linear(d,d,bias=True).double()
pkm.w1.weight.data.zero_(); pkm.w1.bias.data=torch.full((d,),3.0,dtype=torch.float64)
gv=float(torch.nn.functional.silu(torch.tensor(3.0)))
pkm.w2.weight.data=torch.eye(d,dtype=torch.float64)/gv
pkm.wg.weight.data.zero_(); pkm.wg.bias.data=torch.full((cfg.pkm_heads,),10.0,dtype=torch.float64)
print(f"[编译完成] {N}专家→{n*n}格 占用{int((cnt>0).sum())}",flush=True)
en=emb[:lv.size]/np.linalg.norm(emb[:lv.size],axis=1,keepdims=True)+1e-9
VALn=VAL/(np.linalg.norm(VAL,axis=1,keepdims=True)+1e-9)
def gen_k(rids):
    lib=TorchLibrary(card_dim=512,dtype=torch.float64); ctx=m.new_ctx(1,[lib],identity=[[]])
    with torch.no_grad(): o=m(torch.tensor([rids]),ctx,window=128)
    h=o["h"][0,-1].numpy(); h=h/(np.linalg.norm(h)+1e-9)
    return int(np.argmax(en@h))
# 抽样评估(全量太慢,抽500)
import random
idx=random.sample(range(N),min(500,N))
ok=0; cs=0.0
for i in idx:
    pred=gen_k(READ[i]); c=float(en[pred]@VALn[i]); cs+=c; ok+=(c>0.5)
print(f"[全量抽样评估] {ok}/{len(idx)}={ok/len(idx)*100:.1f}% 平均cos{cs/len(idx):.3f}",flush=True)
torch.save({"state_dict":m.state_dict(),"cfg":cfg},r"C:/权重研究/transfer_35b_9b/life_pkm_full10240.pt")
print("[交付] life_pkm_full10240.pt",flush=True)