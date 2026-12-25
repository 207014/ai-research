# 海量PKM正法(build_pkm):捕获life query激活→kmeans几何聚类半键→按簇分配V,10240知识life真实前向GPU
import sys, numpy as np, torch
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
data=np.load(r"C:\权重研究\transfer_35b_9b\life_knowledge_full.npz")
K=data["K"]; V=data["V"]; N,d=K.shape
emb=np.load(r"C:\权重研究\transfer_35b_9b\life_emb_str.npy").astype(np.float64)
E=np.zeros((lv.size,d)); E[:,0:128]=emb[:,:128]*2.0
n=768; Ksl=slice(256,512); DQ=512; HALF=256
cfg=Config(vocab_size=lv.size,d=d,heads=1,dk=512,dv=512,ffn=512,card_dim=512,chunk=8,window_max=128,
           pkm_layers=(5,),pkm_sub=n,pkm_heads=1,pkm_k=4,pkm_dq=DQ,n_sink=1)
m=LifeModel(cfg,lv.end_ids).eval().float().to(DEV)
m.emb.weight.data=torch.tensor(E,dtype=DT,device=DEV); m.fnorm.weight.data=torch.ones(d,dtype=DT,device=DEV)
for blk in m.blocks:
    if hasattr(blk.ffn,'w3') and blk.ffn.__class__.__name__=='FFN': blk.ffn.w3.weight.data.zero_()
for li in [0,1,2,4,6]:
    g=m.blocks[li].mix; g.wo.weight.data.zero_(); g.wb.weight.data.zero_()
    g.wb.bias=torch.nn.Parameter(torch.full((1,),-10.0,dtype=DT,device=DEV)); g.wg.weight.data.zero_()
    g.A_log.data=torch.full((1,),-10.0,dtype=DT,device=DEV); g.conv.weight.data.zero_(); g.conv.weight.data[:,0,-1]=1.0
for li in [3,7]:
    sw=m.blocks[li].mix; sw.wq.weight.data.zero_(); sw.wk.weight.data.zero_(); sw.wv.weight.data.zero_(); sw.wo.weight.data.zero_()
    sw.sink_k.data.zero_(); sw.sink_v.data.zero_()
pkm=m.blocks[5].ffn
WQD=np.eye(DQ,d); pkm.wq.weight.data=torch.tensor(WQD,dtype=DT,device=DEV); pkm.qn.weight.data=torch.ones(HALF,dtype=DT,device=DEV)
# 每条知识K[i]→匹配life token作seq,vals=V[i]
en=emb[:lv.size]/np.linalg.norm(emb[:lv.size],axis=1,keepdims=True)+1e-9
seqs=[]; vals=[]; vtoks=[]
for i in range(N):
    qtok=int(np.argmax(en@K[i])); seqs.append([qtok])
    vtok=int(np.argmax(en@V[i])); vals.append(emb[vtok]); vtoks.append(vtok)  # 值token对齐
vals=np.stack(vals)
# 捕获life query
cap={}; _pf=pkm.forward
def capf(x):
    xf=x.reshape(-1,d); q=pkm.qn(pkm.wq(xf).view(-1,1,2,HALF)); cap['q']=q.detach().clone(); return _pf(x)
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
k1=np.zeros((1,n,HALF)); k2=np.zeros((1,n,HALF)); k1[0,:len(c1)]=c1; k2[0,:len(c2)]=c2
pkm.k1.data=torch.tensor(k1,dtype=DT,device=DEV); pkm.k2.data=torch.tensor(k2,dtype=DT,device=DEV)
Vt=np.zeros((n*n,d)); cnt=np.zeros(n*n)
for i in range(len(vals)):
    g=(int(l1[i])*n+int(l2[i]))%(n*n); Vt[g]+=vals[i]; cnt[g]+=1
cnt[cnt==0]=1; Vt/=cnt[:,None]; pkm.values[0].weight.data=torch.tensor(Vt,dtype=DT,device=DEV)
pkm.w1=torch.nn.Linear(d,d,bias=True).float().to(DEV); pkm.w1.weight.data.zero_(); pkm.w1.bias.data=torch.full((d,),3.0,dtype=DT,device=DEV)
gv=float(torch.nn.functional.silu(torch.tensor(3.0)))
W2=np.eye(d)*20/gv; pkm.w2.weight.data=torch.tensor(W2,dtype=DT,device=DEV)  # 全d单位:读值V[i]直接进残差,readout对齐
pkm.wg.weight.data.zero_(); pkm.wg.bias=torch.nn.Parameter(torch.full((1,),10.0,dtype=DT,device=DEV))
print(f"海量PKM正法编译完成 n{n}格{n*n} 知识{N} 占用格{int((cnt>0).sum())}",flush=True)
def recall(rids):
    lib=TorchLibrary(card_dim=512,dtype=DT,device=DEV); ctx=m.new_ctx(1,[lib],identity=[[]])
    with torch.no_grad(): o=m(torch.tensor([rids],device=DEV),ctx,window=128)
    hh=o["h"][0,-1].cpu().numpy().astype(np.float64)
    return int(np.argmax(en@hh)), hh
ok=0; tot=0; cos_sum=0; cos_hh=0; hit=0
for i in np.random.choice(N,40,replace=False):
    qtok=int(np.argmax(en@K[i])); top,hh=recall([qtok])
    cs=float(en[top]@V[i]/(np.linalg.norm(V[i])+1e-9)); cos_sum+=cs; tot+=1; ok+=cs>0.5
    cos_hh+=float(hh@V[i]/(np.linalg.norm(hh)*np.linalg.norm(V[i])+1e-9))
    hit+= (top==vtoks[i])
print(f"[海量PKM token对齐] token命中{hit}/{tot} 残差cos(hh,V){cos_hh/tot:.3f} readout cos(en,V){cos_sum/tot:.3f}",flush=True)