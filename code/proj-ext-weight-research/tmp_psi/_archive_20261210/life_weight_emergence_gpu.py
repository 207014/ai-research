# 权重级涌现(真不背):PKM权重存X→Y,Y→Z关联,query X不给链,模型逐跳查权重组合出Z. PKM按当前token路由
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
torch.manual_seed(0); random.seed(3)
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
for li in [3,7]:
    sw=m.blocks[li].mix
    sw.wq.weight.data.zero_(); sw.wk.weight.data.zero_(); sw.wv.weight.data.zero_(); sw.wo.weight.data.zero_()
    sw.sink_k.data.zero_(); sw.sink_v.data.zero_()
for blk in m.blocks:
    if hasattr(blk.ffn,'w3') and blk.ffn.__class__.__name__=='FFN': blk.ffn.w3.weight.data.zero_()
prog=json.load(open("C:/权重研究/reverse_35b/complete_program.json",encoding="utf-8"))
assoc={}
for L,exps in prog.items():
    for eid,e in exps.items():
        rd=[t for t in e.get("read",[]) if not t.startswith("[PAD")]
        wt=[t for t in e.get("write",[]) if not t.startswith("[PAD")]
        if rd and wt:
            ri=lv.encode(rd[0].strip()); wi=lv.encode(wt[0].strip())
            if ri and wi: assoc[ri[0]]=wi[0]
chains=[]
for x,y in assoc.items():
    if y in assoc and assoc[y]!=x: chains.append((x,y,assoc[y]))
random.shuffle(chains); chains=chains[:100]
# PKM存关联:当前token X→Y. 按当前token路由(q1=A当前,k2常数忽略prev)
pkm=m.blocks[5].ffn
WQD=np.zeros((cfg.pkm_dq,d)); WQD[:64,:64]=np.eye(64); WQD[64:128,:64]=np.eye(64)  # q1q2都读当前token A(忽略prev)
pkm.wq.weight.data=torch.tensor(WQD,dtype=DT,device=DEV)
pkm.qn.weight.data=torch.ones(cfg.pkm_dq//2,dtype=DT,device=DEV)
# 收集所有关联token
alltoks=sorted(set([x for x,y,z in chains]+[y for x,y,z in chains]+[z for x,y,z in chains]))
tokemb=np.stack([emb[t] for t in alltoks])
cc=tokemb-tokemb.mean(0); _,_,Vt=np.linalg.svd(cc,full_matrices=False)
Pk=np.zeros((256,512)); Pk[:min(256,len(Vt))]=Vt[:256]
# capture每个关联token的残差
cap={}; _pf=pkm.forward
def capf(x):
    xf=x.reshape(-1,d)
    q=pkm.qn(pkm.wq(xf).view(-1,cfg.pkm_heads,2,cfg.pkm_dq//2))
    cap['q']=q.detach().clone(); return _pf(x)
pkm.forward=capf
tokq={}
with torch.no_grad():
    for t in alltoks:
        lib=TorchLibrary(card_dim=512,dtype=DT,device=DEV); ctx=m.new_ctx(1,[lib],identity=[[]])
        m(torch.tensor([[t]],device=DEV),ctx,window=128); tokq[t]=cap['q'][-1].cpu().numpy().astype(np.float64)
pkm.forward=_pf
n=cfg.pkm_sub; dq2=cfg.pkm_dq//2
# 键=关联源token残差,值=目标token emb. 唯一键精确
srcs=sorted(set([x for x,y,z in chains]+[y for x,y,z in chains]))
k1=np.zeros((1,n,dq2)); k2=np.zeros((1,n,dq2))
srcidx={}
for i,s in enumerate(srcs):
    q=tokq[s]; q1=q[0,0]; q2=q[0,1]
    k1[0,i]=q1/(np.linalg.norm(q1)+1e-9); k2[0,i]=q2/(np.linalg.norm(q2)+1e-9); srcidx[s]=i
pkm.k1.data=torch.tensor(k1,dtype=DT,device=DEV); pkm.k2.data=torch.tensor(k2,dtype=DT,device=DEV)
V=np.zeros((n*n,d)); cnt=np.zeros(n*n)
for x,y,z in chains:
    for s,t in [(x,y),(y,z)]:
        g=srcidx[s]*n+srcidx[s]; V[g]+=emb[t]; cnt[g]+=1
cnt[cnt==0]=1; V/=cnt[:,None]
pkm.values[0].weight.data=torch.tensor(V,dtype=DT,device=DEV)
pkm.w1=torch.nn.Linear(d,d,bias=True).float().to(DEV)
pkm.w1.weight.data.zero_(); pkm.w1.bias.data=torch.full((d,),3.0,dtype=DT,device=DEV)
gv=float(torch.nn.functional.silu(torch.tensor(3.0)))
W2=np.zeros((d,d)); W2[256:512,:]=Pk*20/gv
pkm.w2.weight.data=torch.tensor(W2,dtype=DT,device=DEV)
pkm.wg.weight.data.zero_(); pkm.wg.bias.data=torch.full((1,),10.0,dtype=DT,device=DEV)
enK=emb[:lv.size]@Pk.T; enK=enK/(np.linalg.norm(enK,axis=1,keepdims=True)+1e-9)
def gen_weight(start,n=3):
    seq=[start]; out=[]
    with torch.no_grad():
        for _ in range(n):
            lib=TorchLibrary(card_dim=512,dtype=DT,device=DEV); ctx=m.new_ctx(1,[lib],identity=[[]])
            o=m(torch.tensor([seq],device=DEV),ctx,window=128)
            h=o["h"][0,-1].cpu().numpy().astype(np.float64); hk=h[K]; hn=hk/(np.linalg.norm(hk)+1e-9)
            t=int(np.argmax(enK@hn))
            if t in lv.end_ids: break
            out.append(t); seq.append(t)
    return out
ok=0
for x,y,z in chains:
    gen=gen_weight(x,2)
    ok+=(len(gen)>=2 and gen[-1]==z)
print(f"[权重级2跳涌现] {ok}/{len(chains)}={ok/len(chains)*100:.0f}% (query X权重逐跳组合出Z,无链上下文)",flush=True)