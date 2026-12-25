# 律组合正交子空间:指代+知识全K[256:512]区(coref写subject K→PKM读K→property K),归纳A/B隔离
import sys, numpy as np, torch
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
torch.manual_seed(0)
lv=BPEVocab.from_file(r"D:\研究\life\vocab\bpe_32k\vocab.json")
d=512; HD=512; A=slice(0,128); B=slice(128,256); K=slice(256,512)
emb=np.load(r"C:\权重研究\transfer_35b_9b\life_emb_str.npy").astype(np.float64)
E=emb.copy()  # 全emb(K区有值供知识)
cfg=Config(vocab_size=lv.size,d=d,heads=1,dk=HD,dv=HD,ffn=512,card_dim=512,chunk=8,window_max=128,
           pkm_layers=(5,),pkm_sub=128,pkm_heads=1,pkm_k=1,pkm_dq=128,n_sink=1)
m=LifeModel(cfg,lv.end_ids).eval().float().to(DEV)
m.emb.weight.data=torch.tensor(E,dtype=DT,device=DEV)
m.fnorm.weight.data=torch.ones(d,dtype=DT,device=DEV)
H=1
for li in [0,1,2,4,6]:
    g=m.blocks[li].mix; g.wo.weight.data.zero_()
    g.wb.weight.data.zero_(); g.wb.bias=torch.nn.Parameter(torch.full((H,),-10.0,dtype=DT,device=DEV))
    g.wg.weight.data.zero_(); g.A_log.data=torch.full((H,),-10.0,dtype=DT,device=DEV)
    g.conv.weight.data.zero_(); g.conv.weight.data[:,0,-1]=1.0
for li in [7]:
    sw=m.blocks[li].mix
    sw.wq.weight.data.zero_(); sw.wk.weight.data.zero_(); sw.wv.weight.data.zero_(); sw.wo.weight.data.zero_()
    sw.sink_k.data.zero_(); sw.sink_v.data.zero_()
for blk in m.blocks:
    if hasattr(blk.ffn,'w3'): blk.ffn.w3.weight.data.zero_()
facts=[("小明","老师"),("小红","医生"),("小刚","工人"),("小丽","护士")]
subj=[lv.encode(a)[0] for a,b in facts]; prop=[lv.encode(b)[0] for a,b in facts]
pronouns=["他","她"]; pwids=[lv.encode(p)[0] for p in pronouns]
# 指代A3:pronoun→subject,wo[K,A]写subject到K区
swa3=m.blocks[3].mix
swa3.wq=torch.nn.Linear(d,HD,bias=True).float().to(DEV); swa3.wk=torch.nn.Linear(d,HD,bias=True).float().to(DEV)
r=np.zeros(128); r[127]=1.0
subjE=np.stack([E[i,A] for i in subj]); pronE=np.stack([E[i,A] for i in pwids])
WK=np.zeros((HD,d)); WQ=np.zeros((HD,d)); WV=np.zeros((HD,d)); WO=np.zeros((d,HD))
wk_dir=np.linalg.pinv(subjE)@np.ones((len(subj),1)); wq_dir=np.linalg.pinv(pronE)@np.ones((len(pwids),1))
WK[A,A]=np.outer(r,wk_dir[:,0]); WQ[A,A]=np.outer(r,wq_dir[:,0])
WV[A,A]=np.eye(128); WO[256:384,A]=np.eye(128)*5  # 写subject到K[256:384]
F=50.0*np.sqrt(HD)
swa3.wq.weight.data=torch.tensor(WQ*F,dtype=DT,device=DEV); swa3.wk.weight.data=torch.tensor(WK*F,dtype=DT,device=DEV)
swa3.wq.bias.data.zero_(); swa3.wk.bias.data.zero_()
swa3.wv.weight.data=torch.tensor(WV,dtype=DT,device=DEV); swa3.wo.weight.data=torch.tensor(WO,dtype=DT,device=DEV)
swa3.sink_k.data.zero_(); swa3.sink_v.data.zero_(); m.blocks[3].n1.weight.data[0:128]=1.0
# PKM G5读K区subject→property K
pkm=m.blocks[5].ffn
WQD=np.zeros((cfg.pkm_heads*cfg.pkm_dq,d)); WQD[:64,256:320]=np.eye(64); WQD[64:128,320:384]=np.eye(64)  # 读K
pkm.wq.weight.data=torch.tensor(WQD,dtype=DT,device=DEV)
pkm.qn.weight.data=torch.ones(cfg.pkm_dq//2,dtype=DT,device=DEV)
n=cfg.pkm_sub; dq2=cfg.pkm_dq//2
k1=np.zeros((cfg.pkm_heads,n,dq2)); k2=np.zeros((cfg.pkm_heads,n,dq2))
for i,s in enumerate(subj):
    kv=E[s,256:384]; k1[0,i]=kv[:64]/(np.linalg.norm(kv[:64])+1e-9); k2[0,i]=kv[64:]/(np.linalg.norm(kv[64:])+1e-9)
pkm.k1.data=torch.tensor(k1,dtype=DT,device=DEV); pkm.k2.data=torch.tensor(k2,dtype=DT,device=DEV)
V=np.zeros((n*n,d))
for i,p in enumerate(prop): V[i*n+i]=emb[p]  # grid i*n+i
pkm.values[0].weight.data=torch.tensor(V,dtype=DT,device=DEV)
pkm.w1=torch.nn.Linear(d,d,bias=True).float().to(DEV)
pkm.w1.weight.data.zero_(); pkm.w1.bias.data=torch.full((d,),3.0,dtype=DT,device=DEV)
gv=float(torch.nn.functional.silu(torch.tensor(3.0)))
W2=np.zeros((d,d)); W2[256:512,256:512]=np.eye(256)*20/gv  # 写K
pkm.w2.weight.data=torch.tensor(W2,dtype=DT,device=DEV)
pkm.wg.weight.data.zero_(); pkm.wg.bias.data=torch.full((cfg.pkm_heads,),10.0,dtype=DT,device=DEV)
enK=emb[:lv.size,K]/np.linalg.norm(emb[:lv.size,K],axis=1,keepdims=True)+1e-9
def gen1(prompt):
    ids=lv.encode(prompt)
    if not ids: return ""
    lib=TorchLibrary(card_dim=512,dtype=DT,device=DEV); ctx=m.new_ctx(1,[lib],identity=[[]])
    with torch.no_grad(): o=m(torch.tensor([ids],device=DEV),ctx,window=128)
    h=o["h"][0,-1].cpu().numpy().astype(np.float64); hk=h[K]; hn=hk/(np.linalg.norm(hk)+1e-9)
    return lv.decode([int(np.argmax(enK@hn))])
print("=== 知识直接(subject→property K) ===",flush=True)
for a,b in facts: print(f"  [{a}是]→{gen1(a+'是')}(期{b})",flush=True)
print("=== 指代+知识K区组合 ===",flush=True)
ok=0
for a,b in facts:
    for p in pronouns:
        g=gen1(f"{a}是{b}。{p}是"); good=(g==b); ok+=good
        print(f"  [{a}是{b}。{p}是]→{g}(期{b}){'✓' if good else '✗'}",flush=True)
print(f"[K区正交组合] {ok}/8",flush=True)