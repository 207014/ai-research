# 律组合涌现正解:指代A3写subject到B缓冲+归纳A7传播到查询位+PKM G5读subject→property
# 信息流via B缓冲+归纳注意力传播(非静态干涉). pronoun→subject→property新句涌现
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
torch.manual_seed(0); random.seed(7)
lv=BPEVocab.from_file(r"D:\研究\life\vocab\bpe_32k\vocab.json")
d=512; HD=512; A=slice(0,128); B=slice(128,256)
emb=np.load(r"C:\权重研究\transfer_35b_9b\life_emb_str.npy").astype(np.float64)
E=np.zeros((lv.size,d)); E[:,A]=emb[:,:128]*2.0
cfg=Config(vocab_size=lv.size,d=d,heads=1,dk=HD,dv=HD,ffn=512,card_dim=512,chunk=8,window_max=128,
           pkm_layers=(5,),pkm_sub=128,pkm_heads=1,pkm_k=1,pkm_dq=128,n_sink=1)
m=LifeModel(cfg,lv.end_ids).eval().float().to(DEV)
m.emb.weight.data=torch.tensor(E,dtype=DT,device=DEV)
m.fnorm.weight.data=torch.ones(d,dtype=DT,device=DEV)
H=1
for li in [0,1,2,6]:
    g=m.blocks[li].mix; g.wo.weight.data.zero_()
    g.wb.weight.data.zero_(); g.wb.bias=torch.nn.Parameter(torch.full((H,),-10.0,dtype=DT,device=DEV))
    g.wg.weight.data.zero_(); g.A_log.data=torch.full((H,),-10.0,dtype=DT,device=DEV)
    g.conv.weight.data.zero_(); g.conv.weight.data[:,0,-1]=1.0
for blk in m.blocks:
    if hasattr(blk.ffn,'w3'): blk.ffn.w3.weight.data.zero_()
g4=m.blocks[4].mix
g4.wq.weight.data=torch.eye(HD,d,dtype=DT).to(DEV); g4.wk.weight.data=torch.eye(HD,d,dtype=DT).to(DEV); g4.wv.weight.data=torch.eye(HD,d,dtype=DT).to(DEV)
g4.wb.weight.data.zero_(); g4.wb.bias=torch.nn.Parameter(torch.zeros(H,dtype=DT,device=DEV))
g4.wg.weight.data.zero_(); g4.A_log.data=torch.full((H,),-2.0,dtype=DT,device=DEV)
g4.conv.weight.data.zero_(); g4.conv.weight.data[:,0,-1]=1.0
g4.wo.weight.data=torch.eye(d,HD,dtype=DT).to(DEV)*0.15; g4.onorm.weight.data=torch.ones(HD,dtype=DT,device=DEV)
facts=[("小明","老师"),("小红","医生"),("小刚","工人"),("小丽","护士")]
subj=[lv.encode(a)[0] for a,b in facts]; prop=[lv.encode(b)[0] for a,b in facts]
pronouns=["他","她"]; pwids=[lv.encode(p)[0] for p in pronouns]
# 指代A3:pronoun query匹配subject key,wo[B,A]写subject到B缓冲(供归纳传播)
swa3=m.blocks[3].mix
swa3.wq=torch.nn.Linear(d,HD,bias=True).float().to(DEV); swa3.wk=torch.nn.Linear(d,HD,bias=True).float().to(DEV)
r=np.zeros(128); r[127]=1.0
subjE=np.stack([E[i,A] for i in subj]); pronE=np.stack([E[i,A] for i in pwids])
WK=np.zeros((HD,d)); WQ=np.zeros((HD,d)); WV=np.zeros((HD,d)); WO=np.zeros((d,HD))
wk_dir=np.linalg.pinv(subjE)@np.ones((len(subj),1)); wq_dir=np.linalg.pinv(pronE)@np.ones((len(pwids),1))
WK[A,A]=np.outer(r,wk_dir[:,0]); WQ[A,A]=np.outer(r,wq_dir[:,0])
WV[A,A]=np.eye(128); WO[B,A]=np.eye(128)  # 写subject到B缓冲
F=50.0*np.sqrt(HD)
swa3.wq.weight.data=torch.tensor(WQ*F,dtype=DT,device=DEV); swa3.wk.weight.data=torch.tensor(WK*F,dtype=DT,device=DEV)
swa3.wq.bias.data.zero_(); swa3.wk.bias.data.zero_()
swa3.wv.weight.data=torch.tensor(WV,dtype=DT,device=DEV); swa3.wo.weight.data=torch.tensor(WO,dtype=DT,device=DEV)
swa3.sink_k.data.zero_(); swa3.sink_v.data.zero_(); m.blocks[3].n1.weight.data[0:128]=1.0
# 归纳A7:查询位读B缓冲(subject)传播到A
swa7=m.blocks[7].mix
WQ7=np.zeros((HD,d)); WK7=np.zeros((HD,d)); WV7=np.zeros((HD,d)); WO7=np.zeros((d,HD))
WQ7[A,A]=np.eye(128); WK7[A,B]=np.eye(128); WV7[A,A]=np.eye(128); WO7[A,A]=np.eye(128)
swa7.wq.weight.data=torch.tensor(WQ7*F,dtype=DT,device=DEV); swa7.wk.weight.data=torch.tensor(WK7*F,dtype=DT,device=DEV)
swa7.wv.weight.data=torch.tensor(WV7,dtype=DT,device=DEV); swa7.wo.weight.data=torch.tensor(WO7,dtype=DT,device=DEV)
swa7.sink_k.data.zero_(); swa7.sink_v.data.zero_(); m.blocks[7].n1.weight.data[0:256]=2.0; m.blocks[7].n1.weight.data[256:512]=0.0
# PKM G5知识subject→property
pkm=m.blocks[5].ffn
pkm.wq.weight.data=torch.eye(cfg.pkm_heads*cfg.pkm_dq,d,dtype=DT).to(DEV)
pkm.qn.weight.data=torch.ones(cfg.pkm_dq//2,dtype=DT,device=DEV)
n=cfg.pkm_sub; dq2=cfg.pkm_dq//2
k1=np.zeros((cfg.pkm_heads,n,dq2)); k2=np.zeros((cfg.pkm_heads,n,dq2))
for i,s in enumerate(subj): k1[0,i]=E[s,A][:dq2]/(np.linalg.norm(E[s,A][:dq2])+1e-9)
k2[0,0]=np.ones(dq2)/np.sqrt(dq2)
pkm.k1.data=torch.tensor(k1,dtype=DT,device=DEV); pkm.k2.data=torch.tensor(k2,dtype=DT,device=DEV)
V=np.zeros((n*n,d))
for i,p in enumerate(prop): V[i*n]=emb[p]
pkm.values[0].weight.data=torch.tensor(V,dtype=DT,device=DEV)
pkm.w1=torch.nn.Linear(d,d,bias=True).float().to(DEV)
pkm.w1.weight.data.zero_(); pkm.w1.bias.data=torch.full((d,),3.0,dtype=DT,device=DEV)
gv=float(torch.nn.functional.silu(torch.tensor(3.0)))
pkm.w2.weight.data=torch.eye(d,dtype=DT).to(DEV)*20/gv
pkm.wg.weight.data.zero_(); pkm.wg.bias.data=torch.full((cfg.pkm_heads,),10.0,dtype=DT,device=DEV)
en=emb[:lv.size]/np.linalg.norm(emb[:lv.size],axis=1,keepdims=True)+1e-9
def generate(prompt,n=1):
    ids=lv.encode(prompt)
    if not ids: return ""
    seq=list(ids); out=[]
    with torch.no_grad():
        for _ in range(n):
            lib=TorchLibrary(card_dim=512,dtype=DT,device=DEV); ctx=m.new_ctx(1,[lib],identity=[[]])
            o=m(torch.tensor([seq],device=DEV),ctx,window=128)
            h=o["h"][0,-1].cpu().numpy().astype(np.float64); hn=h/(np.linalg.norm(h)+1e-9)
            t=int(np.argmax(en@hn))
            if t in lv.end_ids: break
            out.append(t); seq.append(t)
    return lv.decode(out)
ok=0
for a,b in facts:
    for p in pronouns:
        prompt=f"{a}是{b}。{p}是"
        g=generate(prompt); good=(g==b or b.startswith(g)); ok+=good
        print(f"  [{prompt}]→{g}(期{b}){'✓' if good else '✗'}",flush=True)
print(f"[组合涌现传播] {ok}/8",flush=True)