# 海量生成式知识子集分析:视觉marker/中/英/俄/其他 各类召回率(证多语言多模态覆盖)
import sys, json, numpy as np, torch, collections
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
lv=BPEVocab.from_file(r"D:\研究\life\vocab\bpe_32k\vocab.json")
d=512; K=slice(256,512)
ck=torch.load(r"C:/权重研究/transfer_35b_9b/life_gen_massive.pt",weights_only=False)
cfg=ck["cfg"]; Pk=ck["Pk"]
m=LifeModel(cfg,lv.end_ids).eval().float().to(DEV)
m.blocks[5].ffn.w1=torch.nn.Linear(d,d,bias=True).float().to(DEV)
m.blocks[3].mix.wq=torch.nn.Linear(d,512,bias=True).float().to(DEV)
m.blocks[3].mix.wk=torch.nn.Linear(d,512,bias=True).float().to(DEV)
m.load_state_dict({k:v.to(DEV) for k,v in ck["state_dict"].items()})
emb=np.load(r"C:\权重研究\transfer_35b_9b\life_emb_str.npy").astype(np.float64)
prog=json.load(open(r"C:\权重研究\reverse_35b\complete_program.json",encoding='utf-8'))
enK=emb[:lv.size]@Pk.T; enK=enK/(np.linalg.norm(enK,axis=1,keepdims=True)+1e-9)
def cat(rd):
    if any(t in rd for t in ['vision','image','video','<|']): return 'vision'
    if any('\u4e00'<=c<='\u9fff' for c in rd): return 'zh'
    if any('\u0400'<=c<='\u04ff' for c in rd): return 'ru'
    if any('\u0600'<=c<='\u06ff' for c in rd): return 'ar'
    if any(c.isascii() and c.isalpha() for c in rd): return 'en'
    return 'other'
READ=[]; WTOK=[]; CAT=[]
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
            if wids: READ.append(rids[:8]); WTOK.append(wids[0]); CAT.append(cat(' '.join(e.get('read',[]))))
N=len(READ)
stat=collections.defaultdict(lambda:[0,0])
for i in range(N):
    lib=TorchLibrary(card_dim=512,dtype=DT,device=DEV); ctx=m.new_ctx(1,[lib],identity=[[]])
    with torch.no_grad(): o=m(torch.tensor([READ[i]],device=DEV),ctx,window=128)
    h=o["h"][0,-1].cpu().numpy().astype(np.float64); hk=h[K]; hn=hk/(np.linalg.norm(hk)+1e-9)
    pred=int(np.argmax(enK@hn)); good=(pred==WTOK[i])
    stat[CAT[i]][0]+=good; stat[CAT[i]][1]+=1
    if i%2000==0: print(f"  {i}/{N}",flush=True)
print("[子集召回率]",flush=True)
for c,(ok,n) in sorted(stat.items()): print(f"  {c}: {ok}/{n}={ok/n*100:.1f}%",flush=True)
tot=sum(v[0] for v in stat.values()); totn=sum(v[1] for v in stat.values())
print(f"  总: {tot}/{totn}={tot/totn*100:.1f}%",flush=True)