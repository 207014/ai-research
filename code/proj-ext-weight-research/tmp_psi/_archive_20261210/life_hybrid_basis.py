# 混合基底保token身份+概念可分:A区0:128概念SVD(概念可分)+128:512 P_str(token身份readout)
import sys, numpy as np, torch, json, functools
sys.path.insert(0,r"D:\研究\life"); sys.path.insert(0,r"C:\aimodels\llama.cpp\gguf-py")
import torch_directml
from life.model.vocab import BPEVocab
from life.model.config import Config
from life.model.lib import TorchLibrary
from life.model.model import LifeModel
from gguf import GGUFReader
DEV=torch_directml.device(); DT=torch.float32
torch.set_default_device(DEV)
_orig_eye=torch.eye
def _eye_cpu(*a,**k):
    k['device']='cpu'; return _orig_eye(*a,**k).to(DEV)
torch.eye=_eye_cpu
import life.model.attn as AT
_orig_rope=AT.rope; AT.rope=lambda x,pos,base=1e7:_orig_rope(x,pos,base=1e7)
torch.manual_seed(0)
lv=BPEVocab.from_file(r"D:\研究\life\vocab\bpe_32k\vocab.json")
W=r"C:\权重研究\psi_compiler_real\qwen4_35b_tensors"; T=r"C:\权重研究\transfer_35b_9b"
tok_emb=np.load(f"{W}/token_embd_weight.npy").astype(np.float64)
Pstr=np.load(f"{T}/procrustes_P_str.npy").astype(np.float64)
r=GGUFReader(r"C:\aimodels\Qwen4-35B-A3B-GGUF\UD-IQ4_XS\Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf")
for f in r.fields.values():
    if f.name=="tokenizer.ggml.tokens":
        rt=[bytes(f.parts[int(i)]).decode("utf-8","replace") for i in f.data]; break
@functools.lru_cache(maxsize=None)
def _b2u():
    bs=list(range(33,127))+list(range(161,173))+list(range(174,256)); cs=bs[:]; n=0
    for b in range(256):
        if b not in bs: bs.append(b); cs.append(256+n); n+=1
    return dict(zip(bs,[chr(c) for c in cs]))
U2B={v:k for k,v in _b2u().items()}
def dec(s):
    try: return bytes(U2B[c] for c in s).decode("utf-8","replace")
    except KeyError: return s
tok35={dec(s):i for i,s in enumerate(rt)}
ck=json.load(open(r"C:\权重研究\reverse_35b\contextual_knowledge.json",encoding="utf-8"))
def emb35(w):
    j=tok35.get(w)
    if j is not None: return tok_emb[j]
    ids=lv.encode(w); js=[tok35.get(lv.decode([i])) for i in ids]; js=[j for j in js if j is not None]
    return tok_emb[js].mean(0) if js else None
concepts=[]
for a,b,dom in ck:
    if a in('X','Y') or b in('X','Y'): continue
    ea=emb35(a); eb=emb35(b)
    if ea is not None and eb is not None: concepts.append((a,b,ea,eb))
Kc=np.stack([c[2] for c in concepts]); Kcn=Kc/np.linalg.norm(Kc,axis=1,keepdims=True)
_,_,Vc=np.linalg.svd(Kcn-Kcn.mean(0),full_matrices=False)
PcA=np.zeros((128,2048)); PcA[:min(128,len(Vc))]=Vc[:128]  # A区概念可分基底128(补零)
# 混合基底:A区0:128=PcA概念可分,128:512=Pstr[128:512]token身份
Phyb=np.zeros((512,2048)); Phyb[:128]=PcA; Phyb[128:]=Pstr[128:512]
E=np.zeros((lv.size,512))
for i,t in enumerate(lv.tokens):
    j=tok35.get(t)
    if j is not None: E[i]=Phyb@tok_emb[j]
mu=E[E.sum(1)!=0].mean(0); E[E.sum(1)==0]=mu*0.1
print(f"混合基底 A区概念可分+128:512 token身份 概念{len(concepts)}",flush=True)
d=512; A=slice(0,128); E[:,A]=E[:,:128]*2.0
cfg=Config(vocab_size=lv.size,d=d,heads=1,dk=512,dv=512,ffn=len(concepts),card_dim=512,chunk=8,window_max=128,
           pkm_layers=(),pkm_sub=64,pkm_heads=1,pkm_k=1,pkm_dq=128,n_sink=1)
m=LifeModel(cfg,lv.end_ids).eval().float().to(DEV)
m.emb.weight.data=torch.tensor(E,dtype=DT,device=DEV); m.fnorm.weight.data=torch.ones(d,dtype=DT,device=DEV)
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
for blk in m.blocks:
    if hasattr(blk.ffn,'w3') and blk.ffn.__class__.__name__=='FFN': blk.ffn.w3.weight.data.zero_()
for li in [3,7]:
    sw=m.blocks[li].mix; sw.wq.weight.data.zero_(); sw.wk.weight.data.zero_(); sw.wv.weight.data.zero_(); sw.wo.weight.data.zero_()
    sw.sink_k.data.zero_(); sw.sink_v.data.zero_()
h=len(concepts); ffn=m.blocks[5].ffn
Km=np.stack([Phyb@c[2] for c in concepts]); Vm=np.stack([Phyb@c[3] for c in concepts])
Kmn=Km/np.linalg.norm(Km,axis=1,keepdims=True); Vmn=Vm/np.linalg.norm(Vm,axis=1,keepdims=True)
gateL=Kmn.copy(); upL=Kmn.copy()
ffn.w1.weight.data=torch.tensor(gateL,dtype=DT,device=DEV); ffn.w2.weight.data=torch.tensor(upL,dtype=DT,device=DEV)
G=Kmn@gateL.T; H=(G/(1+np.exp(-G)))*G
downL=Vmn.T@np.linalg.pinv(H.T)
ffn.w3.weight.data=torch.tensor(downL*8.0,dtype=DT,device=DEV)
en=E/(np.linalg.norm(E,axis=1,keepdims=True)+1e-9)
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
ok=0
for p,exp in [("中国的首都是","北京"),("法国的首都是","巴黎"),("熊猫吃","竹子"),("老虎吃","肉"),("日本的首都是","东京")]:
    g=gen(p); good=exp in g; ok+=good; print(f"[{p}]→'{g}'(期{exp}){'OK' if good else 'XX'}",flush=True)
print(f"[混合基底概念可分+token身份] {ok}/5",flush=True)