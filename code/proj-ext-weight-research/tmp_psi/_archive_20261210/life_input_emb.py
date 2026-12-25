# 输入emb几何解中国重叠:token_embd输入emb(非output_weight untied)P_input PCA+surface匹配,测中国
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
W=r"C:\权重研究\psi_compiler_real\qwen4_35b_tensors"
tok_emb=np.load(f"{W}/token_embd_weight.npy").astype(np.float64)  # 输入emb(非output)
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
# P_input从输入emb匹配行PCA
rows=np.zeros((lv.size,2048)); matched=[]
for i,t in enumerate(lv.tokens):
    j=tok35.get(t)
    if j is not None and j<len(tok_emb): rows[i]=tok_emb[j]; matched.append(i)
X=rows[matched]; Xc=X-X.mean(0); cov=Xc.T@Xc/len(Xc); w,Vv=np.linalg.eigh(cov)
Pin=Vv[:,-512:].T  # 输入emb PCA基
E=rows@Pin.T
mu=E[matched].mean(0)
for i in range(lv.size):
    if i not in set(matched): E[i]=mu*0.1
print(f"输入emb几何P_input 匹配{len(matched)}",flush=True)
def te(w):
    ids=lv.encode(w); return E[ids].mean(0) if ids else None
ck=json.load(open(r"C:\权重研究\reverse_35b\contextual_knowledge.json",encoding="utf-8"))
pairs=[]
for a,b,dom in ck:
    if a in('X','Y') or b in('X','Y'): continue
    ka=te(a); vb=te(b)
    if ka is not None and vb is not None and np.linalg.norm(ka)>1e-6 and np.linalg.norm(vb)>1e-6: pairs.append((ka,vb))
h=len(pairs)
d=512; A=slice(0,128); E[:,A]=E[:,:128]*2.0
cfg=Config(vocab_size=lv.size,d=d,heads=1,dk=512,dv=512,ffn=h,card_dim=512,chunk=8,window_max=128,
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
ffn=m.blocks[5].ffn
Km=np.stack([p[0] for p in pairs]); Vm=np.stack([p[1] for p in pairs])
Kmn=Km/np.linalg.norm(Km,axis=1,keepdims=True); Vmn=Vm/np.linalg.norm(Vm,axis=1,keepdims=True)
ffn.w1.weight.data=torch.tensor(Kmn,dtype=DT,device=DEV); ffn.w2.weight.data=torch.tensor(Kmn,dtype=DT,device=DEV)
G=Kmn@Kmn.T; H=(G/(1+np.exp(-G)))*G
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
print(f"[输入emb几何] {ok}/5 (output_weight P_str中国重叠6/8)",flush=True)