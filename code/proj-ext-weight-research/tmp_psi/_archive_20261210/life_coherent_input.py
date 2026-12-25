# 跨架构相干:life emb=P@input_embed输入几何(对齐35B残差基)+知识值同几何+write law对齐
import sys, json, numpy as np, torch
sys.path.insert(0, r"D:\研究\life"); sys.path.insert(0, r"C:\权重研究\tools")
from life.model.vocab import BPEVocab
from life.model.config import Config
from life.model.lib import TorchLibrary
from life.model.model import LifeModel
torch.manual_seed(0)
lv=BPEVocab.from_file(r"D:\研究\life\vocab\bpe_32k\vocab.json")
d=512
W=r"C:\权重研究\psi_compiler_real\qwen4_35b_tensors"
Pm=np.load(r"C:\权重研究\transfer_35b_9b\procrustes_P_str.npy").astype(np.float64)
inp=np.load(f"{W}/token_embd_weight.npy").astype(np.float64)  # [248320,2048]输入几何
# life emb=P@input_embed (字符串匹配life token→35B id)
import functools
sys.path.insert(0,r"C:\aimodels\llama.cpp\gguf-py")
from gguf import GGUFReader
r=GGUFReader(r"C:\aimodels\Qwen4-35B-A3B-GGUF\UD-IQ4_XS\Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf")
for f in r.fields.values():
    if f.name=='tokenizer.ggml.tokens':
        rt=[bytes(f.parts[int(i)]).decode('utf-8','replace') for i in f.data]; break
@functools.lru_cache(maxsize=None)
def _b2u():
    bs=list(range(33,127))+list(range(161,173))+list(range(174,256)); cs=bs[:]; n=0
    for b in range(256):
        if b not in bs: bs.append(b); cs.append(256+n); n+=1
    return dict(zip(bs,[chr(c) for c in cs]))
U2B={v:k for k,v in _b2u().items()}
def dec(s):
    try: return bytes(U2B[c] for c in s).decode('utf-8','replace')
    except KeyError: return s
tok35={dec(s):i for i,s in enumerate(rt)}
emb=np.zeros((lv.size,d),dtype=np.float64)
for i,t in enumerate(lv.tokens):
    j=tok35.get(t)
    if j is not None: emb[i]=Pm@inp[j]
emb=emb/(np.linalg.norm(emb,axis=1,keepdims=True)+1e-9)
np.save(r"C:\权重研究\transfer_35b_9b\life_emb_input.npy",emb)
print(f"life emb输入几何 {emb.shape}",flush=True)
cfg=Config(vocab_size=lv.size,d=d,heads=1,dk=512,dv=512,ffn=512,card_dim=512,chunk=8,window_max=128,
           pkm_layers=(),pkm_sub=64,pkm_heads=2,pkm_k=4,pkm_dq=128)
m=LifeModel(cfg,lv.end_ids).eval().double()
m.emb.weight.data=torch.tensor(emb,dtype=torch.float64)
m.fnorm.weight.data=torch.ones(d,dtype=torch.float64)
H=1
facts=[("中国","北京"),("法国","巴黎"),("日本","东京"),("德国","柏林"),("英国","伦敦")]
def tid(w):
    ids=lv.encode(w); return ids[0] if ids else None
for li in [0,1,2,5,6]:
    g=m.blocks[li].mix; g.wo.weight.data.zero_()
    g.wb.weight.data.zero_(); g.wb.bias=torch.nn.Parameter(torch.full((H,),-10.0,dtype=torch.float64))
    g.wg.weight.data.zero_(); g.A_log.data=torch.full((H,),-10.0,dtype=torch.float64)
    g.conv.weight.data.zero_(); g.conv.weight.data[:,0,-1]=1.0
for li in [3,7]:
    sw=m.blocks[li].mix
    sw.wq.weight.data.zero_(); sw.wk.weight.data.zero_()
    sw.wv.weight.data=torch.eye(512,d,dtype=torch.float64); sw.wo.weight.data=torch.eye(d,512,dtype=torch.float64)*(0.5 if li==3 else 0.0)
    sw.sink_k.data.zero_(); sw.sink_v.data.zero_()
for blk in m.blocks:
    if hasattr(blk.ffn,'w3'): blk.ffn.w3.weight.data.zero_()
# G4知识召回:键捕获残差,值=输入几何emb[answer]
seqs=[lv.encode(f"{ka}的首都是") for ka,vb in facts]
g4=m.blocks[4].mix; _o4=g4.forward; cap={}
def cap4(x,st=None,impl="auto"): cap['x']=x.detach().clone(); return _o4(x,st,impl)
g4.forward=cap4
R=[]
with torch.no_grad():
    for sq in seqs:
        lib=TorchLibrary(card_dim=512,dtype=torch.float64); ctx=m.new_ctx(1,[lib],identity=[[]])
        m(torch.tensor([sq]),ctx,window=128); R.append(cap['x'][0,-1].numpy())
R=np.stack(R); g4.forward=_o4
codes=np.random.randn(len(facts),512)
Q,_=np.linalg.qr(codes.T); codes=Q[:,:len(facts)].T
Wq4=codes.T@np.linalg.pinv(R.T)
g4.wq.weight.data=torch.tensor(Wq4,dtype=torch.float64); g4.wk.weight.data=torch.tensor(Wq4,dtype=torch.float64)
g4.wv.weight.data=torch.eye(512,d,dtype=torch.float64)
g4.wo.weight.data=torch.eye(d,512,dtype=torch.float64)
S4=torch.zeros(1,H,512,512,dtype=torch.float64)
for i,(ka,vb) in enumerate(facts):
    S4[0,0]+=torch.outer(torch.tensor(codes[i],dtype=torch.float64),torch.tensor(emb[tid(vb)],dtype=torch.float64))*5.0
def pf(x,st=None,impl="auto"):
    return _o4(x,{"S":S4.clone(),"conv":torch.zeros(x.shape[0],cfg.conv_k-1,g4.C,dtype=x.dtype)},impl)
g4.forward=pf
en=emb/np.linalg.norm(emb,axis=1,keepdims=True)+1e-9
def gen_k(sq):
    lib=TorchLibrary(card_dim=512,dtype=torch.float64); ctx=m.new_ctx(1,[lib],identity=[[]])
    with torch.no_grad(): o=m(torch.tensor([sq]),ctx,window=128)
    h=o["h"][0,-1].numpy(); h=h/(np.linalg.norm(h)+1e-9)
    return int(np.argmax(en@h))
ok=0
for i,(ka,vb) in enumerate(facts):
    pred=gen_k(seqs[i]); good=lv.decode([pred])==vb; ok+=good
    print(f"  {ka}→{lv.decode([pred])} {'✓' if good else '✗'}",flush=True)
print(f"[输入几何知识] {ok}/{len(facts)}",flush=True)