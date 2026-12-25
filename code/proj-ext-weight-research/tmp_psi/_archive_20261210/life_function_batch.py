# 整套批量函数编译:35B dump残差→output_weight预测token(权重算法)V + life前向h K → 写律hierarchical批量编译whole函数
import sys, numpy as np, torch, glob, re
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
_orig_rope=AT.rope
AT.rope=lambda x,pos,base=1e7:_orig_rope(x,pos,base=1e7)
torch.manual_seed(0)
lv=BPEVocab.from_file(r"D:\研究\life\vocab\bpe_32k\vocab.json")
W=r"C:\权重研究\psi_compiler_real\qwen4_35b_tensors"
O=np.load(f"{W}/output_weight.npy").astype(np.float64)
d=512; HD=512; A=slice(0,128)
emb=np.load(r"C:\权重研究\transfer_35b_9b\life_emb_str.npy").astype(np.float64)
surf2emb={t:emb[i] for i,t in enumerate(lv.tokens)}
sys.path.insert(0,r"C:\aimodels\llama.cpp\gguf-py")
from gguf import GGUFReader
import functools
_r=GGUFReader(r"C:\aimodels\Qwen4-35B-A3B-GGUF\UD-IQ4_XS\Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf")
for _f in _r.fields.values():
    if _f.name=="tokenizer.ggml.tokens":
        _rt=[bytes(_f.parts[int(i)]).decode("utf-8","replace") for i in _f.data]; break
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
vocab35=[dec(s) for s in _rt]
E=np.zeros((lv.size,d)); E[:,A]=emb[:,:128]*2.0
cfg=Config(vocab_size=lv.size,d=d,heads=1,dk=HD,dv=HD,ffn=512,card_dim=512,chunk=8,window_max=128,
           pkm_layers=(),pkm_sub=64,pkm_heads=1,pkm_k=1,pkm_dq=128,n_sink=1)
m=LifeModel(cfg,lv.end_ids).eval().float().to(DEV)
m.emb.weight.data=torch.tensor(E,dtype=DT,device=DEV); m.fnorm.weight.data=torch.ones(d,dtype=DT,device=DEV)
H=1
for li in [0,1,2,4,6]:
    g=m.blocks[li].mix
    g.wq.weight.data=torch.eye(HD,d,dtype=DT,device=DEV); g.wk.weight.data=torch.eye(HD,d,dtype=DT,device=DEV); g.wv.weight.data=torch.eye(HD,d,dtype=DT,device=DEV)
    C=g.conv.weight.shape[0]; kk=g.conv.weight.shape[2]; cw=torch.zeros(C,1,kk,dtype=DT,device=DEV); cw[:,0,0]=1.0; g.conv.weight.data=cw
    g.wb.weight.data.zero_(); g.wb.bias=torch.nn.Parameter(torch.full((H,),2.0,dtype=DT,device=DEV))
    g.wa.weight.data.zero_(); g.A_log.data=torch.full((H,),-3.0,dtype=DT,device=DEV); g.wg.weight.data.zero_()
    g.wo.weight.data=torch.eye(d,HD,dtype=DT,device=DEV)*0.5
for blk in m.blocks:
    if hasattr(blk.ffn,'w3') and blk.ffn.__class__.__name__=='FFN': blk.ffn.w3.weight.data.zero_()
for li in [3,7]:
    sw=m.blocks[li].mix; sw.wq.weight.data.zero_(); sw.wk.weight.data.zero_(); sw.wv.weight.data.zero_(); sw.wo.weight.data.zero_(); sw.sink_k.data.zero_(); sw.sink_v.data.zero_()
# dump残差→35B预测token(V) + life前向h(K) 批量配对
prompts=["中国的首都是北京。法国的首都是巴黎。日本的首都是东京。","猫吃鱼。鸟吃虫。牛吃草。马吃草。",
 "因为下雨所以带伞。因为天冷所以穿衣。","先打开文件然后读取内容。先学习再实践最后总结。",
 "太阳从东方升起。月亮在夜晚出现。星星闪烁。","医生治病。老师教书。农民种田。工人做工。",
 "春天花开。夏天炎热。秋天凉爽。冬天雪落。","学习需要思考。思考需要知识。知识需要积累。"]
Ks=[]; Vs=[]
for pi,p in enumerate(prompts):
    f=f"C:/权重研究/reverse_35b/activations_diverse/p{pi}/00401_l_last_39.f32"
    import os
    if not os.path.exists(f):
        cand=glob.glob(f"C:/权重研究/reverse_35b/activations_diverse/p{pi}/*_l_last_39.f32")
        if not cand: continue
        f=cand[0]
    res=np.fromfile(f,dtype=np.float32).reshape(-1,2048).astype(np.float64)
    ids=lv.encode(p)
    # 35B预测token:output_weight@残差(末位置)
    pred=int(np.argmax(O@res[-1]))
    # life前向h(K):驱动prompt捕获末残差
    lib=TorchLibrary(card_dim=512,dtype=DT,device=DEV); ctx=m.new_ctx(1,[lib],identity=[[]])
    with torch.no_grad(): o=m(torch.tensor([ids],device=DEV),ctx,window=128)
    hh=o["h"][0,-1].cpu().numpy().astype(np.float64)
    psurf=vocab35[pred]
    if psurf not in surf2emb: continue
    Ks.append(hh); Vs.append(surf2emb[psurf])
K=np.stack(Ks); V=np.stack(Vs); N=len(K)
Kn=K/(np.linalg.norm(K,axis=1,keepdims=True)+1e-9); G=min(8,N)
cent=Kn[np.random.choice(N,G,replace=False)].copy()
for _ in range(30):
    lab=(Kn@cent.T).argmax(1)
    for g in range(G):
        mm=lab==g
        if mm.sum(): cent[g]=Kn[mm].mean(0)
    cent/=np.linalg.norm(cent,axis=1,keepdims=True)+1e-9
Ws=[V[lab==g].T@np.linalg.pinv(K[lab==g].T) for g in range(G)]
print(f"整套函数批量编译{N}配对{G}组 (35B预测V+life h K)",flush=True)
en=emb[:lv.size]/np.linalg.norm(emb[:lv.size],axis=1,keepdims=True)+1e-9
def gen(prompt,n=4):
    ids=lv.encode(prompt)
    if not ids: return ""
    seq=list(ids); out=[]
    with torch.no_grad():
        for _ in range(n):
            lib=TorchLibrary(card_dim=512,dtype=DT,device=DEV); ctx=m.new_ctx(1,[lib],identity=[[]])
            o=m(torch.tensor([seq],device=DEV),ctx,window=128)
            hh=o["h"][0,-1].cpu().numpy().astype(np.float64); hn=hh/(np.linalg.norm(hh)+1e-9)
            g=int(np.argmax(cent@hn)); ov=Ws[g]@hh; ovn=ov/(np.linalg.norm(ov)+1e-9)
            t=int(np.argmax(en@ovn))
            if t in lv.end_ids: break
            out.append(t); seq.append(t)
    return lv.decode(out)
tests=[("中国的首都是","北京"),("法国的首都是","巴黎"),("猫吃","鱼"),("因为下雨","所以"),("医生","治病")]
ok=0
for p,exp in tests:
    g=gen(p); good=(exp in g or g.startswith(exp)); ok+=good
    print(f"[{p}]→'{g}'(期{exp}){'✓' if good else '✗'}",flush=True)
print(f"[整套函数批量编译] {ok}/{len(tests)}",flush=True)