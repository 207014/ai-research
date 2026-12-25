# 联合基底P_joint(GDN wqkv方向+output方向并集正交512)解基底权衡,重拟GDN+统一空间整前向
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
Pw=np.load(r"C:\权重研究\reverse_35b\activations_long\P_weight_gdn.npy")  # GDN方向
Ps=np.load(r"C:\权重研究\transfer_35b_9b\procrustes_P_str.npy")  # output方向
# 联合基底:GDN top256 + output top256 正交化512
Pjoint=np.vstack([Pw[:256],Ps[:256]])
Q,_=np.linalg.qr(Pjoint.T); P=Q[:,:512].T  # (512,2048)正交联合
print(f"联合基底P_joint建成{P.shape}",flush=True)
# 重拟GDN Wq/Wk/Wv on P_joint@hc_mixed (batch221)
def loaddir(D):
    mf=[json.loads(l) for l in open(f"{D}/manifest.jsonl",encoding="utf-8")]
    def get(name,L=0):
        for e in mf:
            if e["name"]==f"{name}-{L}":
                a=np.fromfile(f"{D}/{e['file']}",dtype=np.float32).astype(np.float64)
                return a.reshape(e["ne"][3],e["ne"][2],e["ne"][1],e["ne"][0])
        return None
    return get
g3=loaddir(r"C:\权重研究\reverse_35b\activations_long3"); g4=loaddir(r"C:\权重研究\reverse_35b\activations_long4")
def gd(get):
    q=get("q_conv_predelta")[0]; k=get("k_conv_predelta")[0]; v=get("v_conv_predelta")[0]; hc=get("hc_mixed")[0,0]
    T=q.shape[0]; return q.reshape(T,-1),k.reshape(T,-1),v.reshape(T,-1),hc
q3,k3,v3,hc3=gd(g3); q4,k4,v4,hc4=gd(g4)
x=np.vstack([hc3,hc4])@P.T; pinv=np.linalg.pinv(x.T)
Wq=np.vstack([q3,q4]).T@pinv; Wk=np.vstack([k3,k4]).T@pinv; Wv=np.vstack([v3,v4]).T@pinv
print("GDN重拟P_joint空间完成",flush=True)
tok_emb=np.load(f"{W}/token_embd_weight.npy").astype(np.float64); out=np.load(f"{W}/output_weight.npy").astype(np.float64)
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
emb_in=np.zeros((lv.size,512)); emb_out=np.zeros((lv.size,512)); matched=[]
for i,t in enumerate(lv.tokens):
    j=tok35.get(t)
    if j is not None and j<len(out): emb_in[i]=P@tok_emb[j]; emb_out[i]=P@out[j]; matched.append(i)
mu=emb_in[matched].mean(0)
for i in range(lv.size):
    if i not in set(matched): emb_in[i]=mu*0.1; emb_out[i]=emb_in[i]
d=512; H=32; dk=128; dv=128
cfg=Config(vocab_size=lv.size,d=d,heads=H,dk=dk,dv=dv,ffn=512,card_dim=512,chunk=8,window_max=128,
           pkm_layers=(),pkm_sub=64,pkm_heads=1,pkm_k=1,pkm_dq=128,n_sink=1)
m=LifeModel(cfg,lv.end_ids).eval().float().to(DEV)
m.emb.weight.data=torch.tensor(emb_in,dtype=DT,device=DEV); m.fnorm.weight.data=torch.ones(d,dtype=DT,device=DEV)
ssm_out=np.load(f"{W}/blk_0_ssm_out_weight.npy").astype(np.float64)
Wq32=np.vstack([Wq[(h%16)*128:(h%16+1)*128] for h in range(32)])
Wk32=np.vstack([Wk[(h%16)*128:(h%16+1)*128] for h in range(32)])
wo=P@ssm_out
for li in [0,1,2,4,6]:
    g=m.blocks[li].mix
    g.wq.weight.data=torch.tensor(Wq32,dtype=DT,device=DEV); g.wk.weight.data=torch.tensor(Wk32,dtype=DT,device=DEV)
    g.wv.weight.data=torch.tensor(Wv,dtype=DT,device=DEV)
    C=g.conv.weight.shape[0]; kk=g.conv.weight.shape[2]
    cwt=torch.zeros(C,1,kk,dtype=DT,device=DEV); cwt[:,0,-1]=1.0; g.conv.weight.data=cwt
    g.wb.weight.data.zero_(); g.wb.bias=torch.nn.Parameter(torch.full((H,),2.0,dtype=DT,device=DEV))
    g.wa.weight.data.zero_(); g.A_log.data=torch.full((H,),-3.0,dtype=DT,device=DEV)
    g.wg.weight.data.zero_()
    if g.wg.bias is not None: g.wg.bias=torch.nn.Parameter(torch.full((H*dv,),3.0,dtype=DT,device=DEV))
    g.wo.weight.data=torch.tensor(wo*0.3,dtype=DT,device=DEV); g.onorm.weight.data=torch.ones(dv,dtype=DT,device=DEV)
for blk in m.blocks:
    if hasattr(blk.ffn,'w3') and blk.ffn.__class__.__name__=='FFN': blk.ffn.w3.weight.data.zero_()
for li in [3,7]:
    sw=m.blocks[li].mix; sw.wq.weight.data.zero_(); sw.wk.weight.data.zero_(); sw.wv.weight.data.zero_(); sw.wo.weight.data.zero_()
    sw.sink_k.data.zero_(); sw.sink_v.data.zero_()
ck=json.load(open(r"C:\权重研究\reverse_35b\contextual_knowledge.json",encoding="utf-8"))
def te(w):
    ids=lv.encode(w); return emb_in[ids[0]] if len(ids)==1 else None
pairs=[]
for a,b,dom in ck:
    ka=te(a); vb=te(b)
    if ka is not None and vb is not None and np.linalg.norm(ka)>1e-6 and np.linalg.norm(vb)>1e-6: pairs.append((ka,vb))
h=len(pairs); ffn=m.blocks[5].ffn
gateL=np.zeros((h,d)); upL=np.zeros((h,d)); downL=np.zeros((d,h))
for i,(k,v) in enumerate(pairs):
    kn=k/(np.linalg.norm(k)+1e-9); gateL[i]=kn; upL[i]=kn; downL[:,i]=v/(np.linalg.norm(v)+1e-9)
ffn.w1.weight.data=torch.tensor(gateL,dtype=DT,device=DEV); ffn.w2.weight.data=torch.tensor(upL,dtype=DT,device=DEV)
ffn.w3.weight.data=torch.tensor(downL*8.0,dtype=DT,device=DEV)
en=emb_out/(np.linalg.norm(emb_out,axis=1,keepdims=True)+1e-9)
def gen(prompt,n=4):
    ids=lv.encode(prompt)
    if not ids: return ""
    seq=list(ids); out=[]
    with torch.no_grad():
        for _ in range(n):
            lib=TorchLibrary(card_dim=512,dtype=DT,device=DEV); ctx=m.new_ctx(1,[lib],identity=[[]])
            o=m(torch.tensor([seq],device=DEV),ctx,window=128)
            hh=o["h"][0,-1].cpu().numpy().astype(np.float64)
            t=int(np.argmax(en@hh))
            if t in lv.end_ids: break
            out.append(t); seq.append(t)
    return lv.decode(out)
tests=[("中国的首都是","北京"),("法国的首都是","巴黎"),("熊猫吃","竹子"),
 ("中国的首都是北京。法国的首都是巴黎。中国的首都是","北京"),
 ("熊猫吃竹子。老虎吃肉。熊猫吃","竹子"),
 ("日本的首都是东京。请问日本的首都是哪里？日本的首都是","东京"),
 ("法国的首都是巴黎。德国的首都是柏林。法国的首都是","巴黎"),
 ("老虎吃肉。兔子吃草。老虎吃","肉")]
ok=0
for p,exp in tests:
    g=gen(p); good=(exp in g or g.startswith(exp)); ok+=good
    print(f"[{p}]→'{g}'(期{exp}){'OK' if good else 'XX'}",flush=True)
print(f"[联合基底P_joint整前向] {ok}/{len(tests)} (P_weight0/8,P_str hand6/8)",flush=True)
np.save(r"C:\权重研究\reverse_35b\activations_long\P_joint.npy",P)