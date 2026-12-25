# 编译GDN重拟P_str空间(life emb对齐空间)+非线性Wa/Wb/Wz input-dependent,端到端life空间整前向测多轮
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
P=np.load(r"C:\权重研究\transfer_35b_9b\procrustes_P_str.npy")  # P_str life emb对齐空间
emb=np.load(r"C:\权重研究\transfer_35b_9b\life_emb_str.npy").astype(np.float64)  # P_str emb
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
    q=get("q_conv_predelta")[0]; k=get("k_conv_predelta")[0]; v=get("v_conv_predelta")[0]
    gate=get("gate")[0,0]; beta=get("beta_sigmoid")[0,:,:,0]; hc=get("hc_mixed")[0,0]
    T=q.shape[0]; z=get("z")[0,0].reshape(T,32,128)
    return q.reshape(T,-1),k.reshape(T,-1),v.reshape(T,-1),gate,beta,z.reshape(T,-1),hc
q3,k3,v3,ga3,be3,z3,hc3=gd(g3); q4,k4,v4,ga4,be4,z4,hc4=gd(g4)
x=np.vstack([hc3,hc4])@P.T; pinv=np.linalg.pinv(x.T)
Wq=np.vstack([q3,q4]).T@pinv; Wk=np.vstack([k3,k4]).T@pinv; Wv=np.vstack([v3,v4]).T@pinv
gate=np.vstack([ga3,ga4]); beta=np.vstack([be3,be4]); z=np.vstack([z3,z4])
def softplus_inv(y): return np.log(np.exp(np.clip(y,-20,20))-1+1e-9)
def logit(p): return np.log(np.clip(p,1e-6,1-1e-6)/(1-np.clip(p,1e-6,1-1e-6)))
Wa=softplus_inv(-gate).T@pinv; Wb=logit(beta).T@pinv; Wz=z.T@pinv
print("GDN全组件重拟P_str空间+非线性Wa/Wb/Wz完成",flush=True)
d=512; H=32; dk=128; dv=128
E=np.zeros((lv.size,d)); E[:,0:128]=emb[:,:128]*2.0
cfg=Config(vocab_size=lv.size,d=d,heads=H,dk=dk,dv=dv,ffn=512,card_dim=512,chunk=8,window_max=128,
           pkm_layers=(),pkm_sub=64,pkm_heads=1,pkm_k=1,pkm_dq=128,n_sink=1)
m=LifeModel(cfg,lv.end_ids).eval().float().to(DEV)
m.emb.weight.data=torch.tensor(E,dtype=DT,device=DEV); m.fnorm.weight.data=torch.ones(d,dtype=DT,device=DEV)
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
    g.wb.weight.data=torch.tensor(Wb,dtype=DT,device=DEV); g.wb.bias=torch.nn.Parameter(torch.zeros(H,dtype=DT,device=DEV))
    g.wa.weight.data=torch.tensor(Wa,dtype=DT,device=DEV); g.wa.bias=torch.nn.Parameter(torch.zeros(H,dtype=DT,device=DEV))
    g.A_log.data=torch.zeros(H,dtype=DT,device=DEV); g.dt_bias.data=torch.zeros(H,dtype=DT,device=DEV)
    g.wg.weight.data=torch.tensor(Wz,dtype=DT,device=DEV)
    if g.wg.bias is not None: g.wg.bias=torch.nn.Parameter(torch.zeros(H*dv,dtype=DT,device=DEV))
    g.wo.weight.data=torch.tensor((P@ssm_out)*0.024,dtype=DT,device=DEV); g.onorm.weight.data=torch.ones(dv,dtype=DT,device=DEV)  # hc inject比例0.024块贡献
for blk in m.blocks:
    if hasattr(blk.ffn,'w3') and blk.ffn.__class__.__name__=='FFN': blk.ffn.w3.weight.data.zero_()
for li in [3,7]:
    sw=m.blocks[li].mix; sw.wq.weight.data.zero_(); sw.wk.weight.data.zero_(); sw.wv.weight.data.zero_(); sw.wo.weight.data.zero_()
    sw.sink_k.data.zero_(); sw.sink_v.data.zero_()
ck=json.load(open(r"C:\权重研究\reverse_35b\contextual_knowledge.json",encoding="utf-8"))
def te(w):
    ids=lv.encode(w); return emb[ids[0]] if len(ids)==1 else None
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
en=emb[:lv.size]/np.linalg.norm(emb[:lv.size],axis=1,keepdims=True)+1e-9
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
print(f"[编译GDN P_str空间+非线性动力学整前向] {ok}/{len(tests)} (hand6/8)",flush=True)