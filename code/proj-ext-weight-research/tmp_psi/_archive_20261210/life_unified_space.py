# 整前向联合:life残差全程P_weight@35B空间对齐(emb/GDN/FFN/readout同P),编译GDN+FFN配套,测多轮
import sys, numpy as np, torch, json
sys.path.insert(0,r"D:\研究\life")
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
_orig_rope=AT.rope; AT.rope=lambda x,pos,base=1e7:_orig_rope(x,pos,base=1e7)
torch.manual_seed(0)
lv=BPEVocab.from_file(r"D:\研究\life\vocab\bpe_32k\vocab.json")
d=512; H=32; dk=128; dv=128
# 统一P_weight空间:emb/GDN/FFN/readout全用P_weight@35B
P=np.load(r"C:\权重研究\reverse_35b\activations_long\P_weight_gdn.npy")  # (512,2048)
emb35=np.load(r"C:\权重研究\psi_compiler_real\qwen4_35b_tensors\token_embd_weight.npy").astype(np.float64)
# life词表surface→35B emb→P_weight
emb=np.load(r"C:\权重研究\transfer_35b_9b\life_emb_str.npy").astype(np.float64)  # 已P_str@35B,需重投P_weight
# 用P_str伪逆恢复35B emb再P_weight: emb35_life≈emb@pinv(P_str)→@P_weight.T
Pstr=np.load(r"C:\权重研究\transfer_35b_9b\procrustes_P_str.npy").astype(np.float64)
emb_pw=(emb@np.linalg.pinv(Pstr).T)@P.T  # life emb恢复35B再投P_weight空间
E=emb_pw.copy()
cfg=Config(vocab_size=lv.size,d=d,heads=H,dk=dk,dv=dv,ffn=512,card_dim=512,chunk=8,window_max=128,
           pkm_layers=(),pkm_sub=64,pkm_heads=1,pkm_k=1,pkm_dq=128,n_sink=1)
m=LifeModel(cfg,lv.end_ids).eval().float().to(DEV)
m.emb.weight.data=torch.tensor(E,dtype=DT,device=DEV); m.fnorm.weight.data=torch.ones(d,dtype=DT,device=DEV)
cw=np.load(r"C:\权重研究\reverse_35b\activations_long4\gdn_batch2_W.npz")
Wq=cw["Wq"]; Wk=cw["Wk"]; Wv=cw["Wv"]
ssm_out=np.load(r"C:\权重研究\psi_compiler_real\qwen4_35b_tensors\blk_0_ssm_out_weight.npy").astype(np.float64)
Wq32=np.vstack([Wq[(h%16)*128:(h%16+1)*128] for h in range(32)])
Wk32=np.vstack([Wk[(h%16)*128:(h%16+1)*128] for h in range(32)])
wo=P@ssm_out
for li in [0,1,2,4,6]:
    g=m.blocks[li].mix
    g.wq.weight.data=torch.tensor(Wq32,dtype=DT,device=DEV)
    g.wk.weight.data=torch.tensor(Wk32,dtype=DT,device=DEV)
    g.wv.weight.data=torch.tensor(Wv,dtype=DT,device=DEV)
    C=g.conv.weight.shape[0]; kk=g.conv.weight.shape[2]
    cwt=torch.zeros(C,1,kk,dtype=DT,device=DEV); cwt[:,0,-1]=1.0
    g.conv.weight.data=cwt
    g.wb.weight.data.zero_(); g.wb.bias=torch.nn.Parameter(torch.full((H,),2.0,dtype=DT,device=DEV))
    g.wa.weight.data.zero_(); g.A_log.data=torch.full((H,),-3.0,dtype=DT,device=DEV)
    g.wg.weight.data.zero_()
    if g.wg.bias is not None: g.wg.bias=torch.nn.Parameter(torch.full((H*dv,),3.0,dtype=DT,device=DEV))
    g.wo.weight.data=torch.tensor(wo*0.3,dtype=DT,device=DEV)
    g.onorm.weight.data=torch.ones(dv,dtype=DT,device=DEV)
for blk in m.blocks:
    if hasattr(blk.ffn,'w3') and blk.ffn.__class__.__name__=='FFN': blk.ffn.w3.weight.data.zero_()
for li in [3,7]:
    sw=m.blocks[li].mix; sw.wq.weight.data.zero_(); sw.wk.weight.data.zero_(); sw.wv.weight.data.zero_(); sw.wo.weight.data.zero_()
    sw.sink_k.data.zero_(); sw.sink_v.data.zero_()
ck=json.load(open(r"C:\权重研究\reverse_35b\contextual_knowledge.json",encoding="utf-8"))
def te(w):
    ids=lv.encode(w); return emb_pw[ids[0]] if len(ids)==1 else None
pairs=[]
for a,b,dom in ck:
    ka=te(a); vb=te(b)
    if ka is not None and vb is not None and np.linalg.norm(ka)>1e-6 and np.linalg.norm(vb)>1e-6: pairs.append((ka,vb))
h=len(pairs); ffn=m.blocks[5].ffn
gateL=np.zeros((h,d)); upL=np.zeros((h,d)); downL=np.zeros((d,h))
for i,(k,v) in enumerate(pairs):
    kn=k/(np.linalg.norm(k)+1e-9); gateL[i]=kn; upL[i]=kn; downL[:,i]=v/(np.linalg.norm(v)+1e-9)
ffn.w1.weight.data=torch.tensor(gateL,dtype=DT,device=DEV)
ffn.w2.weight.data=torch.tensor(upL,dtype=DT,device=DEV)
ffn.w3.weight.data=torch.tensor(downL*8.0,dtype=DT,device=DEV)
en=emb_pw/(np.linalg.norm(emb_pw,axis=1,keepdims=True)+1e-9)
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
print(f"[统一P_weight空间整前向] {ok}/{len(tests)} (朴素集成2/8,hand-written6/8)",flush=True)