# 专家切换码实际写life SwiGLU FFN验行为:流形对齐投影w1/w2/w3,真life模块前向cos+unembed token匹配
import sys, numpy as np, torch, glob
sys.path.insert(0, r"D:\研究\life")
import torch_directml
from life.model.vocab import BPEVocab
from life.model.config import Config
from life.model.model import LifeModel
DEV=torch_directml.device(); DT=torch.float32
torch.set_default_device(DEV)
_orig_eye=torch.eye
def _eye_cpu(*a,**k):
    k['device']='cpu'; return _orig_eye(*a,**k).to(DEV)
torch.eye=_eye_cpu
W=r"C:\权重研究\psi_compiler_real\qwen4_35b_tensors"; A=r"C:\权重研究\reverse_35b\activations"
lv=BPEVocab.from_file(r"D:\研究\life\vocab\bpe_32k\vocab.json")
d=512
cfg=Config(vocab_size=lv.size,d=d,heads=1,dk=512,dv=512,ffn=512,card_dim=512,chunk=8,window_max=128,
           pkm_layers=(),pkm_sub=64,pkm_heads=1,pkm_k=1,pkm_dq=128,n_sink=1)
m=LifeModel(cfg,lv.end_ids).eval().float().to(DEV)
down=np.load(f"{W}/blk_39_ffn_down_exps_weight.npy").astype(np.float64)
gate=np.load(f"{W}/blk_39_ffn_gate_exps_weight.npy").astype(np.float64)
up=np.load(f"{W}/blk_39_ffn_up_exps_weight.npy").astype(np.float64)
O=np.load(f"{W}/output_weight.npy").astype(np.float64)  # (vocab,2048) unembed
def silu(g): return np.maximum(g,0)*(1/(1+np.exp(-g)))
real=[]
for f in sorted(glob.glob(f"{A}/*_l_last_39.f32")):
    a=np.fromfile(f,dtype=np.float32)
    if a.size==8192: real.append(a.reshape(4,2048).astype(np.float64))
real=np.vstack(real)
rc=real-real.mean(0); _,_,Vr=np.linalg.svd(rc,full_matrices=False); rb=Vr[:6]
e=235; g=gate[e]; u=up[e]; dd=down[e]
gu=np.vstack([g,u]); gu_orth=gu-(gu@rb.T)@rb; _,_,Vgo=np.linalg.svd(gu_orth,full_matrices=False)
Pin=np.vstack([rb,Vgo[:506]]); Ud,_,_=np.linalg.svd(dd,full_matrices=False); Pout=Ud[:,:512].T
# 写life FFN blocks[5]: w1=gate w2=up w3=down
ffn=m.blocks[5].ffn
ffn.w1.weight.data=torch.tensor(g@Pin.T,dtype=DT,device=DEV)
ffn.w2.weight.data=torch.tensor(u@Pin.T,dtype=DT,device=DEV)
ffn.w3.weight.data=torch.tensor(Pout@dd,dtype=DT,device=DEV)
cos=[]; tok_match=0
with torch.no_grad():
    for x in real:
        xl=torch.tensor((Pin@x).reshape(1,1,d),dtype=DT,device=DEV)
        yl=ffn(xl)[0,0].cpu().numpy().astype(np.float64)  # 真life FFN前向
        yb=Pout.T@yl; full=dd@(silu(g@x)*(u@x))
        cos.append(float(full@yb/(np.linalg.norm(full)*np.linalg.norm(yb)+1e-9)))
        t_life=int(np.argmax(O@yb)); t_full=int(np.argmax(O@full)); tok_match+=(t_life==t_full)
print(f"[专家235写life FFN真前向] 真实残差{len(real)}个 cos均值{np.mean(cos):.4f}最小{np.min(cos):.4f}",flush=True)
print(f"[行为token匹配] {tok_match}/{len(real)}={tok_match/len(real)*100:.0f}% (life FFN输出unembed top1 vs 专家完整输出)",flush=True)