# 多专家切换码写life FFN泛化验证:8真实L39专家各流形对齐投影写life,测cos+行为token普适性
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
O=np.load(f"{W}/output_weight.npy").astype(np.float64)
def silu(g): return np.maximum(g,0)*(1/(1+np.exp(-g)))
real=[]
for f in sorted(glob.glob(f"{A}/*_l_last_39.f32")):
    a=np.fromfile(f,dtype=np.float32)
    if a.size==8192: real.append(a.reshape(4,2048).astype(np.float64))
real=np.vstack(real)
_,_,Vr=np.linalg.svd(real,full_matrices=False); rb=Vr[:12]  # 未中心化含均值12维
ffn=m.blocks[5].ffn
print("专家 | life真前向cos均值/最小 | 行为token匹配")
allcos=[]; alltok=0; alln=0
for e in [244,235,148,222,141,17,229,98]:
    g=gate[e]; u=up[e]; dd=down[e]
    gu=np.vstack([g,u]); gu_orth=gu-(gu@rb.T)@rb; _,_,Vgo=np.linalg.svd(gu_orth,full_matrices=False)
    Pin=np.vstack([rb,Vgo[:500]]); Ud,_,_=np.linalg.svd(dd,full_matrices=False); Pout=Ud[:,:512].T
    ffn.w1.weight.data=torch.tensor(g@Pin.T,dtype=DT,device=DEV)
    ffn.w2.weight.data=torch.tensor(u@Pin.T,dtype=DT,device=DEV)
    ffn.w3.weight.data=torch.tensor(Pout@dd,dtype=DT,device=DEV)
    cos=[]; tm=0
    with torch.no_grad():
        for x in real:
            xl=torch.tensor((Pin@x).reshape(1,1,d),dtype=DT,device=DEV)
            yl=ffn(xl)[0,0].cpu().numpy().astype(np.float64)
            yb=Pout.T@yl; full=dd@(silu(g@x)*(u@x))
            cos.append(float(full@yb/(np.linalg.norm(full)*np.linalg.norm(yb)+1e-9)))
            tm+=(int(np.argmax(O@yb))==int(np.argmax(O@full)))
    allcos+=cos; alltok+=tm; alln+=len(real)
    print(f"{e:3d} | {np.mean(cos):.4f}/{np.min(cos):.4f} | {tm}/{len(real)}={tm/len(real)*100:.0f}%",flush=True)
print(f"[8专家泛化] 总cos均值{np.mean(allcos):.4f} 总行为token{alltok}/{alln}={alltok/alln*100:.0f}%",flush=True)