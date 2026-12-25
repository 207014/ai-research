# GDN混合律life原生编译:M=Vq@Vk.T SVD分解→life wq/wk(wq@wk.T=M_top保混合),GDN保真测试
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
torch.manual_seed(0)
lv=BPEVocab.from_file(r"D:\研究\life\vocab\bpe_32k\vocab.json")
W=r"C:\权重研究\psi_compiler_real\qwen4_35b_tensors"; ADIR=r"C:\权重研究\reverse_35b\activations"
qkv=np.load(f"{W}/blk_0_attn_qkv_gate_weight.npy").astype(np.float64)
q35=qkv[0:2048]; k35=qkv[2048:4096]; v35=qkv[4096:8192]
ba=np.load(f"{W}/blk_0_ssm_beta_alpha_weight.npy").astype(np.float64)
a35=np.load(f"{W}/blk_0_ssm_a.npy").astype(np.float64)
conv35=np.load(f"{W}/blk_0_ssm_conv1d_weight.npy").astype(np.float64)
out35=np.load(f"{W}/blk_0_ssm_out_weight.npy").astype(np.float64)
Pstr=np.load(r"C:\权重研究\transfer_35b_9b\procrustes_P_str.npy").astype(np.float64)
def ld(nm):
    fs=glob.glob(f"{ADIR}/*_{nm}_0.f32") or glob.glob(f"{ADIR}/*_{nm}.f32")
    return np.fromfile(fs[0],dtype=np.float32).astype(np.float64) if fs else None
emb35=ld("model_input_embed"); gdnout=ld("linear_attn_out")
Uq,Sq,Vq=np.linalg.svd(q35,full_matrices=False); Uk,Sk,Vk=np.linalg.svd(k35,full_matrices=False)
M=Vq@Vk.T; Mlife=Pstr@M@Pstr.T
Um,Sm,Vm=np.linalg.svd(Mlife,full_matrices=False)
sq=np.sqrt(Sm.clip(1e-9))
wq_mix=Um*sq; wk_mix=Vm*sq  # (512,512) wq@wk.T=Mlife保混合
d=512; HD=512
emb=np.load(r"C:\权重研究\transfer_35b_9b\life_emb_str.npy").astype(np.float64)
E=np.zeros((lv.size,d)); E[:,0:128]=emb[:,:128]*2.0
cfg=Config(vocab_size=lv.size,d=d,heads=1,dk=HD,dv=HD,ffn=512,card_dim=512,chunk=8,window_max=128,
           pkm_layers=(),pkm_sub=64,pkm_heads=1,pkm_k=1,pkm_dq=128,n_sink=1)
m=LifeModel(cfg,lv.end_ids).eval().float().to(DEV)
m.emb.weight.data=torch.tensor(E,dtype=DT,device=DEV)
g=m.blocks[0].mix
g.wq.weight.data=torch.tensor(wq_mix,dtype=DT,device=DEV)
g.wk.weight.data=torch.tensor(wk_mix,dtype=DT,device=DEV)
_,_,Vvt=np.linalg.svd(v35.T,full_matrices=False); Poutv=Vvt[:512]
g.wv.weight.data=torch.tensor(Poutv@v35@Pstr.T,dtype=DT,device=DEV)*0.3
C=g.conv.weight.shape[0]; kk=g.conv.weight.shape[2]; cw=torch.zeros(C,1,kk,dtype=DT,device=DEV)
ck=conv35.mean(0); ck=ck/(np.abs(ck).max()+1e-9)
for j in range(min(kk,4)): cw[:,0,j]=float(ck[j])
g.conv.weight.data=cw
g.wb.weight.data.zero_(); g.wb.bias=torch.nn.Parameter(torch.full((1,),1.0,dtype=DT,device=DEV))
g.wa.weight.data.zero_(); g.A_log.data=torch.full((1,),-2.0,dtype=DT,device=DEV)
g.wg.weight.data=torch.eye(d,HD,dtype=DT,device=DEV)
g.wo.weight.data=torch.eye(d,HD,dtype=DT,device=DEV)*0.3
if emb35 is not None and gdnout is not None:
    X=emb35.reshape(-1,2048); GO=gdnout.reshape(-1,2048); n=min(len(X),len(GO)); X=X[:n]; GO=GO[:n]
    xl=torch.tensor((X@Pstr.T).reshape(1,n,d),dtype=DT,device=DEV)
    st=g.init_state(1,device=DEV,dtype=DT)
    with torch.no_grad(): out,_=g(xl,st,impl="recurrent")
    ol=out[0].cpu().numpy().astype(np.float64); target=GO@Pstr.T
    cs=[float(ol[i]@target[i]/(np.linalg.norm(ol[i])*np.linalg.norm(target[i])+1e-9)) for i in range(n)]
    print(f"[GDN混合律编译保真] {n}token cos均值{np.mean(cs):.4f} 最小{np.min(cs):.4f}",flush=True)
    print(f"M_top512能量占比{np.sum(Sm[:512]**2)/np.sum(Sm**2)*100:.1f}%",flush=True)