# 隔离GDN程序转移保真:life GDN全程序权重投影,喂P@35B输入,对比life输出vs P@35B GDN输出(dump)
import sys, numpy as np, torch, glob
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
print("emb35",None if emb35 is None else emb35.shape,"gdnout",None if gdnout is None else gdnout.shape)
d=512; HD=512
emb=np.load(r"C:\权重研究\transfer_35b_9b\life_emb_str.npy").astype(np.float64)
E=np.zeros((lv.size,d)); E[:,0:128]=emb[:,:128]*2.0
cfg=Config(vocab_size=lv.size,d=d,heads=1,dk=HD,dv=HD,ffn=512,card_dim=512,chunk=8,window_max=128,
           pkm_layers=(),pkm_sub=64,pkm_heads=1,pkm_k=1,pkm_dq=128,n_sink=1)
m=LifeModel(cfg,lv.end_ids).eval().float().to(DEV)
m.emb.weight.data=torch.tensor(E,dtype=DT,device=DEV)
gist=np.vstack([q35,k35,v35]); _,_,Vin=np.linalg.svd(gist,full_matrices=False); Pin=Vin[:512]
gost=np.vstack([q35.T,k35.T]); _,_,Vout=np.linalg.svd(gost,full_matrices=False); Pout=Vout[:512]
_,_,Voutv=np.linalg.svd(v35.T,full_matrices=False); Poutv=Voutv[:512]
g=m.blocks[0].mix
g.wq.weight.data=torch.tensor(Pout@q35@Pin.T,dtype=DT,device=DEV)
g.wk.weight.data=torch.tensor(Pout@k35@Pin.T,dtype=DT,device=DEV)
g.wv.weight.data=torch.tensor(Poutv@v35@Pin.T,dtype=DT,device=DEV)
C=g.conv.weight.shape[0]; kk=g.conv.weight.shape[2]; cw=torch.zeros(C,1,kk,dtype=DT,device=DEV)
ck=conv35.mean(0); ck=ck/(np.abs(ck).max()+1e-9)
for j in range(min(kk,4)): cw[:,0,j]=float(ck[j])
g.conv.weight.data=cw
g.wb.weight.data=torch.tensor((Pout@ba[:32].T).mean(1).reshape(1,d),dtype=DT,device=DEV); g.wb.bias=torch.nn.Parameter(torch.zeros(1,dtype=DT,device=DEV))
g.wa.weight.data.zero_(); g.A_log.data=torch.full((1,),float(np.log(np.exp(-a35.mean()).clip(1e-3,10))),dtype=DT,device=DEV)
g.wg.weight.data=torch.eye(d,HD,dtype=DT,device=DEV)
g.wo.weight.data=torch.tensor(Pout@out35@Poutv.T,dtype=DT,device=DEV)
# 喂P@35B emb输入,life GDN输出 vs P@35B GDN输出
if emb35 is not None and gdnout is not None:
    X=emb35.reshape(-1,2048); GO=gdnout.reshape(-1,2048)
    n=min(len(X),len(GO)); X=X[:n]; GO=GO[:n]
    xl=torch.tensor((X@Pin.T).reshape(1,n,d),dtype=DT,device=DEV)
    st=g.init_state(1,device=DEV,dtype=DT)
    with torch.no_grad(): out,_=g(xl,st,impl="recurrent")
    ol=out[0].cpu().numpy().astype(np.float64)
    target=GO@Pout.T
    cs=[float(ol[i]@target[i]/(np.linalg.norm(ol[i])*np.linalg.norm(target[i])+1e-9)) for i in range(n)]
    print(f"[GDN程序转移保真] {n}token cos均值{np.mean(cs):.4f} 最小{np.min(cs):.4f}",flush=True)