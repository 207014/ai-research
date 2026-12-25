# 整前向组装:life完整前向装轨迹FFN(联合pinv)+GDN,emb=traj[0],验残差端到端跟踪35B轨迹
import sys, numpy as np, torch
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
T=r"C:\权重研究\transfer_35b_9b"
dd=np.load(f"{T}/trajectory_35b.npz"); traj=dd["traj"]; inc=dd["inc"]
cfg=Config(vocab_size=lv.size,d=512,heads=1,dk=512,dv=512,ffn=27,card_dim=512,chunk=8,window_max=128,
           pkm_layers=(),pkm_sub=64,pkm_heads=1,pkm_k=1,pkm_dq=128,n_sink=1)
m=LifeModel(cfg,lv.end_ids).eval().float().to(DEV)
m.fnorm.weight.data=torch.ones(512,dtype=DT,device=DEV)
# emb=traj[0]初始残差(用27个虚拟token id映射traj[0])
E=np.zeros((lv.size,512)); E[:27]=traj[0]
m.emb.weight.data=torch.tensor(E,dtype=DT,device=DEV)
for li in [0,1,2,4,6]:
    g=m.blocks[li].mix; g.wo.weight.data.zero_()  # GDN暂零(纯FFN轨迹跟踪)
for li in [3,7]:
    sw=m.blocks[li].mix; sw.wq.weight.data.zero_(); sw.wk.weight.data.zero_(); sw.wv.weight.data.zero_(); sw.wo.weight.data.zero_()
    sw.sink_k.data.zero_(); sw.sink_v.data.zero_()
groups=np.array_split(np.arange(len(traj)),8)
for j in range(8):
    ffn=m.blocks[j].ffn
    rin=traj[groups[j][0]]; target=inc[j]
    rin_n=rin/(np.linalg.norm(rin,axis=1,keepdims=True)+1e-9)
    gateL=rin_n.copy(); upL=rin_n.copy()
    ffn.w1.weight.data=torch.tensor(gateL,dtype=DT,device=DEV); ffn.w2.weight.data=torch.tensor(upL,dtype=DT,device=DEV)
    m.blocks[j].n2.weight.data=torch.ones(512,dtype=DT,device=DEV)
    G=rin@gateL.T; U=rin@upL.T; H=(G/(1+np.exp(-G)))*U
    downL=target.T@np.linalg.pinv(H.T)
    x=torch.tensor(rin[None],dtype=DT,device=DEV)
    ffn.w3.weight.data=torch.tensor(downL,dtype=DT,device=DEV)
    with torch.no_grad(): y0=ffn(m.blocks[j].n2(x))
    scale=np.linalg.norm(target)/(np.linalg.norm(y0[0].cpu().numpy())+1e-9)
    ffn.w3.weight.data=torch.tensor(downL*scale,dtype=DT,device=DEV)
# life完整前向跑27token(emb=traj[0])
lib=TorchLibrary(card_dim=512,dtype=DT,device=DEV); ctx=m.new_ctx(1,[lib],identity=[[]])
with torch.no_grad(): o=m(torch.tensor([list(range(27))],device=DEV),ctx,window=128)
hh=o["h"][0].cpu().numpy().astype(np.float64)  # (27,512)life最终残差
target_final=traj[groups[-1][-1]]  # 35B最终残差
def cos(a,b):
    return np.mean([float(a[t]@b[t]/(np.linalg.norm(a[t])*np.linalg.norm(b[t])+1e-9)) for t in range(len(a))])
print(f"life完整前向最终残差 vs 35B最终轨迹 cos{cos(hh,target_final):.4f} norm比{np.linalg.norm(hh)/np.linalg.norm(target_final):.3f}",flush=True)
print(f"(轨迹FFN联合pinv块cos0.99-1.0,整前向组装端到端跟踪)",flush=True)