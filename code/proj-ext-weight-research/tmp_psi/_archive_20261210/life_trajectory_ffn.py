# 整前向轨迹FFN编译:life 8 FFN块写律产出8组增量(gate残差键/down增量值),验增量保真
import sys, numpy as np, torch
sys.path.insert(0,r"D:\研究\life")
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
T=r"C:\权重研究\transfer_35b_9b"
d=np.load(f"{T}/trajectory_35b.npz"); traj=d["traj"]; inc=d["inc"]  # (39,27,512),(8,27,512)
print(f"轨迹{traj.shape} 增量{inc.shape}",flush=True)
cfg=Config(vocab_size=lv.size,d=512,heads=1,dk=512,dv=512,ffn=27,card_dim=512,chunk=8,window_max=128,
           pkm_layers=(),pkm_sub=64,pkm_heads=1,pkm_k=1,pkm_dq=128,n_sink=1)
m=LifeModel(cfg,lv.end_ids).eval().float().to(DEV)
m.fnorm.weight.data=torch.ones(512,dtype=DT,device=DEV)
for blk in m.blocks:
    if hasattr(blk.ffn,'w3'): blk.ffn.w3.weight.data.zero_()
for li in [0,1,2,4,6]:
    g=m.blocks[li].mix; g.wo.weight.data.zero_()
for li in [3,7]:
    sw=m.blocks[li].mix; sw.wq.weight.data.zero_(); sw.wk.weight.data.zero_(); sw.wv.weight.data.zero_(); sw.wo.weight.data.zero_()
    sw.sink_k.data.zero_(); sw.sink_v.data.zero_()
groups=np.array_split(np.arange(len(traj)),8)
def cos(a,b):
    return np.mean([float(a[t]@b[t]/(np.linalg.norm(a[t])*np.linalg.norm(b[t])+1e-9)) for t in range(len(a))])
# 每FFN块编译产出inc[j]:输入residual_in=traj[group_start],gate键=residual_in,down值=inc[j]
for j in range(8):
    li=j  # life块j
    ffn=m.blocks[li].ffn
    rin=traj[groups[j][0]]  # (27,512)
    target=inc[j]  # (27,512)
    rin_n=rin/(np.linalg.norm(rin,axis=1,keepdims=True)+1e-9)
    h=27
    gateL=rin_n.copy(); upL=rin_n.copy()  # (27,512)
    ffn.w1.weight.data=torch.tensor(gateL,dtype=DT,device=DEV)
    ffn.w2.weight.data=torch.tensor(upL,dtype=DT,device=DEV)
    m.blocks[li].n2.weight.data=torch.ones(512,dtype=DT,device=DEV)
    x=torch.tensor(rin[None],dtype=DT,device=DEV)
    # 联合pinv写律解SwiGLU键blend:H=SwiGLU键响应,down=target.T@pinv(H.T)
    G=rin@gateL.T; U=rin@upL.T; H=(G/(1+np.exp(-G)))*U  # (27,27)SwiGLU响应
    downL=target.T@np.linalg.pinv(H.T)  # (512,27)联合pinv精确解
    ffn.w3.weight.data=torch.tensor(downL,dtype=DT,device=DEV)
    with torch.no_grad(): y0=ffn(m.blocks[li].n2(x))
    n0=np.linalg.norm(y0[0].cpu().numpy()); nt=np.linalg.norm(target)
    scale=nt/(n0+1e-9)
    ffn.w3.weight.data=torch.tensor(downL*scale,dtype=DT,device=DEV)
    with torch.no_grad(): y=ffn(m.blocks[li].n2(x))
    yout=y[0].cpu().numpy().astype(np.float64)
    print(f"life块{j} FFN联合pinv cos{cos(yout,target):.4f} norm比{np.linalg.norm(yout)/nt:.3f}",flush=True)
print("整前向轨迹FFN编译:8块增量保真验毕",flush=True)