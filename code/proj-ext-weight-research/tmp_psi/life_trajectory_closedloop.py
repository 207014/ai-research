# 闭环轨迹编译:逐块捕获life实际残差,FFN键拟life残差target=traj目标-life残差,联合pinv迭代8块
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
E=np.zeros((lv.size,512)); E[:27]=traj[0]; m.emb.weight.data=torch.tensor(E,dtype=DT,device=DEV)
for li in [0,1,2,4,6]:
    g=m.blocks[li].mix; g.wo.weight.data.zero_()
for li in [3,7]:
    sw=m.blocks[li].mix; sw.wq.weight.data.zero_(); sw.wk.weight.data.zero_(); sw.wv.weight.data.zero_(); sw.wo.weight.data.zero_()
    sw.sink_k.data.zero_(); sw.sink_v.data.zero_()
for blk in m.blocks:
    if hasattr(blk.ffn,'w3'): blk.ffn.w3.weight.data.zero_()
groups=np.array_split(np.arange(len(traj)),8)
ids=torch.tensor([list(range(27))],device=DEV)
def run_capture(stop_j):
    # 跑life前向到块stop_j输入,捕获残差
    cap={}
    hooks=[]
    for j in range(stop_j+1):
        blk=m.blocks[j]
        def mk(j,blk):
            orig=blk.forward
            def hook(x,st,pos=None,window=None,plan=None,kv=None,qadd=None):
                if j==stop_j: cap['x']=x.detach().clone()
                return orig(x,st,pos,window,plan,kv,qadd)
            return hook
        blk.forward=mk(j,blk); hooks.append((blk,blk.forward))
    lib=TorchLibrary(card_dim=512,dtype=DT,device=DEV); ctx=m.new_ctx(1,[lib],identity=[[]])
    with torch.no_grad(): m(ids,ctx,window=128)
    return cap.get('x')
# 闭环逐块编译
for j in range(8):
    xj=run_capture(j)  # life块j输入残差
    if xj is None: print(f"块{j}捕获失败"); continue
    rin=xj[0].cpu().numpy().astype(np.float64)  # (27,512)life实际残差
    target_res=traj[groups[j][-1]]  # 35B目标残差
    delta=target_res-rin  # 纠正量
    rin_n=rin/(np.linalg.norm(rin,axis=1,keepdims=True)+1e-9)
    ffn=m.blocks[j].ffn
    ffn.w1.weight.data=torch.tensor(rin_n,dtype=DT,device=DEV); ffn.w2.weight.data=torch.tensor(rin_n,dtype=DT,device=DEV)
    m.blocks[j].n2.weight.data=torch.ones(512,dtype=DT,device=DEV)
    G=rin@rin_n.T; U=G.copy(); H=(G/(1+np.exp(-G)))*U
    downL=delta.T@np.linalg.pinv(H.T)
    ffn.w3.weight.data=torch.tensor(downL,dtype=DT,device=DEV)
    # 尺度校准:测output norm缩放到delta norm
    xtest=torch.tensor(rin[None],dtype=DT,device=DEV)
    with torch.no_grad(): y0=ffn(m.blocks[j].n2(xtest))
    scale=np.linalg.norm(delta)/(np.linalg.norm(y0[0].cpu().numpy())+1e-9)
    ffn.w3.weight.data=torch.tensor(downL*scale,dtype=DT,device=DEV)
# 最终全前向
lib=TorchLibrary(card_dim=512,dtype=DT,device=DEV); ctx=m.new_ctx(1,[lib],identity=[[]])
with torch.no_grad(): o=m(ids,ctx,window=128)
hh=o["h"][0].cpu().numpy().astype(np.float64)
tf=traj[groups[-1][-1]]
def cos(a,b): return np.mean([float(a[t]@b[t]/(np.linalg.norm(a[t])*np.linalg.norm(b[t])+1e-9)) for t in range(len(a))])
print(f"[闭环轨迹编译] life最终残差vs35B最终 cos{cos(hh,tf):.4f} norm比{np.linalg.norm(hh)/np.linalg.norm(tf):.3f} (开环0.864)",flush=True)