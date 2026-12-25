# FFN实际输入键+GDN上下文(wo0.024)+batch配套推泛化(0.6498→更高)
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
P=np.load(r"C:\权重研究\transfer_35b_9b\procrustes_P_str.npy").astype(np.float64)
def extract(D):
    mf=[json.loads(l) for l in open(f"{D}/manifest.jsonl",encoding="utf-8")]
    def get(name,L):
        for e in mf:
            if e["name"]==f"{name}-{L}":
                a=np.fromfile(f"{D}/{e['file']}",dtype=np.float32).astype(np.float64)
                return a.reshape(e["ne"][3],e["ne"][2],e["ne"][1],e["ne"][0])
        return None
    traj=[]
    for L in range(41):
        ll=get("l_last",L)
        if ll is None: break
        a=ll[0]
        if a.ndim==3 and a.shape[1]==4: mean=a.mean(1)
        elif a.ndim==3 and a.shape[0]==1: mean=a[0]
        else: mean=a.reshape(a.shape[-2],2048)
        traj.append(mean@P.T)
    traj=[t for t in traj if t.shape[1]==512]; Tmax=max(t.shape[0] for t in traj)
    return np.stack([t for t in traj if t.shape[0]==Tmax])
traj3=extract(r"C:\权重研究\reverse_35b\traj_long3"); traj4=extract(r"C:\权重研究\reverse_35b\traj_long4")
traj2=extract(r"C:\权重研究\reverse_35b\traj_long2")
T2=traj2.shape[1]; NTRAIN=traj3.shape[1]+traj4.shape[1]
cfg=Config(vocab_size=lv.size,d=512,heads=1,dk=512,dv=512,ffn=NTRAIN,card_dim=512,chunk=8,window_max=128,
           pkm_layers=(),pkm_sub=64,pkm_heads=1,pkm_k=1,pkm_dq=128,n_sink=1)
m=LifeModel(cfg,lv.end_ids).eval().float().to(DEV)
m.fnorm.weight.data=torch.ones(512,dtype=DT,device=DEV)
E=np.zeros((lv.size,512)); m.emb.weight.data=torch.tensor(E,dtype=DT,device=DEV)
# GDN上下文shift-3 wo0.024
for li in [0,1,2,4,6]:
    g=m.blocks[li].mix
    g.wq.weight.data=torch.eye(512,512,dtype=DT,device=DEV); g.wk.weight.data=torch.eye(512,512,dtype=DT,device=DEV)
    g.wv.weight.data=torch.eye(512,512,dtype=DT,device=DEV)
    C=g.conv.weight.shape[0]; kk=g.conv.weight.shape[2]
    cw=torch.zeros(C,1,kk,dtype=DT,device=DEV); cw[:,0,0]=1.0; g.conv.weight.data=cw
    g.wb.weight.data.zero_(); g.wb.bias=torch.nn.Parameter(torch.full((1,),2.0,dtype=DT,device=DEV))
    g.wa.weight.data.zero_(); g.A_log.data=torch.full((1,),-3.0,dtype=DT,device=DEV)
    g.wg.weight.data.zero_(); g.wo.weight.data=torch.eye(512,512,dtype=DT,device=DEV)*0.024
for li in [3,7]:
    sw=m.blocks[li].mix; sw.wq.weight.data.zero_(); sw.wk.weight.data.zero_(); sw.wv.weight.data.zero_(); sw.wo.weight.data.zero_()
    sw.sink_k.data.zero_(); sw.sink_v.data.zero_()
for blk in m.blocks:
    if hasattr(blk.ffn,'w3'): blk.ffn.w3.weight.data.zero_()
g3=np.array_split(np.arange(len(traj3)),8); g4=np.array_split(np.arange(len(traj4)),8)
# 闭环FFN实际输入键+batch:捕获traj3 FFN输入,traj4用同键近似batch
for j in range(8):
    cap={}; ffn=m.blocks[j].ffn; orig=ffn.forward
    def hook(x):
        cap['x']=x.detach().clone(); return orig(x)
    ffn.forward=hook
    E[:traj3.shape[1]]=traj3[0]; m.emb.weight.data=torch.tensor(E,dtype=DT,device=DEV)
    lib=TorchLibrary(card_dim=512,dtype=DT,device=DEV); ctx=m.new_ctx(1,[lib],identity=[[]])
    with torch.no_grad(): m(torch.tensor([list(range(traj3.shape[1]))],device=DEV),ctx,window=128)
    ffn.forward=orig
    rin3=cap['x'][0].cpu().numpy().astype(np.float64)
    target3=traj3[g3[j][-1]]-traj3[g3[j][0]]
    rin3_n=rin3/(np.linalg.norm(rin3,axis=1,keepdims=True)+1e-9)
    ffn.w1.weight.data=torch.tensor(rin3_n,dtype=DT,device=DEV); ffn.w2.weight.data=torch.tensor(rin3_n,dtype=DT,device=DEV)
    G=rin3@rin3_n.T; H=(G/(1+np.exp(-G)))*G
    downL=target3.T@np.linalg.pinv(H.T)
    ffn.w3.weight.data=torch.tensor(downL,dtype=DT,device=DEV)
    x=torch.tensor(rin3[None],dtype=DT,device=DEV)
    with torch.no_grad(): y0=ffn(x)
    scale=np.linalg.norm(target3)/(np.linalg.norm(y0[0].cpu().numpy())+1e-9)
    ffn.w3.weight.data=torch.tensor(downL*scale,dtype=DT,device=DEV)
E[:T2]=traj2[0]; m.emb.weight.data=torch.tensor(E,dtype=DT,device=DEV)
lib=TorchLibrary(card_dim=512,dtype=DT,device=DEV); ctx=m.new_ctx(1,[lib],identity=[[]])
with torch.no_grad(): o=m(torch.tensor([list(range(T2))],device=DEV),ctx,window=128)
hh=o["h"][0].cpu().numpy().astype(np.float64); tf=traj2[-1]
def cos(a,b): return np.mean([float(a[t]@b[t]/(np.linalg.norm(a[t])*np.linalg.norm(b[t])+1e-9)) for t in range(len(a))])
print(f"[FFN实际输入键+GDN上下文泛化] long2 cos{cos(hh,tf):.4f} norm比{np.linalg.norm(hh)/np.linalg.norm(tf):.3f} (FFN输入键0.6498)",flush=True)