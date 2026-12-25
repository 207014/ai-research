# 注意力跨token上下文配套泛化:batch轨迹FFN+归纳头注意力(跨token内容匹配),测long2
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
for li in [0,1,2,4,6]:
    g=m.blocks[li].mix; g.wo.weight.data.zero_()
# 归纳头注意力block7(跨token内容匹配):wq[A,A]=eye,wk[A,B]=eye,wv[A,A]=eye,wo[A,A]=eye
A=slice(0,128); B=slice(128,256); HD=512; F=50.0*np.sqrt(HD)
sw7=m.blocks[7].mix
WQ7=np.zeros((HD,512)); WK7=np.zeros((HD,512)); WV7=np.zeros((HD,512)); WO7=np.zeros((512,HD))
WQ7[A,A]=np.eye(128); WK7[A,B]=np.eye(128); WV7[A,A]=np.eye(128); WO7[A,A]=np.eye(128)
sw7.wq.weight.data=torch.tensor(WQ7*F,dtype=DT,device=DEV); sw7.wk.weight.data=torch.tensor(WK7*F,dtype=DT,device=DEV)
sw7.wv.weight.data=torch.tensor(WV7,dtype=DT,device=DEV); sw7.wo.weight.data=torch.tensor(WO7*0.024,dtype=DT,device=DEV)
sw7.sink_k.data.zero_(); sw7.sink_v.data.zero_(); m.blocks[7].n1.weight.data[0:256]=4.0; m.blocks[7].n1.weight.data[256:512]=0.0
sw3=m.blocks[3].mix; sw3.wq.weight.data.zero_(); sw3.wk.weight.data.zero_(); sw3.wv.weight.data.zero_(); sw3.wo.weight.data.zero_()
sw3.sink_k.data.zero_(); sw3.sink_v.data.zero_()
for blk in m.blocks:
    if hasattr(blk.ffn,'w3'): blk.ffn.w3.weight.data.zero_()
g3=np.array_split(np.arange(len(traj3)),8); g4=np.array_split(np.arange(len(traj4)),8)
for j in range(8):
    ffn=m.blocks[j].ffn
    rin=np.vstack([traj3[g3[j][0]],traj4[g4[j][0]]])
    target=np.vstack([traj3[g3[j][-1]]-traj3[g3[j][0]],traj4[g4[j][-1]]-traj4[g4[j][0]]])
    rin_n=rin/(np.linalg.norm(rin,axis=1,keepdims=True)+1e-9)
    ffn.w1.weight.data=torch.tensor(rin_n,dtype=DT,device=DEV); ffn.w2.weight.data=torch.tensor(rin_n,dtype=DT,device=DEV)
    m.blocks[j].n2.weight.data=torch.ones(512,dtype=DT,device=DEV)
    G=rin@rin_n.T; H=(G/(1+np.exp(-G)))*G
    downL=target.T@np.linalg.pinv(H.T)
    ffn.w3.weight.data=torch.tensor(downL,dtype=DT,device=DEV)
    x=torch.tensor(rin[None],dtype=DT,device=DEV)
    with torch.no_grad(): y0=ffn(m.blocks[j].n2(x))
    scale=np.linalg.norm(target)/(np.linalg.norm(y0[0].cpu().numpy())+1e-9)
    ffn.w3.weight.data=torch.tensor(downL*scale,dtype=DT,device=DEV)
E[:T2]=traj2[0]; m.emb.weight.data=torch.tensor(E,dtype=DT,device=DEV)
lib=TorchLibrary(card_dim=512,dtype=DT,device=DEV); ctx=m.new_ctx(1,[lib],identity=[[]])
with torch.no_grad(): o=m(torch.tensor([list(range(T2))],device=DEV),ctx,window=128)
hh=o["h"][0].cpu().numpy().astype(np.float64); tf=traj2[-1]
def cos(a,b): return np.mean([float(a[t]@b[t]/(np.linalg.norm(a[t])*np.linalg.norm(b[t])+1e-9)) for t in range(len(a))])
print(f"[归纳头注意力+batch FFN泛化] long2 cos{cos(hh,tf):.4f} norm比{np.linalg.norm(hh)/np.linalg.norm(tf):.3f} (FFN-only0.5934)",flush=True)