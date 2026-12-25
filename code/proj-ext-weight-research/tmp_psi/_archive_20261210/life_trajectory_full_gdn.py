# 完整GDN程序非线性编译life空间(Wa softplus_inv/Wb logit/Wz input-dependent)+batch FFN泛化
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
T=r"C:\权重研究\transfer_35b_9b"; W=r"C:\权重研究\psi_compiler_real\qwen4_35b_tensors"
P=np.load(f"{T}/procrustes_P_str.npy").astype(np.float64)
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
def loaddir(D):
    mf=[json.loads(l) for l in open(f"{D}/manifest.jsonl",encoding="utf-8")]
    def get(name,L=0):
        for e in mf:
            if e["name"]==f"{name}-{L}":
                a=np.fromfile(f"{D}/{e['file']}",dtype=np.float32).astype(np.float64)
                return a.reshape(e["ne"][3],e["ne"][2],e["ne"][1],e["ne"][0])
        return None
    return get
ga=loaddir(r"C:\权重研究\reverse_35b\activations_long3")
def softplus_inv(y): return np.log(np.exp(np.clip(y,-20,20))-1+1e-9)
def logit(p): return np.log(np.clip(p,1e-6,1-1e-6)/(1-np.clip(p,1e-6,1-1e-6)))
T2=traj2.shape[1]; NTRAIN=traj3.shape[1]+traj4.shape[1]
cfg=Config(vocab_size=lv.size,d=512,heads=32,dk=128,dv=128,ffn=NTRAIN,card_dim=512,chunk=8,window_max=128,
           pkm_layers=(),pkm_sub=64,pkm_heads=1,pkm_k=1,pkm_dq=128,n_sink=1)
m=LifeModel(cfg,lv.end_ids).eval().float().to(DEV)
m.fnorm.weight.data=torch.ones(512,dtype=DT,device=DEV)
E=np.zeros((lv.size,512)); m.emb.weight.data=torch.tensor(E,dtype=DT,device=DEV)
ssm_out=np.load(f"{W}/blk_0_ssm_out_weight.npy").astype(np.float64)
for li in [0,1,2,4,6]:
    g=m.blocks[li].mix
    q=ga("q_conv_predelta",li); k=ga("k_conv_predelta",li); v=ga("v_conv_predelta",li)
    gate=ga("gate",li); beta=ga("beta_sigmoid",li); z=ga("z",li)
    if q is None or gate is None: continue
    q=q[0]; k=k[0]; v=v[0]; Tq=q.shape[0]
    gate=gate[0,0][:Tq]; beta=beta[0,:,:,0][:Tq]; z=z[0,0].reshape(-1,32,128)[:Tq].reshape(Tq,-1)
    rin=traj3[li][:Tq]; pinv=np.linalg.pinv(rin.T)
    Wq=q.reshape(Tq,-1).T@pinv; Wk=k.reshape(Tq,-1).T@pinv; Wv=v.reshape(Tq,-1).T@pinv
    Wq32=np.vstack([Wq[(h%16)*128:(h%16+1)*128] for h in range(32)])
    Wk32=np.vstack([Wk[(h%16)*128:(h%16+1)*128] for h in range(32)])
    g.wq.weight.data=torch.tensor(Wq32,dtype=DT,device=DEV); g.wk.weight.data=torch.tensor(Wk32,dtype=DT,device=DEV)
    g.wv.weight.data=torch.tensor(Wv,dtype=DT,device=DEV)
    C=g.conv.weight.shape[0]; kk=g.conv.weight.shape[2]
    cw=torch.zeros(C,1,kk,dtype=DT,device=DEV); cw[:,0,-1]=1.0; g.conv.weight.data=cw
    # input-dependent非线性gate/beta/z
    Wa=softplus_inv(-gate).T@pinv; Wb=logit(beta).T@pinv; Wz=z.T@pinv
    g.wa.weight.data=torch.tensor(Wa,dtype=DT,device=DEV); g.wa.bias=torch.nn.Parameter(torch.zeros(32,dtype=DT,device=DEV))
    g.A_log.data=torch.zeros(32,dtype=DT,device=DEV); g.dt_bias.data=torch.zeros(32,dtype=DT,device=DEV)
    g.wb.weight.data=torch.tensor(Wb,dtype=DT,device=DEV); g.wb.bias=torch.nn.Parameter(torch.zeros(32,dtype=DT,device=DEV))
    g.wg.weight.data=torch.tensor(Wz,dtype=DT,device=DEV)
    if g.wg.bias is not None: g.wg.bias=torch.nn.Parameter(torch.zeros(32*128,dtype=DT,device=DEV))
    g.wo.weight.data=torch.tensor((P@ssm_out)*0.024,dtype=DT,device=DEV); g.onorm.weight.data=torch.ones(128,dtype=DT,device=DEV)
for li in [3,7]:
    sw=m.blocks[li].mix; sw.wq.weight.data.zero_(); sw.wk.weight.data.zero_(); sw.wv.weight.data.zero_(); sw.wo.weight.data.zero_()
    sw.sink_k.data.zero_(); sw.sink_v.data.zero_()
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
print(f"[完整GDN非线性+batch FFN泛化] long2 cos{cos(hh,tf):.4f} norm比{np.linalg.norm(hh)/np.linalg.norm(tf):.3f} (常数GDN0.5349/FFN-only0.5934)",flush=True)