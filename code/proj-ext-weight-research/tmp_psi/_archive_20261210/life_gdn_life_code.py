# 集成验:用life真实gdn_recurrent代码跑编译q/k/v(batch221),证life程序代码承载GDN转移(GPU)
import sys, numpy as np, json, torch
sys.path.insert(0,r"D:\研究\life")
import torch_directml
from life.model.gdn import gdn_recurrent
DEV=torch_directml.device(); DT=torch.float32
torch.set_default_device(DEV)
W=r"C:\权重研究\psi_compiler_real\qwen4_35b_tensors"
def loaddir(D):
    mf=[json.loads(l) for l in open(f"{D}/manifest.jsonl",encoding="utf-8")]
    def get(name,L=0):
        for e in mf:
            if e["name"]==f"{name}-{L}":
                a=np.fromfile(f"{D}/{e['file']}",dtype=np.float32).astype(np.float64)
                return a.reshape(e["ne"][3],e["ne"][2],e["ne"][1],e["ne"][0])
        return None
    return get
g3=loaddir(r"C:\权重研究\reverse_35b\activations_long3"); g4=loaddir(r"C:\权重研究\reverse_35b\activations_long4")
g2=loaddir(r"C:\权重研究\reverse_35b\activations_long2")
P=np.load(r"C:\权重研究\reverse_35b\activations_long\P_weight_gdn.npy")
gamma=np.load(f"{W}/blk_0_ssm_norm_weight.npy").astype(np.float64)
ssm_out=np.load(f"{W}/blk_0_ssm_out_weight.npy").astype(np.float64)
def data(get):
    q=get("q_conv_predelta")[0]; k=get("k_conv_predelta")[0]; v=get("v_conv_predelta")[0]
    gate=get("gate")[0,0]; beta=get("beta_sigmoid")[0,:,:,0]
    T=q.shape[0]; z=get("z")[0,0].reshape(T,32,128); la=get("linear_attn_out")[0,0]; hc=get("hc_mixed")[0,0]
    return dict(q=q,k=k,v=v,gate=gate,beta=beta,z=z,la=la,hc=hc,T=T)
d3=data(g3); d4=data(g4); d2=data(g2)
x=np.vstack([d3["hc"],d4["hc"]])@P.T
def stack(key): return np.vstack([d3[key].reshape(d3["T"],-1),d4[key].reshape(d4["T"],-1)])
pinv=np.linalg.pinv(x.T)
Wq=stack("q").T@pinv; Wk=stack("k").T@pinv; Wv=stack("v").T@pinv
Wgate=np.vstack([d3["gate"],d4["gate"]]).T@pinv; Wbeta=np.vstack([d3["beta"],d4["beta"]]).T@pinv; Wz=stack("z").T@pinv
x2=d2["hc"]@P.T; T2=d2["T"]
qf=(x2@Wq.T).reshape(T2,16,128); kf=(x2@Wk.T).reshape(T2,16,128); vf=(x2@Wv.T).reshape(T2,32,128)
gatef=x2@Wgate.T; betaf=x2@Wbeta.T; zf=(x2@Wz.T).reshape(T2,32,128)
# GQA:q/k复制到32头(h%16),配life统一H
q32=np.stack([qf[:,h%16] for h in range(32)],axis=1)  # (T,32,128)
k32=np.stack([kf[:,h%16] for h in range(32)],axis=1)
# life gdn_recurrent: q,k[B,H,T,dk] v[B,H,T,dv] g,beta[B,H,T] S[B,H,dk,dv]
qt=torch.tensor(q32.transpose(1,0,2)[None],dtype=DT,device=DEV)  # (1,32,T,128)
kt=torch.tensor(k32.transpose(1,0,2)[None],dtype=DT,device=DEV)
vt=torch.tensor(vf.transpose(1,0,2)[None],dtype=DT,device=DEV)
gt=torch.tensor(gatef.T[None],dtype=DT,device=DEV)  # (1,32,T)
bt=torch.tensor(betaf.T[None],dtype=DT,device=DEV)
S=torch.zeros(1,32,128,128,dtype=DT,device=DEV)
with torch.no_grad(): o,_=gdn_recurrent(qt,kt,vt,gt,bt,S)  # life真实代码
raw=o[0].transpose(0,1).cpu().numpy().astype(np.float64)  # (T,32,128)
rms=raw/np.sqrt((raw**2).mean(-1,keepdims=True)+1e-6)
fin=(rms*gamma)*(1/(1+np.exp(-zf)))
la_repro=fin.reshape(T2,-1)@ssm_out.T
def cos(a,b):
    return np.mean([float(a[t]@b[t]/(np.linalg.norm(a[t])*np.linalg.norm(b[t])+1e-9)) for t in range(len(a))])
print(f"[life真实gdn_recurrent代码] held-out linear cos{cos(la_repro,d2['la']):.4f} (numpy delta律=0.9342)",flush=True)