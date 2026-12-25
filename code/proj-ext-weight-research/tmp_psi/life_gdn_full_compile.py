# 完整GDN程序编译:Wq/Wk/Wv+Wgate/Wbeta/Wz全激活匹配拟合,跑全程序(非借35B gate/beta/z)验held-out
import numpy as np, json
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
import os as _os
def _dd(p):  # 旧转储已移D(49号§5.3)
    return p if _os.path.exists(p+"\\manifest.jsonl") else r"D:\权重研究_dump\old_activations_archive\\"+_os.path.basename(p)
g3=loaddir(_dd(r"C:\权重研究\reverse_35b\activations_long3"))
g2=loaddir(r"C:\权重研究\reverse_35b\activations_long2")
_PW=r"C:\权重研究\reverse_35b\activations_long\P_weight_gdn.npy"
if not _os.path.exists(_PW): _PW=r"D:\权重研究_dump\old_activations_archive\activations_long\P_weight_gdn.npy"
P=np.load(_PW)
gamma=np.load(f"{W}/blk_0_ssm_norm_weight.npy").astype(np.float64)
ssm_out=np.load(f"{W}/blk_0_ssm_out_weight.npy").astype(np.float64)
def data(get):
    q=get("q_conv_predelta")[0]; k=get("k_conv_predelta")[0]; v=get("v_conv_predelta")[0]
    gate=get("gate")[0,0]; beta=get("beta_sigmoid")[0,:,:,0]
    T=q.shape[0]; z=get("z")[0,0].reshape(T,32,128); la=get("linear_attn_out")[0,0]; hc=get("hc_mixed")[0,0]
    return dict(q=q,k=k,v=v,gate=gate,beta=beta,z=z,la=la,hc=hc,T=T)
d3=data(g3); d2=data(g2)
x3=d3["hc"]@P.T; x2=d2["hc"]@P.T; pinv=np.linalg.pinv(x3.T)
def fit(target): return target.T@pinv
Wq=fit(d3["q"].reshape(d3["T"],-1)); Wk=fit(d3["k"].reshape(d3["T"],-1)); Wv=fit(d3["v"].reshape(d3["T"],-1))
Wgate=fit(d3["gate"]); Wbeta=fit(d3["beta"]); Wz=fit(d3["z"].reshape(d3["T"],-1))
def cos(a,b):
    a=a.reshape(len(a),-1); b=b.reshape(len(b),-1)
    return np.mean([float(a[t]@b[t]/(np.linalg.norm(a[t])*np.linalg.norm(b[t])+1e-9)) for t in range(len(a))])
T2=d2["T"]
qf=(x2@Wq.T).reshape(T2,16,128); kf=(x2@Wk.T).reshape(T2,16,128); vf=(x2@Wv.T).reshape(T2,32,128)
gatef=x2@Wgate.T; betaf=x2@Wbeta.T; zf=(x2@Wz.T).reshape(T2,32,128)
print(f"组件held-out拟合 q{cos(qf,d2['q']):.3f}/k{cos(kf,d2['k']):.3f}/v{cos(vf,d2['v']):.3f}/gate{cos(gatef,d2['gate']):.3f}/beta{cos(betaf,d2['beta']):.3f}/z{cos(zf,d2['z']):.3f}")
def delta(qq,kk,vv,gate,beta,z,T):
    Hv,dv=vv.shape[1],vv.shape[2]; dk=kk.shape[2]
    S=np.zeros((Hv,dk,dv)); outs=[]
    for t in range(T):
        for h in range(Hv):
            kh=h%16; S[h]*=np.exp(gate[t,h])
            kv=S[h].T@kk[t,kh]; d=(vv[t,h]-kv)*beta[t,h]
            S[h]+=np.outer(kk[t,kh],d); outs.append(S[h].T@qq[t,kh])
    raw=np.array(outs).reshape(T,Hv,dv)
    rms=raw/np.sqrt((raw**2).mean(-1,keepdims=True)+1e-6)
    return (rms*gamma)*(1/(1+np.exp(-z)))
fin_full=delta(qf,kf,vf,gatef,betaf,zf,T2)  # 全编译组件
fin_qkv=delta(qf,kf,vf,d2["gate"],d2["beta"],d2["z"],T2)  # 借35B gate/beta/z
print(f"[全程序编译] held-out linear cos{cos(fin_full.reshape(T2,-1)@ssm_out.T,d2['la']):.4f}")
print(f"[仅q/k/v编译借gate/beta/z] held-out linear cos{cos(fin_qkv.reshape(T2,-1)@ssm_out.T,d2['la']):.4f}")
# 重跑不写D归档(16935独立目录纪律);原件在D归档activations_long3/gdn_full_W.npz
np.savez(r"C:\权重研究\reverse_35b\gdn_full_W_rerun.npz",Wq=Wq,Wk=Wk,Wv=Wv,Wgate=Wgate,Wbeta=Wbeta,Wz=Wz,P=P,gamma=gamma,ssm_out=ssm_out)
print("已存 gdn_full_W.npz (完整GDN程序编译权重)")