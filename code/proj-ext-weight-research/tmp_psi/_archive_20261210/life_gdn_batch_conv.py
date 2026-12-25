# batch221+conv窗口组合杠杆:k瓶颈0.889是否conv时间混合,窗口输入拟合验held-out输出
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
def window(hc):
    x=hc@P.T; T=len(x); xw=np.zeros((T,4*512))
    for t in range(T):
        for j in range(4):
            tt=max(0,t-3+j); xw[t,j*512:(j+1)*512]=x[tt]
    return xw
# 堆叠序列须各自窗口(跨序列边界不混)
xw3=window(d3["hc"]); xw4=window(d4["hc"]); xw=np.vstack([xw3,xw4])
x2w=window(d2["hc"]); T2=d2["T"]
def stack(key): return np.vstack([d3[key].reshape(d3["T"],-1),d4[key].reshape(d4["T"],-1)])
qt=stack("q"); kt=stack("k"); vt=stack("v")
gat=np.vstack([d3["gate"],d4["gate"]]); bet=np.vstack([d3["beta"],d4["beta"]]); zt=stack("z")
pinv=np.linalg.pinv(xw.T)
Wq=qt.T@pinv; Wk=kt.T@pinv; Wv=vt.T@pinv; Wgate=gat.T@pinv; Wbeta=bet.T@pinv; Wz=zt.T@pinv
qf=(x2w@Wq.T).reshape(T2,16,128); kf=(x2w@Wk.T).reshape(T2,16,128); vf=(x2w@Wv.T).reshape(T2,32,128)
gatef=x2w@Wgate.T; betaf=x2w@Wbeta.T; zf=(x2w@Wz.T).reshape(T2,32,128)
def cos(a,b):
    a=a.reshape(len(a),-1); b=b.reshape(len(b),-1)
    return np.mean([float(a[t]@b[t]/(np.linalg.norm(a[t])*np.linalg.norm(b[t])+1e-9)) for t in range(len(a))])
print(f"[batch221+conv窗口] held-out q{cos(qf,d2['q']):.3f}/k{cos(kf,d2['k']):.3f}/v{cos(vf,d2['v']):.3f}/gate{cos(gatef,d2['gate']):.3f}/beta{cos(betaf,d2['beta']):.3f}")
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
fin=delta(qf,kf,vf,gatef,betaf,zf,T2)
print(f"[batch221+conv窗口全程序] held-out linear cos{cos(fin.reshape(T2,-1)@ssm_out.T,d2['la']):.4f} (单token batch221=0.9342)")