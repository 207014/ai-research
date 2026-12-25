# 单变量:权重导出基底P_weight(GDN wqkv_z top512 SVD) vs P_str(token-emb),held-out GDN输出cos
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
g1=loaddir(r"C:\权重研究\reverse_35b\activations_long")
g2=loaddir(r"C:\权重研究\reverse_35b\activations_long2")
Wqkv=np.load(f"{W}/blk_0_attn_qkv_gate_weight.npy").astype(np.float64)  # (12288,2048)
_,_,Vt=np.linalg.svd(Wqkv,full_matrices=False)
P_weight=Vt[:512]  # (512,2048) 权重导出基底
P_str=np.load(r"C:\权重研究\transfer_35b_9b\procrustes_P_str.npy").astype(np.float64)
gamma=np.load(f"{W}/blk_0_ssm_norm_weight.npy").astype(np.float64)
ssm_out=np.load(f"{W}/blk_0_ssm_out_weight.npy").astype(np.float64)
def data(get):
    q=get("q_conv_predelta")[0]; k=get("k_conv_predelta")[0]; v=get("v_conv_predelta")[0]
    gate=get("gate")[0,0]; beta=get("beta_sigmoid")[0,:,:,0]
    T=q.shape[0]; z=get("z")[0,0].reshape(T,32,128); la=get("linear_attn_out")[0,0]; hc=get("hc_mixed")[0,0]
    return q,k,v,gate,beta,z,la,hc
q1,k1,v1,ga1,be1,z1,la1,hc1=data(g1); q2,k2,v2,ga2,be2,z2,la2,hc2=data(g2)
def cos(a,b):
    a=a.reshape(len(a),-1); b=b.reshape(len(b),-1)
    return np.mean([float(a[t]@b[t]/(np.linalg.norm(a[t])*np.linalg.norm(b[t])+1e-9)) for t in range(len(a))])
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
for name,P in [("P_str(token-emb)",P_str),("P_weight(wqkv SVD)",P_weight)]:
    x1=hc1@P.T; x2=hc2@P.T; T1=len(x1); T2=len(x2)
    Wq=q1.reshape(T1,-1).T@np.linalg.pinv(x1.T); Wk=k1.reshape(T1,-1).T@np.linalg.pinv(x1.T); Wv=v1.reshape(T1,-1).T@np.linalg.pinv(x1.T)
    qf=(x2@Wq.T).reshape(T2,16,128); kf=(x2@Wk.T).reshape(T2,16,128); vf=(x2@Wv.T).reshape(T2,32,128)
    fin=delta(qf,kf,vf,ga2,be2,z2,T2)
    print(f"[{name}] held-out q{cos(qf,q2):.3f}/k{cos(kf,k2):.3f}/v{cos(vf,v2):.3f} → linear cos{cos(fin.reshape(T2,-1)@ssm_out.T,la2):.4f}")
np.save(r"C:\权重研究\reverse_35b\activations_long\P_weight_gdn.npy",P_weight)
print("已存 P_weight_gdn.npy")