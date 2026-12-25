# GDN激活匹配编译:life残差x=P@35B hc_mixed,写律拟合Wq/Wk/Wv匹配q/k/v激活,delta律验输出
import numpy as np, json
D=r"C:\权重研究\reverse_35b\activations_long"; W=r"C:\权重研究\psi_compiler_real\qwen4_35b_tensors"
mf=[json.loads(l) for l in open(f"{D}/manifest.jsonl",encoding="utf-8")]
def get(name,L=0):
    for e in mf:
        if e["name"]==f"{name}-{L}":
            a=np.fromfile(f"{D}/{e['file']}",dtype=np.float32).astype(np.float64)
            return a.reshape(e["ne"][3],e["ne"][2],e["ne"][1],e["ne"][0])
    return None
L=0
q=get("q_conv_predelta",L)[0]; k=get("k_conv_predelta",L)[0]; v=get("v_conv_predelta",L)[0]
gate=get("gate",L)[0,0]; beta=get("beta_sigmoid",L)[0,:,:,0]; z=get("z",L)[0,0].reshape(27,32,128)
fo=get("final_output",L)[0,0]; la=get("linear_attn_out",L)[0,0]
hc=get("hc_mixed",L)[0,0]  # (27,2048) GDN输入残差
gamma=np.load(f"{W}/blk_{L}_ssm_norm_weight.npy").astype(np.float64)
ssm_out=np.load(f"{W}/blk_{L}_ssm_out_weight.npy").astype(np.float64)
Pstr=np.load(r"C:\权重研究\transfer_35b_9b\procrustes_P_str.npy").astype(np.float64)  # (512,2048)
T,Hk,dk=q.shape; Hv,dv=v.shape[1],v.shape[2]
x=hc@Pstr.T  # (27,512) life残差
qt=q.reshape(T,-1); kt=k.reshape(T,-1); vt=v.reshape(T,-1)  # (27,2048/2048/4096)
# 写律拟合 W = target.T @ pinv(x.T)
Wq=qt.T@np.linalg.pinv(x.T); Wk=kt.T@np.linalg.pinv(x.T); Wv=vt.T@np.linalg.pinv(x.T)
qf=(x@Wq.T).reshape(T,Hk,dk); kf=(x@Wk.T).reshape(T,Hk,dk); vf=(x@Wv.T).reshape(T,Hv,dv)
def cos(a,b):
    a=a.reshape(len(a),-1); b=b.reshape(len(b),-1)
    return np.mean([float(a[t]@b[t]/(np.linalg.norm(a[t])*np.linalg.norm(b[t])+1e-9)) for t in range(len(a))])
print(f"激活拟合 q cos{cos(qf,q):.4f} k cos{cos(kf,k):.4f} v cos{cos(vf,v):.4f} (样本内27token)")
def delta(qq,kk,vv):
    S=np.zeros((Hv,dk,dv)); outs=[]
    for t in range(T):
        for h in range(Hv):
            kh=h%16; S[h]*=np.exp(gate[t,h])
            kv=S[h].T@kk[t,kh]; d=(vv[t,h]-kv)*beta[t,h]
            S[h]+=np.outer(kk[t,kh],d); outs.append(S[h].T@qq[t,kh])
    raw=np.array(outs).reshape(T,Hv,dv)
    rms=raw/np.sqrt((raw**2).mean(-1,keepdims=True)+1e-6)
    return (rms*gamma)*(1/(1+np.exp(-z)))
fin_f=delta(qf,kf,vf); fin_t=delta(q,k,v)
print(f"拟合q/k/v→delta输出 linear cos{cos(fin_f.reshape(T,-1)@ssm_out.T,la):.4f} (vs真35B)")
print(f"真q/k/v→delta输出 linear cos{cos(fin_t.reshape(T,-1)@ssm_out.T,la):.4f} (程序复现基线)")
np.savez(f"{D}/gdn_compile_W.npz",Wq=Wq,Wk=Wk,Wv=Wv,Pstr=Pstr)
print("已存 gdn_compile_W.npz (激活匹配编译权重)")