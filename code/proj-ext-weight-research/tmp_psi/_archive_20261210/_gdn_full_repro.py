# 全GDN程序复现:delta律+RMSNorm(ssm_norm)*sigmoid(z)门控,比final_output/linear_attn_out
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
gamma=np.load(f"{W}/blk_{L}_ssm_norm_weight.npy").astype(np.float64)
ssm_out=np.load(f"{W}/blk_{L}_ssm_out_weight.npy").astype(np.float64)
print("gamma",gamma.shape,"ssm_out",ssm_out.shape,"gate范围",gate.min(),gate.max(),"z范围",z.min(),z.max())
T,Hk,dk=q.shape; Hv,dv=v.shape[1],v.shape[2]
def repro(kh_map,decay):
    S=np.zeros((Hv,dk,dv)); outs=[]
    for t in range(T):
        for h in range(Hv):
            kh=kh_map(h)
            S[h]*=decay[t,h]
            kv=S[h].T@k[t,kh]; delta=(v[t,h]-kv)*beta[t,h]
            S[h]+=np.outer(k[t,kh],delta); outs.append(S[h].T@q[t,kh])
    return np.array(outs).reshape(T,Hv,dv)
def gated(raw):
    rms=raw/np.sqrt((raw**2).mean(-1,keepdims=True)+1e-6)
    return (rms*gamma)* (1/(1+np.exp(-z)))
def cos(a,b):
    a=a.reshape(T,-1); b=b.reshape(T,-1)
    return np.mean([float(a[t]@b[t]/(np.linalg.norm(a[t])*np.linalg.norm(b[t])+1e-9)) for t in range(T)])
for name,kh_map,decay in [("h//2,exp(gate)",lambda h:h//2,np.exp(gate)),
                          ("h%16,exp(gate)",lambda h:h%16,np.exp(gate)),
                          ("h//2,gate直乘",lambda h:h//2,gate)]:
    raw=repro(kh_map,decay); fin=gated(raw); finf=fin.reshape(T,-1)
    print(f"[{name}] final cos{cos(fin,fo):.4f} linear cos{cos(finf@ssm_out.T,la):.4f}")