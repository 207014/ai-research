# 桥接:life GDN非线性参数化(wa softplus/wb sigmoid/wg)input-dependent拟合35B gate/beta/z,验真实参数化匹配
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
def gd(get):
    gate=get("gate")[0,0]; beta=get("beta_sigmoid")[0,:,:,0]; hc=get("hc_mixed")[0,0]
    T=len(gate); z=get("z")[0,0].reshape(T,32,128)
    return gate,beta,z,hc
ga3,be3,z3,hc3=gd(g3); ga4,be4,z4,hc4=gd(g4); ga2,be2,z2,hc2=gd(g2)
x=np.vstack([hc3,hc4])@P.T; x2=hc2@P.T
gate=np.vstack([ga3,ga4]); beta=np.vstack([be3,be4]); z=np.vstack([z3.reshape(len(z3),-1),z4.reshape(len(z4),-1)])
pinv=np.linalg.pinv(x.T)
def softplus_inv(y): return np.log(np.exp(np.clip(y,-20,20))-1+1e-9)
def logit(p): return np.log(np.clip(p,1e-6,1-1e-6)/(1-np.clip(p,1e-6,1-1e-6)))
# life gate=-exp(A_log)*softplus(wa(x)+dt_bias), A_log=0,dt_bias=0 → softplus(wa(x))=-gate → wa(x)=softplus_inv(-gate)
Wa=softplus_inv(-gate).T@pinv
# life beta=sigmoid(wb(x)) → wb(x)=logit(beta)
Wb=logit(beta).T@pinv
# life z gate: wg(x)=z
Wz=z.T@pinv
# 验life真实参数化产出
gate_life=-np.exp(0.0)*np.log1p(np.exp(np.clip(x2@Wa.T,-20,20)))  # -softplus(wa(x))
beta_life=1/(1+np.exp(-(x2@Wb.T)))
z_life=(x2@Wz.T).reshape(len(x2),32,128)
def cos(a,b):
    a=a.reshape(len(a),-1); b=b.reshape(len(b),-1)
    return np.mean([float(a[t]@b[t]/(np.linalg.norm(a[t])*np.linalg.norm(b[t])+1e-9)) for t in range(len(a))])
print(f"life非线性参数化input-dependent拟合 held-out gate cos{cos(gate_life,ga2):.4f} beta cos{cos(beta_life,be2):.4f} z cos{cos(z_life,z2):.4f}")
print(f"(线性拟合基线 gate1.000/beta0.998/z0.989)")
np.savez(r"C:\权重研究\reverse_35b\activations_long4\gdn_nonlinear_W.npz",Wa=Wa,Wb=Wb,Wz=Wz,P=P)
print("已存 gdn_nonlinear_W.npz (life wa/wb/wg非线性参数化权重)")