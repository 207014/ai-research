# 交付坎单变量:life GDN pipeline(conv=identity+silu+l2norm)对编译q/k/v失真,验纯权重模块产出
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
def data(get):
    q=get("q_conv_predelta")[0]; k=get("k_conv_predelta")[0]; v=get("v_conv_predelta")[0]
    T=q.shape[0]; hc=get("hc_mixed")[0,0]
    return dict(q=q.reshape(T,-1),k=k.reshape(T,-1),v=v.reshape(T,-1),hc=hc,T=T)
d3=data(g3); d4=data(g4); d2=data(g2)
x=np.vstack([d3["hc"],d4["hc"]])@P.T; pinv=np.linalg.pinv(x.T)
def stack(key): return np.vstack([d3[key],d4[key]])
Wq=stack("q").T@pinv; Wk=stack("k").T@pinv; Wv=stack("v").T@pinv
x2=d2["hc"]@P.T; T2=d2["T"]
def cos(a,b):
    a=a.reshape(len(a),-1); b=b.reshape(len(b),-1)
    return np.mean([float(a[t]@b[t]/(np.linalg.norm(a[t])*np.linalg.norm(b[t])+1e-9)) for t in range(len(a))])
def silu(z): return z/(1+np.exp(-z))
def l2norm(a): return a/np.linalg.norm(a,axis=-1,keepdims=True)
# 直接编译产出(无pipeline)
q_direct=x2@Wq.T; k_direct=x2@Wk.T
# life pipeline: conv=identity→silu→l2norm (q/k)
q_pipe=l2norm(silu(x2@Wq.T)); k_pipe=l2norm(silu(x2@Wk.T))
print(f"q cos 直接{cos(q_direct,d2['q']):.4f} → life silu+l2norm后{cos(q_pipe,d2['q']):.4f}")
print(f"k cos 直接{cos(k_direct,d2['k']):.4f} → life silu+l2norm后{cos(k_pipe,d2['k']):.4f}")
# 补偿:拟合wq产出pre-silu值使silu+l2norm后匹配(q_target方向反silu)
# silu_inv近似:z≈y+softplus(-y)迭代; 用q_target*scale作silu输入目标
# 试scale扫描找最佳
qt=d2["q"].reshape(T2,-1)
best=None
for scale in [1,2,3,5,8]:
    # wq产出=q_target*scale, silu后l2norm
    qp=l2norm(silu(qt*scale))
    c=cos(qp,qt)
    if best is None or c>best[1]: best=(scale,c)
print(f"silu失真补偿扫描最佳scale{best[0]} cos{best[1]:.4f} (q_target自身过silu+l2norm)")