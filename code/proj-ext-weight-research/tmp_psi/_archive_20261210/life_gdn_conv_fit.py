# 单变量:conv时间窗口输入拟合Wk vs 单token,验held-out k cos是否回升(conv核4依赖前3token)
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
Pstr=np.load(r"C:\权重研究\transfer_35b_9b\procrustes_P_str.npy").astype(np.float64)
def data(get):
    k=get("k_conv_predelta")[0]; hc=get("hc_mixed")[0,0]
    T=k.shape[0]; x=hc@Pstr.T  # (T,512)
    xw=np.zeros((T,4*512))
    for t in range(T):
        for j in range(4):
            tt=max(0,t-3+j); xw[t,j*512:(j+1)*512]=x[tt]
    return x,xw,k.reshape(T,-1)
x1,xw1,kt1=data(g1); x2,xw2,kt2=data(g2)
def cos(a,b):
    return np.mean([float(a[t]@b[t]/(np.linalg.norm(a[t])*np.linalg.norm(b[t])+1e-9)) for t in range(len(a))])
# 单token拟合
Wk_s=kt1.T@np.linalg.pinv(x1.T); kf_s=x2@Wk_s.T
# 窗口拟合
Wk_w=kt1.T@np.linalg.pinv(xw1.T); kf_w=xw2@Wk_w.T
print(f"held-out k cos 单token输入{cos(kf_s,kt2):.4f} vs 4token窗口输入{cos(kf_w,kt2):.4f}")
print(f"样本内 k cos 单token{cos(x1@Wk_s.T,kt1):.4f} 窗口{cos(xw1@Wk_w.T,kt1):.4f}")