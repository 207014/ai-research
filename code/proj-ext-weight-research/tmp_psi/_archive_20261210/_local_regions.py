import numpy as np, glob
W=r"C:\权重研究\psi_compiler_real\qwen4_35b_tensors"
down=np.load(f"{W}/blk_39_ffn_down_exps_weight.npy").astype(np.float64)
gate=np.load(f"{W}/blk_39_ffn_gate_exps_weight.npy").astype(np.float64)
up=np.load(f"{W}/blk_39_ffn_up_exps_weight.npy").astype(np.float64)
def silu(g): return np.maximum(g,0)*(1/(1+np.exp(-g)))
def load(d):
    out=[]
    for f in sorted(glob.glob(d+"/**/*_l_last_39.f32",recursive=True)):
        a=np.fromfile(f,dtype=np.float32)
        if a.size%2048==0 and a.size>0: out.append(a.reshape(-1,2048).astype(np.float64))
    return np.vstack(out)
X=load(r"C:\权重研究\reverse_35b\activations_diverse")
e=235; g=gate[e]; u=up[e]; d=down[e]
# 每输入firing pattern
acts=[]
for x in X:
    a=silu(g@x)*(u@x); acts.append((np.abs(a)>0.1*np.abs(a).max()).astype(float))
acts=np.array(acts)
fit=acts[:24]; test=acts[24:]; Xf=X[:24]; Xt=X[24:]
def kmeans(X,k,it=30):
    cc=X[np.random.choice(len(X),min(k,len(X)),replace=False)].copy()
    for _ in range(it):
        lab=(X@cc.T).argmax(1)
        for ci in range(k):
            mm=lab==ci
            if mm.sum(): cc[ci]=X[mm].mean(0)
        cc/=np.linalg.norm(cc,axis=1,keepdims=True)+1e-9
    return cc,(X@cc.T).argmax(1)
print(f"专家235 多样{len(X)}样本 fit24/test{len(Xt)} 局部路由投影")
for K in [4,8,16]:
    cent,lab=kmeans(fit,K)
    # 每区union firing神经元→局部Pin
    localPin=[]
    for ci in range(K):
        neurons=np.where(fit[lab==ci].sum(0)>0)[0] if (lab==ci).sum() else np.arange(512)
        gu=np.vstack([g[neurons],u[neurons]]); _,_,V=np.linalg.svd(gu,full_matrices=False)
        localPin.append(V[:512])
    tl=(test@cent.T).argmax(1)
    cs=[]
    for i,x in enumerate(Xt):
        Pin=localPin[tl[i]]; xl=Pin@x
        yl=(np.linalg.svd(d,full_matrices=False)[0][:,:512].T@d)@(silu((g@Pin.T)@xl)*((u@Pin.T)@xl))
        yb=np.linalg.svd(d,full_matrices=False)[0][:,:512]@yl
        full=d@(silu(g@x)*(u@x))
        cs.append(float(full@yb/(np.linalg.norm(full)*np.linalg.norm(yb)+1e-9)))
    print(f"K{K}区: held-out cos均值{np.mean(cs):.4f}最小{np.min(cs):.4f}",flush=True)