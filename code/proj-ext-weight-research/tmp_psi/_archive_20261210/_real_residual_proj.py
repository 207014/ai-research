import numpy as np, glob
W=r"C:\权重研究\psi_compiler_real\qwen4_35b_tensors"; A=r"C:\权重研究\reverse_35b\activations"
down=np.load(f"{W}/blk_39_ffn_down_exps_weight.npy").astype(np.float64)
gate=np.load(f"{W}/blk_39_ffn_gate_exps_weight.npy").astype(np.float64)
up=np.load(f"{W}/blk_39_ffn_up_exps_weight.npy").astype(np.float64)
def silu(g): return np.maximum(g,0)*(1/(1+np.exp(-g)))
# 真实残差:多dump的l_last_39(8192=4流×2048)
files=sorted(glob.glob(f"{A}/*_l_last_39.f32"))
real=[]
for f in files:
    a=np.fromfile(f,dtype=np.float32)
    if a.size==8192: real.append(a.reshape(4,2048).astype(np.float64))
real=np.vstack(real) if real else np.zeros((0,2048))
print(f"真实L39残差样本{len(real)}个(来自{len(files)}dump) 范数均值{np.linalg.norm(real,axis=1).mean():.1f}")
# 真实残差有效秩
if len(real)>1:
    rc=real-real.mean(0); _,sr,_=np.linalg.svd(rc,full_matrices=False)
    cum=np.cumsum(sr**2)/np.sum(sr**2)
    print(f"真实残差有效秩: 90%={int(np.searchsorted(cum,0.9)+1)} 99%={int(np.searchsorted(cum,0.99)+1)} (vs随机满秩2048)")
rng=np.random.RandomState(2); Xr=rng.randn(30,2048); Xr=Xr/np.linalg.norm(Xr,axis=1,keepdims=True)*146.0
e=235; g=gate[e]; u=up[e]; d=down[e]
gu=np.vstack([g,u]); _,_,Vgu=np.linalg.svd(gu,full_matrices=False); Pin=Vgu[:512]
Ud,_,_=np.linalg.svd(d,full_matrices=False); Pout=Ud[:,:512].T
def fidelity(X):
    cs=[]; ce=[]
    for x in X:
        full=d@(silu(g@x)*(u@x))
        xl=Pin@x; yl=(Pout@d)@(silu((g@Pin.T)@xl)*((u@Pin.T)@xl)); yb=Pout.T@yl
        cs.append(float(full@yb/(np.linalg.norm(full)*np.linalg.norm(yb)+1e-9)))
        ce.append(float(np.linalg.norm(Pout@full)/np.linalg.norm(full)))
    return np.mean(cs),np.mean(ce)
cr,er=fidelity(Xr)
print(f"专家235 随机输入: 转移cos{cr:.3f} 输出P空间能量{er:.3f}")
if len(real)>0:
    cc,ec=fidelity(real)
    print(f"专家235 真实残差: 转移cos{cc:.3f} 输出P空间能量{ec:.3f}")