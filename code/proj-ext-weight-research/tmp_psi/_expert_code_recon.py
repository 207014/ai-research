import numpy as np
W=r"C:\权重研究\psi_compiler_real\qwen4_35b_tensors"
L=39; E=235
down=np.load(f"{W}/blk_{L}_ffn_down_exps_weight.npy")[E].astype(np.float64)
gate=np.load(f"{W}/blk_{L}_ffn_gate_exps_weight.npy")[E].astype(np.float64)
up=np.load(f"{W}/blk_{L}_ffn_up_exps_weight.npy")[E].astype(np.float64)
rng=np.random.RandomState(1)
def recon(x,k):
    g=gate@x; silu=np.maximum(g,0)*(1/(1+np.exp(-g))); u=up@x
    contrib=silu*u  # 每隐藏维标量贡献
    full=down@contrib
    idx=np.argsort(-np.abs(contrib))[:k]
    approx=down[:,idx]@contrib[idx]
    cos=float(full@approx/(np.linalg.norm(full)*np.linalg.norm(approx)+1e-9))
    return cos,np.linalg.norm(full)
print("专家235 L39 切换码紧凑度(top-k隐藏维重构cosine):")
for norm in [10.0,50.0,146.0]:
    coss={k:[] for k in [32,64,100,150,200,300,512]}
    for t in range(20):
        x=rng.randn(2048); x=x/np.linalg.norm(x)*norm
        for k in coss:
            c,_=recon(x,k); coss[k].append(c)
    print(f" 残差范数{norm}: "+" ".join(f"k{k}={np.mean(coss[k]):.3f}" for k in [32,64,100,150,200,300,512]))
# gate激活pattern跨输入聚类(输入区组织)
acts=[]
for t in range(200):
    x=rng.randn(2048); x=x/np.linalg.norm(x)*146.0
    g=gate@x; silu=np.maximum(g,0)*(1/(1+np.exp(-g)))
    acts.append((silu>0.1*silu.max()).astype(float))
acts=np.array(acts); sim=acts@acts.T/ (np.linalg.norm(acts,axis=1,keepdims=True)*np.linalg.norm(acts,axis=1,keepdims=True).T+1e-9)
print(f"gate激活pattern相似度: 均值{sim.mean():.3f} (高=输入分区共享代码,低=每输入独立代码)")