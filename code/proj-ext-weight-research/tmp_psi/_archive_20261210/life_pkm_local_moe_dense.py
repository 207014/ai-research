# 密集局部MoE路由泛化(优化:cos全量+行为预计算O投影限量):验流形饱和cos冲0.97
import numpy as np, glob, time
t0=time.time()
W=r"C:\权重研究\psi_compiler_real\qwen4_35b_tensors"
down=np.load(f"{W}/blk_39_ffn_down_exps_weight.npy").astype(np.float32)
gate=np.load(f"{W}/blk_39_ffn_gate_exps_weight.npy").astype(np.float32)
up=np.load(f"{W}/blk_39_ffn_up_exps_weight.npy").astype(np.float32)
gi=np.load(f"{W}/blk_39_ffn_gate_inp_weight.npy").astype(np.float32)
O=np.load(f"{W}/output_weight.npy").astype(np.float32)
def silu(g): return np.maximum(g,0)*(1/(1+np.exp(-np.clip(g,-30,30))))
X=[]
for d in [r"C:\权重研究\reverse_35b\activations_diverse2",r"C:\权重研究\reverse_35b\activations_diverse"]:
    for f in sorted(glob.glob(d+"/**/*_l_last_*.f32",recursive=True)):
        if "__reshaped_" in f: continue
        a=np.fromfile(f,dtype=np.float32)
        if a.size%2048==0 and a.size>0: X.append(a.reshape(-1,2048))
X=np.vstack(X)
if len(X)>1200: X=X[np.random.RandomState(1).choice(len(X),1200,replace=False)]
X=X.astype(np.float32); n=len(X); print(f"残差{n}样本 load{time.time()-t0:.1f}s",flush=True)
def moe_batch(X):
    S=X@gi.T; idx=np.argsort(-S,axis=1)[:,:8]; sv=np.take_along_axis(S,idx,axis=1)
    w=np.exp(sv-sv.max(1,keepdims=True)); w/=w.sum(1,keepdims=True)
    MO=np.zeros((len(X),2048),np.float32)
    for e in range(256):
        si,sj=np.where(idx==e)
        if len(si)==0: continue
        xe=X[si]; g=gate[e]@xe.T; u=up[e]@xe.T
        MO[si]+=w[si,sj][:,None]*(down[e]@(silu(g)*u)).T
    return MO
MO=moe_batch(X); print(f"MoE算完{time.time()-t0:.1f}s",flush=True)
_,_,Vm=np.linalg.svd((MO-MO.mean(0)).astype(np.float64),full_matrices=False); Pout=np.zeros((512,2048),np.float32); Pout[:min(512,len(Vm))]=Vm[:512]
MOl=MO@Pout.T; print(f"SVD{time.time()-t0:.1f}s",flush=True)
Xn=X/(np.linalg.norm(X,axis=1,keepdims=True)+1e-9)
def kmeans(X,k,it=50):
    cc=X[np.random.choice(len(X),min(k,len(X)),replace=False)].copy()
    for _ in range(it):
        lab=(X@cc.T).argmax(1)
        for ci in range(k):
            mm=lab==ci
            if mm.sum(): cc[ci]=X[mm].mean(0)
        cc/=np.linalg.norm(cc,axis=1,keepdims=True)+1e-9
    return cc,(X@cc.T).argmax(1)
INJECT=0.024
rng=np.random.RandomState(0); perm=rng.permutation(n); nte=100; te=perm[:nte]; tr=perm[nte:]
OX=O@X[te].T; OM=O@MO[te].T; OP=O@Pout.T  # 预计算行为投影(限量100)
print(f"拟合{len(tr)} 测试{nte} 投影预计算{time.time()-t0:.1f}s",flush=True)
print("K区 | held-out cos均值/min | 行为(残差+贡献) | top5",flush=True)
for K in [16,64,128]:
    cent,lab=kmeans(Xn[tr],K)
    reg=np.zeros((K,512),np.float32); cnt=np.zeros(K)
    for j,idx in zip(tr,lab): reg[idx]+=MOl[j]; cnt[idx]+=1
    cnt[cnt==0]=1; reg/=cnt[:,None]
    cos=[]; beh=0; t5=0
    for ii,i in enumerate(te):
        r=int(np.argmax(cent@Xn[i])); yl=reg[r]; yb=Pout.T@yl; full=MO[i]
        cos.append(float(full@yb/(np.linalg.norm(full)*np.linalg.norm(yb)+1e-9)))
        rf=OX[:,ii]+INJECT*OM[:,ii]; rt=OX[:,ii]+INJECT*(OP@yl)
        beh+=(int(np.argmax(rf))==int(np.argmax(rt)))
        t5+=len(set(np.argsort(-rf)[:5])&set(np.argsort(-rt)[:5]))/5
    print(f"{K:4d} | {np.mean(cos):.4f}/{np.min(cos):.4f} | {beh}/{nte}={beh/nte*100:.0f}% | {t5/nte*100:.0f}% | {time.time()-t0:.1f}s",flush=True)
print("[密集局部MoE路由泛化完成]",flush=True)