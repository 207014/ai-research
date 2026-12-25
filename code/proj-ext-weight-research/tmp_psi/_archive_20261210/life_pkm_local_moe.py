# 正路破容量frontier:PKM动态局部MoE路由(输入分区+每区真实专家函数忠实输出),leave-one-out验泛化vs公共基底cos0.37
import numpy as np, glob
W=r"C:\权重研究\psi_compiler_real\qwen4_35b_tensors"
down=np.load(f"{W}/blk_39_ffn_down_exps_weight.npy").astype(np.float64)
gate=np.load(f"{W}/blk_39_ffn_gate_exps_weight.npy").astype(np.float64)
up=np.load(f"{W}/blk_39_ffn_up_exps_weight.npy").astype(np.float64)
gi=np.load(f"{W}/blk_39_ffn_gate_inp_weight.npy").astype(np.float64)
O=np.load(f"{W}/output_weight.npy").astype(np.float64)
def silu(g): return np.maximum(g,0)*(1/(1+np.exp(-g)))
X=[]
for f in sorted(glob.glob(r"C:\权重研究\reverse_35b\activations_diverse/**/*_l_last_39.f32",recursive=True)):
    a=np.fromfile(f,dtype=np.float32)
    if a.size%2048==0 and a.size>0: X.append(a.reshape(-1,2048).astype(np.float64))
X=np.vstack(X); n=len(X); print(f"多样残差{n}",flush=True)
def real_moe(x):
    s=gi@x; idx=np.argsort(-s)[:8]; w=np.exp(s[idx]-s[idx].max()); w/=w.sum()
    out=np.zeros(2048)
    for wi,e in zip(w,idx): out+=wi*(down[e]@(silu(gate[e]@x)*(up[e]@x)))
    return out
MO=np.stack([real_moe(x) for x in X])  # 真实MoE输出(专家专属基底忠实)
# 输出公共基(权重导出:MoE输出空间)
_,_,Vm=np.linalg.svd(MO-MO.mean(0),full_matrices=False); Pout=np.zeros((512,2048)); Pout[:min(512,len(Vm))]=Vm[:512]
MOl=MO@Pout.T  # life512 MoE输出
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
print("K区 | leave-one-out局部MoE cos均值/min | 行为(残差+贡献) | top5",flush=True)
for K in [4,8,12,18]:
    cos=[]; beh=0; t5=0
    for i in range(n):
        tr=np.delete(np.arange(n),i)
        cent,lab=kmeans(Xn[tr],K)
        # 每区MoE输出均值(life512)
        reg=np.zeros((K,512)); cnt=np.zeros(K)
        for j,idx in zip(tr,lab): reg[idx]+=MOl[j]; cnt[idx]+=1
        cnt[cnt==0]=1; reg/=cnt[:,None]
        # held-out x路由到最近区
        xn=Xn[i]; r=int(np.argmax(cent@xn)); yl=reg[r]; yb=Pout.T@yl
        full=MO[i]
        cos.append(float(full@yb/(np.linalg.norm(full)*np.linalg.norm(yb)+1e-9)))
        rf=X[i]+INJECT*full; rt=X[i]+INJECT*yb
        beh+=(int(np.argmax(O@rf))==int(np.argmax(O@rt)))
        t5+=len(set(np.argsort(-(O@rf))[:5])&set(np.argsort(-(O@rt))[:5]))/5
    print(f"{K:3d} | {np.mean(cos):.4f}/{np.min(cos):.4f} | {beh}/{n}={beh/n*100:.0f}% | {t5/n*100:.0f}%",flush=True)
print("[PKM局部MoE路由leave-one-out完成] 对照公共静态基底cos0.37",flush=True)