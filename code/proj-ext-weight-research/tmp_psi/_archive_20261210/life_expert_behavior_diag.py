# 行为gap诊断:孤立专家输出argmax(现metric)vs残差+专家贡献argmax(正确metric).验31-58%是否度量伪影
import numpy as np, glob
W=r"C:\权重研究\psi_compiler_real\qwen4_35b_tensors"
down=np.load(f"{W}/blk_39_ffn_down_exps_weight.npy").astype(np.float64)
gate=np.load(f"{W}/blk_39_ffn_gate_exps_weight.npy").astype(np.float64)
up=np.load(f"{W}/blk_39_ffn_up_exps_weight.npy").astype(np.float64)
O=np.load(f"{W}/output_weight.npy").astype(np.float64)
def silu(g): return np.maximum(g,0)*(1/(1+np.exp(-g)))
X=[]
for f in sorted(glob.glob(r"C:\权重研究\reverse_35b\activations_diverse/**/*_l_last_39.f32",recursive=True)):
    a=np.fromfile(f,dtype=np.float32)
    if a.size%2048==0 and a.size>0: X.append(a.reshape(-1,2048).astype(np.float64))
X=np.vstack(X); print(f"多样残差{len(X)}",flush=True)
INJECT=0.024  # hc块贡献比例
print("专家 | 孤立argmax匹配(现) | 残差+贡献argmax匹配(正确) | top5重叠 | cos",flush=True)
for e in [235,17,98,148,222]:
    g=gate[e]; u=up[e]; d=down[e]
    gu=np.vstack([g,u]); _,_,Vgu=np.linalg.svd(gu,full_matrices=False); Pin=Vgu[:512]
    Ud,_,_=np.linalg.svd(d,full_matrices=False); Pout=Ud[:,:512].T
    gl=g@Pin.T; ul=u@Pin.T; dl=Pout@d
    iso=0; res=0; t5=0; cs=[]
    for x in X:
        full=d@(silu(g@x)*(u@x))
        xl=Pin@x; yl=dl@(silu(gl@xl)*(ul@xl)); yb=Pout.T@yl
        cs.append(float(full@yb/(np.linalg.norm(full)*np.linalg.norm(yb)+1e-9)))
        iso+=(int(np.argmax(O@yb))==int(np.argmax(O@full)))
        # 正确:残差+专家贡献(inject缩放)
        rf=x+INJECT*full; rt=x+INJECT*yb
        res+=(int(np.argmax(O@rf))==int(np.argmax(O@rt)))
        t5f=set(np.argsort(-(O@rf))[:5]); t5t=set(np.argsort(-(O@rt))[:5])
        t5+=len(t5f&t5t)/5
    n=len(X)
    print(f"{e:3d} | {iso}/{n}={iso/n*100:.0f}% | {res}/{n}={res/n*100:.0f}% | {t5/n*100:.0f}% | {np.mean(cs):.3f}",flush=True)
print("[行为gap诊断完成]",flush=True)