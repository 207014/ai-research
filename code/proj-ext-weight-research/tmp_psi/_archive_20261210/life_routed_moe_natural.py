# 正路整合:权重导出公共输入/输出基底routed MoE(全256专家),正确行为metric测多样残差泛化
import numpy as np, glob
W=r"C:\权重研究\psi_compiler_real\qwen4_35b_tensors"
down=np.load(f"{W}/blk_39_ffn_down_exps_weight.npy").astype(np.float64)  # (256,2048,512)
gate=np.load(f"{W}/blk_39_ffn_gate_exps_weight.npy").astype(np.float64)  # (256,512,2048)
up=np.load(f"{W}/blk_39_ffn_up_exps_weight.npy").astype(np.float64)
gi=np.load(f"{W}/blk_39_ffn_gate_inp_weight.npy").astype(np.float64)  # (256,2048)
O=np.load(f"{W}/output_weight.npy").astype(np.float64)
def silu(g): return np.maximum(g,0)*(1/(1+np.exp(-g)))
X=[]
for f in sorted(glob.glob(r"C:\权重研究\reverse_35b\activations_diverse/**/*_l_last_39.f32",recursive=True)):
    a=np.fromfile(f,dtype=np.float32)
    if a.size%2048==0 and a.size>0: X.append(a.reshape(-1,2048).astype(np.float64))
X=np.vstack(X); print(f"多样残差{len(X)} gate{gate.shape} down{down.shape}",flush=True)
REP=[244,235,148,222,141,17,229,98]
# 公共输入基底:先保gate_inp全行空间(路由),再专家gate/up正交补
_,_,Vgi=np.linalg.svd(gi,full_matrices=False); Qgi=Vgi[:256]  # gate_inp全256行空间
rows=[]
for e in REP: rows+=[gate[e],up[e]]
Ue=np.vstack(rows); Uo=Ue-(Ue@Qgi.T)@Qgi  # 正交化去gate_inp空间
_,_,Vuo=np.linalg.svd(Uo,full_matrices=False); Pin=np.vstack([Qgi,Vuo[:256]])  # (512,2048)保路由
# 公共输出基底(权重导出):全专家down列空间并集 sum down@down.T 顶512
M=np.zeros((2048,2048))
for e in range(256): M+=down[e]@down[e].T
w,V=np.linalg.eigh(M); Pout=V[:,-512:].T  # (512,2048)顶512输出方向
gi_l=gi@Pin.T  # (256,512)路由
# 全256专家统一基底转移
gl_all=gate@Pin.T  # (256,512,512)批量
ul_all=up@Pin.T
dl_all=np.einsum('ij,ejk->eik',Pout,down)  # (256,512,512)
def real_moe(x):
    s=gi@x; idx=np.argsort(-s)[:8]; w=np.exp(s[idx]-s[idx].max()); w/=w.sum()
    out=np.zeros(2048)
    for wi,e in zip(w,idx): out+=wi*(down[e]@(silu(gate[e]@x)*(up[e]@x)))
    return out,idx
def life_moe(x):
    xl=Pin@x; s=gi_l@xl; idx=np.argsort(-s)[:8]; w=np.exp(s[idx]-s[idx].max()); w/=w.sum()
    out=np.zeros(512)
    for wi,e in zip(w,idx):
        out+=wi*(dl_all[e]@(silu(gl_all[e]@xl)*(ul_all[e]@xl)))
    return out,idx
INJECT=0.024
cos=[]; beh=0; t5=0; sel=0
for x in X:
    full,ridx=real_moe(x); yl,lidx=life_moe(x); yb=Pout.T@yl
    cos.append(float(full@yb/(np.linalg.norm(full)*np.linalg.norm(yb)+1e-9)))
    rf=x+INJECT*full; rt=x+INJECT*yb
    beh+=(int(np.argmax(O@rf))==int(np.argmax(O@rt)))
    t5+=len(set(np.argsort(-(O@rf))[:5])&set(np.argsort(-(O@rt))[:5]))/5
    sel+=(set(ridx.tolist())==set(lidx.tolist()))
n=len(X)
print(f"[routed MoE公共自然基底] cos{np.mean(cos):.4f}/min{np.min(cos):.4f} | 行为(残差+贡献){beh}/{n}={beh/n*100:.0f}% | top5重叠{t5/n*100:.0f}% | 路由top8选择{sel}/{n}={sel/n*100:.0f}%",flush=True)