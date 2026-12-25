# GDN递归核验证：delta律 S=S*decay+β(v-Sk)kᵀ, out=Sq + 门控norm(sigmoid z)
import json, numpy as np
D=r"C:\权重研究\reverse_35b\activations"; W=r"C:\权重研究\psi_compiler_real\qwen4_35b_tensors"
import os as _os
if not _os.path.exists(D + "\\manifest.jsonl"): D = r"D:\权重研究_dump\old_activations_archive\activations"  # 旧转储已移D(49号§5.3)
rows=[json.loads(l) for l in open(f"{D}/manifest.jsonl",encoding="utf-8") if l.strip()]
def ri(i):
    r=rows[i]; ne=r["ne"]; return np.fromfile(f"{D}/{r['file']}",dtype=np.float32).reshape(ne[3],ne[2],ne[1],ne[0])
def fa(n): return [i for i,r in enumerate(rows) if r["name"]==n]
def sig(x): return 1/(1+np.exp(-x))
L=0; Hv=32; Hk=16; dh=128; T=3
q=ri(fa(f"q_conv_predelta-{L}")[0])[0]   # (3,16,128)
k=ri(fa(f"k_conv_predelta-{L}")[0])[0]   # (3,16,128)
v=ri(fa(f"v_conv_predelta-{L}")[0])[0]   # (3,32,128)
beta=ri(fa(f"beta_sigmoid-{L}")[0])[0].reshape(T,Hv)
a=ri(fa(f"a_softplus-{L}")[0])[0].reshape(T,Hv)
ssm_a=np.load(f"{W}/blk_{L}_ssm_a.npy")            # (32,)
ssm_norm=np.load(f"{W}/blk_{L}_ssm_norm_weight.npy")  # (128,)
qkvz=ri(fa(f"linear_attn_qkvz-{L}")[0])[0,0]       # (3,12288)
z=qkvz[:,8192:].reshape(T,Hv,dh)                   # (3,32,128)
decay=np.exp(a*ssm_a[None,:])                      # (3,32)

S=np.zeros((Hv,dh,dh))
out=np.zeros((T,Hv,dh))
for t in range(T):
    for hv in range(Hv):
        kh=hv%Hk
        kt=k[t,kh]; vt=v[t,hv]; qt=q[t,kh]
        Sd=S[hv]*decay[t,hv]          # 先衰减
        sk=Sd@kt                       # 用衰减后的M算delta
        delta=vt-sk
        S[hv]=Sd+beta[t,hv]*np.outer(delta,kt)
        out[t,hv]=(S[hv]@qt)*(1/np.sqrt(dh))   # scale=1/√128必须加(eps与scale交互)
out=out.reshape(T,Hv*dh)                            # (3,4096)
# 门控norm: RMSnorm over dh * ssm_norm * sigmoid(z)
rms=np.sqrt((out.reshape(T,Hv,dh)**2).mean(-1,keepdims=True)+1e-6)
normed=out.reshape(T,Hv,dh)/rms*ssm_norm[None,None,:]
final=normed*sig(z)
final=final.reshape(T,Hv*dh)
fo=ri(fa(f"final_output-{L}")[0])[0,0]
err=np.abs(final-fo).max(); rel=err/(np.abs(fo).max()+1e-9)
print(f"GDN递归+门控norm: err{err:.3e} rel{rel:.3e} corr{np.corrcoef(final.reshape(-1),fo.reshape(-1))[0,1]:.6f}")
print(f"  预测norm{np.linalg.norm(final):.3f} 真实{np.linalg.norm(fo):.3f}")