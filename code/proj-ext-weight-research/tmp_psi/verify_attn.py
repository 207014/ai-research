# 组装验证：注意力前向各阶段 vs 原版真实激活
import json, numpy as np
D=r"C:\权重研究\reverse_35b\activations"; W=r"C:\权重研究\psi_compiler_real\qwen4_35b_tensors"
import os as _os
if not _os.path.exists(D + "\\manifest.jsonl"): D = r"D:\权重研究_dump\old_activations_archive\activations"  # 旧转储已移D(49号§5.3)
rows=[json.loads(l) for l in open(f"{D}/manifest.jsonl",encoding="utf-8") if l.strip()]
def ri(i):
    r=rows[i]; ne=r["ne"]; return np.fromfile(f"{D}/{r['file']}",dtype=np.float32).reshape(ne[3],ne[2],ne[1],ne[0])
def fa(n): return [i for i,r in enumerate(rows) if r["name"]==n]
def sig(x): return 1/(1+np.exp(-x))
def cmp(name,a,b):
    a=a.reshape(-1); b=b.reshape(-1)
    err=np.abs(a-b).max(); rel=err/(np.abs(b).max()+1e-9); c=np.corrcoef(a,b)[0,1]
    print(f"{name}: 最大误差{err:.3e} 相对{rel:.3e} corr{c:.6f}")
L=3; nh=16; nkv=2; dh=256; scale=1/np.sqrt(dh)
cur=ri(fa(f"hc_mixed-{L}")[0])[0,0]      # (3,2048) attn mix输出=注意力输入
# 1) Q投影
wq=np.load(f"{W}/blk_{L}_attn_q_weight.npy")   # (8192,2048)
qfull_pred=(wq@cur.T).T                         # (3,8192)
qfull=ri(fa(f"Qcur_full-{L}")[0])[0,0]            # (3,8192)
cmp("Q投影(wq@cur)",qfull_pred,qfull)
# 2) 注意力核 GQA: Qcur(post-rope) Kcur Vcur
Q=ri(fa(f"Qcur-{L}")[0])[0]                        # (3,16,256) post-rope
K=ri(fa(f"Kcur-{L}")[1])[0]                        # 第二个=reshaped (3,2,256)
V=ri(fa(f"Vcur-{L}")[1])[0]                        # (3,2,256)
T=Q.shape[0]
mask=np.triu(np.ones((T,T)),1).astype(bool)
pregate=np.zeros((T,nh,dh))
for h in range(nh):
    kv=h//8
    s=Q[:,h,:]@K[:,kv,:].T*scale                # (T,T)
    s[mask]=-1e9
    a=np.exp(s-s.max(-1,keepdims=True)); a/=a.sum(-1,keepdims=True)
    pregate[:,h,:]=a@V[:,kv,:]
pregate=pregate.reshape(T,nh*dh)                # (3,4096)
pg=ri(fa(f"attn_pregate-{L}")[0])[0,0]
cmp("注意力核softmax(QK)V",pregate,pg)
# 3) 门控: gate=Qcur_full后半, attn_gated=pregate*sigmoid(gate)
gate=qfull.reshape(T,nh,2,dh)[:,:,1,:].reshape(T,nh*dh)  # 每头后半
gated_pred=pregate*sig(gate)
gated=ri(fa(f"attn_gated-{L}")[0])[0,0]
cmp("门控pregate*sigmoid(gate)",gated_pred,gated)
# 4) 输出投影 wo
wo=np.load(f"{W}/blk_{L}_attn_output_weight.npy")  # (2048,4096)
out_pred=(wo@gated.T).T
out=ri(fa(f"attn_output-{L}")[0])[0,0]
cmp("输出投影wo@gated",out_pred,out)