# 用真实27token dump的q/k/v+gate+beta跑delta律,验证复现35B GDN前向,逆向主语存储检索
import numpy as np, glob, json
D=r"C:\权重研究\reverse_35b\activations_long"
mf=[json.loads(l) for l in open(f"{D}/manifest.jsonl",encoding="utf-8")]
def get(name,layer=0):
    for e in mf:
        if e["name"]==f"{name}-{layer}":
            a=np.fromfile(f"{D}/{e['file']}",dtype=np.float32).astype(np.float64)
            return a.reshape(e["ne"][3],e["ne"][2],e["ne"][1],e["ne"][0])  # (1,T,H,d)
    return None
L=0
q=get("q_conv_predelta",L)[0]  # (T,16,128)
k=get("k_conv_predelta",L)[0]  # (T,16,128)
v=get("v_conv_predelta",L)[0]  # (T,32,128)
gate=get("gate",L)[0,0]        # (T,32) log衰减
bs=get("beta_sigmoid",L)
print("q",q.shape,"k",k.shape,"v",v.shape,"gate",gate.shape,"beta_raw",bs.shape if bs is not None else None)
T,Hk,dk=q.shape; Hv,dv=v.shape[1],v.shape[2]
beta=bs[0,:,:,0]  # (T,32)
g=gate  # (T,32) log decay
S=np.zeros((Hv,dk,dv))
outs=[]
for t in range(T):
    for h in range(Hv):
        kh=h//2  # 2 v-heads per k-head
        S[h]*=np.exp(g[t,h])
        kv=S[h]@k[t,kh]
        delta=(v[t,h]-kv)*beta[t,h]
        S[h]+=np.outer(k[t,kh],delta)
        outs.append(S[h]@q[t,kh])
out=np.array(outs).reshape(T,Hv,dv)  # (T,32,128) raw GDN output before gated norm
print("raw GDN output",out.shape,"norm均值",np.linalg.norm(out,axis=-1).mean())
# 主语检索检验:问题token的q检索到的value方向 vs 北京token存的v
# 找token位置:prompt 27token, 问题在尾部
fo=get("final_output",L)[0,0]  # (T,4096) gated-normed
la=get("linear_attn_out",L)[0,0]  # (T,2048)
print("final_output",fo.shape,"linear_attn_out",la.shape)
# raw out vs final_output方向相关(final是gated norm,方向应大致保)
on=out.reshape(T,-1); fn=fo
cs=[float(on[t]@fn[t]/(np.linalg.norm(on[t])*np.linalg.norm(fn[t])+1e-9)) for t in range(T)]
print(f"raw delta输出 vs final_output cos均值{np.mean(cs):.4f} (gated norm前 vs 后)")
np.savez(f"{D}/gdn_layer0_repro.npz",q=q,k=k,v=v,gate=g,beta=beta,raw_out=out,final_output=fo,linear_attn_out=la)
print("已存 gdn_layer0_repro.npz (真实序列GDN程序激活+复现输出)")