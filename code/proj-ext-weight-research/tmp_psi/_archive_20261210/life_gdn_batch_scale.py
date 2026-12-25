# 扩batch:第二条多域长序列(英文/数学/对话/科学)堆叠long3→~222token拟合,验held-out冲0.95+
import os, subprocess, numpy as np, json
D4=r"C:\权重研究\reverse_35b\activations_long4"; W=r"C:\权重研究\psi_compiler_real\qwen4_35b_tensors"
os.makedirs(D4,exist_ok=True)
mf4=os.path.join(D4,"manifest.jsonl")
if os.path.exists(mf4): os.remove(mf4)
env=dict(os.environ,LLAMA_DUMP_DIR=D4)
exe=r"C:\aimodels\llama.cpp\build\bin\Release\llama-eval-callback.exe"
model=r"C:\aimodels\Qwen4-35B-A3B-GGUF\UD-IQ4_XS\Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"
prompt=("The capital of France is Paris. The capital of Japan is Tokyo. Water boils at one hundred degrees. "
        "Ice melts at zero degrees. The sun rises in the east. Plants need sunlight to grow. "
        "你好请问今天天气怎么样。我想去公园散步。因为下雨了所以带伞。如果努力学习就能取得好成绩。"
        "一加一等于二。二加二等于四。三乘以三等于九。十除以二等于五。"
        "地球绕着太阳转。月亮绕着地球转。光速每秒三十万公里。声音在空气中传播。")
filters=["q_conv_predelta","k_conv_predelta","v_conv_predelta","gate","beta_sigmoid","z","final_output","linear_attn_out","hc_mixed"]
args=[exe,"-m",model,"-p",prompt,"-ngl","99","-c","512","-n","0"]
for f in filters: args+=["--tensor-filter",f]
print("扩batch dump:",len(prompt),"字",flush=True)
r=subprocess.run(args,env=env,capture_output=True,text=True,encoding="utf-8",errors="replace")
print("rc",r.returncode,flush=True)
def loaddir(D):
    mf=[json.loads(l) for l in open(f"{D}/manifest.jsonl",encoding="utf-8")]
    def get(name,L=0):
        for e in mf:
            if e["name"]==f"{name}-{L}":
                a=np.fromfile(f"{D}/{e['file']}",dtype=np.float32).astype(np.float64)
                return a.reshape(e["ne"][3],e["ne"][2],e["ne"][1],e["ne"][0])
        return None
    return get
g3=loaddir(r"C:\权重研究\reverse_35b\activations_long3"); g4=loaddir(D4)
g2=loaddir(r"C:\权重研究\reverse_35b\activations_long2")
P=np.load(r"C:\权重研究\reverse_35b\activations_long\P_weight_gdn.npy")
gamma=np.load(f"{W}/blk_0_ssm_norm_weight.npy").astype(np.float64)
ssm_out=np.load(f"{W}/blk_0_ssm_out_weight.npy").astype(np.float64)
def data(get):
    q=get("q_conv_predelta")[0]; k=get("k_conv_predelta")[0]; v=get("v_conv_predelta")[0]
    gate=get("gate")[0,0]; beta=get("beta_sigmoid")[0,:,:,0]
    T=q.shape[0]; z=get("z")[0,0].reshape(T,32,128); la=get("linear_attn_out")[0,0]; hc=get("hc_mixed")[0,0]
    return dict(q=q.reshape(T,-1),k=k.reshape(T,-1),v=v.reshape(T,-1),gate=gate,beta=beta,z=z.reshape(T,-1),la=la,hc=hc,T=T)
d3=data(g3); d4=data(g4); d2=data(g2)
# 堆叠long3+long4
x=np.vstack([d3["hc"],d4["hc"]])@P.T
def stack(key): return np.vstack([d3[key],d4[key]])
qt=stack("q"); kt=stack("k"); vt=stack("v"); gat=stack("gate"); bet=stack("beta"); zt=stack("z")
Ttot=len(x); print(f"堆叠训练 {Ttot}token (long3 {d3['T']}+long4 {d4['T']}), held-out {d2['T']}",flush=True)
pinv=np.linalg.pinv(x.T)
Wq=qt.T@pinv; Wk=kt.T@pinv; Wv=vt.T@pinv; Wgate=gat.T@pinv; Wbeta=bet.T@pinv; Wz=zt.T@pinv
x2=d2["hc"]@P.T; T2=d2["T"]
qf=(x2@Wq.T).reshape(T2,16,128); kf=(x2@Wk.T).reshape(T2,16,128); vf=(x2@Wv.T).reshape(T2,32,128)
gatef=x2@Wgate.T; betaf=x2@Wbeta.T; zf=(x2@Wz.T).reshape(T2,32,128)
def cos(a,b):
    a=a.reshape(len(a),-1); b=b.reshape(len(b),-1)
    return np.mean([float(a[t]@b[t]/(np.linalg.norm(a[t])*np.linalg.norm(b[t])+1e-9)) for t in range(len(a))])
def delta(qq,kk,vv,gate,beta,z,T):
    Hv,dv=vv.shape[1],vv.shape[2]; dk=kk.shape[2]
    S=np.zeros((Hv,dk,dv)); outs=[]
    for t in range(T):
        for h in range(Hv):
            kh=h%16; S[h]*=np.exp(gate[t,h])
            kv=S[h].T@kk[t,kh]; d=(vv[t,h]-kv)*beta[t,h]
            S[h]+=np.outer(kk[t,kh],d); outs.append(S[h].T@qq[t,kh])
    raw=np.array(outs).reshape(T,Hv,dv)
    rms=raw/np.sqrt((raw**2).mean(-1,keepdims=True)+1e-6)
    return (rms*gamma)*(1/(1+np.exp(-z)))
fin=delta(qf,kf,vf,gatef,betaf,zf,T2)
print(f"[扩batch {Ttot}token全程序] held-out q{cos(qf,d2['q'].reshape(T2,16,128)):.3f}/k{cos(kf,d2['k'].reshape(T2,16,128)):.3f}/v{cos(vf,d2['v'].reshape(T2,32,128)):.3f} → linear cos{cos(fin.reshape(T2,-1)@ssm_out.T,d2['la']):.4f}",flush=True)
np.savez(f"{D4}/gdn_batch2_W.npz",Wq=Wq,Wk=Wk,Wv=Wv,Wgate=Wgate,Wbeta=Wbeta,Wz=Wz,P=P)
print("已存 gdn_batch2_W.npz",flush=True)