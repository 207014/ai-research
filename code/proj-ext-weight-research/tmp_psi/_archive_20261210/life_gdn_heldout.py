# held-out泛化验:不同prompt dump,用同一套编译Wq/Wk/Wv,看GDN输出是否泛化(非过拟合)
import os, subprocess, numpy as np, json
D2=r"C:\权重研究\reverse_35b\activations_long2"; W=r"C:\权重研究\psi_compiler_real\qwen4_35b_tensors"
os.makedirs(D2,exist_ok=True)
mf2=os.path.join(D2,"manifest.jsonl")
if os.path.exists(mf2): os.remove(mf2)
env=dict(os.environ,LLAMA_DUMP_DIR=D2)
exe=r"C:\aimodels\llama.cpp\build\bin\Release\llama-eval-callback.exe"
model=r"C:\aimodels\Qwen4-35B-A3B-GGUF\UD-IQ4_XS\Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"
prompt="熊猫吃竹子。老虎吃肉。兔子吃草。请问熊猫吃什么？"
filters=["q_conv_predelta","k_conv_predelta","v_conv_predelta","gate","beta_sigmoid","z","final_output","linear_attn_out","hc_mixed"]
args=[exe,"-m",model,"-p",prompt,"-ngl","99","-c","512","-n","0"]
for f in filters: args+=["--tensor-filter",f]
print("held-out dump:",prompt,flush=True)
r=subprocess.run(args,env=env,capture_output=True,text=True,encoding="utf-8",errors="replace")
print("rc",r.returncode,flush=True)
mf=[json.loads(l) for l in open(mf2,encoding="utf-8")]
def get(name,L=0):
    for e in mf:
        if e["name"]==f"{name}-{L}":
            a=np.fromfile(f"{D2}/{e['file']}",dtype=np.float32).astype(np.float64)
            return a.reshape(e["ne"][3],e["ne"][2],e["ne"][1],e["ne"][0])
    return None
L=0
q=get("q_conv_predelta",L)[0]; k=get("k_conv_predelta",L)[0]; v=get("v_conv_predelta",L)[0]
gate=get("gate",L)[0,0]; beta=get("beta_sigmoid",L)[0,:,:,0]
T=q.shape[0]; z=get("z",L)[0,0].reshape(T,32,128)
la=get("linear_attn_out",L)[0,0]; hc=get("hc_mixed",L)[0,0]
gamma=np.load(f"{W}/blk_{L}_ssm_norm_weight.npy").astype(np.float64)
ssm_out=np.load(f"{W}/blk_{L}_ssm_out_weight.npy").astype(np.float64)
cw=np.load(r"C:\权重研究\reverse_35b\activations_long\gdn_compile_W.npz")
Wq=cw["Wq"]; Wk=cw["Wk"]; Wv=cw["Wv"]; Pstr=cw["Pstr"]
Hk,dk=q.shape[1],q.shape[2]; Hv,dv=v.shape[1],v.shape[2]
x=hc@Pstr.T
qf=(x@Wq.T).reshape(T,Hk,dk); kf=(x@Wk.T).reshape(T,Hk,dk); vf=(x@Wv.T).reshape(T,Hv,dv)
def cos(a,b):
    a=a.reshape(len(a),-1); b=b.reshape(len(b),-1)
    return np.mean([float(a[t]@b[t]/(np.linalg.norm(a[t])*np.linalg.norm(b[t])+1e-9)) for t in range(len(a))])
print(f"[held-out {T}token] 激活拟合 q cos{cos(qf,q):.4f} k cos{cos(kf,k):.4f} v cos{cos(vf,v):.4f}",flush=True)
def delta(qq,kk,vv):
    S=np.zeros((Hv,dk,dv)); outs=[]
    for t in range(T):
        for h in range(Hv):
            kh=h%16; S[h]*=np.exp(gate[t,h])
            kv=S[h].T@kk[t,kh]; d=(vv[t,h]-kv)*beta[t,h]
            S[h]+=np.outer(kk[t,kh],d); outs.append(S[h].T@qq[t,kh])
    raw=np.array(outs).reshape(T,Hv,dv)
    rms=raw/np.sqrt((raw**2).mean(-1,keepdims=True)+1e-6)
    return (rms*gamma)*(1/(1+np.exp(-z)))
fin_f=delta(qf,kf,vf)
print(f"[held-out] 编译W→delta输出 linear cos{cos(fin_f.reshape(T,-1)@ssm_out.T,la):.4f} (泛化判据)",flush=True)
fin_t=delta(q,k,v)
print(f"[held-out] 真q/k/v→delta linear cos{cos(fin_t.reshape(T,-1)@ssm_out.T,la):.4f} (程序基线)",flush=True)