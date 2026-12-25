# batch杠杆:长多样prompt(100+token一次dump)拟合Wq/Wk/Wv vs 27token,held-out泛化对比
import os, subprocess, numpy as np, json
D3=r"C:\权重研究\reverse_35b\activations_long3"; W=r"C:\权重研究\psi_compiler_real\qwen4_35b_tensors"
os.makedirs(D3,exist_ok=True)
mf3=os.path.join(D3,"manifest.jsonl")
if os.path.exists(mf3): os.remove(mf3)
env=dict(os.environ,LLAMA_DUMP_DIR=D3)
exe=r"C:\aimodels\llama.cpp\build\bin\Release\llama-eval-callback.exe"
model=r"C:\aimodels\Qwen4-35B-A3B-GGUF\UD-IQ4_XS\Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"
prompt=("中国的首都是北京。法国的首都是巴黎。日本的首都是东京。德国的首都是柏林。意大利的首都是罗马。"
        "熊猫吃竹子。老虎吃肉。兔子吃草。牛吃草。猫吃鱼。狗啃骨头。"
        "沙子做玻璃。木材做纸。铁矿炼钢。棉花织布。葡萄酿酒。"
        "天空是蓝色。草地是绿色。火焰是红色。雪花是白色。泥土是棕色。"
        "一年有四季。一周有七天。一天有二十四小时。三角形有三条边。正方形有四条边。")
filters=["q_conv_predelta","k_conv_predelta","v_conv_predelta","gate","beta_sigmoid","z","final_output","linear_attn_out","hc_mixed"]
args=[exe,"-m",model,"-p",prompt,"-ngl","99","-c","512","-n","0"]
for f in filters: args+=["--tensor-filter",f]
print("batch长多样dump:",len(prompt),"字",flush=True)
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
g3=loaddir(D3); g2=loaddir(r"C:\权重研究\reverse_35b\activations_long2")
P_weight=np.load(r"C:\权重研究\reverse_35b\activations_long\P_weight_gdn.npy")
gamma=np.load(f"{W}/blk_0_ssm_norm_weight.npy").astype(np.float64)
ssm_out=np.load(f"{W}/blk_0_ssm_out_weight.npy").astype(np.float64)
def data(get):
    q=get("q_conv_predelta")[0]; k=get("k_conv_predelta")[0]; v=get("v_conv_predelta")[0]
    gate=get("gate")[0,0]; beta=get("beta_sigmoid")[0,:,:,0]
    T=q.shape[0]; z=get("z")[0,0].reshape(T,32,128); la=get("linear_attn_out")[0,0]; hc=get("hc_mixed")[0,0]
    return q,k,v,gate,beta,z,la,hc
q3,k3,v3,ga3,be3,z3,la3,hc3=data(g3); q2,k2,v2,ga2,be2,z2,la2,hc2=data(g2)
T3=len(q3); T2=len(q2)
print(f"batch训练序列 {T3}token (vs 27), held-out {T2}token",flush=True)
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
x3=hc3@P_weight.T; x2=hc2@P_weight.T
Wq=q3.reshape(T3,-1).T@np.linalg.pinv(x3.T); Wk=k3.reshape(T3,-1).T@np.linalg.pinv(x3.T); Wv=v3.reshape(T3,-1).T@np.linalg.pinv(x3.T)
qf=(x2@Wq.T).reshape(T2,16,128); kf=(x2@Wk.T).reshape(T2,16,128); vf=(x2@Wv.T).reshape(T2,32,128)
fin=delta(qf,kf,vf,ga2,be2,z2,T2)
print(f"[batch {T3}token拟合] held-out q{cos(qf,q2):.3f}/k{cos(kf,k2):.3f}/v{cos(vf,v2):.3f} → linear cos{cos(fin.reshape(T2,-1)@ssm_out.T,la2):.4f}",flush=True)
np.savez(f"{D3}/gdn_batch_W.npz",Wq=Wq,Wk=Wk,Wv=Wv,P=P_weight)
print("已存 gdn_batch_W.npz",flush=True)