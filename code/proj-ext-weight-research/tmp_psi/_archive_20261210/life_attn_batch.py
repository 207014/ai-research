# 注意力batch杠杆:堆叠long3+long4注意力输出拟合,held-out泛化(GDN同法0.79→0.934)
import os, subprocess, numpy as np, json
W=r"C:\权重研究\psi_compiler_real\qwen4_35b_tensors"
D4=r"C:\权重研究\reverse_35b\attn_long4"
os.makedirs(D4,exist_ok=True)
mf4=os.path.join(D4,"manifest.jsonl")
if not os.path.exists(mf4):
    env=dict(os.environ,LLAMA_DUMP_DIR=D4)
    exe=r"C:\aimodels\llama.cpp\build\bin\Release\llama-eval-callback.exe"
    model=r"C:\aimodels\Qwen4-35B-A3B-GGUF\UD-IQ4_XS\Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"
    prompt=("The capital of France is Paris. The capital of Japan is Tokyo. Water boils at one hundred degrees. "
            "Ice melts at zero degrees. The sun rises in the east. Plants need sunlight to grow. "
            "你好请问今天天气怎么样。我想去公园散步。因为下雨了所以带伞。如果努力学习就能取得好成绩。"
            "一加一等于二。二加二等于四。三乘以三等于九。十除以二等于五。"
            "地球绕着太阳转。月亮绕着地球转。光速每秒三十万公里。声音在空气中传播。")
    filters=["attn_output","hc_mixed"]
    args=[exe,"-m",model,"-p",prompt,"-ngl","99","-c","512","-n","0"]
    for f in filters: args+=["--tensor-filter",f]
    print("attn long4 dump",flush=True)
    r=subprocess.run(args,env=env,capture_output=True,text=True,encoding="utf-8",errors="replace")
    print("rc",r.returncode,flush=True)
def loaddir(D):
    mf=[json.loads(l) for l in open(f"{D}/manifest.jsonl",encoding="utf-8")]
    def get(name,L=3):
        for e in mf:
            if e["name"]==f"{name}-{L}":
                a=np.fromfile(f"{D}/{e['file']}",dtype=np.float32).astype(np.float64)
                return a.reshape(e["ne"][3],e["ne"][2],e["ne"][1],e["ne"][0])
        return None
    return get
g3=loaddir(r"C:\权重研究\reverse_35b\attn_long"); g4=loaddir(D4)
g2=loaddir(r"C:\权重研究\reverse_35b\attn_long2")
P=np.load(r"C:\权重研究\reverse_35b\attn_long\P_attn.npy")
def data(get): return get("attn_output")[0,0], get("hc_mixed")[0,0]
ao3,hc3=data(g3); ao4,hc4=data(g4); ao2,hc2=data(g2)
x=np.vstack([hc3,hc4])@P.T; ao=np.vstack([ao3,ao4]); x2=hc2@P.T
Ttot=len(x); print(f"注意力batch {Ttot}token (long3 {len(ao3)}+long4 {len(ao4)}), held-out {len(ao2)}",flush=True)
Wmat=ao.T@np.linalg.pinv(x.T); fit=x2@Wmat.T
def cos(a,b):
    return np.mean([float(a[t]@b[t]/(np.linalg.norm(a[t])*np.linalg.norm(b[t])+1e-9)) for t in range(len(a))])
print(f"[注意力batch {Ttot}token] held-out cos{cos(fit,ao2):.4f} (111token=0.7814)",flush=True)
np.savez(r"C:\权重研究\reverse_35b\attn_long4\attn_batch_W.npz",W=Wmat,P=P)