# 注意力激活匹配编译(GDN同方法):life残差→attn_output写律拟合,held-out泛化验
import os, subprocess, numpy as np, json
W=r"C:\权重研究\psi_compiler_real\qwen4_35b_tensors"
D2=r"C:\权重研究\reverse_35b\attn_long2"
os.makedirs(D2,exist_ok=True)
mf2=os.path.join(D2,"manifest.jsonl")
if not os.path.exists(mf2):
    env=dict(os.environ,LLAMA_DUMP_DIR=D2)
    exe=r"C:\aimodels\llama.cpp\build\bin\Release\llama-eval-callback.exe"
    model=r"C:\aimodels\Qwen4-35B-A3B-GGUF\UD-IQ4_XS\Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"
    prompt="熊猫吃竹子。老虎吃肉。兔子吃草。请问熊猫吃什么？"
    filters=["Qcur","Kcur","Vcur","attn_output","hc_mixed"]
    args=[exe,"-m",model,"-p",prompt,"-ngl","99","-c","512","-n","0"]
    for f in filters: args+=["--tensor-filter",f]
    print("attn held-out dump",flush=True)
    r=subprocess.run(args,env=env,capture_output=True,text=True,encoding="utf-8",errors="replace")
    print("rc",r.returncode,flush=True)
else:
    print("held-out dump已存在跳过",flush=True)
def loaddir(D):
    mf=[json.loads(l) for l in open(f"{D}/manifest.jsonl",encoding="utf-8")]
    def get(name,L=3):
        for e in mf:
            if e["name"]==f"{name}-{L}":
                a=np.fromfile(f"{D}/{e['file']}",dtype=np.float32).astype(np.float64)
                return a.reshape(e["ne"][3],e["ne"][2],e["ne"][1],e["ne"][0])
        return None
    return get
g1=loaddir(r"C:\权重研究\reverse_35b\attn_long"); g2=loaddir(D2)
Pstr=np.load(r"C:\权重研究\transfer_35b_9b\procrustes_P_str.npy").astype(np.float64)
# 注意力权重导出基底:blk_3 attn_q/k/v vstack SVD
Wqkv=np.vstack([np.load(f"{W}/blk_3_attn_{n}_weight.npy").astype(np.float64) for n in ["q","k","v"]])
_,_,Vt=np.linalg.svd(Wqkv,full_matrices=False); P_attn=Vt[:512]
def data(get):
    ao=get("attn_output")[0,0]; hc=get("hc_mixed")[0,0]
    return ao,hc
ao1,hc1=data(g1); ao2,hc2=data(g2)
T1=len(ao1); T2=len(ao2)
print(f"注意力训练{T1}token held-out{T2}token, attn_output{ao1.shape}",flush=True)
def cos(a,b):
    return np.mean([float(a[t]@b[t]/(np.linalg.norm(a[t])*np.linalg.norm(b[t])+1e-9)) for t in range(len(a))])
for name,P in [("P_str",Pstr),("P_attn(wqkv SVD)",P_attn)]:
    x1=hc1@P.T; x2=hc2@P.T
    Wmat=ao1.T@np.linalg.pinv(x1.T)
    fit=x2@Wmat.T
    print(f"[{name}] 注意力输出 held-out cos{cos(fit,ao2):.4f} (样本内{cos(x1@Wmat.T,ao1):.4f})",flush=True)
np.save(r"C:\权重研究\reverse_35b\attn_long\P_attn.npy",P_attn)