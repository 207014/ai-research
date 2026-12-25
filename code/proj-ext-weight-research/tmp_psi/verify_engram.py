# Engram查表原理独立实现+验证：n-gram哈希→160M表gather→ple_embd
import json, os, numpy as np
D=r"C:\权重研究\reverse_35b\activations"
if not os.path.exists(os.path.join(D,"manifest.jsonl")):   # 旧转储已移 D（49号§5.3），回退 D 归档
    D=r"D:\权重研究_dump\old_activations_archive\activations"
rows=[json.loads(l) for l in open(f"{D}/manifest.jsonl",encoding="utf-8") if l.strip()]
def ri(i):
    r=rows[i]; ne=r["ne"]; return np.fromfile(f"{D}/{r['file']}",dtype=np.float32).reshape(ne[3],ne[2],ne[1],ne[0])
def fa(n): return [i for i,r in enumerate(rows) if r["name"]==n]
M=np.array([23703573157769,20109073645365,8052911324071],dtype=np.uint64)
OFF=np.array([0,10000019,20000098,30000201,40000322,50000461,60000602,70000771,80000960,90001183,100001412,110001659,120001912,130002173,140002444,150002747],dtype=np.uint64)
VS=np.array([10000019,10000079,10000103,10000121,10000139,10000141,10000169,10000189,10000223,10000229,10000247,10000253,10000261,10000271,10000303,10000339],dtype=np.uint64)
EOS=248044; ngram=3; per=8
table=np.load(r"D:\qwen4_35b_engram\per_layer_token_embd_fp16.npy",mmap_mode="r")  # (160M,128)

def ple_lookup(tokens):
    T=len(tokens); idx=np.zeros((T,16),dtype=np.int64)
    for i in range(T):
        ctx=[tokens[i]]
        cut=False
        for s in range(1,ngram):
            t=tokens[i-s] if i-s>=0 else -1
            cut=cut or t<0 or t==EOS
            ctx.append(EOS if cut else t)
        for n in range(2,ngram+1):
            mixed=np.uint64(ctx[0])*M[0]
            for j in range(1,n):
                mixed=mixed^(np.uint64(ctx[j])*M[j])
            base=(n-2)*per
            for g in range(per):
                h=base+g
                idx[i,h]=int(mixed%VS[h]+OFF[h])
    emb=table[idx.reshape(-1)].astype(np.float32).reshape(T,16,128).reshape(T,2048)
    return emb,idx

tokens=[96328,102357,96878]
emb,idx=ple_lookup(tokens)
real=ri(fa("ple_embd")[0])[0,0]   # (3,2048)
c=np.corrcoef(emb.reshape(-1),real.reshape(-1))[0,1]
rel=np.abs(emb-real).max()/(np.abs(real).max()+1e-9)
print(f"Engram独立查表 vs dump ple_embd: corr{c:.6f} rel{rel:.3e}")
print("token0查表idx前4:",idx[0,:4].tolist())
print("emb norm",np.linalg.norm(emb,axis=-1),"real norm",np.linalg.norm(real,axis=-1))