# 路由器律提取(漏提取的规律):gate_inp(256,2048)每行=选该专家的输入方向. token lens解码select_tokens+投影life d512
import sys, os, json, time, functools
import numpy as np, torch, torch_directml
DEV=torch_directml.device()
W=r"C:\权重研究\psi_compiler_real\qwen4_35b_tensors"; OUT=r"C:\权重研究\reverse_35b"
T=r"C:\权重研究\transfer_35b_9b"
sys.path.insert(0,r"C:\aimodels\llama.cpp\gguf-py")
from gguf import GGUFReader
r=GGUFReader(r"C:\aimodels\Qwen4-35B-A3B-GGUF\UD-IQ4_XS\Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf")
for f in r.fields.values():
    if f.name=="tokenizer.ggml.tokens":
        rt=[bytes(f.parts[int(i)]).decode("utf-8","replace") for i in f.data]; break
@functools.lru_cache(maxsize=None)
def _b2u():
    bs=list(range(33,127))+list(range(161,173))+list(range(174,256)); cs=bs[:]; n=0
    for b in range(256):
        if b not in bs: bs.append(b); cs.append(256+n); n+=1
    return dict(zip(bs,[chr(c) for c in cs]))
U2B={v:k for k,v in _b2u().items()}
def dec(s):
    try: return bytes(U2B[c] for c in s).decode("utf-8","replace")
    except KeyError: return s
vocab=[dec(s) for s in rt]
E=np.load(f"{W}/token_embd_weight.npy").astype(np.float32)
En=torch.from_numpy(E/np.linalg.norm(E,axis=1,keepdims=True).clip(1e-8)).to(DEV)
del E
# 投影矩阵口径核对
Pstr=np.load(f"{T}/procrustes_P_str.npy").astype(np.float64)
print("P_str shape=",Pstr.shape,flush=True)
life_emb=np.load(f"{T}/life_emb_str.npy").astype(np.float64)
print("life_emb_str shape=",life_emb.shape,flush=True)
def topk_gpu(cos,k=6):
    idx=torch.topk(cos,k,dim=0).indices.cpu().numpy()
    return [[vocab[int(idx[t,j])] for t in range(k)] for j in range(cos.shape[1])]
rule={}; lifekeys={}; t0=time.time()
for L in range(41):
    fp=f"{W}/blk_{L}_ffn_gate_inp_weight.npy"
    if not os.path.exists(fp): continue
    G=np.load(fp).astype(np.float32)  # (256,2048)
    norms=np.linalg.norm(G,axis=1)
    Gn=torch.from_numpy(G/np.linalg.norm(G,axis=1,keepdims=True).clip(1e-8)).to(DEV)
    cos=En@Gn.T  # (vocab,256)
    sel=topk_gpu(cos,6)
    rule[L]={e:{"select":sel[e],"norm":round(float(norms[e]),2)} for e in range(G.shape[0])}
    # 投影life d512: P_str若(512,2048)则 keys=G@P_str.T ->(256,512)
    if Pstr.shape==(512,2048):
        lk=G.astype(np.float64)@Pstr.T
    elif Pstr.shape==(2048,512):
        lk=G.astype(np.float64)@Pstr
    else:
        lk=None
    if lk is not None: lifekeys[L]=lk.astype(np.float32)
    del G,Gn,cos
    if L%10==0: print(L,"done",round(time.time()-t0),"s",flush=True)
json.dump(rule,open(f"{OUT}/router_rule.json","w",encoding="utf-8"),ensure_ascii=False)
if lifekeys:
    np.savez_compressed(f"{OUT}/router_life_keys.npz",**{f"L{k}":v for k,v in lifekeys.items()})
print("DONE",round(time.time()-t0),"s layers=",len(rule),flush=True)
# 分析:hub专家(norm高)+路由方向重叠
import numpy as np
for L in [0,11,22,39]:
    if L not in rule: continue
    ns=np.array([rule[L][e]["norm"] for e in range(256)])
    top=np.argsort(-ns)[:8]
    print(f"L{L} router norm: mean{ns.mean():.1f} max{ns.max():.1f} min{ns.min():.1f} hub专家{top.tolist()}",flush=True)
    print(f"  L{L} expert0 select={rule[L][0]['select']} expert235 select={rule[L][235]['select']}",flush=True)