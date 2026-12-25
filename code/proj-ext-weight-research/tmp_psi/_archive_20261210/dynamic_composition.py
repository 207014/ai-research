# 动态组合分析：真实激活下专家firing序列+残差结晶=智能的动态程序流
import json, numpy as np, sys, functools
D=r"C:\权重研究\reverse_35b\activations"; W=r"C:\权重研究\psi_compiler_real\qwen4_35b_tensors"
rows=[json.loads(l) for l in open(f"{D}/manifest.jsonl",encoding="utf-8") if l.strip()]
def ri(i):
    r=rows[i]; ne=r["ne"]; return np.fromfile(f"{D}/{r['file']}",dtype=np.float32).reshape(ne[3],ne[2],ne[1],ne[0])
def fa(n): return [i for i,r in enumerate(rows) if r["name"]==n]
O=np.load(f"{W}/output_weight.npy").astype(np.float32)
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
bj=next(i for i,t in enumerate(vocab) if t=="北京")

print("=== 动态组合：专家firing序列（中国的首都是→北京）===")
firing_seq=[]
for L in range(40):
    tk=fa(f"ffn_moe_topk-{L}")
    if not tk: continue
    experts=ri(tk[0]).reshape(-1).astype(int)
    # 预测位专家（最后8个或前8）
    e8=experts[-8:] if len(experts)>=8 else experts
    firing_seq.append((L,e8.tolist()))
    if L%4==0 or L>=36:
        wn=fa(f"ffn_moe_weights_norm-{L}")
        w=ri(wn[0]).reshape(-1)[-8:] if wn else []
        print(f"  L{L:2d} firing专家{e8.tolist()} 权重{[round(float(x),2) for x in w]}")
# 残差结晶轨迹
print("\n=== 残差结晶（北京rank逐层）===")
for L in [0,10,20,28,31,33,35,37,39]:
    ll=fa(f"l_last-{L}")
    if not ll: continue
    res=ri(ll[0])[0]  # (T,4,2048) or (4,2048)
    res=res.reshape(-1,4,2048)[-1].mean(0)  # 预测位4流均值
    lg=O@res; rank=int((lg>lg[bj]).sum())+1
    print(f"  L{L:2d} 北京rank={rank}")
# 专家复用：哪些专家跨多层firing（组合枢纽）
from collections import Counter
all_e=Counter()
for L,es in firing_seq:
    for e in es: all_e[e]+=1
hub=[(e,c) for e,c in all_e.most_common(10)]
print("\n=== 组合枢纽（跨层复用最多的专家）===")
print(hub)
json.dump({"firing_seq":firing_seq,"hubs":hub},open(r"C:\权重研究\reverse_35b\dynamic_composition.json","w",encoding="utf-8"),ensure_ascii=False,indent=1)
print("saved dynamic_composition.json")