# 思考协同分析：35B推理"鸟会飞麻雀是鸟所以麻雀会→飞"哪个头复制飞(归纳)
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
# tokens: 鸟0会1飞2麻3雀4是5鸟6所7以8麻9雀10会11
fei_pos=2
print("=== 各注意力层末token注意分布(找复制飞的归纳头) ===")
copy_heads=[]
for L in [3,7,11,15,19,23,27,31,35,39]:
    Q=ri(fa(f"Qcur-{L}")[0])[0]   # (T,16,256)
    K=ri(fa(f"Kcur-{L}")[1])[0]   # (T,2,256)
    Tn=Q.shape[0]
    for h in range(16):
        kv=h//8
        s=Q[-1,h]@K[:,kv].T/16.0  # (Tn,)
        s=np.exp(s-s.max()); s/=s.sum()
        attn_pos=int(s.argmax())
        if attn_pos==fei_pos and s[fei_pos]>0.3:
            copy_heads.append((L,h,round(float(s[fei_pos]),3)))
    # 该层整体注意飞的程度
    s_all=[]
    for h in range(16):
        kv=h//8; s=Q[-1,h]@K[:,kv].T/16.0; s=np.exp(s-s.max()); s/=s.sum(); s_all.append(s[fei_pos])
    print(f"  L{L}: 16头注意飞位置均值{np.mean(s_all):.3f} max{np.max(s_all):.3f}")
print(f"\n=== 复制飞的归纳头(注意飞位置>0.3) ===")
print(copy_heads[:20])
print(f"共{len(copy_heads)}个头次复制飞")
# 飞的结晶
print("\n=== 飞结晶轨迹 ===")
fei_id=next(i for i,t in enumerate(vocab) if t=="飞")
for L in [3,15,27,35,39]:
    res=ri(fa(f"l_last-{L}")[0])[0].reshape(-1,4,2048)[-1].mean(0)
    lg=O@res; rank=int((lg>lg[fei_id]).sum())+1
    print(f"  L{L} 飞rank={rank}")
json.dump({"copy_heads":copy_heads},open(r"C:\权重研究\reverse_35b\reasoning_composition.json","w",encoding="utf-8"),ensure_ascii=False,indent=1)
print("saved reasoning_composition.json")