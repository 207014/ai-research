# 分析原版35B真实激活：logits预测 + 残差流逐层演化 + FFN输出
import json, os, sys, functools
import numpy as np
sys.path.insert(0, r"C:\aimodels\llama.cpp\gguf-py")
from gguf import GGUFReader
D = r"C:\权重研究\reverse_35b\activations"
rows = [json.loads(l) for l in open(f"{D}/manifest.jsonl", encoding="utf-8") if l.strip()]
def load(name):
    r = next(x for x in rows if x["name"] == name)
    a = np.fromfile(f"{D}/{r['file']}", dtype=np.float32)
    ne = r["ne"]
    return a.reshape(ne[3], ne[2], ne[1], ne[0]).squeeze()

# 词表解码
rr = GGUFReader(r"C:\aimodels\Qwen4-35B-A3B-GGUF\UD-IQ4_XS\Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf")
for f in rr.fields.values():
    if f.name == "tokenizer.ggml.tokens":
        raw = [bytes(f.parts[int(i)]).decode("utf-8","replace") for i in f.data]; break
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
vocab=[dec(s) for s in raw]

logits = load("result_output").reshape(-1)
top = np.argsort(-logits)[:8]
print("=== 原版预测 '中国的首都是' -> ===")
for i in top: print(f"  {vocab[int(i)]!r}  logit={logits[i]:.2f}")

print("\n=== 残差流逐层演化（l_last，4流均值范数）===")
emb = load("model.input_embed")
print(f"  输入嵌入 shape {emb.shape} norm {np.linalg.norm(emb,axis=-1).mean():.3f}")
for L in range(40):
    ll = load(f"l_last-{L}")
    ff = load(f"ffn_out-{L}")
    # l_last [T,4,2048] or [4,2048] etc; 取每token残差范数
    ll_flat = ll.reshape(-1, 2048)
    ff_flat = ff.reshape(-1, 2048)
    print(f"  L{L:2d} 残差norm {np.linalg.norm(ll_flat,axis=-1).mean():8.3f}  FFN输出norm {np.linalg.norm(ff_flat,axis=-1).mean():8.3f}")
rn = load("result_norm").reshape(-1)
print(f"  最终norm向量范数 {np.linalg.norm(rn):.3f}")