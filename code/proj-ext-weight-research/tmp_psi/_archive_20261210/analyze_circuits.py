# 全线路组件真实激活分析：GDN记忆/注意力/ indexer选择/ PLE知识注入/超连接
import json, numpy as np
D=r"C:\权重研究\reverse_35b\activations"; W=r"C:\权重研究\psi_compiler_real\qwen4_35b_tensors"
rows=[json.loads(l) for l in open(f"{D}/manifest.jsonl",encoding="utf-8") if l.strip()]
def raw(n):
    r=next(x for x in rows if x["name"]==n); ne=r["ne"]
    return np.fromfile(f"{D}/{r['file']}",dtype=np.float32).reshape(ne[3],ne[2],ne[1],ne[0])
O=np.load(f"{W}/output_weight.npy")
import sys, functools
sys.path.insert(0,r"C:\aimodels\llama.cpp\gguf-py")
from gguf import GGUFReader
rr=GGUFReader(r"C:\aimodels\Qwen4-35B-A3B-GGUF\UD-IQ4_XS\Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf")
for f in rr.fields.values():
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
def writes(v,k=5):
    lg=O@v; return [vocab[int(i)] for i in np.argsort(-lg)[:k]]

print("=== GDN 序列记忆（30层）===")
for L in [0,10,20,29]:
    st=raw(f"state_predelta-{L}")       # 递归态 S
    beta=raw(f"beta_sigmoid-{L}")       # 写强度
    a=raw(f"a_softplus-{L}")            # 衰减输入
    out=raw(f"linear_attn_out-{L}")
    print(f"L{L:2d} 态shape{st.shape} 态norm{np.linalg.norm(st):.2f} 写强度β均值{beta.mean():.3f} 衰减输入均值{a.mean():.3f} 输出norm{np.linalg.norm(out):.2f}")

print("\n=== 注意力输出功能（正确矩阵output.weight）===")
for L in [3,11,19,27,35,39]:
    ao=raw(f"attn_output-{L}")
    v=ao.reshape(-1,2048)[-1]           # 预测位
    print(f"L{L:2d} attn写: {writes(v)}")

print("\n=== Indexer 稀疏选择（长上下文选关键）===")
for L in [3,39]:
    try:
        sc=raw(f"indexer_score-{L}"); tk=raw(f"indexer_top_k-{L}")
        print(f"L{L} score shape{sc.shape} top_k shape{tk.shape} top_k值{tk.reshape(-1)[:8].tolist()}")
    except StopIteration: print(f"L{L} 无indexer")

print("\n=== PLE/Engram 知识注入 ===")
for n in ["ple_gate","ple_gated_value","ple_conv_out"]:
    try:
        x=raw(n); print(f"{n} shape{x.shape} norm{np.linalg.norm(x):.3f} 均值{x.mean():.4f}")
        if n=="ple_gated_value":
            v=x.reshape(-1,2048)[-1]; print(f"  注入知识写: {writes(v)}")
    except StopIteration: print(n,"无")

print("\n=== 超连接 4流混合 ===")
hm=raw("hc_mixed-39"); hg=raw("hc_gate-39")
print(f"L39 hc_mixed shape{hm.shape} hc_gate shape{hg.shape} gate均值{hg.mean():.3f} gate范围[{hg.min():.3f},{hg.max():.3f}]")