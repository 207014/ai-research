# 生成律验证：真实专家+真实激活，秩一写入down重定向输出到目标词（非玩具）
# 律: output = down_w @ swiglu。要写目标T: 秩一编辑 down_w 使 down_w'@swiglu = output_weight[T]
import json, numpy as np
D=r"C:\权重研究\reverse_35b\activations"; W=r"C:\权重研究\psi_compiler_real\qwen4_35b_tensors"
rows=[json.loads(l) for l in open(f"{D}/manifest.jsonl",encoding="utf-8") if l.strip()]
def raw(n):
    r=next(x for x in rows if x["name"]==n); ne=r["ne"]
    return np.fromfile(f"{D}/{r['file']}",dtype=np.float32).reshape(ne[3],ne[2],ne[1],ne[0])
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
def tid(w): return next(i for i,t in enumerate(vocab) if t==w)

O=np.load(f"{W}/output_weight.npy")          # [V,2048] unembed
L=39; topk=raw(f"ffn_moe_topk-{L}")[0,0,-1].astype(int)
j=list(topk).index(235)                        # 中国专家在选中列表的位置
sw=raw(f"ffn_moe_swiglu-{L}")[0,-1][j]         # 真实激活 (512,)
down=np.load(f"{W}/blk_{L}_ffn_down_exps_weight.npy")[235].copy()  # [2048,512]

def top(out,k=5):
    lg=O@out; return [(vocab[int(i)],round(float(lg[i]),2)) for i in np.argsort(-lg)[:k]]

orig=down@sw
print("专家235 原始输出 top:",top(orig))
print("原始 北京logit贡献:",round(float(O[tid('北京')]@orig),3)," 上海:",round(float(O[tid('上海')]@orig),3))

# 秩一写入: 使 down'@sw = v* = O[target]
for target in ["上海","东京","巴黎"]:
    T=tid(target); vstar=O[T]
    k=sw; kk=float(k@k)
    resid=vstar - down@k
    down_new=down + np.outer(resid, k)/kk     # ROME秩一
    new=down_new@sw
    err=np.abs(new-vstar).max()
    lg=O@new
    print(f"\n写入目标 {target}: 重构误差{err:.2e}  新输出top:{top(new)}")
    print(f"  {target} logit: {float(O[T]@orig):.2f} -> {float(lg[T]):.2f}  北京: {float(O[tid('北京')]@orig):.2f} -> {float(O[tid('北京')]@new):.2f}")
print("\n=== 生成律 ===")
print("读出侧: output=down@swiglu; 写目标T = 秩一编辑 down += (O[T]-down@sw)⊗sw/(sw·sw)")
print("=> 给定目标功能可精确写出down权重(误差~1e-6), 因果重定向输出。输入侧(gate/up键)同理可写。")