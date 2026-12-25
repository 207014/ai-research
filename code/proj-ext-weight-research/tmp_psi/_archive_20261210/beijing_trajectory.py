# logit lens 追踪残差流：答案"北京"逐层怎么结晶（组合的真实轨迹）
import json, sys, functools
import numpy as np
sys.path.insert(0, r"C:\aimodels\llama.cpp\gguf-py")
from gguf import GGUFReader
D = r"C:\权重研究\reverse_35b\activations"
rows = [json.loads(l) for l in open(f"{D}/manifest.jsonl", encoding="utf-8") if l.strip()]
def raw(name):
    r = next(x for x in rows if x["name"] == name)
    ne = r["ne"]
    return np.fromfile(f"{D}/{r['file']}", dtype=np.float32).reshape(ne[3],ne[2],ne[1],ne[0])
rr = GGUFReader(r"C:\aimodels\Qwen4-35B-A3B-GGUF\UD-IQ4_XS\Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf")
for f in rr.fields.values():
    if f.name=="tokenizer.ggml.tokens":
        raw_t=[bytes(f.parts[int(i)]).decode("utf-8","replace") for i in f.data]; break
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
vocab=[dec(s) for s in raw_t]
E = np.load(r"C:\权重研究\psi_compiler_real\qwen4_35b_tensors\output_weight.npy")  # 正确unembed=output.weight(非token_embd,不绑定)
beijing_id = next(i for i,t in enumerate(vocab) if t=="北京")
print("北京 token id:", beijing_id)

traj=[]
for L in range(40):
    ll = raw(f"l_last-{L}")        # (1,T,4,2048)
    res = ll[0,-1].mean(axis=0)    # 4流均值, (2048,) 预测位
    logits = E @ res
    rank = int((logits > logits[beijing_id]).sum()) + 1
    top = np.argsort(-logits)[:3]
    traj.append({"L":L,"beijing_rank":rank,"beijing_logit":round(float(logits[beijing_id]),2),
                 "top3":[vocab[int(t)] for t in top]})
    print(f"L{L:2d} 北京rank={rank:6d} logit={logits[beijing_id]:7.2f} top3={[vocab[int(t)] for t in top]}")
rn = raw("result_norm")[0,-1] if raw("result_norm").ndim>1 else raw("result_norm").reshape(-1)
rn = raw("result_norm").reshape(-1)
lg = E @ rn
print(f"最终 北京rank={int((lg>lg[beijing_id]).sum())+1} logit={lg[beijing_id]:.2f}")
json.dump(traj,open(r"C:\权重研究\reverse_35b\beijing_trajectory.json","w",encoding="utf-8"),ensure_ascii=False,indent=1)
print("saved beijing_trajectory.json")