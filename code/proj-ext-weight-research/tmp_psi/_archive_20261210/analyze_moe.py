# 分析真实MoE激活（取每层最后一个token=预测位）：专家firing+隐神经元+写出
import json, os, sys, functools
import numpy as np
sys.path.insert(0, r"C:\aimodels\llama.cpp\gguf-py")
from gguf import GGUFReader
D = r"C:\权重研究\reverse_35b\activations"
rows = [json.loads(l) for l in open(f"{D}/manifest.jsonl", encoding="utf-8") if l.strip()]
def raw(name):
    r = next(x for x in rows if x["name"] == name)
    a = np.fromfile(f"{D}/{r['file']}", dtype=np.float32)
    ne = r["ne"]
    return a.reshape(ne[3], ne[2], ne[1], ne[0]), ne  # (ne3,ne2,ne1,ne0)

rr = GGUFReader(r"C:\aimodels\Qwen4-35B-A3B-GGUF\UD-IQ4_XS\Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf")
for f in rr.fields.values():
    if f.name == "tokenizer.ggml.tokens":
        raw_t = [bytes(f.parts[int(i)]).decode("utf-8","replace") for i in f.data]; break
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
E = np.load(r"C:\权重研究\psi_compiler_real\qwen4_35b_tensors\output_weight.npy")  # 正确unembed
En = E / np.linalg.norm(E,axis=1,keepdims=True).clip(1e-8)
def writes(d):
    cos = En @ (d/np.linalg.norm(d).clip(1e-8))
    return [vocab[int(t)] for t in np.argsort(-cos)[:6]]

out={}
for L in [11,22,39]:
    tk,_ = raw(f"ffn_moe_topk-{L}")      # (1,T,8)
    wn,_ = raw(f"ffn_moe_weights_norm-{L}")
    sw,_ = raw(f"ffn_moe_swiglu-{L}")    # (1,T,8,512)
    dn,_ = raw(f"ffn_moe_down-{L}")      # (1,T,8,2048)
    mo,_ = raw(f"ffn_moe_out-{L}")       # (1,T,2048)
    topk = tk[0,0,-1].astype(int)        # (8,)  ne=[8,T]
    w = wn[0,0,-1]                        # (8,)
    swj = sw[0,-1]                       # (8,512) ne=[512,8,T]
    dnj = dn[0,-1]                       # (8,2048)
    moe_out = mo[0,0,-1]                  # (2048,) ne=[2048,T]
    print(f"\n=== L{L} MoE (预测位) ===")
    print(f"选中专家: {topk.tolist()}  权重: {[round(float(x),3) for x in w]}")
    exp_info=[]
    for j,e in enumerate(topk):
        act = swj[j]                     # (512,)
        nz = int((np.abs(act)>0.05*np.abs(act).max()).sum())
        topn = np.argsort(-np.abs(act))[:5]
        wr = writes(dnj[j])
        exp_info.append({"expert":int(e),"weight":round(float(w[j]),3),"n_firing":nz,
                         "top_neurons":[int(x) for x in topn],"writes":wr})
        print(f"  专家{e:3d} w={w[j]:.3f} firing{nz:3d}/512 top神经元{topn.tolist()} 写{wr}")
    mw = writes(moe_out)
    print(f"  MoE总输出写: {mw}")
    out[L]={"experts":exp_info,"moe_writes":mw}
json.dump(out,open(r"C:\权重研究\reverse_35b\moe_activation_analysis.json","w",encoding="utf-8"),ensure_ascii=False,indent=1)
print("\nsaved moe_activation_analysis.json")