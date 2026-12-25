# 对比六类任务的线路分工：预测词/MoE专家功能/注意力/PLE门控/GDN写强度
import json, os, numpy as np, sys, functools
sys.path.insert(0,r"C:\aimodels\llama.cpp\gguf-py")
from gguf import GGUFReader
W=r"C:\权重研究\psi_compiler_real\qwen4_35b_tensors"
base=r"C:\权重研究\reverse_35b\multitask"
O=np.load(f"{W}/output_weight.npy")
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
def writes(v,k=4):
    lg=O@v; return [vocab[int(i)] for i in np.argsort(-lg)[:k]]

tasks=["fact","math","reason","dialogue","code","translate"]
summary={}
for name in tasks:
    D=os.path.join(base,name)
    mf=os.path.join(D,"manifest.jsonl")
    if not os.path.exists(mf): print(name,"无dump"); continue
    rows=[json.loads(l) for l in open(mf,encoding="utf-8") if l.strip()]
    def raw(n):
        r=next((x for x in rows if x["name"]==n),None)
        if r is None: return None
        ne=r["ne"]; return np.fromfile(os.path.join(D,r["file"]),dtype=np.float32).reshape(ne[3],ne[2],ne[1],ne[0])
    ro=raw("result_output")
    pred=vocab[int(np.argmax(ro.reshape(-1)))] if ro is not None else "?"
    # MoE L39
    tk=raw("ffn_moe_topk-39"); wn=raw("ffn_moe_weights_norm-39"); dn=raw("ffn_moe_down-39")
    moe_info=[]
    if tk is not None:
        topk=tk.reshape(-1).astype(int)[:8]; w=wn.reshape(-1)[:8]
        d=dn.reshape(-1,8,2048) if dn.ndim>=3 else dn.reshape(8,2048)
        for j,e in enumerate(topk):
            dj=d[j] if d.ndim==2 else d[0,j]
            moe_info.append((int(e),round(float(w[j]),2),writes(dj,3)))
    ao=raw("attn_output-39")
    attn_w=writes(ao.reshape(-1,2048)[-1],3) if ao is not None else []
    pg=raw("ple_gate-1")
    ple=float(pg.mean()) if pg is not None else None
    beta=raw("beta_sigmoid-0")
    bmean=float(beta.mean()) if beta is not None else None
    summary[name]={"pred":pred,"moe":moe_info,"attn":attn_w,"ple_gate":ple,"beta0":bmean}
    print(f"\n=== {name} → 预测 {pred!r} ===")
    print(f"  MoE L39专家: {[(e,w,wr) for e,w,wr in moe_info[:4]]}")
    print(f"  注意力写: {attn_w}  PLE门控均值: {ple}  GDN写强度L0: {bmean}")
json.dump(summary,open(os.path.join(base,"comparison.json"),"w",encoding="utf-8"),ensure_ascii=False,indent=1)
print("\nsaved comparison.json")