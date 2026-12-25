import numpy as np, json, sys
sys.path.insert(0,r"C:\aimodels\llama.cpp\gguf-py")
from gguf import GGUFReader
W=r"C:\权重研究\psi_compiler_real\qwen4_35b_tensors"
down=np.load(f"{W}/blk_39_ffn_down_exps_weight.npy").astype(np.float64)
gate=np.load(f"{W}/blk_39_ffn_gate_exps_weight.npy").astype(np.float64)
up=np.load(f"{W}/blk_39_ffn_up_exps_weight.npy").astype(np.float64)
O=np.load(f"{W}/output_weight.npy").astype(np.float64)
emb=np.load(f"{W}/token_embd_weight.npy").astype(np.float64)
rr=json.load(open(r"C:\权重研究\reverse_35b\router_rule.json",encoding="utf-8"))
r=GGUFReader(r"C:\aimodels\Qwen4-35B-A3B-GGUF\UD-IQ4_XS\Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf")
for f in r.fields.values():
    if f.name=="tokenizer.ggml.tokens":
        rt=[bytes(f.parts[int(i)]).decode("utf-8","replace") for i in f.data]; break
import functools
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
def is_cjk(s): return any('\u4e00'<=c<='\u9fff' for c in s)
def silu(g): return np.maximum(g,0)*(1/(1+np.exp(-g)))
assoc=[]
for e in range(256):
    sel=rr["39"][str(e)].get("select",[])
    for t in sel:
        ts=t.strip()
        if not is_cjk(ts): continue
        ids=[i for i,v in enumerate(vocab) if v==t]
        if not ids: continue
        x=emb[ids[0]]; x=x/(np.linalg.norm(x)+1e-9)*146.0
        out=down[e]@(silu(gate[e]@x)*(up[e]@x))
        wt=int(np.argmax(O@out)); wts=vocab[wt]
        if is_cjk(wts) and wts!=ts: assoc.append((ts,wts,e))
print(f"L39中文有意义关联{len(assoc)}条(read中文→write中文)")
print("样本:",assoc[:20])
json.dump(assoc,open(r"C:\权重研究\reverse_35b\meaningful_assoc_L39.json","w",encoding="utf-8"),ensure_ascii=False)