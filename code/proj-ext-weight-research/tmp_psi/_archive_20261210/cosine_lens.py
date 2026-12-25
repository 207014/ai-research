# 余弦归一化功能译码：去掉嵌入范数偏置（biblical假象），GPU
# 专家读/写 + 头OV读/写，方向与词向量都归一化 -> 纯方向相似度
import sys, os, json, time, functools
from collections import Counter
sys.path.insert(0, r"C:\aimodels\llama.cpp\gguf-py")
import numpy as np, torch, torch_directml
from gguf import GGUFReader
DEV = torch_directml.device()
D = r"C:\权重研究\psi_compiler_real\qwen4_35b_tensors"
OUT = r"C:\权重研究\reverse_35b"

r = GGUFReader(r"C:\aimodels\Qwen4-35B-A3B-GGUF\UD-IQ4_XS\Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf")
for f in r.fields.values():
    if f.name == "tokenizer.ggml.tokens":
        vocab = [bytes(f.parts[int(i)]).decode("utf-8","replace") for i in f.data]; break
@functools.lru_cache(maxsize=None)
def _b2u():
    bs=list(range(33,127))+list(range(161,173))+list(range(174,256)); cs=bs[:]; n=0
    for b in range(256):
        if b not in bs: bs.append(b); cs.append(256+n); n+=1
    return dict(zip(bs,[chr(c) for c in cs]))
U2B={v:k for k,v in _b2u().items()}
def tok(i):
    s=vocab[int(i)]
    try: return bytes(U2B[c] for c in s).decode("utf-8","replace")
    except KeyError: return s

E = torch.from_numpy(np.load(f"{D}/token_embd_weight.npy")).to(DEV)
En = E / E.norm(dim=1, keepdim=True).clamp(min=1e-8)   # 词向量行归一化
def topk_cos(dirs, k=5):
    # dirs [2048, n] 列归一化 -> En@dirs 余弦
    dn = dirs / dirs.norm(dim=0, keepdim=True).clamp(min=1e-8)
    idx = torch.topk(En @ dn, k, dim=0).indices.cpu().numpy()
    return [[tok(idx[t,j]) for t in range(k)] for j in range(idx.shape[1])]

res={}; t0=time.time()
def save(): json.dump(res, open(f"{OUT}/cosine_lens.json","w",encoding="utf-8"), ensure_ascii=False, indent=1)

# 专家读/写（余弦）
for L in [0,20,39]:
    down=np.load(f"{D}/blk_{L}_ffn_down_exps_weight.npy")
    gate=np.load(f"{D}/blk_{L}_ffn_gate_exps_weight.npy")
    layer={}
    for e in range(256):
        dn=torch.from_numpy(down[e]).to(DEV)   # [2048,512]
        gt=torch.from_numpy(gate[e]).to(DEV)   # [512,2048]
        wt=topk_cos(dn,3); del dn
        rt=topk_cos(gt.T,3); del gt
        layer[e]={"write_top":[w for w,_ in Counter([x[0] for x in wt]).most_common(12)],
                  "read_top":[w for w,_ in Counter([x[0] for x in rt]).most_common(12)]}
        if e%64==0: print(f"expert L{L} {e}/256 {time.time()-t0:.0f}s",flush=True)
    res[f"expert_L{L}"]=layer; save()
    del down,gate

# 头OV（余弦，U/Vh已单位化，只需En）
for L in [3,7,11,15,19,23,27,31,35,39]:
    v=torch.from_numpy(np.load(f"{D}/blk_{L}_attn_v_weight.npy")).to(DEV)
    o=torch.from_numpy(np.load(f"{D}/blk_{L}_attn_output_weight.npy")).to(DEV)
    heads={}
    for h in range(16):
        kv=h//8
        OV=o[:,h*256:(h+1)*256] @ v[kv*256:(kv+1)*256,:]
        U,S,Vh=torch.linalg.svd(OV,full_matrices=False)
        U=U.to(DEV); Vh=Vh.to(DEV)
        wt=topk_cos(U[:,:3],5); rt=topk_cos(Vh[:3].T,5)
        heads[h]={"write":[x[0] for x in wt],"read":[x[0] for x in rt]}
        del OV,U,S,Vh
    res[f"head_L{L}"]=heads; save(); del v,o
    print(f"head L{L} done {time.time()-t0:.0f}s",flush=True)
print(f"DONE {time.time()-t0:.0f}s",flush=True)