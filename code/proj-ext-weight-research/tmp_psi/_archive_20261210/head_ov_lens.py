# 35B 注意力头 OV 电路功能译码（GPU）：每个头 读什么->写什么
# OV = W_V @ W_O (2048x2048)，SVD主方向：输入侧unembed=读，输出侧unembed=写
# 输出: reverse_35b/head_ov_lens.json
import sys, os, json, time
sys.path.insert(0, r"C:\aimodels\llama.cpp\gguf-py")
import numpy as np
import torch
import torch_directml
from gguf import GGUFReader

DEV = torch_directml.device()
D = r"C:\权重研究\psi_compiler_real\qwen4_35b_tensors"
OUT = r"C:\权重研究\reverse_35b"

r = GGUFReader(r"C:\aimodels\Qwen4-35B-A3B-GGUF\UD-IQ4_XS\Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf")
for f in r.fields.values():
    if f.name == "tokenizer.ggml.tokens":
        vocab = [bytes(f.parts[int(i)]).decode("utf-8", "replace") for i in f.data]
        break
def tok(i): return vocab[int(i)]
import functools
@functools.lru_cache(maxsize=None)
def _b2u():
    bs = list(range(33,127))+list(range(161,173))+list(range(174,256)); cs=bs[:]; n=0
    for b in range(256):
        if b not in bs: bs.append(b); cs.append(256+n); n+=1
    return dict(zip(bs,[chr(c) for c in cs]))
_U2B = {v:k for k,v in _b2u().items()}
def tok(i):
    s = vocab[int(i)]
    try: return bytes(_U2B[c] for c in s).decode("utf-8","replace")
    except KeyError: return s

E = torch.from_numpy(np.load(f"{D}/token_embd_weight.npy")).to(DEV)  # [V,2048]
ATTN_LAYERS = [3, 7, 11, 15, 19, 23, 27, 31, 35, 39]
result = {}
t0 = time.time()
for L in ATTN_LAYERS:
    v = torch.from_numpy(np.load(f"{D}/blk_{L}_attn_v_weight.npy")).to(DEV)      # [512,2048]
    o = torch.from_numpy(np.load(f"{D}/blk_{L}_attn_output_weight.npy")).to(DEV) # [2048,4096]
    heads = {}
    for h in range(16):
        kv = h // 8
        Wv = v[kv*256:(kv+1)*256, :]          # [256,2048] out=256,in=2048
        Wo = o[:, h*256:(h+1)*256]            # [2048,256] out=2048,in=256
        OV = Wo @ Wv                          # [2048,2048] 残差->残差
        U, S, Vh = torch.linalg.svd(OV, full_matrices=False)  # DML无SVD,CPU回退
        U = U.to(DEV); Vh = Vh.to(DEV); S = S.to(DEV)
        k = 3
        out_dir = U[:, :k]                    # [2048,k] 写方向(左奇异)
        in_dir = Vh[:k].T                     # [2048,k] 读方向(右奇异)
        wtop = torch.topk(E @ out_dir, 5, dim=0).indices.cpu().numpy()   # [5,k]
        rtop = torch.topk(E @ in_dir, 5, dim=0).indices.cpu().numpy()
        heads[h] = {
            "sv": [round(float(x), 2) for x in S[:k].cpu().tolist()],
            "write": [[tok(wtop[t, j]) for t in range(5)] for j in range(k)],
            "read": [[tok(rtop[t, j]) for t in range(5)] for j in range(k)],
        }
        del OV, U, S, Vh
    result[L] = heads
    with open(f"{OUT}/head_ov_lens.json", "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=1)
    del v, o
    print(f"L{L} 16 heads done {time.time()-t0:.0f}s", flush=True)

with open(f"{OUT}/head_ov_lens.json", "w", encoding="utf-8") as f:
    json.dump(result, f, ensure_ascii=False, indent=1)
print(f"DONE {time.time()-t0:.0f}s -> {OUT}/head_ov_lens.json", flush=True)