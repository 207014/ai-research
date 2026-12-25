# 35B MoE 功能级译码（权重logit lens，GPU）：每个专家 读什么/写什么/什么词路由给它
# 输出: reverse_35b/expert_lens.json
import sys, os, json, time
sys.path.insert(0, r"C:\aimodels\llama.cpp\gguf-py")
import numpy as np
import torch
import torch_directml

DEV = torch_directml.device()
D = r"C:\权重研究\psi_compiler_real\qwen4_35b_tensors"
OUT = r"C:\权重研究\reverse_35b"
os.makedirs(OUT, exist_ok=True)

# 词表直接从35B GGUF元数据取（权威）
from gguf import GGUFReader
r = GGUFReader(r"C:\aimodels\Qwen4-35B-A3B-GGUF\UD-IQ4_XS\Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf")
vocab = None
for f in r.fields.values():
    if f.name == "tokenizer.ggml.tokens":
        vocab = [bytes(f.parts[int(i)]).decode("utf-8", "replace") for i in f.data]
        break
assert vocab and len(vocab) == 248320, f"vocab {len(vocab) if vocab else None}"
def tok(i): return vocab[int(i)]

embd_fp = f"{D}/token_embd_weight.npy"
for _ in range(360):  # 等提取器写出token_embd（最多30分钟）
    if os.path.exists(embd_fp):
        break
    time.sleep(5)
assert os.path.exists(embd_fp), "token_embd not extracted in 30min"
sz = -1
while True:  # 等文件大小稳定（写盘完成）
    s = os.path.getsize(embd_fp)
    if s == sz and s > 0:
        break
    sz = s; time.sleep(5)
embd = np.load(embd_fp)  # [248320, 2048]
E = torch.from_numpy(embd).to(DEV)            # fp32 ~2GB VRAM
V = E.shape[0]

def top_tokens(scores, k=8):
    # scores [V, n] -> 每列top-k词（idx搬CPU再索引，DirectML非连续切片tolist会炸）
    vals, idx = torch.topk(scores, k, dim=0)
    idx = idx.cpu().numpy()
    return [[tok(idx[t, j]) for t in range(k)] for j in range(idx.shape[1])]

result = {}
t0 = time.time()

# 1) 路由透镜：全部40层，每个专家的routing key最匹配哪些词
router_all = {}
for L in range(40):
    g = np.load(f"{D}/blk_{L}_ffn_gate_inp_weight.npy")  # [256,2048]
    G = torch.from_numpy(g).to(DEV)
    scores = E @ G.T                                       # [V,256]
    tops = top_tokens(scores, 8)
    router_all[L] = {e: tops[e] for e in range(256)}
    del G, scores
    print(f"router L{L} done {time.time()-t0:.0f}s", flush=True)
result["router"] = router_all
def save():
    with open(f"{OUT}/expert_lens.json", "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=1)
save()

# 2) 专家读/写透镜：代表层 0/20/39，全部256专家
for L in [0, 20, 39]:
    down = np.load(f"{D}/blk_{L}_ffn_down_exps_weight.npy")  # [256,2048,512]
    gate = np.load(f"{D}/blk_{L}_ffn_gate_exps_weight.npy")  # [256,512,2048]
    layer = {}
    for e0 in range(0, 256, 1):
        dn = torch.from_numpy(down[e0:e0+1]).to(DEV)         # [1,2048,512]
        gt = torch.from_numpy(gate[e0:e0+1]).to(DEV)         # [1,512,2048]
        # 写：down每列=残差方向 -> unembed top词
        W = dn.permute(1, 0, 2).reshape(2048, -1)            # [2048, 512]
        ws = E @ W
        wtop = top_tokens(ws, 3)
        del ws, W
        # 读：gate每行=输入键 -> unembed top词
        R = gt.permute(0, 2, 1).reshape(2048, -1)            # [2048, 512]
        rs = E @ R
        rtop = top_tokens(rs, 3)
        del rs, R
        for k in range(1):
            e = e0 + k
            wt = [wtop[k*512 + j][0] for j in range(512)]
            rt = [rtop[k*512 + j][0] for j in range(512)]
            from collections import Counter
            layer[e] = {
                "write_top": [w for w, _ in Counter(wt).most_common(12)],
                "read_top": [w for w, _ in Counter(rt).most_common(12)],
            }
        del dn, gt
        if e0 % 32 == 0:
            print(f"L{L} experts {e0+1}/256 {time.time()-t0:.0f}s", flush=True)
    result[f"expert_L{L}"] = layer
    save()
    del down, gate

with open(f"{OUT}/expert_lens.json", "w", encoding="utf-8") as f:
    json.dump(result, f, ensure_ascii=False, indent=1)
print(f"DONE {time.time()-t0:.0f}s -> {OUT}/expert_lens.json", flush=True)