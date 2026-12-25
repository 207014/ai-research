# 余弦功能译码（正确矩阵）：write用output.weight，read用token_embd。GPU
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

E = torch.from_numpy(np.load(f"{D}/token_embd_weight.npy")).to(DEV)   # read空间
O = torch.from_numpy(np.load(f"{D}/output_weight.npy")).to(DEV)       # write空间(正确unembed)
En = E / E.norm(dim=1,keepdim=True).clamp(min=1e-8)
On = O / O.norm(dim=1,keepdim=True).clamp(min=1e-8)
del E, O  # 归一化后原始矩阵不需要，省4GB显存
def topk_cos(dirs, k, mat):
    dn = dirs / dirs.norm(dim=0,keepdim=True).clamp(min=1e-8)
    idx = torch.topk(mat @ dn, k, dim=0).indices.cpu().numpy()
    return [[tok(idx[t,j]) for t in range(k)] for j in range(idx.shape[1])]

res={}; t0=time.time()
def save(): json.dump(res, open(f"{OUT}/functional_map.json","w",encoding="utf-8"), ensure_ascii=False, indent=1)

# 路由（read空间，键匹配输入嵌入）
router={}
for L in range(40):
    G=torch.from_numpy(np.load(f"{D}/blk_{L}_ffn_gate_inp_weight.npy")).to(DEV)
    router[L]={e:topk_cos(G[e:e+1].T,8,En)[0] for e in range(256)}
    del G
    if L%10==0: print(f"router L{L} {time.time()-t0:.0f}s",flush=True)
res["router"]=router; save()

# 专家 read/write
for L in [0,10,20,30,39]:
    down=np.load(f"{D}/blk_{L}_ffn_down_exps_weight.npy")
    gate=np.load(f"{D}/blk_{L}_ffn_gate_exps_weight.npy")
    layer={}
    for e in range(256):
        dn=torch.from_numpy(down[e]).to(DEV)
        gt=torch.from_numpy(gate[e]).to(DEV)
        wt=topk_cos(dn,3,On); del dn          # write=output.weight
        rt=topk_cos(gt.T,3,En); del gt        # read=token_embd
        layer[e]={"write":[w for w,_ in Counter([x[0] for x in wt]).most_common(10)],
                  "read":[w for w,_ in Counter([x[0] for x in rt]).most_common(10)]}
        if e%64==0: print(f"expert L{L} {e}/256 {time.time()-t0:.0f}s",flush=True)
    res[f"expert_L{L}"]=layer; save(); del down,gate

# 头 OV read/write
for L in [3,11,19,27,35,39]:
    v=torch.from_numpy(np.load(f"{D}/blk_{L}_attn_v_weight.npy")).to(DEV)
    o=torch.from_numpy(np.load(f"{D}/blk_{L}_attn_output_weight.npy")).to(DEV)
    heads={}
    for h in range(16):
        kv=h//8
        OV=o[:,h*256:(h+1)*256] @ v[kv*256:(kv+1)*256,:]
        U,S,Vh=torch.linalg.svd(OV,full_matrices=False)
        U=U.to(DEV); Vh=Vh.to(DEV)
        wt=topk_cos(U[:,:3],5,On); rt=topk_cos(Vh[:3].T,5,En)
        heads[h]={"write":[x[0] for x in wt],"read":[x[0] for x in rt]}
        del OV,U,S,Vh
    res[f"head_L{L}"]=heads; save(); del v,o
    print(f"head L{L} {time.time()-t0:.0f}s",flush=True)
print(f"DONE {time.time()-t0:.0f}s -> functional_map.json",flush=True)