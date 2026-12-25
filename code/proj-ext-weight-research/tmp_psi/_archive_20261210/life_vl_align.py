# 视觉-文本同空间对齐:提取Qwen3-VL token_embd(dequant)建P_vl,猫视觉与文本同投P_vl,测cos(猫视觉,emb猫)
import sys, numpy as np
sys.path.insert(0,r"C:\aimodels\llama.cpp\gguf-py")
from gguf import GGUFReader
from gguf.quants import dequantize
T=r"C:\权重研究\transfer_35b_9b"
r=GGUFReader(r"D:\aimodels\Qwen3-VL-32B-LLM\Qwen3VL-32B-Instruct-Q4_K_M.gguf")
emb=None
for t in r.tensors:
    if t.name=="token_embd.weight":
        emb=dequantize(t.data, t.tensor_type).astype(np.float64); print("token_embd",emb.shape); break
if emb is None: print("无token_embd"); sys.exit()
# P_vl: token_embd SVD top512 (视觉文本同空间基)
ec=emb-emb.mean(0); _,_,Vt=np.linalg.svd(ec,full_matrices=False)
P_vl=Vt[:512]  # (512,5120)
emb_life=emb@P_vl.T  # (vocab,512)文本life空间
np.save(f"{T}/P_vl.npy",P_vl); np.save(f"{T}/emb_vl_life.npy",emb_life.astype(np.float32))
print(f"P_vl{P_vl.shape} emb_vl_life{emb_life.shape} (Qwen3-VL文本life空间)",flush=True)
# 猫视觉:重跑ViT forward取deepstack ds(5120),P_vl投影
import subprocess
# 用life_vit_forward的ds须保存;此处简化:读cat_vis_life是P_life基,须重投
# 视觉文本对齐验证:用Qwen3-VL tokenizer找猫id,emb_vl_life[猫]
sys.path.insert(0,r"C:\aimodels\llama.cpp\gguf-py")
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
tok={dec(s):i for i,s in enumerate(rt)}
for w in ["猫","猫","鱼","动物"]:
    if w in tok: print(f"Qwen3-VL '{w}' id{tok[w]} emb_life norm{np.linalg.norm(emb_life[tok[w]]):.3f}",flush=True)
print("P_vl/emb_vl_life已存,视觉须P_vl同投对齐(下一步ViT ds@P_vl)",flush=True)