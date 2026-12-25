# 多语言/多模态保留:35B专家read/write surface→life emb映射(P@output.weight[tok35],GPU)
# 免lv.encode丢35B-only多语言subword. 多模态占位符→life来源标记. gpu_env跑
import sys, json, numpy as np, torch, functools
sys.path.insert(0, r"C:\aimodels\llama.cpp\gguf-py")
import torch_directml
from gguf import GGUFReader
DEV=torch_directml.device()
ROOT=r"C:\权重研究"
prog=json.load(open(f"{ROOT}/reverse_35b/complete_program.json",encoding='utf-8'))
out=np.load(f"{ROOT}/psi_compiler_real/qwen4_35b_tensors/output_weight.npy").astype(np.float32)
Pm=np.load(f"{ROOT}/transfer_35b_9b/procrustes_P_str.npy").astype(np.float32)
r=GGUFReader(r"C:\aimodels\Qwen4-35B-A3B-GGUF\UD-IQ4_XS\Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf")
for f in r.fields.values():
    if f.name=='tokenizer.ggml.tokens':
        rt=[bytes(f.parts[int(i)]).decode('utf-8','replace') for i in f.data]; break
@functools.lru_cache(maxsize=None)
def _b2u():
    bs=list(range(33,127))+list(range(161,173))+list(range(174,256)); cs=bs[:]; n=0
    for b in range(256):
        if b not in bs: bs.append(b); cs.append(256+n); n+=1
    return dict(zip(bs,[chr(c) for c in cs]))
U2B={v:k for k,v in _b2u().items()}
def dec(s):
    try: return bytes(U2B[c] for c in s).decode('utf-8','replace')
    except KeyError: return s
tok35={dec(s):i for i,s in enumerate(rt)}
# 收集专家read/write唯一surface
surfs=set()
for L,exps in prog.items():
    for eid,e in exps.items():
        for t in e.get('read',[])+e.get('write',[]):
            if not t.startswith('[PAD'): surfs.add(t.strip())
surfs=sorted(surfs)
ids=[tok35.get(t) for t in surfs]
valid=[(t,i) for t,i in zip(surfs,ids) if i is not None]
print(f"专家surface {len(surfs)}唯一, 35B匹配{len(valid)}",flush=True)
# GPU映射life emb
Pt=torch.from_numpy(Pm).to(DEV)
idarr=np.array([i for t,i in valid])
emb35=torch.from_numpy(out[idarr]).to(DEV)  # [Nv,2048]
lifeemb=(emb35@Pt.T).cpu().numpy()  # [Nv,512]
lifeemb=lifeemb/(np.linalg.norm(lifeemb,axis=1,keepdims=True)+1e-9)
smap={t:lifeemb[k] for k,(t,i) in enumerate(valid)}
np.savez(f"{ROOT}/transfer_35b_9b/surface_life_map.npz",
         surfaces=np.array([t for t,i in valid]),emb=lifeemb)
print(f"保存 surface_life_map.npz {len(valid)}surface→life emb (多语言/多模态全保留)",flush=True)
# 多模态占位符统计
mm=[t for t,i in valid if '<|' in t]
print(f"特殊占位符{len(mm)}个: {mm[:10]}",flush=True)