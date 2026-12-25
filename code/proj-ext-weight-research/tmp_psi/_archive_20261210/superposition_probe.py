# 叠加存储原语逆向：拿真实35B专家当样本
# 1) 权重几何：输入键/输出方向的重叠度+有效秩（superposition签名）
# 2) 前向探针：喂真实词嵌入，看哪些神经元对哪些词 firing（一个神经元管多少不相关功能）
# GPU，单专家（512隐神经元，小， fits VRAM）
import sys, os, json, time
sys.path.insert(0, r"C:\aimodels\llama.cpp\gguf-py")
import numpy as np, torch, torch_directml
import torch.nn.functional as F
from gguf import GGUFReader
DEV = torch_directml.device()
D = r"C:\权重研究\psi_compiler_real\qwen4_35b_tensors"
OUT = r"C:\权重研究\reverse_35b"; os.makedirs(OUT, exist_ok=True)

# 词表（字节级解码）
r = GGUFReader(r"C:\aimodels\Qwen4-35B-A3B-GGUF\UD-IQ4_XS\Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf")
for f in r.fields.values():
    if f.name == "tokenizer.ggml.tokens":
        raw = [bytes(f.parts[int(i)]).decode("utf-8","replace") for i in f.data]; break
import functools
@functools.lru_cache(maxsize=None)
def _b2u():
    bs=list(range(33,127))+list(range(161,173))+list(range(174,256)); cs=bs[:]; n=0
    for b in range(256):
        if b not in bs: bs.append(b); cs.append(256+n); n+=1
    return dict(zip(bs,[chr(c) for c in cs]))
U2B={v:k for k,v in _b2u().items()}
def decode(s):
    try: return bytes(U2B[c] for c in s).decode("utf-8","replace")
    except KeyError: return s
vocab=[decode(s) for s in raw]

E = torch.from_numpy(np.load(f"{D}/token_embd_weight.npy")).to(DEV)  # [V,2048]
En = E / E.norm(dim=1,keepdim=True).clamp(min=1e-8)

L, EXP = 39, 128
gate = torch.from_numpy(np.load(f"{D}/blk_{L}_ffn_gate_exps_weight.npy")[EXP]).to(DEV)  # [512,2048] W1
up   = torch.from_numpy(np.load(f"{D}/blk_{L}_ffn_up_exps_weight.npy")[EXP]).to(DEV)    # [512,2048] W2
down = torch.from_numpy(np.load(f"{D}/blk_{L}_ffn_down_exps_weight.npy")[EXP]).to(DEV)  # [2048,512] W3

def geom(M, name):
    # M [n,2048] 行=方向；归一化重叠 + 有效秩
    Mn = M / M.norm(dim=1,keepdim=True).clamp(min=1e-8)
    ov = (Mn @ Mn.T).cpu().numpy()
    np.fill_diagonal(ov, 0)
    off = ov[np.triu_indices(ov.shape[0],1)]
    s = torch.linalg.svdvals(M).cpu().numpy()
    p = s/s.sum(); eff = float(np.exp(-(p*np.log(p+1e-12)).sum()))  # 熵有效秩
    return {"name":name, "n":int(M.shape[0]),
            "overlap_mean":round(float(off.mean()),4), "overlap_absmax":round(float(np.abs(off).max()),4),
            "overlap_frac_gt0.3":round(float((np.abs(off)>0.3).mean()),4),
            "eff_rank":round(eff,1), "sv_top5":[round(float(x),2) for x in s[:5]]}

res={"layer":L,"expert":EXP}
res["geom_gate"]=geom(gate,"输入键W1(gate)")
res["geom_up"]=geom(up,"输入键W2(up)")
res["geom_down"]=geom(down.T,"输出方向W3列")
print("几何:",json.dumps(res,ensure_ascii=False),flush=True)

# 前向探针：选多样真实词（中/英/代码/阿/俄/日），喂嵌入看神经元firing
probe_words=["the","中国","computer","الله","Россия","日本","def","water","爱情","return","数学","音楽",
             "President","函数","кафе","東京","import","科学","الحب","代码"]
ids=[]
for w in probe_words:
    cand=[i for i,t in enumerate(vocab) if t.strip()==w or t==w or t.strip()==w]
    if cand: ids.append((w,cand[0]))
print("探针词命中:",[(w,i) for w,i in ids],flush=True)

firing={}
for w,i in ids:
    x=E[i:i+1]                                   # [1,2048] 真实词嵌入
    h=F.silu(gate@x.T)*(up@x.T)                  # [512,1] 隐神经元激活
    h=h.squeeze(1)
    y=down@h                                     # [2048] 输出残差方向（h已squeeze）
    top=torch.topk(En@ (y/y.norm().clamp(min=1e-8)),5).indices.cpu().numpy()
    act=h.cpu().numpy()
    nz=int((np.abs(act)>0.1*np.abs(act).max()).sum())  # 显著 firing 神经元数
    topn=np.argsort(-np.abs(act))[:5]
    firing[w]={"n_firing":nz,
               "top_neurons":[int(j) for j in topn],
               "top_neuron_act":[round(float(act[j]),3) for j in topn],
               "promotes":[vocab[int(t)] for t in top]}
res["firing"]=firing
for w in firing: print(w, firing[w],flush=True)

# 叠加度：每个神经元对多少不相关探针词显著响应
neu_resp={j:[] for j in range(512)}
for w,i in ids:
    x=E[i:i+1]; h=(F.silu(gate@x.T)*(up@x.T)).squeeze(1).cpu().numpy()
    thr=0.1*np.abs(h).max()
    for j in np.where(np.abs(h)>thr)[0]: neu_resp[int(j)].append(w)
multi=[(j,ws) for j,ws in neu_resp.items() if len(ws)>=3]
res["superposition_neurons"]=len(multi)
res["examples"]=[{"neuron":j,"words":ws} for j,ws in sorted(multi,key=lambda x:-len(x[1]))[:10]]
print(f"管>=3个不相关探针词的神经元: {len(multi)}/512",flush=True)
for ex in res["examples"][:10]: print(ex,flush=True)

# 多模态候选：对所有文本探针都沉默的神经元（图像/音频方向不在文本空间）
silent=[j for j,ws in neu_resp.items() if len(ws)==0]
res["text_silent_neurons"]=len(silent)
res["text_silent_ids"]=silent[:50]
print(f"对所有文本探针沉默的神经元(多模态候选): {len(silent)}/512",flush=True)

json.dump(res,open(f"{OUT}/superposition_probe.json","w",encoding="utf-8"),ensure_ascii=False,indent=1)
print("saved superposition_probe.json",flush=True)