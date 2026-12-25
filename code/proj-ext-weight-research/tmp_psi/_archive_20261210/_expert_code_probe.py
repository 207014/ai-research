import numpy as np
W=r"C:\权重研究\psi_compiler_real\qwen4_35b_tensors"
L=39; E=235
down=np.load(f"{W}/blk_{L}_ffn_down_exps_weight.npy")[E].astype(np.float64)  # (2048,512)
gate=np.load(f"{W}/blk_{L}_ffn_gate_exps_weight.npy")[E].astype(np.float64)  # (512,2048)
up=np.load(f"{W}/blk_{L}_ffn_up_exps_weight.npy")[E].astype(np.float64)      # (512,2048)
print(f"专家{E} L{L}: down{down.shape} gate{gate.shape} up{up.shape}")
# down全局秩(Gram 512x512 eigh)
Gd=down.T@down; ev=np.linalg.eigvalsh(Gd)[::-1].clip(0)
tot=ev.sum(); cum=np.cumsum(ev)/tot
eff90=int(np.searchsorted(cum,0.90)+1); eff99=int(np.searchsorted(cum,0.99)+1)
print(f"down全局: top1能量{ev[0]/tot*100:.1f}% 90%能量需{eff90}维 99%需{eff99}维 (满秩512)")
# gate行聚类(512隐藏维的输入选择子是否分组=切换代码)
gn=gate/(np.linalg.norm(gate,axis=1,keepdims=True)+1e-9)
sim=gn@gn.T
print(f"gate行相似度: 均值{sim.mean():.3f} 非对角最大{sim[~np.eye(512,dtype=bool)].max():.3f}")
# 随机输入激活稀疏度+有效秩(切换线性系统假设)
rng=np.random.RandomState(0)
for trial in range(3):
    x=rng.randn(2048); x=x/np.linalg.norm(x)*np.sqrt(2048)  # 典型残差范数
    g=gate@x; act=np.abs(np.maximum(g,0)* (1/(1+np.exp(-g))))  # silu
    active=np.where(act>0.1*act.max())[0]
    # 有效OV=down[:,active]@up[active,:]
    if len(active)>0:
        OV=down[:,active]@up[active,:]
        Go=OV.T@OV; evo=np.linalg.eigvalsh(Go)[::-1].clip(0); cumo=np.cumsum(evo)/(evo.sum()+1e-9)
        r90=int(np.searchsorted(cumo,0.90)+1)
    else: r90=0
    print(f"输入{trial}: silu激活{len(active)}/512维(>{0.1}max) 有效OV90%秩={r90}")
# 真实token输入:用token_embd中国/北京(找ID)
import sys; sys.path.insert(0,r"C:\aimodels\llama.cpp\gguf-py")
from gguf import GGUFReader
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
emb35=np.load(f"{W}/token_embd_weight.npy").astype(np.float64)
for w in ["中国","北京","国家","城市","上海"]:
    ids=[i for i,t in enumerate(vocab) if t==w]
    if ids:
        x=emb35[ids[0]]; g=gate@x; silu=np.maximum(g,0)*(1/(1+np.exp(-g)))
        active=np.where(silu>0.1*silu.max())[0]
        OV=down[:,active]@up[active,:] if len(active) else np.zeros((2048,2048))
        Go=OV.T@OV; evo=np.linalg.eigvalsh(Go)[::-1].clip(0); cumo=np.cumsum(evo)/(evo.sum()+1e-9)
        r90=int(np.searchsorted(cumo,0.90)+1) if evo.sum()>0 else 0
        out=down@(silu*(up@x))
        print(f"真实[{w}] id{ids[0]}: 激活{len(active)}/512 有效OV90%秩={r90} 输出范数{np.linalg.norm(out):.1f}")