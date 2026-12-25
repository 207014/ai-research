# 真能力移植：35B组件权重Procrustes对齐→life(活跃动态非查表)
import sys, numpy as np, torch
sys.path.insert(0, r"D:\研究\life")
from life.model.vocab import BPEVocab
from life.model.config import Config
from life.model.model import LifeModel
W=r"C:\权重研究\psi_compiler_real\qwen4_35b_tensors"
lv=BPEVocab.from_file(r"D:\研究\life\vocab\bpe_32k\vocab.json")
emb_life=np.load(r"C:\权重研究\transfer_35b_9b\life_emb_transferred.npy").astype(np.float64)
E35=np.load(f"{W}/token_embd_weight.npy").astype(np.float64)  # [248320,2048]
d=512
# Procrustes P[512,2048]: 用共同词嵌入对齐(35B emb→life emb)
# 词表映射:life BPE token表面→35B token
sys.path.insert(0,r"C:\aimodels\llama.cpp\gguf-py")
from gguf import GGUFReader
import functools
r=GGUFReader(r"C:\aimodels\Qwen4-35B-A3B-GGUF\UD-IQ4_XS\Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf")
for f in r.fields.values():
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
vocab35=[dec(s) for s in rt]
tok35={t:i for i,t in enumerate(vocab35)}
# 配对:life token表面在35B词表找
X35=[]; Ylife=[]
for i,t in enumerate(lv.tokens):
    j=tok35.get(t)
    if j is not None:
        X35.append(E35[j]); Ylife.append(emb_life[i])
X35=np.stack(X35); Ylife=np.stack(Ylife)
print(f"Procrustes配对{len(X35)}词")
# P=Ylife.T @ pinv(X35.T) [512,2048]
P=Ylife.T@np.linalg.pinv(X35.T)
# 验证对齐
align=P@X35.T
cos=np.sum(align*Ylife.T,axis=0)/(np.linalg.norm(align,axis=0)*np.linalg.norm(Ylife.T,axis=0)+1e-9)
print(f"对齐余弦均值{cos.mean():.3f}")
np.save(r"C:\权重研究\transfer_35b_9b\procrustes_P.npy",P)
# 移植35B注意力权重→life SWA (P旋转)
cfg=Config(vocab_size=lv.size,d=d,heads=8,dk=64,dv=64,ffn=2048,chunk=8,window_max=128,
           window_train=(32,128),card_dim=512,k_ret=4,ret_rounds=2,cand_m=16,unit_cap=24,
           min_gap=3,fan=4,hl_base=2.0,pkm_layers=(2,5),pkm_sub=64,pkm_heads=2,pkm_k=4,pkm_dq=128)
m=LifeModel(cfg,lv.end_ids).eval().double()
m.emb.weight.data=torch.tensor(emb_life[:lv.size],dtype=torch.float64)
m.fnorm.weight.data=torch.ones(d,dtype=torch.float64)
Pt=torch.tensor(P,dtype=torch.float64)
# 35B L3注意力 wq[8192,2048]→life wq[512,512]: 取前8头×64, P旋转
wq35=np.load(f"{W}/blk_3_attn_q_weight.npy").astype(np.float64)  # [8192,2048]
wo35=np.load(f"{W}/blk_3_attn_output_weight.npy").astype(np.float64)  # [2048,4096]
# life wq[H*dh,d]=[512,512]: W_life = P @ W35[:512,:] (输入旋转,输出取前512)
# 简化:W_life = P @ W35_sub @ P.T 需方阵; wq是[8192,2048]非方. 用 W_life=P@W35[:512,:].T?
# 注意力wq: out= wq@x, wq[512,2048]→life[512,512]=wq35[:512,:]@P.T
wq_life=wq35[:512,:]@P.T   # [512,512]
a_layers=[i for i,b in enumerate(m.blocks) if b.kind=="A"]
swa=m.blocks[a_layers[0]].mix
swa.wq.weight.data=torch.tensor(wq_life,dtype=torch.float64)
swa.wk.weight.data=torch.tensor(wq_life,dtype=torch.float64)
swa.wv.weight.data=torch.tensor(wq_life,dtype=torch.float64)
swa.wo.weight.data=torch.tensor(P@wo35[:,:512],dtype=torch.float64)  # [512,512]
print("35B L3注意力权重Procrustes移植life SWA")
torch.save({"state":m.state_dict(),"P":P}, r"C:\权重研究\transfer_35b_9b\life_capability_transfer.pt")
print("能力移植模型保存")