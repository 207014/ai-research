# 正确35B语义转移:字符串匹配life→35B行,PCA基从匹配行算(基与行匹配)
# 继承35B真语义几何(多语言). 非ID直映错行
import sys, numpy as np, functools
sys.path.insert(0,r"D:\研究\life")
sys.path.insert(0,r"C:\aimodels\llama.cpp\gguf-py")
from life.model.vocab import BPEVocab
from gguf import GGUFReader
lv=BPEVocab.from_file(r"D:\研究\life\vocab\bpe_32k\vocab.json")
W=r"C:\权重研究\psi_compiler_real\qwen4_35b_tensors"
out=np.load(f"{W}/output_weight.npy").astype(np.float64)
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
tok35={dec(s):i for i,s in enumerate(rt)}
# 字符串匹配收集35B行
rows=np.zeros((lv.size,2048),dtype=np.float64); matched=[]
for i,t in enumerate(lv.tokens):
    j=tok35.get(t)
    if j is not None and j<len(out):
        rows[i]=out[j]; matched.append(i)
print(f"匹配{len(matched)}/{lv.size}")
# PCA基从匹配行算
X=rows[matched]; Xc=X-X.mean(0)
cov=Xc.T@Xc/len(Xc)
w,Vv=np.linalg.eigh(cov)
P=Vv[:,-512:].T  # [512,2048]正交
emb=rows@P.T
# 未匹配行用匹配均值方向小随机
mu=emb[matched].mean(0)
for i in range(lv.size):
    if i not in set(matched): emb[i]=mu*0.1+np.random.randn(512)*0.01
nrm=np.linalg.norm(emb,axis=1,keepdims=True); nrm[nrm==0]=1; emb=emb/nrm
def tid(w):
    ids=lv.encode(w); return ids[0] if ids else None
print("正确语义对余弦:")
for a,b in [('中国','北京'),('中国','中华'),('China','Beijing'),('Paris','France'),('cat','dog'),('猫','狗'),('Hello','Hi')]:
    ia,ib=tid(a),tid(b)
    if ia is None or ib is None: print(f'  {a}/{b} 缺'); continue
    print(f'  {a}-{b}: {float(emb[ia]@emb[ib]):.3f}')
np.save(r"C:\权重研究\transfer_35b_9b\procrustes_P_str.npy",P)
np.save(r"C:\权重研究\transfer_35b_9b\life_emb_str.npy",emb)
print("保存 procrustes_P_str.npy / life_emb_str.npy")