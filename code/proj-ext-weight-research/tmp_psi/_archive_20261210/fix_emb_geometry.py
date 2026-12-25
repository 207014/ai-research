# 修根因:life tied readout须用语义output.weight(非token_embd)
# P=output.weight顶512主成分(正交基P@P.T=I); emb=output.weight@P.T; 验证readout语义
import numpy as np, sys
sys.path.insert(0,r'D:\研究\life')
from life.model.vocab import BPEVocab
lv=BPEVocab.from_file(r'D:\研究\life\vocab\bpe_32k\vocab.json')
W=r'C:\权重研究\psi_compiler_real\qwen4_35b_tensors'
out=np.load(f'{W}/output_weight.npy').astype(np.float64)  # [248320,2048]
V=lv.size
X=out[:V]  # life词表对应行 [V,2048]
Xc=X-X.mean(0)
cov=Xc.T@Xc/len(Xc)  # [2048,2048]
w,Vv=np.linalg.eigh(cov)  # 升序
P=Vv[:,-512:].T  # [512,2048] 顶512主成分,正交行
print('P@P.T diag mean%.4f offdiag%.5f (应1/0)'%((P@P.T).diagonal().mean(),np.abs(P@P.T-np.eye(512)).mean()))
emb=X@P.T  # [V,512]
emb=emb/np.linalg.norm(emb,axis=1,keepdims=True)  # 单位行
en=emb
def tid(w):
    ids=lv.encode(w); return ids[0] if ids else None
pairs=[('中国','中华'),('中国','北京'),('巴黎','法国'),('东京','日本'),('猫','狗'),('猫','汽车'),('北京','上海')]
print('新emb语义对余弦:')
for a,b in pairs:
    ia,ib=tid(a),tid(b)
    if ia is None or ib is None: continue
    print(f'  {a}-{b}: {float(en[ia]@en[ib]):.3f}')
print('纯emb readout top6(语义邻居):')
for w in ['中国','北京','首都','猫','法国']:
    i=tid(w)
    if i is None: continue
    lg=en@en[i]; top=np.argsort(-lg)[:6]
    print(f'  {w}→{[lv.decode([int(j)]) for j in top]}')
np.save(r'C:\权重研究\transfer_35b_9b\procrustes_P_out.npy',P)
np.save(r'C:\权重研究\transfer_35b_9b\life_emb_out.npy',emb)
print('保存 procrustes_P_out.npy / life_emb_out.npy')