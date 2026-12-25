# 干净概念→答案分层路由(hierarchical正法解dense键干涉):聚类概念键G组+组内joint pinv+稀疏路由测生成
import sys, numpy as np, json
sys.path.insert(0,r"D:\研究\life")
from life.model.vocab import BPEVocab
lv=BPEVocab.from_file(r"D:\研究\life\vocab\bpe_32k\vocab.json")
emb=np.load(r"C:\权重研究\transfer_35b_9b\life_emb_str.npy").astype(np.float64)
ck=json.load(open(r"C:\权重研究\reverse_35b\contextual_knowledge.json",encoding="utf-8"))
def te(w):
    ids=lv.encode(w)
    if not ids: return None
    return emb[ids].mean(0)  # 多token概念均值emb(含熊猫/老虎)
pairs=[]
for a,b,dom in ck:
    if a in ('X','Y') or b in ('X','Y'): continue
    ka=te(a); vb=te(b)
    if ka is not None and vb is not None and np.linalg.norm(ka)>1e-6 and np.linalg.norm(vb)>1e-6: pairs.append((a,b,ka,vb))
h=len(pairs); K=np.stack([p[2] for p in pairs]); V=np.stack([p[3] for p in pairs])
Kn=K/np.linalg.norm(K,axis=1,keepdims=True)
G=h  # 每概念独立组(解混组路由错,组内1对rank-1精确)
cent=Kn.copy()  # 每概念自身质心(无kmeans平均碰撞),路由对角=1必中
lab=np.arange(h)
Ws=[]
for g in range(G):
    idx=np.where(lab==g)[0]
    Ws.append(V[idx].T@np.linalg.pinv(K[idx].T) if len(idx) else np.zeros((512,512)))
en=emb[:lv.size]/np.linalg.norm(emb[:lv.size],axis=1,keepdims=True)+1e-9
enK=emb[:lv.size,256:512]/(np.linalg.norm(emb[:lv.size,256:512],axis=1,keepdims=True)+1e-9)
# 路由召回:concept key→组→Wg@key→answer token
ok=0
for i,(a,b,ka,vb) in enumerate(pairs):
    g=int((Kn[i]@cent.T).argmax())
    out=Ws[g]@ka
    pred=int(np.argmax(en@out))
    cs=float(en[pred]@vb/(np.linalg.norm(vb)+1e-9))
    ok+=cs>0.5
print(f"[干净概念→答案分层路由 G{G}] 召回{ok}/{h} cos>0.5 (dense FFN scale41对3/8生成)",flush=True)
# 生成测试:query=concept emb路由
def gen_route(concept):
    ids=lv.encode(concept)
    if not ids: return ""
    k=emb[ids].mean(0); kn=k/(np.linalg.norm(k)+1e-9)
    g=int((kn@cent.T).argmax()); out=Ws[g]@k
    return lv.decode([int(np.argmax(enK@out[256:512]))])  # full-K cosine抑杂散
for c,exp in [("中国","北京"),("法国","巴黎"),("熊猫","竹子"),("老虎","肉"),("日本","东京")]:
    g=gen_route(c); print(f"  {c}→{g}(期{exp}){'OK' if exp in g else 'XX'}",flush=True)