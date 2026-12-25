import numpy as np, json, sys
sys.path.insert(0, r"D:\研究\life")
from life.model.vocab import BPEVocab
lv=BPEVocab.from_file(r"D:\研究\life\vocab\bpe_32k\vocab.json")
emb=np.load(r"C:\权重研究\transfer_35b_9b\life_emb_str.npy").astype(np.float64)
z=np.load(r"C:\权重研究\reverse_35b\router_life_keys.npz")
print("npz keys:",list(z.keys())[:5],"... total",len(z.keys()))
K=z["L0"]; print("L0 shape",K.shape,"norm mean",round(float(np.linalg.norm(K,axis=1).mean()),3))
rr=json.load(open(r"C:\权重研究\reverse_35b\router_rule.json",encoding="utf-8"))
print("router_rule type",type(rr),"top keys",list(rr.keys())[:3] if isinstance(rr,dict) else len(rr))
# 分析:干净链token vs 专家read token 路由是否分开
def tok(w):
    ids=lv.encode(w); return ids[0] if len(ids)==1 else None
clean=["猫","鱼","水","中国","北京","法国","巴黎","春天","冬天","学习"]
cleant=[tok(w) for w in clean if tok(w) is not None]
prog=json.load(open(r"C:\权重研究\reverse_35b\complete_program.json",encoding="utf-8"))
exread=[]
for L,exps in prog.items():
    for eid,e in exps.items():
        rd=[t for t in e.get("read",[]) if not t.startswith("[PAD")]
        if rd:
            ids=lv.encode(rd[0].strip())
            if ids: exread.append(ids[0])
exread=exread[:200]
for L in ["L0","L20","L39"]:
    K=z[L].astype(np.float64); Kn=K/(np.linalg.norm(K,axis=1,keepdims=True)+1e-9)
    cs=[]; es=[]
    for t in cleant:
        v=emb[t]; vn=v/(np.linalg.norm(v)+1e-9); sc=Kn@vn; cs.append(int(sc.argmax()))
    for t in exread:
        v=emb[t]; vn=v/(np.linalg.norm(v)+1e-9); sc=Kn@vn; es.append(int(sc.argmax()))
    from collections import Counter
    print(f"{L} clean top-expert {Counter(cs).most_common(5)}")
    print(f"{L} expert-read top-expert {Counter(es).most_common(5)}")
    print(f"{L} clean max-score mean {np.mean([ (Kn@(emb[t]/(np.linalg.norm(emb[t])+1e-9))).max() for t in cleant]):.3f} expert-read {np.mean([ (Kn@(emb[t]/(np.linalg.norm(emb[t])+1e-9))).max() for t in exread]):.3f}")