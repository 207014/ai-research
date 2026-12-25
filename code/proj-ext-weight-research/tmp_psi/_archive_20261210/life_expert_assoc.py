# 正路探针:真实专家路由+切换码输出是否隐含编码联想下一跳(看书→阅读/文字).全life512 P_str一致空间
import sys, json, numpy as np
W=r"C:\权重研究\psi_compiler_real\qwen4_35b_tensors"
m=np.load(r"C:\权重研究\transfer_35b_9b\surface_life_map.npz",allow_pickle=True)
surfaces=list(m['surfaces']); semb=m['emb'].astype(np.float64)
P=np.load(r"C:\权重研究\transfer_35b_9b\procrustes_P_str.npy").astype(np.float64)  # (512,2048)
s2i={}
for i,s in enumerate(surfaces): s2i.setdefault(s,i)
def find(word):
    if word in s2i: return semb[s2i[word]]
    hits=[i for i,s in enumerate(surfaces) if word in s and len(s)<=len(word)+3]
    return semb[hits].mean(0) if hits else None
# 路由律+专家输出方向投影life512
gi=np.load(f"{W}/blk_39_ffn_gate_inp_weight.npy").astype(np.float64)  # (256,2048)
gi_life=gi@P.T  # (256,512)
sc=json.load(open(r"C:\权重研究\reverse_35b\switched_code_L39.json",encoding="utf-8"))
mod=np.zeros((256,512))
for e in range(256):
    v=np.array(sc[str(e)]['mean_out_dir'],dtype=np.float64); mod[e]=P@v  # 投影life512
modn=mod/(np.linalg.norm(mod,axis=1,keepdims=True)+1e-9)
semn=semb/(np.linalg.norm(semb,axis=1,keepdims=True)+1e-9)
def assoc(word,k=8):
    e=find(word)
    if e is None: return None
    en=e/(np.linalg.norm(e)+1e-9)
    score=gi_life@en; idx=np.argsort(-score)[:k]
    w=np.exp(score[idx]-score[idx].max()); w/=w.sum()
    out=(w[:,None]*modn[idx]).sum(0); out/=np.linalg.norm(out)+1e-9
    sims=semn@out; top=np.argsort(-sims)[:12]
    return [(surfaces[t],round(float(sims[t]),3)) for t in top], idx.tolist()
# 地面真值链:看书→阅读→文字→符号→语言→思维→意识→时间→开端→宇宙→大爆炸
chain=["看书","阅读","文字","符号","语言","思维","意识","时间","开端","宇宙","大爆炸","竹子","中国","红色","苹果"]
print("=== 专家路由联想输出(投影life512) ===",flush=True)
for w in chain:
    r=assoc(w)
    if r is None: print(f"  {w}: 无surface",flush=True); continue
    tops,idx=r
    print(f"  {w} →路由专家{idx[:5]} 联想top: {tops[:8]}",flush=True)
print("\n[专家路由联想探针完成]",flush=True)