# 抽象搭桥联想机制探针:中国↔苹果是否通过红色等抽象枢纽中转?emb几何+专家路由双证据
import sys, numpy as np, json
sys.path.insert(0, r"C:\aimodels\llama.cpp\gguf-py")
W = r"C:\权重研究\psi_compiler_real\qwen4_35b_tensors"
m = np.load(r"C:\权重研究\transfer_35b_9b\surface_life_map.npz", allow_pickle=True)
surfaces = list(m['surfaces']); semb = m['emb'].astype(np.float64)  # (52906,512) P_str空间
s2i = {}
for i, s in enumerate(surfaces):
    s2i.setdefault(s, i)
P = np.load(r"C:\权重研究\transfer_35b_9b\procrustes_P_str.npy").astype(np.float64)  # (512,2048)
print("P_str", P.shape, "surface emb", semb.shape, flush=True)

def find_emb(word):
    # 精确surface匹配,否则含word的surface均值
    if word in s2i:
        return semb[s2i[word]], [word]
    hits = [i for i, s in enumerate(surfaces) if word in s and len(s) <= len(word) + 3]
    if hits:
        return semb[hits].mean(0), [surfaces[i] for i in hits[:4]]
    return None, []

concepts = ["中国", "苹果", "红色", "红", "国旗", "水果", "北京", "熊猫", "竹子", "树", "木",
            "太阳", "火", "血", "玫瑰", "樱桃", "草莓", "辣椒", "红旗", "共产", "秋天", "枫叶"]
E = {}; found = {}
for c in concepts:
    e, hits = find_emb(c)
    if e is not None and np.linalg.norm(e) > 1e-6:
        E[c] = e / np.linalg.norm(e); found[c] = hits
print("找到概念:", list(E.keys()), flush=True)
for c in list(E.keys())[:8]:
    print(f"  {c} <- {found[c]}", flush=True)

def cos(a, b): return float(E[a] @ E[b])

print("\n=== emb几何 cosine(P_str 512空间) ===", flush=True)
keys = [c for c in ["中国", "苹果", "红色", "红", "国旗", "水果", "太阳", "火", "血"] if c in E]
for i, a in enumerate(keys):
    row = " ".join(f"{b}:{cos(a,b):+.2f}" for b in keys)
    print(f"  {a:4s} {row}", flush=True)

print("\n=== 搭桥检验:中国↔苹果 直接 vs 经抽象枢纽中转 ===", flush=True)
if "中国" in E and "苹果" in E:
    direct = cos("中国", "苹果")
    print(f"  直接 cos(中国,苹果)={direct:+.3f}", flush=True)
    bridges = []
    for mname in E:
        if mname in ("中国", "苹果"): continue
        c1, c2 = cos("中国", mname), cos(mname, "苹果")
        bridges.append((min(c1, c2), mname, c1, c2))
    bridges.sort(reverse=True)
    print("  最佳中转枢纽(min两跳cosine排序):", flush=True)
    for score, mname, c1, c2 in bridges[:8]:
        print(f"    中国→{mname}→苹果: {c1:+.2f}/{c2:+.2f} (瓶颈{score:+.2f}){'  ★超直接' if score > direct else ''}", flush=True)

# 专家路由证据:gate_inp投影life空间,看概念共享枢纽专家
print("\n=== 专家路由枢纽(L39 gate_inp投影P_str) ===", flush=True)
gi = np.load(f"{W}/blk_39_ffn_gate_inp_weight.npy").astype(np.float64)  # (256,2048)
gi_life = gi @ P.T  # (256,512)
def top_experts(c, k=8):
    s = gi_life @ E[c]
    return set(np.argsort(-s)[:k].tolist()), s
route = {}
for c in ["中国", "苹果", "红色", "红", "国旗", "水果"]:
    if c in E:
        idx, s = top_experts(c); route[c] = idx
        print(f"  {c} top8专家: {sorted(idx)}", flush=True)
if "中国" in route and "苹果" in route:
    direct_shared = route["中国"] & route["苹果"]
    print(f"  中国∩苹果 直接共享专家: {sorted(direct_shared)} ({len(direct_shared)}个)", flush=True)
    for mid in ["红色", "红", "国旗", "水果"]:
        if mid in route:
            b1 = route["中国"] & route[mid]; b2 = route[mid] & route["苹果"]
            print(f"  经{mid}: 中国∩{mid}={sorted(b1)} {mid}∩苹果={sorted(b2)}", flush=True)
print("\n[抽象搭桥探针完成]", flush=True)