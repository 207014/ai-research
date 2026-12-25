# 先算（第二步）：素材全集上的精确判别解 + 全词表最小二乘牵引。
# 设计（推导见对话）：
#   k 门：主语 → +1（精确），其余素材词 → -1（精确）；q 门：代词 → +1，其余 → -1。
#   素材 ~80 词 < 128 维 ⇒ 线性方程组 M w = t 有精确解（min-norm），裕量 m = 1。
#   运行时 pre = G·s·(emb·w)，s = n1增益/rms(h6) > 0 ⇒ 符号与 s 无关。
#   负类 pre ≤ -750 ⇒ float64 下 silu = x·sigmoid(x) 精确下溢为 0 ⇒ k/q 向量精确为 0
#   （F.normalize(0)=0）⇒ 不写不读，S 精确保持 0 ⇒ 对其余四律零干扰（不是幅度竞争，是精确零）。
#   v 用符号拆对：v_{2i}=silu(+G·s·emb_i), v_{2i+1}=silu(-G·s·emb_i)；
#   恒等式 silu(x)-silu(-x)=x ⇒ wo 差分精确还原 emb，无 relu 信息损失。
import sys, json
import numpy as np
sys.path.insert(0, r"D:\研究\life")
from life.model.vocab import BPEVocab

lv = BPEVocab.from_file(r"D:\研究\life\vocab\bpe_32k\vocab.json")
emb = np.load(r"C:\权重研究\transfer_35b_9b\life_emb_str.npy").astype(np.float64)
E = emb[:lv.size, :128]

subjects = ["小明", "小红", "小刚", "小丽", "老师", "医生", "猫", "狗"]
pronouns = ["他", "她", "它"]
ordinary = ["中国", "北京", "日本", "东京", "法国", "巴黎", "鱼", "太阳", "月亮",
            "春天", "冬天", "学习", "实践", "森林", "河流", "山脉", "海洋", "沙漠"]
sw = [lv.encode(s)[0] for s in subjects if lv.encode(s) and len(lv.encode(s)) == 1]
pw = [lv.encode(p)[0] for p in pronouns if lv.encode(p) and len(lv.encode(p)) == 1]
ow = [lv.encode(w)[0] for w in ordinary if lv.encode(w) and len(lv.encode(w)) == 1]
verb = lv.encode("说")[0]
CK = json.load(open(r"C:\权重研究\reverse_35b\contextual_knowledge.json", encoding="utf-8"))
kw = sorted({lv.encode(x)[0] for a, b, _ in CK for x in (a, b)
             if x not in ("X", "Y") and lv.encode(x) and len(lv.encode(x)) == 1})
print("单token主语:", [lv.decode([i]) for i in sw])
print("多token被滤:", [s for s in subjects if not (lv.encode(s) and len(lv.encode(s)) == 1)])
print("代词:", [lv.decode([i]) for i in pw], "普通词", len(ow), "知识词", len(kw))

material = sorted(set(sw) | set(pw) | set(ow) | set(kw) | {verb})
print("素材全集:", len(material), "词；emb 范数 min %.4f max %.4f" % (
    np.linalg.norm(E[material], axis=1).min(), np.linalg.norm(E[material], axis=1).max()))


def fit_gate(pos_ids, lam=1e-8):
    """等式：素材正类 +1、素材负类 -1（精确）；目标：其余全词表 → -1（LS 牵引）。
    KKT 闭式：H = NᵀN+λI；w_u = -H⁻¹Nᵀ1；w = w_u - H⁻¹Mᵀ(MH⁻¹Mᵀ)⁻¹(Mw_u - t)。"""
    neg_mat = [i for i in material if i not in pos_ids]
    M = E[pos_ids + neg_mat]
    t = np.array([1.0] * len(pos_ids) + [-1.0] * len(neg_mat))
    rest = np.array([i for i in range(lv.size) if i not in set(material)])
    N = E[rest]
    H = N.T @ N
    H += lam * np.trace(H) / 128 * np.eye(128)
    Hi = np.linalg.inv(H)
    w_u = -Hi @ N.sum(0)
    w = w_u - Hi @ M.T @ np.linalg.solve(M @ Hi @ M.T, M @ w_u - t)
    proj = E @ w
    return w, proj, rest


out = {}
for name, pos in (("k", sw), ("q", pw)):
    w, proj, rest = fit_gate(pos)
    mat_pos = proj[pos]
    mat_neg = proj[[i for i in material if i not in pos]]
    print(f"\n=== {name} 门 ===")
    print("正类投影:", np.round(mat_pos, 8))
    print("素材负类投影 min %.6f max %.6f（目标 -1）" % (mat_neg.min(), mat_neg.max()))
    print("18普通词:", np.round(proj[ow], 4))
    print("全词表(素材外) 正比例 %.4f  中位 %.4f  max %.4f" % (
        (proj[rest] > 0).mean(), np.median(proj[rest]), proj[rest].max()))
    print("||w|| = %.4f" % np.linalg.norm(w))
    out[name] = w

np.savez(r"C:\权重研究\tmp_psi\coref_gate_dirs.npz",
         wk=out["k"], wq=out["q"], sw=np.array(sw), pw=np.array(pw),
         ow=np.array(ow), kw=np.array(kw), verb=verb, material=np.array(material))
print("\nsaved coref_gate_dirs.npz")