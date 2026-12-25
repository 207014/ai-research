# 先算：判别式门槛的闭式解与裕量（纯 numpy，不跑模型、不扫参数）。
# 问题：求 w∈R^128，使  S w = 1（主语/代词精确映到 +1），
#       且对其余全部词表 N w ≈ -t（负区，silu/sigmoid 自然关门）。
# 闭式：等式约束最小二乘（KKT）。
#   min ||N w + t·1||²  s.t. S w = 1
#   H = NᵀN + λI,  w_u = -t H⁻¹ Nᵀ1
#   w = w_u - H⁻¹ Sᵀ (S H⁻¹ Sᵀ)⁻¹ (S w_u - 1)
# 无偏置项 ⇒ 对输入的正缩放（RMSNorm 的 1/rms）符号不变，裕量按 1/rms 缩放。
import sys, json
import numpy as np
sys.path.insert(0, r"D:\研究\life")
from life.model.vocab import BPEVocab

lv = BPEVocab.from_file(r"D:\研究\life\vocab\bpe_32k\vocab.json")
emb = np.load(r"C:\权重研究\transfer_35b_9b\life_emb_str.npy").astype(np.float64)
E = emb[:lv.size, :128]
print("vocab", lv.size, "emb", E.shape, "rank", np.linalg.matrix_rank(E))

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
print("subjects", len(sw), "pronouns", len(pw), "ordinary", len(ow), "knowledge words", len(kw))


def fit(pos_ids, t=1.0, lam=1e-9):
    """等式约束 LS：正样本精确 +1，其余全词表最小二乘映到 -t。返回 w 与诊断。"""
    S = E[pos_ids]
    mask = np.ones(lv.size, bool); mask[pos_ids] = False
    N = E[mask]
    H = N.T @ N
    H += lam * np.trace(H) / 128 * np.eye(128)
    Hinv = np.linalg.inv(H)
    w_u = -t * Hinv @ N.sum(0)
    M = S @ Hinv @ S.T
    w = w_u - Hinv @ S.T @ np.linalg.solve(M, S @ w_u - 1.0)
    proj = E @ w
    neg = proj[mask]
    return w, dict(pos=proj[pos_ids].tolist(),
                   neg_max=float(neg.max()), neg_median=float(np.median(neg)),
                   neg_frac_positive=float((neg > 0).mean()),
                   neg_argmax_word=lv.decode([int(np.where(mask)[0][neg.argmax()])]))


wk, dk = fit(sw)
wq, dq = fit(pw)
print("\n=== k 门（主语 vs 其余全词表）===")
print("主语投影:", np.round(dk["pos"], 6))
print("负类 max %.4f  median %.4f  正比例 %.5f  最坏词 %r" % (
    dk["neg_max"], dk["neg_median"], dk["neg_frac_positive"], dk["neg_argmax_word"]))
print("18普通词投影:", np.round(E[ow] @ wk, 4))
print("代词投影:", np.round(E[pw] @ wk, 4), " 动词说:", round(float(E[verb] @ wk), 4))
print("知识词投影 max %.4f" % float((E[kw] @ wk).max()))
print("\n=== q 门（代词 vs 其余全词表）===")
print("代词投影:", np.round(dq["pos"], 6))
print("负类 max %.4f  median %.4f  正比例 %.5f  最坏词 %r" % (
    dq["neg_max"], dq["neg_median"], dq["neg_frac_positive"], dq["neg_argmax_word"]))
print("18普通词投影:", np.round(E[ow] @ wq, 4))
print("主语投影:", np.round(E[sw] @ wq, 4), " 动词说:", round(float(E[verb] @ wq), 4))
print("知识词投影 max %.4f" % float((E[kw] @ wq).max()))

# 全词表最坏的几个负类词（两个门各列前5）
for name, w, pos in (("k", wk, sw), ("q", wq, pw)):
    mask = np.ones(lv.size, bool); mask[pos] = False
    pr = E @ w
    idx = np.where(mask)[0]
    worst = idx[np.argsort(pr[idx])[-5:]]
    print(f"{name} 门最坏5词:", [(lv.decode([int(i)]), round(float(pr[i]), 4)) for i in worst])

np.savez(r"C:\权重研究\tmp_psi\coref_gate_dirs.npz", wk=wk, wq=wq,
         sw=np.array(sw), pw=np.array(pw), ow=np.array(ow), kw=np.array(kw), verb=verb)
print("\nsaved coref_gate_dirs.npz")