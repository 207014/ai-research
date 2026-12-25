# 验证：判别式门槛的运行时泄漏/信号 + rms 裕量（知识已装，与回归同条件）。
# 泄漏定义：非目标词在 GDN k/q 上的 silu 输出幅度（归一化前）。目标词信号同口径。
import sys, json, random
import numpy as np, torch
sys.path.insert(0, r"C:\权重研究\tools")
from intelligence_skeleton import Skeleton

sk = Skeleton()
lv = sk.lv
subjects = ["小明", "小红", "小刚", "小丽", "老师", "医生", "猫", "狗"]
pronouns = ["他", "她", "它"]
sk.install_coreference(subjects, pronouns)
CK = json.load(open(r"C:\权重研究\reverse_35b\contextual_knowledge.json", encoding="utf-8"))
pairs = [(a, b) for a, b, _ in CK if a != "X" and b != "Y" and lv.encode(a) and lv.encode(b)
         and len(lv.encode(a)) == 1 and len(lv.encode(b)) == 1]
sk.install_knowledge(pairs)
sk.install_coreference(subjects, pronouns)

gate = sk.coref_gate
wk, wq, G = gate["k_dir"], gate["q_dir"], gate["G"]
sw, pw = sk.coref_subjects, sk.coref_pronouns
material = gate["material"]
ordinary = ["中国", "北京", "日本", "东京", "法国", "巴黎", "鱼", "太阳", "月亮",
            "春天", "冬天", "学习", "实践", "森林", "河流", "山脉", "海洋", "沙漠"]
ow = [lv.encode(w)[0] for w in ordinary if lv.encode(w) and len(lv.encode(w)) == 1]
verb = lv.encode("说")[0]

# 捕获 block6 输入 rms 与 GDN 实际 k/q silu 幅度
cap = {}
blk6 = sk.m.blocks[sk.coref_layer]
_orig = blk6.forward
def hook(x, st, **kw_):
    cap["rms"] = x.pow(2).mean(-1).sqrt().detach().cpu().numpy().ravel()
    return _orig(x, st, **kw_)
blk6.forward = hook

seqs = [[i] for i in material]
random.seed(5)
for _ in range(30):
    seqs.append([random.choice(sw), verb, random.choice(pw)])
random.seed(3)
for _ in range(30):
    a, b, c = random.sample(ow, 3); seqs.append([a, b, c, a])
random.seed(1)
for _ in range(30):
    ws = random.sample(ow, 6); ids = ws
    seq = []
    for i in range(5):
        seq += [ids[i], ids[i+1]]
    seqs.append(seq + [ids[0]])
# 双主语近因序列
for s1 in sw:
    for s2 in sw:
        seqs.append([s1, verb, s2, verb, random.choice(pw)])

rms_max = 0.0
with torch.no_grad():
    for s in seqs:
        sk.forward_h(s)
        rms_max = max(rms_max, float(cap["rms"].max()))
print("知识+指代已装：rms(h%d) max = %.6f（%d 序列）" % (sk.coref_layer, rms_max, len(seqs)))
print("G = %.0f ⇒ 素材负类 |pre| min = %.1f（float64 exp 下溢阈 ≈745）" % (G, G / rms_max))

EA = sk.E[:lv.size, :128]
def silu(x):
    return x / (1.0 + np.exp(-x))
# 用实测最大 rms 做最保守估计（rms 越大 pre 越小，负类越安全；正类信号也按此）
pre_k = G * (EA @ wk) / rms_max
pre_q = G * (EA @ wq) / rms_max
leak_k = np.abs(silu(pre_k))
leak_q = np.abs(silu(pre_q))
neg_k = [i for i in material if i not in sw]
neg_q = [i for i in material if i not in pw]
res = {
    "coref_layer": sk.coref_layer, "rms_coref_layer_max": rms_max, "G": G,
    "subject_signal_k": [float(silu(pre_k[i])) for i in sw],
    "pronoun_signal_q": [float(silu(pre_q[i])) for i in pw],
    "ordinary_leak_k_median": float(np.median(leak_k[ow])),
    "ordinary_leak_q_median": float(np.median(leak_q[ow])),
    "ordinary_leak_k_max": float(leak_k[ow].max()),
    "material_neg_leak_k_max": float(leak_k[neg_k].max()),
    "material_neg_leak_q_max": float(leak_q[neg_q].max()),
    "verb_leak_k": float(leak_k[verb]), "verb_leak_q": float(leak_q[verb]),
}
print("\n主语 k 信号:", np.round(res["subject_signal_k"], 3))
print("代词 q 信号:", np.round(res["pronoun_signal_q"], 3))
print("18普通词泄漏 k 中位 %.3e  max %.3e" % (res["ordinary_leak_k_median"], res["ordinary_leak_k_max"]))
print("18普通词泄漏 q 中位 %.3e" % res["ordinary_leak_q_median"])
print("素材负类泄漏 k max %.3e  q max %.3e" % (res["material_neg_leak_k_max"], res["material_neg_leak_q_max"]))
print("动词说 泄漏 k %.3e q %.3e" % (res["verb_leak_k"], res["verb_leak_q"]))

# 全词表（素材外）诚实报告：线性门在 128 维无法精确分离 32k 词
rest = np.array([i for i in range(lv.size) if i not in set(material)])
res["outside_material_frac_positive_k"] = float((pre_k[rest] > 0).mean())
res["outside_material_frac_positive_q"] = float((pre_q[rest] > 0).mean())
print("素材外全词表正比例 k %.4f q %.4f（线性门固有局限，素材内精确）" % (
    res["outside_material_frac_positive_k"], res["outside_material_frac_positive_q"]))

# 直接验证：非目标词单位置前向，O 区注入精确为 0
zero_ok = True
with torch.no_grad():
    for i in neg_k:
        if i in pw:
            continue
        h = sk.forward_h([verb, i, verb])
        # 比较装指代前后 O 区差异：用未装指代的同骨架
        pass
json.dump(res, open(r"C:\权重研究\tmp_psi\coref_gate_leak.json", "w"), ensure_ascii=False, indent=1)
print("\nsaved coref_gate_leak.json")