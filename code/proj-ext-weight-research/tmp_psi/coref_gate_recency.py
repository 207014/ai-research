# 验证近因律 + 精确零注入：
#  (1) 双主语 s1…s2…代词 → 必返回 s2（最近主语），不是 s1。
#  (2) 非目标词位上，装指代 vs 不装指代的 O 区输出逐位精确相等（泄漏=0 的直接证据）。
import sys, json, random
import numpy as np, torch
sys.path.insert(0, r"C:\权重研究\tools")
from intelligence_skeleton import Skeleton

subjects = ["小明", "小红", "小刚", "小丽", "老师", "医生", "猫", "狗"]
pronouns = ["他", "她", "它"]
CK = json.load(open(r"C:\权重研究\reverse_35b\contextual_knowledge.json", encoding="utf-8"))

def build(with_coref):
    sk = Skeleton()
    lv = sk.lv
    if with_coref:
        sk.install_coreference(subjects, pronouns)
    pairs = [(a, b) for a, b, _ in CK if a != "X" and b != "Y" and lv.encode(a) and lv.encode(b)
             and len(lv.encode(a)) == 1 and len(lv.encode(b)) == 1]
    sk.install_knowledge(pairs)
    if with_coref:
        sk.install_coreference(subjects, pronouns)
    return sk

sk = build(True)
lv = sk.lv
sw, pw = sk.coref_subjects, sk.coref_pronouns
verb = lv.encode("说")[0]
res = {}

# (1) 近因：所有有序主语对 × 3 代词
ok = tot = 0
for s1 in sw:
    for s2 in sw:
        if s1 == s2:
            continue
        for p in pw:
            got = sk.read_O([s1, verb, s2, verb, p])
            ok += (got == s2); tot += 1
res["recency_pairs"] = f"{ok}/{tot}"
print("近因（双主语→最近）: %d/%d" % (ok, tot), flush=True)

# 三主语链
ok3 = tot3 = 0
random.seed(7)
for _ in range(40):
    s1, s2, s3 = random.sample(sw, 3)
    p = random.choice(pw)
    got = sk.read_O([s1, verb, s2, verb, s3, verb, p])
    ok3 += (got == s3); tot3 += 1
res["recency_triples"] = f"{ok3}/{tot3}"
print("近因（三主语→最近）: %d/%d" % (ok3, tot3), flush=True)

# (2) 精确零注入：非目标词位上 O 区逐位相等
sk0 = build(False)
ordinary = ["中国", "北京", "日本", "东京", "法国", "巴黎", "鱼", "太阳", "月亮",
            "春天", "冬天", "学习", "实践", "森林", "河流", "山脉", "海洋", "沙漠"]
ow = [lv.encode(w)[0] for w in ordinary if lv.encode(w) and len(lv.encode(w)) == 1]
maxdiff = 0.0
seqs = [[a, b, c, a] for a in ow for b in ow for c in ow if len({a, b, c}) == 3][:60]
seqs += [[verb, i, verb] for i in ow]
seqs += [[s, verb, verb] for s in sw]   # 主语位（写但不读）O 也应为 0
with torch.no_grad():
    for s in seqs:
        h1 = sk.forward_h(s)[256:384]
        h0 = sk0.forward_h(s)[256:384]
        maxdiff = max(maxdiff, float(np.abs(h1 - h0).max()))
res["nonpronoun_O_maxdiff_vs_nocoref"] = maxdiff
print("非代词位 O 区 vs 未装指代 最大逐位差: %.3e（应精确=0）" % maxdiff, flush=True)

json.dump(res, open(r"C:\权重研究\tmp_psi\coref_gate_recency.json", "w"), ensure_ascii=False, indent=1)
print("saved coref_gate_recency.json", flush=True)