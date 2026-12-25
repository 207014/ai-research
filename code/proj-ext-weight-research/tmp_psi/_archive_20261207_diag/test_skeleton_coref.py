# 并入指代律后回归：指代 + 归纳 + 多步推理 + 知识，同一模型同一前向。
import sys, random, json
from pathlib import Path
import numpy as np

sys.path.insert(0, r"C:\权重研究\tools")
from intelligence_skeleton import Skeleton

sk = Skeleton()
lv = sk.lv
subjects = ["小明", "小红", "小刚", "小丽", "老师", "医生", "猫", "狗"]
pronouns = ["他", "她", "它"]
sk.install_coreference(subjects, pronouns)

CK = json.load(open(r"C:\权重研究\reverse_35b\contextual_knowledge.json", encoding="utf-8"))
pairs = [(a, b) for a, b, _ in CK
         if a != "X" and b != "Y" and lv.encode(a) and lv.encode(b)
         and len(lv.encode(a)) == 1 and len(lv.encode(b)) == 1]
sk.install_knowledge(pairs)
# 知识安装会重建模型 ⇒ 需重装指代
sk.install_coreference(subjects, pronouns)

res = {}
sw = sk.coref_subjects
pw = sk.coref_pronouns
verb = lv.encode("说")[0] if lv.encode("说") else sw[0]
random.seed(5)
ok = 0
for _ in range(30):
    s = random.choice(sw); p = random.choice(pw)
    got = sk.read_O([s, verb, p])
    ok += (got == s)
res["coreference"] = f"{ok}/30"
print(f"指代律: {ok}/30", flush=True)

words = ["中国", "北京", "日本", "东京", "法国", "巴黎", "鱼", "太阳", "月亮",
         "春天", "冬天", "学习", "实践", "森林", "河流", "山脉", "海洋", "沙漠"]
pool = [w for w in words if lv.encode(w) and len(lv.encode(w)) == 1]
random.seed(3)
ok = 0
for _ in range(30):
    a, b, c = random.sample(pool, 3)
    ok += (sk.read_O([lv.encode(w)[0] for w in (a, b, c, a)]) == lv.encode(b)[0])
res["induction"] = f"{ok}/30"
print(f"归纳 copy: {ok}/30", flush=True)

for steps in (1, 3, 5):
    random.seed(1)
    ok = 0
    for _ in range(30):
        ws = random.sample(pool, steps + 1)
        gen, ids = sk.chain(ws, steps)
        ok += (gen[-1] == ids[-1])
    res[f"transitive_{steps}"] = f"{ok}/30"
    print(f"传递推理 {steps}步: {ok}/30", flush=True)

ok = sum(sk.read_K(lv.encode(a)) == lv.encode(b)[0] for a, b in pairs)
res["knowledge"] = f"{ok}/{len(pairs)}"
print(f"知识召回: {ok}/{len(pairs)}", flush=True)

out = Path(r"C:\权重研究\reverse_35b\skeleton_coref_regression.json")
with out.open("w", encoding="utf-8") as f:
    json.dump(dict(results=res), f, ensure_ascii=False, indent=1)
print("saved", out, flush=True)