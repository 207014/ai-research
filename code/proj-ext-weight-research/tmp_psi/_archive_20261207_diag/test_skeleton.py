# 智能骨架回归：同一模型同一前向，验多步推理 1–5 步 + 归纳 copy。
import sys, random, json
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, r"C:\权重研究\tools")
from intelligence_skeleton import Skeleton

sk = Skeleton()
lv = sk.lv
print("rope cut index:", sk.rope_cut_index, flush=True)

words = ["中国", "北京", "日本", "东京", "法国", "巴黎", "猫", "狗", "鱼", "太阳",
         "月亮", "春天", "冬天", "学习", "实践", "森林", "河流", "山脉", "海洋", "沙漠"]
pool = [w for w in words if lv.encode(w) and len(lv.encode(w)) == 1]
res = {}
for steps in (1, 2, 3, 4, 5):
    random.seed(1)
    ok = 0
    trials = 30
    for _ in range(trials):
        ws = random.sample(pool, steps + 1)
        gen, ids = sk.chain(ws, steps)
        ok += (gen[-1] == ids[-1])
    res[f"transitive_{steps}step"] = f"{ok}/{trials}"
    print(f"传递推理 {steps}步: {ok}/{trials}", flush=True)

# 归纳 copy：A B C A → B（上下文模式补全，非链）
random.seed(3)
ok = 0
for _ in range(30):
    a, b, c = random.sample(pool, 3)
    ids = [lv.encode(w)[0] for w in (a, b, c, a)]
    p = sk.read_O(ids)
    ok += (p == lv.encode(b)[0])
res["induction_copy"] = f"{ok}/30"
print(f"归纳 copy: {ok}/30", flush=True)

out = Path(r"C:\权重研究\reverse_35b\intelligence_skeleton_regression.json")
with out.open("w", encoding="utf-8") as f:
    json.dump(dict(regions="A查询/B缓冲/O归纳输出/K知识", rope_cut=sk.rope_cut_index,
                   results=res), f, ensure_ascii=False, indent=1)
ck = Path(r"C:\权重研究\transfer_35b_9b\intelligence_skeleton.pt")
sk.save(ck)
print("saved", out, "and", ck, flush=True)