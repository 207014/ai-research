# 智能骨架完整回归：知识 + 归纳 + 多步推理，同一模型同一前向，验分区共存不干涉。
import sys, random, json
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, r"C:\权重研究\tools")
from intelligence_skeleton import Skeleton

sk = Skeleton()
lv = sk.lv
CK = json.load(open(r"C:\权重研究\reverse_35b\contextual_knowledge.json", encoding="utf-8"))
pairs = [(a, b) for a, b, _ in CK
         if a != "X" and b != "Y" and lv.encode(a) and lv.encode(b)
         and len(lv.encode(a)) == 1 and len(lv.encode(b)) == 1]
print("可用知识对:", len(pairs), pairs[:6], flush=True)
sk.install_knowledge(pairs)

res = {}
# 1) 知识召回（K 区）
ok = 0
for a, b in pairs:
    p = sk.read_K(lv.encode(a))
    ok += (p == lv.encode(b)[0])
res["knowledge_K"] = f"{ok}/{len(pairs)}"
print(f"知识召回(K区): {ok}/{len(pairs)}", flush=True)

# 2) 归纳 copy（O 区）——装了知识后是否仍成立
words = ["中国", "北京", "日本", "东京", "法国", "巴黎", "猫", "狗", "鱼", "太阳",
         "月亮", "春天", "冬天", "学习", "实践", "森林", "河流", "山脉", "海洋", "沙漠"]
pool = [w for w in words if lv.encode(w) and len(lv.encode(w)) == 1]
random.seed(3)
ok = 0
for _ in range(30):
    a, b, c = random.sample(pool, 3)
    ids = [lv.encode(w)[0] for w in (a, b, c, a)]
    ok += (sk.read_O(ids) == lv.encode(b)[0])
res["induction_O"] = f"{ok}/30"
print(f"归纳 copy(O区): {ok}/30", flush=True)

# 3) 多步推理（O 区）——与知识共存
for steps in (1, 2, 3, 4, 5):
    random.seed(1)
    ok = 0
    for _ in range(30):
        ws = random.sample(pool, steps + 1)
        gen, ids = sk.chain(ws, steps)
        ok += (gen[-1] == ids[-1])
    res[f"transitive_{steps}"] = f"{ok}/30"
    print(f"传递推理 {steps}步: {ok}/30", flush=True)

out = Path(r"C:\权重研究\reverse_35b\intelligence_skeleton_full.json")
with out.open("w", encoding="utf-8") as f:
    json.dump(dict(regions="A查询/B缓冲/O归纳推理输出/K知识",
                   rope_cut=sk.rope_cut_index, n_knowledge=len(pairs),
                   results=res), f, ensure_ascii=False, indent=1)
ck = Path(r"C:\权重研究\transfer_35b_9b\intelligence_skeleton.pt")
sk.save(ck)
print("saved", out, "and", ck, flush=True)