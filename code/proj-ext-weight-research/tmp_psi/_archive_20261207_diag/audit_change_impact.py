"""改动影响面全量：我改了 GDN 第6层（知识随状态携带），必须量它对所有下游的影响。

第6层写进残差 → 下游消费者：
  - A7 归纳头（读 A/B 区，但 n1 归一化按整体 ⇒ KA 幅值变化会稀释 A/B）
  - PKM 在第5层（上游，不受影响，但要确认）
  - 最终 fnorm 读出（按整体归一化）
判据：改动前后，各下游的输入分布与命中率都要量，不能只量知识。
"""
import sys, json, random
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, r"C:\权重研究\tools")
from intelligence_skeleton import Skeleton, A, B, O, KA, KFLAG

sk = Skeleton()
lv = sk.lv
CK = json.load(open(r"C:\权重研究\reverse_35b\contextual_knowledge.json", encoding="utf-8"))
seen = set(); pairs = []
for a, b, _ in CK:
    if a == "X" or b == "Y": continue
    if not lv.encode(a) or not lv.encode(b): continue
    if (a, b) in seen: continue
    seen.add((a, b)); pairs.append((a, b))
sk.install_knowledge(pairs)

words = ["中国", "北京", "日本", "东京", "法国", "巴黎", "鱼", "太阳", "月亮",
         "春天", "冬天", "学习", "实践", "森林", "河流", "山脉", "海洋", "沙漠"]
pool = [w for w in words if lv.encode(w) and len(lv.encode(w)) == 1]

report = {}

# ---- 1. 下游输入分布：A7 的 n1 输入各区占比（知识携带是否稀释归纳）----
g7 = sk.m.blocks[7]
box = {}
hk = g7.n1.register_forward_hook(lambda mo, i, o: box.__setitem__("x", i[0].detach().cpu().numpy()))
rows = []
for txt in ["中国", "中国。", "中国的首都是"]:
    ids = lv.encode(txt)
    sk.forward_h(ids)
    x = box["x"][0][-1]
    tot = np.linalg.norm(x)
    rows.append(dict(text=txt, A=float(np.linalg.norm(x[A]) / tot),
                     B=float(np.linalg.norm(x[B]) / tot),
                     O=float(np.linalg.norm(x[O]) / tot),
                     KA=float(np.linalg.norm(x[KA]) / tot)))
report["a7_input_region_share"] = rows
hk.remove()

# ---- 2. 知识三档（我改的目标）----
n = 15
kn = {}
for label, suf in [("bare", ""), ("period", "。"), ("copula", "的首都是")]:
    ok = sum(sk.read_K(lv.encode(a + suf)) == lv.encode(b)[0] for a, b in pairs[:n])
    kn[label] = f"{ok}/{n}"
report["knowledge"] = kn

# ---- 3. 归纳（下游，必须不退化）----
random.seed(3)
ok = 0
for _ in range(30):
    a, b, c = random.sample(pool, 3)
    ok += (sk.read_O([lv.encode(w)[0] for w in (a, b, c, a)]) == lv.encode(b)[0])
report["induction"] = f"{ok}/30"

# ---- 4. 推理各步（下游）----
for steps in (1, 3, 5):
    random.seed(1)
    ok = 0
    for _ in range(30):
        ws = random.sample(pool, steps + 1)
        gen, ids = sk.chain(ws, steps)
        ok += (gen[-1] == ids[-1])
    report[f"transitive_{steps}"] = f"{ok}/30"

# ---- 5. 知识装了之后，归纳/推理用的词若也在知识表里，会不会被携带的知识污染？----
overlap = [w for w in pool if any(w == a or w == b for a, b in pairs)]
report["overlap_words"] = overlap
if overlap:
    random.seed(11)
    ok = 0; trials = 20
    for _ in range(trials):
        ws = random.sample(overlap, min(3, len(overlap))) if len(overlap) >= 3 else overlap
        if len(ws) < 3: break
        a, b, c = ws
        ok += (sk.read_O([lv.encode(w)[0] for w in (a, b, c, a)]) == lv.encode(b)[0])
    report["induction_on_knowledge_words"] = f"{ok}/{trials}"

# ---- 6. 真实语料（整体协调的真判据）----
import glob
fs = glob.glob(r"D:/语料/四类预训练语料_最终整理/01_中文语料/**/*.jsonl", recursive=True)
sents = []
for f in fs[:12]:
    for line in open(f, encoding="utf-8"):
        try:
            o = json.loads(line); s = o.get("text") or o.get("content") or ""
            if isinstance(s, str) and len(s) > 8: sents.append(s)
        except Exception: pass
    if len(sents) > 20000: break
hit = [s for s in sents if any(a in s for a, _ in pairs)][:60]
ok = 0
for s in hit:
    a, b = next((a, b) for a, b in pairs if a in s)
    ids = lv.encode(s[:60])
    if ids: ok += sk.read_K(ids) == lv.encode(b)[0]
report["real_corpus"] = f"{ok}/{len(hit)}"

for k, v in report.items():
    print(k, ":", v, flush=True)
out = Path(r"C:\权重研究\reverse_35b\change_impact_audit.json")
with out.open("w", encoding="utf-8") as f:
    json.dump(report, f, ensure_ascii=False, indent=1)
print("saved", out, flush=True)