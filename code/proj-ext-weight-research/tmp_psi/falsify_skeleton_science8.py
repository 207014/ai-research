# -*- coding: utf-8 -*-
"""G4 补充：手写科普语料里全部 8 条含已装概念的真实句（主跑 80 句恰好全来自 CNewSum）。
同口径：句末 read_K + 概念位置 read_K（同一前向），零格式改造。"""
import sys, json, re, time
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, r"C:\权重研究\tools")
from intelligence_skeleton import Skeleton, K
from life.model.lib import TorchLibrary

t0 = time.time()
CK = json.loads(Path(r"C:\权重研究\reverse_35b\contextual_knowledge.json").read_text(encoding="utf-8"))
sk = Skeleton(); lv = sk.lv
first_ans = {}
for a, b, c in CK:
    if a in ("X", "Y") or not lv.encode(a) or not lv.encode(b):
        continue
    first_ans.setdefault(a, b)
sk.install_knowledge(list(first_ans.items()))

def forward_all_h(ids):
    lib = TorchLibrary(card_dim=512, dtype=sk.dtype, device=sk.dev)
    ctx = sk.m.new_ctx(1, [lib], identity=[[]])
    with torch.no_grad():
        o = sk.m(torch.tensor([ids], device=sk.dev), ctx, window=128)
    return o["h"][0].detach().cpu().numpy()

def kread(h):
    hv = h[K]; on = float(np.linalg.norm(hv))
    p = int(np.argmax(sk.enK @ (hv / (on + 1e-9))))
    return lv.decode([p]), round(on, 4)

p = Path(r"D:\语料\四类预训练语料_最终整理\01_中文语料\01_基础语言主料\01_手写高质量中文\06_科普说明.jsonl")
rows = []
with p.open(encoding="utf-8") as f:
    for li, line in enumerate(f):
        if li >= 6000:
            break
        text = json.loads(line).get("text", "")
        for s in re.split(r"[。！？!?\n]", text):
            s = s.strip()
            if not (6 <= len(s) <= 60):
                continue
            ins = [c for c in first_ans if c in s]
            if not ins:
                continue
            a = ins[0]; b = first_ans[a]
            ids = lv.encode(s); ia = lv.encode(a)
            pos = None
            for i in range(len(ids) - len(ia) + 1):
                if ids[i:i + len(ia)] == ia:
                    pos = i + len(ia) - 1; break
            h = forward_all_h(ids)
            at_con = kread(h[pos]) if pos is not None else None
            at_end = kread(h[-1])
            row = dict(sent=s, concept=a, answer=b, concept_pos=pos,
                       read_at_concept=at_con, read_at_end=at_end,
                       end_hit=at_end[0] == b if len(lv.encode(b)) == 1 else None)
            rows.append(row)
            print(row, flush=True)
ok_end = sum(r["read_at_end"][0] == r["answer"] for r in rows)
ok_con = sum(r["read_at_concept"] is not None and r["read_at_concept"][0] == r["answer"] for r in rows)
out = Path(r"C:\权重研究\reverse_35b\skeleton_format_falsification_science8.json")
out.write_text(json.dumps(dict(n=len(rows), end_hit=ok_end, concept_pos_hit=ok_con,
                               elapsed_s=round(time.time() - t0, 1), trials=rows),
                          ensure_ascii=False, indent=1), encoding="utf-8")
print(f"句末命中 {ok_end}/{len(rows)}；概念位置命中 {ok_con}/{len(rows)}", flush=True)
print("saved", out, flush=True)