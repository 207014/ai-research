# -*- coding: utf-8 -*-
"""摸清复制代价：hypothesis_competition.py 的依赖闭包"""
import re
from pathlib import Path
SRC = Path("C:/AI/小梦2/src")
F = SRC / "xiaomeng" / "learning" / "hypothesis_competition.py"
print("目标文件: %s (%.1f KB)" % (F.name, F.stat().st_size/1024))
src = F.read_text(encoding="utf-8")

def imports(text):
    out = set()
    for m in re.finditer(r"^\s*(?:from\s+([\w\.]+)\s+import|import\s+([\w\.]+))", text, re.M):
        mod = m.group(1) or m.group(2)
        if mod and not mod.split(".")[0] in ("__future__","math","json","hashlib","dataclasses","types","typing","collections","functools","itertools","os","sys","re","time"):
            out.add(mod)
    return out

seen, queue, order = set(), [("xiaomeng.learning.hypothesis_competition", F)], []
while queue:
    name, path = queue.pop(0)
    if name in seen or not path.exists(): continue
    seen.add(name); order.append((name, path))
    for mod in imports(path.read_text(encoding="utf-8")):
        p = SRC / (mod.replace(".", "/") + ".py")
        if p.exists() and mod not in seen:
            queue.append((mod, p))
print()
print("=== 依赖闭包（需要一起复制的模块）===")
tot = 0
for name, p in order:
    sz = p.stat().st_size
    tot += sz
    print("   %-52s %7.1f KB" % (str(p)[len(str(SRC))+1:], sz/1024))
print("   合计 %d 个文件  %.1f KB" % (len(order), tot/1024))

# 顺便看第二个目标 event_slicer
F2 = SRC / "xiaomeng" / "neural" / "event_slicer.py"
print()
print("目标文件2: %s (%.1f KB)" % (F2.name, F2.stat().st_size/1024))
print("   其导入:", sorted(imports(F2.read_text(encoding='utf-8'))))
