# -*- coding: utf-8 -*-
"""D 盘顶层勘察（只列顶层，不递归，避免重 IO）"""
from pathlib import Path
import datetime
D = Path("D:/")
print("=== D:/ 顶层 ===")
items = []
for p in D.iterdir():
    try:
        if p.is_dir():
            items.append(("D", p))
        elif p.is_file():
            items.append(("F", p))
    except Exception: pass
# 目录优先按名字排
for kind, p in sorted(items, key=lambda x: (x[0] != "D", x[1].name.lower())):
    if kind == "D":
        print("   [D] %s" % p.name)
    else:
        try: print("   [F] %s  (%.1f MB)" % (p.name, p.stat().st_size/1048576))
        except Exception: print("   [F] %s" % p.name)
print()
print("=== 候选：名字含 通用智能/AI/项目/工程 的 ===")
KW = ("general-intelligence","ai","项目","工程","智能","模型","llm","gpt","nn","ml")
for kind, p in sorted(items, key=lambda x: x[1].name.lower()):
    n = p.name.lower()
    if any(k in n for k in KW):
        print("   %s  %s" % ("[D]" if kind=="D" else "[F]", p.name))
