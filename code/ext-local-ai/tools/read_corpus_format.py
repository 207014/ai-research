# -*- coding: utf-8 -*-
from pathlib import Path
import json
base = Path("C:/AI/小梦2")
d = base / "corpora" / "数学练习-单步-不印答案-1"
print("=== 目录:", d.name, "===")
for f in sorted(d.glob("*")):
    print("   %9.1f KB  %s" % (f.stat().st_size/1024, f.name))
print()
for f in sorted(d.glob("*.txt")):
    print("--- %s 前 300 字符 ---" % f.name)
    print(f.open(encoding="utf-8", errors="ignore").read(300))
    print()
for f in sorted(d.glob("*.json")):
    print("--- %s 前 600 字符 ---" % f.name)
    print(f.open(encoding="utf-8", errors="ignore").read(600))
    print()
print("=== 全仓搜 '乘法' 目录 ===")
for p in base.rglob("*乘法*"):
    print("   ", str(p)[len(str(base))+1:])
