# -*- coding: utf-8 -*-
from pathlib import Path
base = Path("C:/AI/小梦2")
c = base / "corpora"
print("=== corpora 下全部目录 ===")
for d in sorted(c.iterdir()):
    if d.is_dir():
        fs = [f for f in d.glob("*") if f.is_file()]
        print("  %-52s %d 文件  %s" % (d.name[:52], len(fs), ", ".join(f.suffix for f in fs[:6])))
# 找含"乘法"或"通用性"的
print()
for kw in ("乘法", "通用性", "乘"):
    hits = [d for d in c.iterdir() if d.is_dir() and kw in d.name]
    if hits:
        print("含 %r 的目录:" % kw)
        for h in hits:
            print("   ", h.name)
            for f in sorted(h.glob("*"))[:8]:
                print("        %9.1f KB  %s" % (f.stat().st_size/1024, f.name))
