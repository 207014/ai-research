# -*- coding: utf-8 -*-
from pathlib import Path
base = Path("C:/AI/小梦2")
# 找乘法语料
cands = []
for pat in ("**/corpora/**/*", "**/*乘法*", "**/*multiplic*"):
    for f in base.glob(pat):
        if f.is_file():
            cands.append(f)
print("命中文件数:", len(cands))
seen = set()
for f in sorted(cands, key=lambda x: str(x))[:60]:
    d = str(f.parent)
    if d in seen: continue
    seen.add(d)
    print("  [DIR] %s  (%d 个文件)" % (str(f.parent)[len(str(base))+1:], sum(1 for _ in f.parent.glob('*'))))
print()
# 深挖乘法相关目录
for p in base.rglob("*"):
    if p.is_dir() and ("乘法" in p.name or "multiplic" in p.name.lower()):
        print("=== %s ===" % str(p)[len(str(base))+1:])
        for f in sorted(p.glob("*"))[:12]:
            print("    %8.1f KB  %s" % (f.stat().st_size/1024 if f.is_file() else 0, f.name))
