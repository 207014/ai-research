# -*- coding: utf-8 -*-
from pathlib import Path
def lst(p, n=30):
    P = Path(p)
    if not P.exists(): print("  [不存在]", p); return
    print("=== %s ===" % p)
    for f in sorted(P.iterdir()):
        try:
            if f.is_file(): print("   %8.1f KB  %s" % (f.stat().st_size/1024, f.name))
            else:
                sub = sum(1 for _ in f.rglob("*") if _.is_file())
                print("   [D] %-32s %4d 文件" % (f.name, sub))
        except Exception: pass
lst("D:/通用智能/memory")
lst("D:/通用智能/learning")
lst("D:/通用智能/candidates")
print()
print("=== D:/通用智能/docs 全部 ===")
D = Path("D:/通用智能/docs")
if D.exists():
    for f in sorted(D.glob("*.md"))[:40]:
        print("   %7.1f KB  %s" % (f.stat().st_size/1024, f.name))
print()
print("=== D:/ai/xiaomeng_brain 顶层 ===")
B = Path("D:/ai/xiaomeng_brain")
if B.exists():
    for f in sorted(B.iterdir())[:25]:
        try:
            if f.is_file(): print("   %8.2f MB  %s" % (f.stat().st_size/1048576, f.name))
            else:
                sub = sum(1 for _ in f.rglob("*") if _.is_file())
                print("   [D] %-30s %5d 文件" % (f.name[:30], sub))
        except Exception: pass
