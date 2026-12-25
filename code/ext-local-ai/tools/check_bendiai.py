# -*- coding: utf-8 -*-
from pathlib import Path
for p in ("C:/bendiAI", "C:/本地AI", "C:/aimodels"):
    P = Path(p)
    print("=" * 60)
    if not P.exists():
        print("[不存在] %s" % p); continue
    print("%s  存在" % p)
    try:
        for f in sorted(P.iterdir())[:20]:
            if f.is_file():
                print("   [F] %-40s %8.2f MB" % (f.name[:40], f.stat().st_size/1048576))
            else:
                sub = sum(1 for _ in f.rglob("*") if _.is_file())
                print("   [D] %-40s %5d 文件" % (f.name[:40], sub))
    except Exception as e:
        print("   读取失败:", e)
