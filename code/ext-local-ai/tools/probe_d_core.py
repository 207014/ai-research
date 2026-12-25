# -*- coding: utf-8 -*-
"""勘察 D:/通用智能 与 D:/ai（限制深度，不做全递归）"""
from pathlib import Path
def probe(root, depth=2):
    R = Path(root)
    if not R.exists(): print("[不存在]", root); return
    nf = 0; sz = 0
    for f in R.rglob("*"):
        try:
            if f.is_file(): nf += 1; sz += f.stat().st_size
        except Exception: pass
    print("=" * 66)
    print("%s  |  文件 %d 个  |  合计 %.1f MB" % (root, nf, sz/1048576))
    # 顶层
    print("  --- 顶层 ---")
    for p in sorted(R.iterdir()):
        try:
            if p.is_dir():
                sub = sum(1 for _ in p.rglob("*") if _.is_file())
                print("     [D] %-34s %5d 文件" % (p.name[:34], sub))
            else:
                print("     [F] %-34s %8.2f MB" % (p.name[:34], p.stat().st_size/1048576))
        except Exception: pass
    # 关键文档
    print("  --- 文档/入口（前 15） ---")
    docs = []
    for pat in ("*.md","*.txt","README*","AGENTS*","*.json"):
        docs += list(R.glob(pat))
    for f in sorted(set(docs))[:15]:
        try: print("     %8.1f KB  %s" % (f.stat().st_size/1024, f.name))
        except Exception: pass
probe("D:/通用智能")
probe("D:/ai")
