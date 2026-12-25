# -*- coding: utf-8 -*-
"""摸清 开发资料 里到底是什么"""
from pathlib import Path
from collections import Counter
B = Path("C:/AI/xiaomeng成品/训练资料全部/开发资料")
if not B.exists():
    print("不存在"); raise SystemExit
ext = Counter(); ext_sz = Counter()
files = []
for f in B.rglob("*"):
    try:
        if f.is_file():
            e = f.suffix.lower() or "(无后缀)"
            sz = f.stat().st_size
            ext[e] += 1; ext_sz[e] += sz; files.append((sz, f))
    except Exception: pass
print("=== 开发资料 文件类型 ===")
for e, n in ext.most_common(14):
    print("   %-10s %4d 个  %9.1f MB" % (e, n, ext_sz[e]/1048576))
print()
print("=== 顶层目录结构 ===")
for d in sorted(B.iterdir())[:25]:
    if d.is_dir():
        n = sum(1 for _ in d.rglob("*") if _.is_file())
        print("   [D] %-46s %4d 文件" % (d.name[:46], n))
    else:
        print("   [F] %-46s %8.1f MB" % (d.name[:46], d.stat().st_size/1048576))
print()
print("=== 最大的 12 个文件（看是什么形态）===")
files.sort(key=lambda x: -x[0])
for sz, f in files[:12]:
    print("   %8.1f MB  %s" % (sz/1048576, str(f)[len(str(B))+1:][:100]))
print()
print("=== 抽查一些不同类型文件的路径 ===")
seen = set()
for sz, f in files:
    e = f.suffix.lower()
    if e not in seen:
        seen.add(e)
        print("   %-10s %s" % (e, str(f)[len(str(B))+1:][:95]))
    if len(seen) >= 14: break
