# -*- coding: utf-8 -*-
from pathlib import Path
import subprocess, sys
print("=== 机器上所有盘符 ===")
import string, os
for d in string.ascii_uppercase:
    p = d + ":\\"
    if os.path.exists(p):
        try:
            u = __import__("shutil").disk_usage(p)
            print("   %s  总 %.0f GB  可用 %.0f GB" % (p, u.total/2**30, u.free/2**30))
        except Exception: print("   %s" % p)
print()
print("=== D:/models ===")
M = Path("D:/models")
if M.exists():
    for f in sorted(M.iterdir())[:20]:
        try:
            if f.is_file(): print("   %8.2f GB  %s" % (f.stat().st_size/2**30, f.name))
            else:
                sub = sum(x.stat().st_size for x in f.rglob("*") if x.is_file())
                print("   [D] %-30s %6.2f GB" % (f.name[:30], sub/2**30))
        except Exception: pass
print()
print("=== D:/通用智能 最近提交（判断是否还活跃）===")
try:
    out = subprocess.run(["git","-C","D:/通用智能","log","--oneline","-8"], capture_output=True, text=True, timeout=60)
    print(out.stdout or out.stderr)
except Exception as e:
    print("   git 失败:", e)
print("=== D:/通用智能 顶层文件时间 ===")
A = Path("D:/通用智能")
import datetime
for f in sorted(A.iterdir()):
    try:
        t = datetime.datetime.fromtimestamp(f.stat().st_mtime).strftime("%Y-%m-%d %H:%M")
        print("   %s  %s" % (t, f.name))
    except Exception: pass
