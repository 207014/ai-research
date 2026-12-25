# -*- coding: utf-8 -*-
import os, json, glob
from pathlib import Path
sys_out = []
g = Path(r"C:\本地AI\spec\gen")
print("gen 目录存在:", g.exists())
if g.exists():
    for p in sorted(g.glob("*.jsonl")):
        n = sum(1 for _ in p.open(encoding="utf-8"))
        print("   %-18s %d 条" % (p.name, n))
    print("--- 抽样 ---")
    for name in ("items_T1.jsonl", "items_T3.jsonl", "items_T6.jsonl"):
        f = g / name
        if f.exists():
            line = f.open(encoding="utf-8").readline().strip()
            print("  %s: %s" % (name, line[:160]))

print()
print("=== 候选检查点扫描 ===")
roots = [r"C:\AI\xiaomeng成品\checkpoints", r"C:\AI\xiaomeng成品\训练数据和日志",
         r"C:\AI\新版小梦", r"C:\AI\小梦2"]
for r0 in roots:
    p = Path(r0)
    if not p.exists():
        print("  [不存在]", r0); continue
    hits = []
    for pat in ("**/*.pt", "**/*.ckpt", "**/*.safetensors"):
        for f in p.glob(pat):
            try:
                if f.stat().st_size > 20 * 1024 * 1024:
                    hits.append(f)
            except Exception:
                pass
    hits.sort(key=lambda x: -x.stat().st_mtime)
    print("  [%s] 命中 %d 个 >20MB" % (r0, len(hits)))
    for f in hits[:6]:
        import datetime
        t = datetime.datetime.fromtimestamp(f.stat().st_mtime).strftime("%Y-%m-%d")
        print("      %s  %8.1f MB  %s" % (t, f.stat().st_size/1048576, str(f)[len(r0):]))
