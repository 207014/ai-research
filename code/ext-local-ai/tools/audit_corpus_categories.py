# -*- coding: utf-8 -*-
"""训练资料全部：类别结构 + 每类可用纯文本量"""
from pathlib import Path
BASE = Path("C:/AI/xiaomeng成品/训练资料全部")
if not BASE.exists():
    print("不存在"); raise SystemExit
print("=== 顶层类别 ===")
for d in sorted(BASE.iterdir()):
    if d.is_dir():
        nf = 0; sz = 0; txt = 0
        for f in d.rglob("*"):
            try:
                if f.is_file():
                    nf += 1; s = f.stat().st_size; sz += s
                    if f.suffix.lower() in (".txt",".jsonl",".json"): txt += s
            except Exception: pass
        print("  %-22s %5d 文件  %8.1f MB  其中纯文本 %7.1f MB" % (d.name[:22], nf, sz/1048576, txt/1048576))
    else:
        print("  %-22s (文件 %.1f MB)" % (d.name[:22], d.stat().st_size/1048576))
print()
print("=== 有没有代码/指令类语料？（按名字找）===")
KW = ["代码","code","程序","编程","python","js","sql","指令","对话","问答","题库","教材","数学","算"]
hits = {}
for f in BASE.rglob("*"):
    try:
        if f.is_file():
            s = str(f)
            for k in KW:
                if k.lower() in s.lower():
                    hits[k] = hits.get(k, 0) + f.stat().st_size
    except Exception: pass
if hits:
    for k, v in sorted(hits.items(), key=lambda x: -x[1]):
        print("  %-10s %8.1f MB" % (k, v/1048576))
else:
    print("  未发现代码/指令类语料")
