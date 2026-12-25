# -*- coding: utf-8 -*-
"""核查训练数据：规模 + 语言构成"""
from pathlib import Path
BASE = Path("C:/AI/xiaomeng成品")
ROOTS = ["训练数据和日志", "训练资料全部", "训练教程", "工作目录"]
EXT = {".txt",".json",".jsonl",".md",".py",".csv",".tsv",".log",".gz",".zst"}
for name in ROOTS:
    p = BASE / name
    if not p.exists():
        print("[不存在]", name); continue
    nf = 0; tot = 0; byext = {}
    for f in p.rglob("*"):
        if f.is_file():
            try: sz = f.stat().st_size
            except Exception: continue
            nf += 1; tot += sz
            e = f.suffix.lower()
            byext[e] = byext.get(e, 0) + sz
    top = sorted(byext.items(), key=lambda x: -x[1])[:6]
    print("[%-12s] 文件 %5d 个 | 合计 %8.1f MB | %s" % (name, nf, tot/1048576,
          ", ".join("%s %.1fMB" % (k or "-", v/1048576) for k, v in top)))

print()
print("=== 语言构成抽样（最大 25 个文本文件，各抽 200KB）===")
cands = []
for name in ROOTS:
    p = BASE / name
    if not p.exists(): continue
    for f in p.rglob("*"):
        try:
            if f.is_file() and f.suffix.lower() in EXT and f.stat().st_size > 50_000:
                cands.append(f)
        except Exception: pass
cands.sort(key=lambda x: -x.stat().st_size)
cands = cands[:25]
cjk = asc = oth = total = 0
for f in cands:
    try:
        txt = f.open("rb").read(200_000).decode("utf-8", errors="ignore")
    except Exception: continue
    for ch in txt:
        o = ord(ch)
        if 0x4E00 <= o <= 0x9FFF: cjk += 1
        elif ch.isascii() and ch.isalpha(): asc += 1
        else: oth += 1
        total += 1
print("抽样 %d 个文件" % len(cands))
print("  中文字 %9d (%.1f%%)" % (cjk, 100*cjk/max(total,1)))
print("  英文字母 %9d (%.1f%%)" % (asc, 100*asc/max(total,1)))
print("  其他     %9d (%.1f%%)" % (oth, 100*oth/max(total,1)))
print("  合计字符 %d" % total)
print()
print("=== 最大的 8 个文件 ===")
for f in cands[:8]:
    print("    %8.1f MB  %s" % (f.stat().st_size/1048576, str(f)[-88:]))
