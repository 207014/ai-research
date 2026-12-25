# -*- coding: utf-8 -*-
import glob, os, pathlib
print("=== S5 pager/planner/catalog 文件 ===")
for pat in ("D:/NexModels/**/*PagePlanner*", "D:/NexModels/**/*DoubleBuffered*", "D:/NexModels/**/*SourceCatalog*"):
    for h in glob.glob(pat, recursive=True):
        if os.path.isfile(h): print("   %8.1f KB  %s" % (os.path.getsize(h)/1024, h))
print()
print("=== S5 exact-runtime-prototype 内容统计 ===")
p = pathlib.Path("D:/NexModels/research/mimo-v2.6/exact-runtime-prototype")
if p.exists():
    comp = list(p.glob("*.comp")); spv = list(p.glob("*.spv")); other = [f for f in p.glob("*") if f.suffix not in (".comp",".spv")]
    sz = sum(f.stat().st_size for f in comp+spv)
    print("   .comp %d 个 / .spv %d 个 / 合计 %.1f MB" % (len(comp), len(spv), sz/1048576))
    print("   其他文件 %d 个（不复制）: %s" % (len(other), ", ".join(f.name for f in other[:10])))
print()
print("=== S5 tools 目录（看看除三个分页文件外还有没有要的）===")
p = pathlib.Path("D:/NexModels/research/mimo-v2.6/tools")
if p.exists():
    for f in sorted(p.glob("*.py")): print("   %8.1f KB  %s" % (f.stat().st_size/1024, f.name))
print()
print("=== S7 archive REPORT.md 真实位置 ===")
for h in glob.glob("C:/本地AI/archive/**/*", recursive=True):
    if os.path.isfile(h) and os.path.basename(h).upper() in ("REPORT.MD","REPORT.TXT"):
        print("   %8.1f KB  %s" % (os.path.getsize(h)/1024, h))
print()
print("=== S4 patches 备份 ===")
for h in glob.glob("C:/本地AI/patches/*"):
    print("   %8.1f KB  %s" % (os.path.getsize(h)/1024, h))
