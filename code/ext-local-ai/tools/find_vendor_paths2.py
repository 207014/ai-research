# -*- coding: utf-8 -*-
import glob, os
print("=== S5 NexModels 的 Python 文件（分页/页规划/目录）===")
for pat in ("D:/NexModels/**/kv_page_store.py", "D:/NexModels/**/kv_runtime_executor.py",
            "D:/NexModels/**/kv_page_fault_contract.py", "D:/NexModels/**/*pager*.py",
            "D:/NexModels/**/*page_planner*.py", "D:/NexModels/**/*source_catalog*.py",
            "D:/NexModels/**/PagePlanner*", "D:/NexModels/**/DoubleBufferedPager*",
            "D:/NexModels/**/SourceCatalog*"):
    hits = glob.glob(pat, recursive=True)
    for h in hits:
        if os.path.isfile(h):
            print("   %8.1f KB  %s" % (os.path.getsize(h)/1024, h))
print()
print("=== S5 目录结构（research/mimo-v2.6 一层）===")
import pathlib
p = pathlib.Path("D:/NexModels/research/mimo-v2.6")
if p.exists():
    for d in sorted(p.iterdir()):
        print("   ", d.name)
print()
print("=== S7 archive 里的 REPORT.md ===")
for h in glob.glob("C:/本地AI/archive/**/REPORT.md", recursive=True):
    print("   %8.1f KB  %s" % (os.path.getsize(h)/1024, h))
print()
print("=== S4 其他 runtime 文件（看看还有什么）===")
p = pathlib.Path("D:/aimx/runtime")
if p.exists():
    for f in sorted(p.glob("*.py")):
        print("   %8.1f KB  %s" % (f.stat().st_size/1024, f.name))
