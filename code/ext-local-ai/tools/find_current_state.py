# -*- coding: utf-8 -*-
from pathlib import Path
for base in ("C:/AI/新版小梦", "C:/AI/小梦2"):
    b = Path(base)
    if not b.exists(): 
        print("[不存在]", base); continue
    print("=== %s ===" % base)
    for pat in ("docs/architecture/*.md", "docs/*.md", "AGENTS.md", "README.md"):
        for f in sorted(b.glob(pat))[:12]:
            print("   %8.1f KB  %s" % (f.stat().st_size/1024, str(f)[len(base)+1:]))
    st = b / "docs/architecture/当前状态.md"
    if st.exists():
        print("   ★ 找到 当前状态.md  (%.1f KB)" % (st.stat().st_size/1024))
    print()
