# -*- coding: utf-8 -*-
from pathlib import Path
R = Path("C:/bendiAI")
dirs = ["docs", "src/shell/memory", "src/shell/verify", "src/shell/govern",
        "src/shell/context", "src/adapter", "src/vendor", "tools", "tests",
        "config", "reports"]
for d in dirs:
    p = R / d
    p.mkdir(parents=True, exist_ok=True)
    (p / ".gitkeep").write_text("", encoding="utf-8")
print("已建目录:")
for d in dirs: print("   ", d)
