# -*- coding: utf-8 -*-
"""cache_report 单测：用合成会话验证命中率与统计。"""
import io
import json
import os
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

tmp = tempfile.mkdtemp()
good = {
    "record": {"rows": {
        "tokenUsage": {"val": {"totals": {"cacheReadTokens": 900, "cacheWriteTokens": 50, "uncachedInputTokens": 50}}},
        "sessionStats": {"val": {"turns": 10}},
        "modelSelection": {"val": {"lastUsed": {"provider": "p", "model": "m"}}},
    }}
}
bad = {
    "record": {"rows": {
        "tokenUsage": {"val": {"totals": {"cacheReadTokens": 0, "cacheWriteTokens": 100, "uncachedInputTokens": 100}}},
        "sessionStats": {"val": {"turns": 1}},
        "modelSelection": {"val": {"lastUsed": {"provider": "p", "model": "m2"}}},
    }}
}
for name, data in (("a.json", good), ("b.json", bad)):
    with io.open(os.path.join(tmp, name), "w", encoding="utf-8") as f:
        json.dump(data, f)

r = subprocess.run([sys.executable, os.path.join(ROOT, "tools", "cache_report.py"),
                    "--sessions", tmp, "--top", "5"],
                   capture_output=True, text=True, encoding="utf-8", errors="ignore", timeout=60)
out = r.stdout or ""
fails = []
if "90.0" not in out:
    fails.append("命中率 90.0 未出现")
if "0.0" not in out:
    fails.append("命中率 0.0 未出现")
if not ("a.json" in out and "b.json" in out):
    fails.append("两个会话都应出现在报表里")
if fails:
    print("FAIL " + " | ".join(fails))
    print(out[:500])
    sys.exit(1)
print("PASS 缓存体检：命中率与统计正确")
