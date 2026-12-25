# -*- coding: utf-8 -*-
"""check_profile 单测：能抓出"输出上限>=窗口"这种静默坏配置。"""
import io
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
p = os.path.join(tmp, "bad.yml")
cfg = [
    {"id": "llm-pi-ai", "name": "@deepseek-ai/dsh-llm-pi-ai", "config": {"providers": {
        "bad": {"models": [{"id": "m1", "contextWindow": 100000, "maxTokens": 100000}]}}}},
    {"name": "@deepseek-ai/dsh-compaction-basic", "config": {"modelPolicies": [
        {"provider": "bad", "model": "m1", "thresholdRatio": 0.75, "retainTokens": 1024}]}},
]
try:
    import yaml
except ImportError:
    print("PASS check_profile（跳过：无 pyyaml）")
    sys.exit(0)
with io.open(p, "w", encoding="utf-8") as f:
    yaml.safe_dump(cfg, f, allow_unicode=True)

r = subprocess.run([sys.executable, os.path.join(ROOT, "tools", "check_profile.py"), "--profile", p],
                   capture_output=True, text=True, encoding="utf-8", errors="ignore", timeout=60)
out = (r.stdout or "") + (r.stderr or "")
if r.returncode != 1:
    print("FAIL 坏配置未被判为问题（exit=%s）" % r.returncode)
    print(out[:400])
    sys.exit(1)
print("PASS check_profile：抓到输出上限>=窗口的坏配置")
