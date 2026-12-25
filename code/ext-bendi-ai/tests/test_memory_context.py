# -*- coding: utf-8 -*-
"""memory_context（SessionStart 自动注入）单测：契约与内容。"""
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
db = os.path.join(tmp, "t.db")
sys.path.insert(0, os.path.join(ROOT, "tools"))
sys.path.insert(0, os.path.join(ROOT, "src", "shell", "memory"))
import l3_store
l3_store.add_fact(db, "decision", "决定：先备份再改文件", task_id="proj:c:/projX")
l3_store.add_fact(db, "change", "改动：把网关退役，改用 Harness 直连", task_id="proj:c:/projX")

env = dict(os.environ)
env["BENDIAI_MEMORY_DB"] = db
env["PYTHONIOENCODING"] = "utf-8"
payload = json.dumps({"session_id": "t", "cwd": "C:/projX", "hook_event_name": "SessionStart"})
r = subprocess.run([sys.executable, os.path.join(ROOT, "tools", "memory_context.py")],
                   input=payload, capture_output=True, text=True, encoding="utf-8", errors="ignore",
                   env=env, timeout=120)

fails = []
if r.returncode != 0:
    fails.append("退出码非 0: %s" % r.returncode)
try:
    j = json.loads(r.stdout)
except Exception as e:
    j = None
    fails.append("stdout 不是 JSON: %s" % (r.stdout or "")[:120])
if j:
    hso = (j.get("hookSpecificOutput") or {})
    if hso.get("hookEventName") != "SessionStart":
        fails.append("hookEventName 错")
    ctx = hso.get("additionalContext") or ""
    if "先备份再改文件" not in ctx:
        fails.append("未包含本项目记忆")
    if len(ctx) > 2600:
        fails.append("注入内容超长: %d" % len(ctx))
if fails:
    print("FAIL " + " | ".join(fails))
    sys.exit(1)
print("PASS 自动注入：契约正确、包含项目记忆、长度受控")
