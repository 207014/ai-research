# -*- coding: utf-8 -*-
"""教师接线单测（无 key 无网可跑）：stub HTTP 断言形状＋截断＋记账。"""
import json
import os
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src", "adapter"))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tools"))

import brain as B
import manifest as M
from brain_api import ApiBrain, TEACHER_MAX_TOKENS
import teach as T

fails = []


def check(name, cond, info=""):
    print(("PASS " if cond else "FAIL ") + name + (" | " + str(info) if info and not cond else ""))
    if not cond:
        fails.append(name)

seen = {}


class H(BaseHTTPRequestHandler):
    def do_POST(self):
        n = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(n).decode() or "{}")
        seen["body"] = body
        seen["auth"] = self.headers.get("Authorization", "")
        seen["sess"] = self.headers.get("x-opencode-session", "")
        seen["ua"] = self.headers.get("User-Agent", "")
        o = {"choices": [{"message": {"role": "assistant", "content": "Stub lesson text here."},
             "finish_reason": "stop"}], "usage": {"prompt_tokens": 100, "completion_tokens": 20}}
        b = json.dumps(o).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def log_message(self, *a):
        pass


import socket
s = socket.socket()
s.bind(("127.0.0.1", 0))
port = s.getsockname()[1]
s.close()
srv = ThreadingHTTPServer(("127.0.0.1", port), H)
threading.Thread(target=srv.serve_forever, daemon=True).start()
BASE = "http://127.0.0.1:%d" % port


def mk(**kw):
    d = {"name": "t", "endpoint": BASE}
    d.update(kw)
    return M.CapabilityManifest(**d)


# 1. 缺 key 直接拒（fail-closed，不发包）
os.environ.pop("TEACH_TEST_KEY", None)
b0 = ApiBrain(mk(extra={"api_key_env": "TEACH_TEST_KEY", "api_model": "m"}))
check("缺key拒跑", b0.alive() is False)
try:
    b0.generate(B.PromptRequest([{"role": "user", "content": "hi"}]))
    check("缺key抛错", False)
except B.BrainUnavailableError:
    check("缺key抛错", True)

# 2. 有 key：形状＋硬顶
os.environ["TEACH_TEST_KEY"] = "k-test"
b1 = ApiBrain(mk(extra={"api_key_env": "TEACH_TEST_KEY", "api_model": "deepseek-v4.1-flash"}))
check("有key存活", b1.alive() is True)
r = b1.generate(B.PromptRequest([{"role": "user", "content": "hi"}], params={"max_tokens": 4096}))
check("模型透传", seen["body"].get("model") == "deepseek-v4.1-flash", seen["body"].get("model"))
check("输出硬顶4096", seen["body"].get("max_tokens") == TEACHER_MAX_TOKENS == 4096, seen["body"].get("max_tokens"))
check("Bearer头", seen["auth"] == "Bearer k-test", seen["auth"][:12])
check("session头默认", (seen["sess"] or "").startswith("bendiAI-"), seen["sess"])
bS = ApiBrain(mk(extra={"api_key_env": "TEACH_TEST_KEY", "api_model": "m",
                         "http_headers": {"x-opencode-session": "fixed-1"}}))
bS.generate(B.PromptRequest([{"role": "user", "content": "hi"}]))
check("session头可覆盖", seen["sess"] == "fixed-1", seen["sess"])
check("UA默认头", (seen.get("ua") or "").startswith("bendiAI-"), seen.get("ua"))
check("文本可用", r.text == "Stub lesson text here.")
check("用量透传", (r.usage_tokens or {}).get("completion_tokens") == 20, r.usage_tokens)
bE = ApiBrain(mk(extra={"api_key_env": "TEACH_TEST_KEY", "api_model": "m",
                        "sampling_recommended": {"reasoning_effort": "low"}}))
bE.generate(B.PromptRequest([{"role": "user", "content": "hi"}]))
check("effort透传", seen["body"].get("reasoning") == {"effort": "low"}, seen["body"].get("reasoning"))
bN = ApiBrain(mk(extra={"api_key_env": "TEACH_TEST_KEY", "api_model": "m"}))
bN.generate(B.PromptRequest([{"role": "user", "content": "hi"}]))
check("无声明不加effort", "reasoning" not in seen["body"])
bO = ApiBrain(mk(extra={"api_key_env": "TEACH_TEST_KEY", "api_model": "m",
                         "sampling_recommended": {"reasoning_effort": "low"}}))
bO.generate(B.PromptRequest([{"role": "user", "content": "hi"}], params={"reasoning_effort": "high"}))
check("调用方覆盖effort", seen["body"].get("reasoning") == {"effort": "high"})
del os.environ["TEACH_TEST_KEY"]

# 3. 教训清洗：ASCII＋单行＋800硬截
long = ("caf\u00e9 x " * 300)
c = T.clean_lesson(long + chr(10) + "second line")
check("单行ASCII", chr(10) not in c and all(ord(x) < 128 for x in c))
check("800硬截", len(c) <= T.TEACH_MAX_CHARS, len(c))
check("prompt含三要素", "Task:" in T.build_prompt("T", "C", "E") and "Failed code:" in T.build_prompt("T", "C", "E"))
check("答案前置", T.build_prompt("T", "C", "E").startswith("Output ONLY"))

# 4. teach＋maybe_teach（FakeBrain，不碰网）
class FB:
    def __init__(self, text, usage=None):
        self.text = text
        self.usage = usage
    def generate(self, request):
        return type("R", (), {"text": self.text, "usage_tokens": self.usage})()


ta = T.teach("task-T", "code-C", "err-E", FB("Good lesson.", {"prompt_tokens": 1, "completion_tokens": 2}))
check("teach回 lesson+usage", ta["lesson"] == "Good lesson." and ta["usage"]["completion_tokens"] == 2, ta)
import tempfile
tmp = tempfile.TemporaryDirectory()
mdb = os.path.join(tmp.name, "m.db")
ldb = os.path.join(tmp.name, "v.db")
fid, usage = T.maybe_teach("task-T", "code-C", "err-E", FB("Good lesson."), mdb, "deepseek-teacher", ldb)
check("入库task_id", fid is not None)
import sqlite3
row = sqlite3.connect(mdb).execute("SELECT verdict, task_id FROM facts WHERE id = ?", (fid,)).fetchone()
check("verdict入库", row[0] == "VERIFIED" and row[1] == "teacher-deepseek-teacher", row)
check("用量落盘", os.path.isfile(ldb + ".teacher.jsonl"))
fid2, _ = T.maybe_teach("t", "c", "e", FB("   "), mdb, "x", ldb)
check("空教训不入库", fid2 is None)
import tempfile as _tf2
fdb = _tf2.TemporaryDirectory()
fdbp = os.path.join(fdb.name, "f.db")
check("空库不停", T.fuse_tripped(fdbp) is False)
check("缺文件不停", T.fuse_tripped(os.path.join(fdb.name, "no.db")) is False)
import l3_store as _L3
for k in range(4):
    _L3.add_fact(fdbp, "lesson", "strike %d" % k, verdict="VERIFIED", task_id="teacher-x")
ids4 = [r[0] for r in __import__("sqlite3").connect(fdbp).execute("SELECT id FROM facts ORDER BY id").fetchall()]
for fid in ids4:
    _L3.record_shown(fdbp, [fid, fid, fid])
check("4 strike 不停", T.fuse_tripped(fdbp) is False)
fid5 = _L3.add_fact(fdbp, "lesson", "strike 4", verdict="VERIFIED", task_id="teacher-x")
_L3.record_shown(fdbp, [fid5, fid5, fid5])
check("5 strike 熔断", T.fuse_tripped(fdbp) is True)
fid6 = _L3.add_fact(fdbp, "lesson", "good one", verdict="VERIFIED", task_id="teacher-x")
_L3.record_shown(fdbp, [fid6])
_L3.record_adopted(fdbp, [fid6])
check("成功的不计数", T.fuse_tripped(fdbp) is True)
fid7 = _L3.add_fact(fdbp, "lesson", "fresh", verdict="VERIFIED", task_id="teacher-x")
check("曝光不足不计数", T.fuse_tripped(fdbp) is True)

# 26. 离线教师：FAILED 去重＋已覆盖跳过＋来源后缀＋熔断＋limit
import teach_offline as _TO
import tempfile as _tf3
td = _tf3.TemporaryDirectory()
tdb = os.path.join(td.name, "t-l.db")
tmdb = os.path.join(td.name, "t-m.db")
cx0 = __import__("sqlite3").connect(tdb)
cx0.execute("CREATE TABLE records (task_id TEXT, verdict TEXT, raw_output TEXT, created_at REAL)")
cx0.executemany("INSERT INTO records VALUES (?,?,?,?)", [("task-A", "FAILED", "errA", 3.0), ("task-A", "FAILED", "errA2", 4.0), ("task-B", "VERIFIED", "ok", 5.0), ("task-C", "FAILED", "errC", 1.0)])
cx0.commit(); cx0.close()
check("FAILED去重近远序", _TO.failed_tasks(tdb) == ["task-A", "task-C"])
check("空覆盖集", _TO.covered_tasks(tmdb) == set())
class FB2:
    def __init__(self): self.n = 0
    def generate(self, request):
        self.n += 1
        return type("R", (), {"text": "Lesson %d." % self.n, "usage_tokens": {}})()
fb2 = FB2()
fidT, _ = T.maybe_teach("T", "C", "E", fb2, tmdb, "m", None, src_task="task-A")
check("来源后缀入库", fidT is not None)
rowT = __import__("sqlite3").connect(tmdb).execute("SELECT task_id FROM facts WHERE id=?", (fidT,)).fetchone()
check("后缀格式", rowT[0] == "teacher-m:task-A", rowT)
check("覆盖集命中", _TO.covered_tasks(tmdb) == {"task-A"})
lf = _TO.last_failure(tdb, "task-A")
check("取最近失败", lf["error"] == "errA2" and lf["code"] == "")

srv.shutdown()

print("---")
if fails:
    print("失败:", fails)
    sys.exit(1)
print("全部通过")
