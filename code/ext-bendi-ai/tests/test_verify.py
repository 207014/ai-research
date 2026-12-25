# -*- coding: utf-8 -*-
"""S8 单测（无模型可跑）：三值/执行/账本/选择器。"""
import os
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src", "shell", "verify"))

import gate
import runner
import ledger
import scorer

fails = []


def check(name, cond, info=""):
    print(("PASS " if cond else "FAIL ") + name + (" | " + str(info) if info and not cond else ""))
    if not cond:
        fails.append(name)


def R(**kw):
    d = dict(task_id="t1", fingerprint="fp" + "0" * 62, gate=1,
             verdict=gate.VERIFIED, producer="test")
    d.update(kw)
    return gate.make_record(**{k: v for k, v in d.items()
                               if k in ("task_id", "fingerprint", "gate", "verdict",
                                        "raw_output", "prediction", "producer", "candidate_id")})


# 1. 三值与 schema
check("三值名", (gate.VERIFIED, gate.FAILED, gate.UNRESOLVED) == ("VERIFIED", "FAILED", "UNRESOLVED"))
r = R()
check("建记录", r["verdict"] == "VERIFIED" and len(r["record_id"]) == 32)
try:
    gate.make_record("t", "", 1, gate.VERIFIED)
    check("缺指纹拒收", False)
except gate.MissingFingerprintError:
    check("缺指纹拒收", True)
try:
    gate.make_record("t", "x", 1, "MAYBE")
    check("非法 verdict 拒收", False)
except ValueError:
    check("非法 verdict 拒收", True)
try:
    gate.make_record("t", "x", 9, gate.FAILED)
    check("非法 gate 拒收", False)
except ValueError:
    check("非法 gate 拒收", True)
r2 = R(raw_output="z" * 70000)
check("raw 截断 64K", len(r2["raw_output"]) == 65536, len(r2["raw_output"]))
check("指纹 sha256", gate.fingerprint_of("abc") == gate.fingerprint_of(b"abc") and len(gate.fingerprint_of("x")) == 64)

# 2. 闸1（真进程，不碰模型）
py = sys.executable
v, _ = runner.run_gate1([{"name": "ok", "argv": [py, "-c", "pass"]}])
check("闸1 通过", v == "VERIFIED", v)
v, _ = runner.run_gate1([{"name": "bad", "argv": [py, "-c", "import sys; sys.exit(3)"]}])
check("闸1 失败", v == "FAILED", v)
v, _ = runner.run_gate1([{"name": "no", "argv": ["__no_such_tool_xyz__", "--x"]}])
check("闸1 缺工具 UNRESOLVED", v == "UNRESOLVED", v)
v, _ = runner.run_gate1([])
check("闸1 无配置 UNRESOLVED", v == "UNRESOLVED", v)
v, _ = runner.run_gate1([{"name": "no", "argv": ["__no_such_tool_xyz__"]},
                         {"name": "ok", "argv": [py, "-c", "pass"]}])
check("闸1 混合(过+缺失)判 UNRESOLVED", v == "UNRESOLVED", v)
v, _ = runner.run_gate1([{"name": "bad", "argv": [py, "-c", "import sys; sys.exit(3)"]},
                         {"name": "no", "argv": ["__no_such_tool_xyz__"]}])
check("闸1 混合(失败+缺失)判 FAILED", v == "FAILED", v)
v, _ = runner.run_gate1([{"name": "bad", "argv": [py, "-c", "import sys; sys.exit(3)"]},
                         {"name": "ok", "argv": [py, "-c", "pass"]}])
check("闸1 混合(失败+过)判 FAILED", v == "FAILED", v)

# 3. 闸2（本地真实 HTTP 服务当被测对象）
import socket
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


def free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


class H(BaseHTTPRequestHandler):
    def do_GET(self):
        body = b"ok-health-123"
        self.send_response(200)
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *a):
        pass


port = free_port()
srv = ThreadingHTTPServer(("127.0.0.1", port), H)
threading.Thread(target=srv.serve_forever, daemon=True).start()
v, _ = runner.run_gate2({"start": [py, "-c", "import time; time.sleep(300)"],
                         "health_url": "http://127.0.0.1:%d/" % port,
                         "checks": [{"name": "h", "url": "http://127.0.0.1:%d/" % port, "expect": "ok-health"}]})
check("闸2 全绿", v == "VERIFIED", v)
v, _ = runner.run_gate2({"checks": [{"name": "h", "url": "http://127.0.0.1:%d/" % port, "expect": "绝不可能出现的串zzz"}]})
check("闸2 冒烟不符 FAILED", v == "FAILED", v)
srv.shutdown()
v, _ = runner.run_gate2(None)
check("闸2 无配置 UNRESOLVED", v == "UNRESOLVED", v)
v, _ = runner.run_gate2({"start": ["__no_such_tool_xyz__"], "checks": [{"name": "h", "url": "http://127.0.0.1:1/"}]})
check("闸2 启动命令缺失 UNRESOLVED", v == "UNRESOLVED", v)

# 4. 账本（tmp 库）
tmp = tempfile.TemporaryDirectory()
db = os.path.join(tmp.name, "t.db")
a = R(candidate_id="c1")
b = R(candidate_id="c1", verdict=gate.FAILED)
ledger.append_record(db, a)
ledger.append_record(db, b)
check("入库两条", len(ledger.list_by_task(db, "t1")) == 2)
check("取回一致", ledger.get_record(db, a["record_id"])["verdict"] == "VERIFIED")
try:
    ledger.append_record(db, dict(a))
    check("主键冲突抛错", False)
except Exception:
    check("主键冲突抛错", True)
v, _ = ledger.settle(db, a["record_id"], gate.VERIFIED, "人看过ok", a["object_fingerprint"])
check("指纹一致结算", v == "VERIFIED", v)
v, _ = ledger.settle(db, a["record_id"], gate.VERIFIED, "改过之后", "deadbeef")
check("指纹不符转 UNRESOLVED", v == "UNRESOLVED", v)
try:
    ledger.settle(db, "nope", gate.FAILED, "x", "y")
    check("未知记录抛错", False)
except KeyError:
    check("未知记录抛错", True)
check("结算只追加（2条）", len(ledger.settlements_of(db, a["record_id"])) == 2)
tl = ledger.timeline(db)
check("时间线正序两条", len(tl) == 2 and tl[0]["task_id"] == "t1" and "at" in tl[0] and tl[0]["at"][:4] != "?", tl)
check("since过滤", ledger.timeline(db, since_ts=9999999999.0) == [])

tmp.cleanup()

# 5. 选择器
check("空弃权", scorer.selector([])["abstain"] is True)
check("单样本弃权", scorer.selector([R()])["abstain"] is True)
ra = R(candidate_id="A")
rb = R(candidate_id="A", verdict=gate.FAILED)
out = scorer.selector([ra, rb])
check("选最优组 verified 记录", out["abstain"] is False and out["chosen"] == ra["record_id"], out)
f1 = R(candidate_id="X", verdict=gate.FAILED)
f2 = R(candidate_id="Y", verdict=gate.FAILED)
check("全失败弃权", scorer.selector([f1, f2])["abstain"] is True)
g1 = R(candidate_id="好", verdict=gate.VERIFIED)
g2 = R(candidate_id="好", verdict=gate.VERIFIED)
b1 = R(candidate_id="差", verdict=gate.VERIFIED)
b2 = R(candidate_id="差", verdict=gate.FAILED)
b3 = R(candidate_id="差", verdict=gate.FAILED)
out = scorer.selector([b1, b2, b3, g1, g2])
check("按占比选组", out["chosen"] in (g1["record_id"], g2["record_id"]), out)

# 6b. 纯本地断言（不依赖 vendor）
check("纯本地：n<2 返回 None", scorer._aggregate_log_likelihood({"g": 1}, {"g": 0.0}, {"g": 0.0}) is None)
check("纯本地：全-inf 弃权", scorer._posterior({"a": float("-inf")}) is None)

print("---")

if fails:
    print("失败:", fails)
    sys.exit(1)
print("全部通过")
