# -*- coding: utf-8 -*-
"""件1单测（无模型可跑）：govern 晋升/回滚/合并/审计＋L2 状态列。
门禁（D3§12）：晋升阈值/回滚留史/合并去重/候选隔离。
"""
import os
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src", "shell", "govern"))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src", "shell", "memory"))

import govern as G
import l2_schema as L2

fails = []


def check(name, cond, info=""):
    print(("PASS " if cond else "FAIL ") + name + (" | " + str(info) if info and not cond else ""))
    if not cond:
        fails.append(name)


tmp = tempfile.TemporaryDirectory()
DB = os.path.join(tmp.name, "l2.db")

# 1. 新行默认 candidate，且默认查询隔离（不进注入）
sid = L2.add_schema(DB, "先读原文再改", "修引号 bug 先读原文", task_kind="fix")
s = L2.get_schema(DB, sid)
check("新行candidate", s["status"] == "candidate", s["status"])
check("默认隔离", L2.top_schemas(DB) == [], L2.top_schemas(DB))
check("全量可见", len(L2.top_schemas(DB, status=None)) == 1)

# 2. 早熟不晋升：1/1（conf=0.67）不到线；3 连胜 conf=0.8 到线晋升
conf, st, prom = G.promote(DB, sid, True)
check("早熟不晋升", prom is False and st == "candidate", (conf, st))
G.promote(DB, sid, True)
conf, st, prom = G.promote(DB, sid, True)
check("达线晋升", prom is True and st == "active" and abs(conf - 0.8) < 1e-9, (conf, st))
check("晋升后可见", [r["id"] for r in L2.top_schemas(DB)] == [sid])

# 3. 回滚留史：行还在，状态走，原因记
rb = G.rollback(DB, sid, "误晋升")
check("回滚状态", rb["status"] == "rolled-back" and rb["status_note"] == "误晋升", (rb["status"], rb["status_note"]))
check("回滚后隔离", L2.top_schemas(DB) == [])
check("回滚可查", L2.get_schema(DB, sid)["success"] == 3)

# 4. 合并去重：近似正文不建新行；不同正文建 candidate
id1, created1 = G.merge_or_add(DB, "t", "修 PowerShell 引号先读原文再改", task_kind="fix")
id2, created2 = G.merge_or_add(DB, "t2", "修 PowerShell 引号先读原文再改！！", task_kind="fix")
check("近似合并", created2 is False and id2 == id1, (id1, id2))
id3, created3 = G.merge_or_add(DB, "t3", "数据库连接池超时重试退避", task_kind="fix")
check("不同新建", created3 is True and id3 != id1, (id3, created3))

# 5. 审计排序：最可疑在前
a = G.audit(DB)
check("审计全量", len(a) == 3, len(a))
check("审计升序", [r[0] for r in a] == sorted([r[0] for r in a], key=lambda i: next(x[2] for x in a if x[0] == i)), [r[2] for r in a])

# 6. 非法输入
try:
    L2.set_status(DB, 999999, "active")
    check("未知id抛错", False)
except KeyError:
    check("未知id抛错", True)
try:
    L2.set_status(DB, sid, "ghost")
    check("非法状态拒收", False)
except ValueError:
    check("非法状态拒收", True)
try:
    G.rollback(DB, 999999)
    check("回滚未知抛错", False)
except KeyError:
    check("回滚未知抛错", True)

# 7. 老库迁移：无状态列的老库全转 active（已验证资产）
import sqlite3
DB2 = os.path.join(tmp.name, "old.db")
cx = sqlite3.connect(DB2)
cx.execute("CREATE TABLE schemas (id INTEGER PRIMARY KEY AUTOINCREMENT, title TEXT, body TEXT, task_kind TEXT, success INTEGER, fail INTEGER, updated_at REAL)")
cx.execute("INSERT INTO schemas (title, body, success, fail, updated_at) VALUES (?,?,?,?,?)", ("old", "old body", 2, 0, 1.0))
cx.commit(); cx.close()
olds = L2.top_schemas(DB2)
check("老库转active", len(olds) == 1 and olds[0]["status"] == "active", olds)

# 归纳（D3§15）：FakeBrain 提案/拒收/去重/隔离
class FakeBrain:
    def __init__(self, text):
        self.text = text
    def generate(self, prompt):
        assert "Title:" in prompt  # 提案格式指令在场
        return type("R", (), {"text": self.text})()
import tempfile as _tf5
t6 = _tf5.TemporaryDirectory()
L3I = os.path.join(t6.name, "i3.db")
L2I = os.path.join(t6.name, "i2.db")
check("不足门槛不开口", G.induce(L3I, L2I, FakeBrain("Title: x" + chr(10) + "Body: y")) is None)
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src", "shell", "memory"))
import l3_store as L3S
for k in range(3):
    L3S.add_fact(L3I, "lesson", "Task: pay %d" % k + chr(10) + "Solved with:" + chr(10) + "call billing.pay(%d)" % k, verdict="VERIFIED", task_id="t-pay")
r1 = G.induce(L3I, L2I, FakeBrain("Title: 先读账单再付款" + chr(10) + "Body: 付款前先读账单原文"))
check("提案落candidate", r1 is not None and r1["created"] is True and L2.get_schema(L2I, r1["schema_id"])["status"] == "candidate", r1)
check("候选隔离", L2.top_schemas(L2I) == [])
r2 = G.induce(L3I, L2I, FakeBrain("Title: 先读账单再付款" + chr(10) + "Body: 付款前先读账单原文"))
check("重复提案合并", r2 is not None and r2["created"] is False and r2["schema_id"] == r1["schema_id"], r2)
check("畸形拒收", G.induce(L3I, L2I, FakeBrain("胡言乱语无格式")) is None)
check("解析空拒收", G.parse_proposal("Title:" + chr(10) + "Body: ") is None and G.parse_proposal("garbage") is None)

# 反馈环（D3§17）：trials＋复用 promote
fid = L2.add_schema(DB, "试车规则", "试车正文", task_kind="fix")
c1, s1, p1 = G.feedback(DB, fid, True)
check("反馈记trials", L2.get_schema(DB, fid)["trials"] == 1, L2.get_schema(DB, fid)["trials"])
check("一次不晋升", p1 is False and s1 == "candidate")
G.feedback(DB, fid, True)
c3, s3, p3 = G.feedback(DB, fid, True)
check("三连胜晋升", p3 is True and s3 == "active", (c3, s3))
fid2 = L2.add_schema(DB, "坏规则", "坏正文", task_kind="fix")
G.feedback(DB, fid2, False)
G.feedback(DB, fid2, True)
check("失败照记不晋升", L2.get_schema(DB, fid2)["status"] == "candidate" and L2.get_schema(DB, fid2)["fail"] == 1)
try:
    G.feedback(DB, 999999, True)
    check("反馈未知抛错", False)
except KeyError:
    check("反馈未知抛错", True)

# 自动触发（do_task --auto-induce 的唯一逻辑）：水位＋阈值＋推进
import sys as _sys
_sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tools"))
import induce as IND
class FBB:
    def __init__(self, text): self.text = text
    def generate(self, prompt): return type("R", (), {"text": self.text})()
import tempfile as _tf6
t7 = _tf6.TemporaryDirectory()
MDB = os.path.join(t7.name, "m.db")
QDB = os.path.join(t7.name, "q.db")
check("缺库不触发", IND.maybe_auto_induce(None, QDB, FBB("x")) == (False, None))
check("空库不触发", IND.maybe_auto_induce(MDB, QDB, FBB("x")) == (False, None))
import l3_store as L3T
for k in range(2):
    L3T.add_fact(MDB, "lesson", "ep %d" % k, verdict="VERIFIED", task_id="t")
check("不足阈值不触发", IND.maybe_auto_induce(MDB, QDB, FBB("Title: x" + chr(10) + "Body: y")) == (False, None))
L3T.add_fact(MDB, "lesson", "ep 2", verdict="VERIFIED", task_id="t")
ran, res = IND.maybe_auto_induce(MDB, QDB, FBB("Title: 规则" + chr(10) + "Body: 做法"))
check("达阈值触发", ran is True and res is not None and res["created"] is True, res)
check("水位推进", IND.maybe_auto_induce(MDB, QDB, FBB("Title: 规则" + chr(10) + "Body: 做法")) == (False, None))
L3T.add_fact(MDB, "lesson", "ep 3", verdict="VERIFIED", task_id="t")
L3T.add_fact(MDB, "lesson", "ep 4", verdict="VERIFIED", task_id="t")
L3T.add_fact(MDB, "lesson", "ep 5", verdict="VERIFIED", task_id="t")
ran2, res2 = IND.maybe_auto_induce(MDB, QDB, FBB("胡言乱语"))
check("畸形也推进水位（不空转）", ran2 is True and res2 is None and IND.maybe_auto_induce(MDB, QDB, FBB("x")) == (False, None))

print("---")
if fails:
    print("失败:", fails)
    sys.exit(1)
print("全部通过")
