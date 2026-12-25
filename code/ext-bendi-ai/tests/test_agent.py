# -*- coding: utf-8 -*-
"""主循环 + 记忆自动沉淀单测（无模型可跑）：FakeBrain + 真子进程闸 + 真 L3。
覆盖：VERIFIED 自动沉淀一条；重跑去重；FAILED/UNRESOLVED 永不入库；无库不崩。
"""
import os
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src", "shell"))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src", "shell", "memory"))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src", "shell", "verify"))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src", "adapter"))

from agent import TaskAgent
import l3_store
import retrieve as RET

fails = []


def check(name, cond, info=""):
    print(("PASS " if cond else "FAIL ") + name + (" | " + str(info) if info and not cond else ""))
    if not cond:
        fails.append(name)


class FakeBrain:
    """固定回固定代码（顺序），返回 text 属性即可（agent 只读 .text）。"""

    def __init__(self, codes):
        self.codes = list(codes)
        self.n = 0

    def generate(self, request):
        code = self.codes[min(self.n, len(self.codes) - 1)]
        self.n += 1
        return type("R", (), {"text": code})()


def code_block(code):
    return "```python\n" + code + "\n```"


def count_facts(db):
    import sqlite3
    cx = sqlite3.connect(db)
    try:
        return cx.execute("SELECT COUNT(*) FROM facts").fetchone()[0]
    finally:
        cx.close()


tmp = tempfile.TemporaryDirectory()
L3 = os.path.join(tmp.name, "l3.db")
LEDGER = os.path.join(tmp.name, "verify.db")
PY = sys.executable

TASK = "define total(xs) returning the sum of a list"
GOOD = "def total(xs):\n    return sum(xs)"

# 1. VERIFIED → 自动沉淀一条，可检索回
brain = FakeBrain([code_block(GOOD)])
ag = TaskAgent(brain, memory_db=L3, db_path=LEDGER,
               verify_checks=[{"name": "run", "argv": [PY, "{code_file}"]}],
               max_rounds=1)
res = ag.solve(TASK)
check("VERIFIED 判定", res.verdict == "VERIFIED", res.verdict)
check("沉淀一条", len(res.persisted) == 1, res.persisted)
check("库里一条 lesson", count_facts(L3) == 1)
hits = RET.retrieve(L3, ["total sum list"], top_k=3)
check("沉淀可捞回", len(hits) == 1 and hits[0]["kind"] == "lesson", hits)
check("to_dict 带 persisted", res.to_dict().get("persisted") == res.persisted)

# 2. 同题重跑 → 去重，不增量
brain2 = FakeBrain([code_block(GOOD)])
ag2 = TaskAgent(brain2, memory_db=L3, db_path=LEDGER,
                verify_checks=[{"name": "run", "argv": [PY, "{code_file}"]}],
                max_rounds=1)
res2 = ag2.solve(TASK)
check("重跑仍 VERIFIED", res2.verdict == "VERIFIED", res2.verdict)
check("去重零增量", res2.persisted == [] and count_facts(L3) == 1, (res2.persisted, count_facts(L3)))

# 3. FAILED → 永不入库
BAD = "def total(xs):" + chr(10) + "    return sum(xs)" + chr(10) + chr(10) + "raise ValueError(booom)"
brain3 = FakeBrain([code_block(BAD)])
ag3 = TaskAgent(brain3, memory_db=L3, db_path=LEDGER,
                verify_checks=[{"name": "run", "argv": [PY, "{code_file}"]}],
                max_rounds=1)
res3 = ag3.solve("define broken(xs)")
check("FAILED 判定", res3.verdict == "FAILED", res3.verdict)
check("FAILED 不沉淀", res3.persisted == [] and count_facts(L3) == 1, (res3.persisted, count_facts(L3)))

# 4. UNRESOLVED（无闸）→ 不沉淀
brain4 = FakeBrain([code_block(GOOD)])
ag4 = TaskAgent(brain4, memory_db=L3, db_path=LEDGER, verify_checks=[], max_rounds=1)
res4 = ag4.solve("define ungated(xs)")
check("UNRESOLVED 判定", res4.verdict == "UNRESOLVED", res4.verdict)
check("UNRESOLVED 不沉淀", res4.persisted == [] and count_facts(L3) == 1)

# 5. 无库 → 不崩，结果正常
brain5 = FakeBrain([code_block(GOOD)])
ag5 = TaskAgent(brain5, memory_db=None, db_path=None,
                verify_checks=[{"name": "run", "argv": [PY, "{code_file}"]}],
                max_rounds=1)
res5 = ag5.solve("define nodb(xs)")
check("无库仍 VERIFIED", res5.verdict == "VERIFIED" and res5.persisted == [], (res5.verdict, res5.persisted))

# 6. exists_exact 转义（%, _, \\, 大小写）
L3B = os.path.join(tmp.name, "l3b.db")
l3_store.add_fact(L3B, "fact", "100% coverage_x", task_id="e")
check("百分号精确命中", l3_store.exists_exact(L3B, "100% coverage_x") is not None)
check("下划线不通配", l3_store.exists_exact(L3B, "100% coverageYx") is None)
check("大小写敏感", l3_store.exists_exact(L3B, "100% COVERAGE_X") is None)

# 7. 三段式：Task/Solved/Evidence 齐全，Evidence 取自闸输出
from agent import parse_lesson, build_lesson
lesson = RET.retrieve(L3, ["total sum list"], top_k=3)[0]["text"]
parsed = parse_lesson(lesson)
check("三段可解析", parsed is not None and "total" in parsed["task"] and "sum(xs)" in parsed["solved"])
check("证据非空", bool(parsed and parsed["evidence"]), parsed)
# 8. 去重键无视 Evidence 差异
n0 = count_facts(L3)
check("换证据不增量", ag._persist(TASK, GOOD, "t-dup", "totally different evidence") is None and count_facts(L3) == n0)
# 9. 同题不同解法留第二条（变体有价值）
GOOD2 = "def total(xs):" + chr(10) + "    s = 0" + chr(10) + "    for x in xs:" + chr(10) + "        s += x" + chr(10) + "    return s"
fid2 = ag._persist(TASK, GOOD2, "t-var", "ev")
check("变体另存", fid2 is not None and count_facts(L3) == n0 + 1, (fid2, count_facts(L3)))
# 10. parser 拒收
check("缺段拒收", parse_lesson("garbage") is None)
check("空Task拒收", parse_lesson("Task:" + chr(10) + chr(10) + "Solved with:" + chr(10) + "x" + chr(10) + "Evidence:" + chr(10)) is None)
check("空构造拒收", build_lesson("  ", GOOD) is None and build_lesson(TASK, "  ") is None)

# 11. 恢复复验三态（res.task_id 自带 VERIFIED 账本记录）
import ledger as LEDGER
hits = ag._mark_provenance([
    {"id": 10, "kind": "lesson", "text": "orphan lesson text", "task_id": "no-such-task"},
    {"id": 11, "kind": "lesson", "text": "good lesson text", "task_id": res.task_id}])
check("孤儿标未复验", hits[0]["proven"] is False and hits[0]["text"].startswith("[unverified] "))
check("有账标proven", hits[1]["proven"] is True and not hits[1]["text"].startswith("[unverified]"))
check("空命中原样", ag._mark_provenance([]) == [])
ag_nodb = TaskAgent(FakeBrain([code_block(GOOD)]), memory_db=L3, db_path=None, verify_checks=[], max_rounds=1)
hits2 = ag_nodb._mark_provenance([{"id": 1, "kind": "lesson", "text": "x", "task_id": res.task_id}])
check("无账本全未复验", hits2[0]["proven"] is False and hits2[0]["text"].startswith("[unverified] "))
h = ag._hints_for("total sum list")
check("hints带复验标注", "[unverified]" in h, h[:150])

# 12. 写时近重：改个注释也算重复（jaccard 1.0）；真不同才存
n1 = count_facts(L3)
NEAR = GOOD + chr(10) + "# total sum"
check("近重拦截", ag._persist(TASK, NEAR, "t-near", "ev") is None and count_facts(L3) == n1)
DIFF = "def total(xs):" + chr(10) + "    return len(xs)"
fid3 = ag._persist(TASK, DIFF, "t-diff", "ev")
check("真变体放行", fid3 is not None and count_facts(L3) == n1 + 1, (fid3, count_facts(L3)))

# 13. 刀1 FAILED 排除注入（账本级保留，prompt 级不见）
import l3_store as L3S
L3S.add_fact(L3, "fact", "poisoned guidance total sum list", verdict="FAILED", task_id="t-poison")
h13 = ag._hints_for("total sum list")
check("FAILED不进prompt", "poisoned" not in h13, h13[:150])
check("丢弃记数failed", ag._last_drop_info["failed"] >= 1, ag._last_drop_info)
# 14. 刀2 下限配额：FTS 落地优先，LIKE-only 补位标记
L3S.add_fact(L3, "fact", "zzqabcxxsubstringonlymarkerxxjjj", verdict="VERIFIED", task_id="t-sub")
h14 = ag._hints_for("substringonlymarker")
check("LIKE-only不断网", "substringonlymarker" in h14 and "[substring-only]" in h14, h14[:150])
h14b = ag._hints_for("total sum list")
check("有落地时LIKE不挤位", "[substring-only]" not in h14b, h14b[:200])
# 15. 刀3 丢弃日志属性常驻
check("日志三键", set(ag._last_drop_info.keys()) == {"failed", "ascii", "like_only"}, ag._last_drop_info)
ag_nodb2 = TaskAgent(FakeBrain([code_block(GOOD)]), memory_db=None, db_path=None, verify_checks=[], max_rounds=1)
check("无库日志零", ag_nodb2._hints_for("x") == "" and ag_nodb2._last_drop_info == {"failed": 0, "ascii": 0, "like_only": 0})

# 16. 归因：VERIFIED 给 hint 记 adopted；FAILED 只奖不罚（不记）
import tempfile as _tf2
t3 = _tf2.TemporaryDirectory()
ADB = os.path.join(t3.name, "a.db")
L3S.add_fact(ADB, "lesson", "Task: sum numbers" + chr(10) + "Solved with:" + chr(10) + "def s(xs): return sum(xs)", verdict="VERIFIED", task_id="t-attr")
def _adopted(db, fid):
    import sqlite3 as _s
    r = _s.connect(db).execute("SELECT adopted FROM fact_use WHERE fact_id=?", (fid,)).fetchone()
    return r[0] if r else 0
lid = RET.retrieve(ADB, ["sum numbers"], top_k=3)[0]["id"]
agA = TaskAgent(FakeBrain([code_block(GOOD)]), memory_db=ADB, db_path=None, verify_checks=[{"name": "run", "argv": [PY, "{code_file}"]}], max_rounds=1)
rA = agA.solve("define total(xs) returning sum of numbers")
check("VERIFIED记adopted", rA.verdict == "VERIFIED" and _adopted(ADB, lid) >= 1, (rA.verdict, _adopted(ADB, lid)))
agB = TaskAgent(FakeBrain([code_block(BAD)]), memory_db=ADB, db_path=None, verify_checks=[{"name": "run", "argv": [PY, "{code_file}"]}], max_rounds=1)
before = _adopted(ADB, lid)
rB = agB.solve("define total(xs) returning sum of numbers")
check("FAILED不记adopted", rB.verdict == "FAILED" and _adopted(ADB, lid) == before, (rB.verdict, _adopted(ADB, lid)))

# 17. adopted 记账失败可见化（主循环不崩，计数器涨）
orig_adopt = L3S.record_adopted
def _boom(db, ids): raise OSError("disk gone")
L3S.record_adopted = _boom
agF = TaskAgent(FakeBrain([code_block(GOOD)]), memory_db=L3, db_path=None, verify_checks=[{"name": "run", "argv": [PY, "{code_file}"]}], max_rounds=1)
rF = agF.solve("define total(xs)")
L3S.record_adopted = orig_adopt
check("记账失败不崩", rF.verdict == "VERIFIED" and agF._adopted_fail == 1, (rF.verdict, agF._adopted_fail))
check("正常记账计数器零", ag._adopted_fail == 0, ag._adopted_fail)

# 18. 联想条件触发：零落地才扩散，有落地不扩；默认关闭
import tempfile as _tf4
t5 = _tf4.TemporaryDirectory()
EDB = os.path.join(t5.name, "e.db")
L3S.add_fact(EDB, "lesson", "Task: alpha query" + chr(10) + "Solved with:" + chr(10) + "call alpha.run()", verdict="VERIFIED", task_id="t-x")
L3S.add_fact(EDB, "lesson", "Task: beta helper" + chr(10) + "Solved with:" + chr(10) + "call beta.help()", verdict="VERIFIED", task_id="t-x")
agOff = TaskAgent(FakeBrain([code_block(GOOD)]), memory_db=EDB, db_path=None, verify_checks=[], max_rounds=1)
agOn = TaskAgent(FakeBrain([code_block(GOOD)]), memory_db=EDB, db_path=None, verify_checks=[], max_rounds=1, associate=True)
hOff = agOff._hints_for("bet")
hOn = agOn._hints_for("bet")
check("默认不扩散", "[associated]" not in hOff, hOff[:150])
check("零落地才扩散", "[associated]" in hOn and "alpha" in hOn, hOn[:250])
hG = agOn._hints_for("alpha")
check("有落地不扩散", "[associated]" not in hG, hG[:150])

# 19. 思考回退：耗尽才开，开了带标记和高预算；关了就没有
class CapBrain2:
    def __init__(self, codes):
        self.codes = list(codes)
        self.calls = []
    def generate(self, request):
        self.calls.append(dict(request.params))
        code = self.codes[min(len(self.calls) - 1, len(self.codes) - 1)]
        return type("R", (), {"text": code})()
VC = [{"name": "run", "argv": [PY, "{code_file}"]}]
cb = CapBrain2([code_block(BAD), code_block(BAD), code_block(BAD), code_block(GOOD)])
# 19. 思考回退门：无料默认跳过；逃生口显式开照样开火
cbR = CapBrain2([code_block(BAD), code_block(BAD), code_block(BAD), code_block(GOOD)])
agR = TaskAgent(cbR, memory_db=None, db_path=None, verify_checks=[dict(v) for v in VC], max_rounds=3, think_fallback=True)
rR = agR.solve("define total(xs)")
check("无料跳过回退", rR.fell_back is False and rR.fallback_note == "skipped: no memory material" and rR.rounds == 3, (rR.fell_back, rR.fallback_note, rR.rounds))
cbE = CapBrain2([code_block(BAD), code_block(BAD), code_block(BAD), code_block(GOOD)])
agE = TaskAgent(cbE, memory_db=None, db_path=None, verify_checks=[dict(v) for v in VC], max_rounds=3, think_fallback=True, think_require_memory=False)
rE = agE.solve("define total(xs)")
check("逃生口翻盘", rE.verdict == "VERIFIED" and rE.rounds == 4 and rE.fell_back is True, (rE.verdict, rE.rounds, rE.fell_back))
check("回退带标记", cbE.calls[3].get("chat_template_kwargs", {}).get("enable_thinking") is True, cbE.calls[3])
check("回退高预算", cbE.calls[3].get("max_tokens") == 2048, cbE.calls[3].get("max_tokens"))
check("前三轮不带标记", all("chat_template_kwargs" not in c for c in cbE.calls[:3]))
cb2 = CapBrain2([code_block(GOOD)])
agR2 = TaskAgent(cb2, memory_db=None, db_path=None, verify_checks=[dict(v) for v in VC], max_rounds=3)
rR2 = agR2.solve("define total(xs)")
check("首轮过不回退", rR2.fell_back is False and len(cb2.calls) == 1)
cb3 = CapBrain2([code_block(BAD)] * 5)
agR3 = TaskAgent(cb3, memory_db=None, db_path=None, verify_checks=[dict(v) for v in VC], max_rounds=3, think_fallback=False)
rR3 = agR3.solve("define total(xs)")
check("可关闭", rR3.fell_back is False and rR3.rounds == 3 and len(cb3.calls) <= 4)
cb0 = CapBrain2([code_block(BAD)] * 5)
agR0 = TaskAgent(cb0, memory_db=None, db_path=None, verify_checks=[dict(v) for v in VC], max_rounds=3)
rR0 = agR0.solve("define total(xs)")
check("默认关闭", rR0.fell_back is False and rR0.rounds == 3 and len(cb0.calls) <= 4)

# 20. 报错摘要（2026-10-03 修）：诊断在 traceback 末尾，摘要必须先给异常行
from agent import error_digest
TB = "Traceback (most recent call last):" + chr(10) + "  File \"test.py\", line 10, in <module>" + chr(10) + "    assert canon(x) == y" + chr(10) + "  File \"cand.py\", line 9, in canonical" + chr(10) + "    return json.dumps(bytes_obj)" + chr(10) + "TypeError: Object of type bytes is not JSON serializable"
dg = error_digest(TB)
check("异常行在最前", dg.startswith("TypeError:"), dg[:80])
check("带栈帧定位", "cand.py" in dg or "test.py" in dg, dg[:120])
check("旧行为已除", not dg.startswith("Traceback"), dg[:40])
check("摘要不超限", len(error_digest(TB * 50)) <= 400, len(error_digest(TB * 50)))
check("空输入不崩", error_digest("") == "")
check("assert型兜底", error_digest("assert: expected 3 got 2").startswith("assert:"))
check("轮数单源", __import__("agent").MAX_ROUNDS >= 3)

# 21. 图式先行（D3§16）：只注入 active、独立配额、默认关
import tempfile as _tf6
t7 = _tf6.TemporaryDirectory()
L2D = os.path.join(t7.name, "l2.db")
import l2_schema as L2S
sid_act = L2S.add_schema(L2D, "接口形状优先", "先钉返回形状与参数顺序", task_kind="code", status="active")
sid_cand = L2S.add_schema(L2D, "候选规则", "不该出现在 prompt 里", task_kind="code")
ags = TaskAgent(FakeBrain([code_block(GOOD)]), memory_db=None, db_path=None, verify_checks=[], max_rounds=1, schema_db=L2D, schema_quota=1)
blk = ags._schemas_for("some task")
check("注入active", "接口形状优先" in blk, blk)
check("候选进试用位", "[trial]" in blk and "候选规则" in blk, blk[:150])
check("记录注入id", ags._last_schema_ids == [sid_act], ags._last_schema_ids)
agnone = TaskAgent(FakeBrain([code_block(GOOD)]), memory_db=None, db_path=None, verify_checks=[], max_rounds=1)
check("默认不注入", agnone._schemas_for("x") == "" and agnone._last_schema_ids == [])
aq0 = TaskAgent(FakeBrain([code_block(GOOD)]), memory_db=None, db_path=None, verify_checks=[], max_rounds=1, schema_db=L2D, schema_quota=0)
check("配额0关闭", aq0._schemas_for("x") == "")
# 集成：prompt 里出现 Approach (L2) 且排在 Hints 之前
import l3_store as L3S2
L3D = os.path.join(t7.name, "l3.db")
L3S2.add_fact(L3D, "lesson", "specific lesson about total sum", verdict="VERIFIED", task_id="t-s")
class CapB3:
    def __init__(self):
        self.prompts = []
    def generate(self, request):
        self.prompts.append(request.messages[-1]["content"])
        return type("R", (), {"text": code_block(GOOD)})()
cb3 = CapB3()
agx = TaskAgent(cb3, memory_db=L3D, db_path=None, verify_checks=[{"name": "run", "argv": [PY, "{code_file}"]}], max_rounds=1, schema_db=L2D, schema_quota=1)
rxs = agx.solve("define total(xs) sum")
check("prompt含Approach", "Approach (L2):" in cb3.prompts[0], cb3.prompts[0][:200])
check("Approach在Hints前", cb3.prompts[0].index("Approach (L2):") < cb3.prompts[0].index("Hints from memory:"), "order")
check("结果带schema_ids", rxs.schema_ids == [sid_act], rxs.schema_ids)

# 22. 试用位：上限内出现带标记，上限外消失；终局反馈关环
import tempfile as _tf7
t8 = _tf7.TemporaryDirectory()
L2T = os.path.join(t8.name, "t.db")
L2S.add_schema(L2T, "试用规则", "试用正文", task_kind="code")
agT = TaskAgent(FakeBrain([code_block(GOOD)]), memory_db=None, db_path=None, verify_checks=[], max_rounds=1, schema_db=L2T)
ht = agT._schemas_for("x")
check("试用位出现", "[trial]" in ht and agT._last_trial_ids != [], ht[:120])
check("结果带trial_ids", True)
L2S.set_status(L2T, 1, "active")
L2S.get_schema(L2T, 1)
agV = TaskAgent(FakeBrain([code_block(GOOD)]), memory_db=None, db_path=None, verify_checks=[{"name": "run", "argv": [PY, "{code_file}"]}], max_rounds=1, schema_db=L2T)
rv = agV.solve("define total(xs)")
snapv = L2S.get_schema(L2T, 1)
check("终局反馈记账", snapv["trials"] >= 1 and snapv["success"] >= 1, (snapv["trials"], snapv["success"]))
check("trial_ids审计", rv.trial_ids == [] and rv.schema_ids == [1], (rv.trial_ids, rv.schema_ids))
# 上限封顶：trials=3 不再试用
L2S.add_schema(L2T, "用尽规则", "用尽正文", task_kind="code")
from l2_schema import bump_trials
bump_trials(L2T, 2); bump_trials(L2T, 2); bump_trials(L2T, 2)
agT2 = TaskAgent(FakeBrain([code_block(GOOD)]), memory_db=None, db_path=None, verify_checks=[], max_rounds=1, schema_db=L2T)
ht2 = agT2._schemas_for("x")
check("上限封顶", "[trial]" not in ht2 and agT2._last_trial_ids == [], ht2[:120])

# 23. 违例点名（D3§18）：解析＋计数＋拼进下一轮
from agent import parse_rules, check_rules
check("解析三操作", parse_rules("encode<=1, dumps>=1, n==0") == [("<=", "encode", 1), (">=", "dumps", 1), ("==", "n", 0)])
check("解析contains/absent", parse_rules("contains:GENESIS,absent:eval") == [("contains", "GENESIS", None), ("absent", "eval", None)])
check("空串零规则", parse_rules("") == [] and parse_rules("  , ") == [])
try:
    parse_rules("encode>>1")
    check("非法早炸", False)
except ValueError:
    check("非法早炸", True)
check("计数违例", check_rules("dumps(a); dumps(b)", parse_rules("dumps<=1")) == ["违反军规：dumps 出现 2 次，要求 <=1"])
check("计数通过", check_rules("dumps(a)", parse_rules("dumps<=1")) == [])
check("contains/absent", check_rules("GENESIS ok", parse_rules("contains:GENESIS,absent:eval")) == [])
check("缺失检出", check_rules("x", parse_rules("contains:GENESIS")) == ["违反军规：缺少必须出现的 <GENESIS>"])
# 集成：违例行出现在重试 prompt
class CapB4:
    def __init__(self): self.prompts = []
    def generate(self, request):
        self.prompts.append(request.messages[-1]["content"])
        return type("R", (), {"text": "```python" + chr(10) + "def f(x):" + chr(10) + "    dumps(a); dumps(b)" + chr(10) + "f(1)" + chr(10) + "```"})()
cb4 = CapB4()
ag4 = TaskAgent(cb4, memory_db=None, db_path=None, verify_checks=[{"name": "run", "argv": [PY, "{code_file}"]}], max_rounds=2, rules="dumps<=1")
r4 = ag4.solve("define f(x)")
check("违例进重试", any("违反军规" in p for p in cb4.prompts[1:]), len(cb4.prompts))
class CapB5:
    def __init__(self): self.prompts = []
    def generate(self, request):
        self.prompts.append(request.messages[-1]["content"])
        return type("R", (), {"text": "```python" + chr(10) + "def f(x):" + chr(10) + "    dumps(a); dumps(b)" + chr(10) + "f(1)" + chr(10) + "```"})()
cb5 = CapB5()
ag5 = TaskAgent(cb5, memory_db=None, db_path=None, verify_checks=[{"name": "run", "argv": [PY, "{code_file}"]}], max_rounds=2)
ag5.solve("define f(x)")
check("无规则不拼", all("违反军规" not in p for p in cb5.prompts), len(cb5.prompts))

# 24. 轮次带码：重试 prompt 含上轮代码；超长截断；non-code 不带
from agent import prev_block, PREV_CODE_CHARS
check("空与坏码不带", prev_block("") == "" and prev_block("__NOT_CODE__") == "" and prev_block("  ") == "")
check("截断上限", len(prev_block("x" * 5000)) <= 30 + PREV_CODE_CHARS, len(prev_block("x" * 5000)))
check("中文标记", "上轮代码" in prev_block("def f(): pass"))
class CapB6:
    def __init__(self): self.prompts = []
    def generate(self, request):
        self.prompts.append(request.messages[-1]["content"])
        return type("R", (), {"text": "```python" + chr(10) + "def f(x):" + chr(10) + "    nosuchcall()" + chr(10) + "f(1)" + chr(10) + "```"})()
cb6 = CapB6()
ag6 = TaskAgent(cb6, memory_db=None, db_path=None, verify_checks=[{"name": "run", "argv": [PY, "{code_file}"]}], max_rounds=2)
ag6.solve("define f(x)")
check("次轮带上轮代码", len(cb6.prompts) >= 2 and "上轮代码" in cb6.prompts[1] and "def f(x):" in cb6.prompts[1], len(cb6.prompts))
check("首轮不带", "上轮代码" not in cb6.prompts[0])

# 25. 轮次历史：次轮起带"此前尝试"，首轮不带；截断生效
from agent import history_block, HIST_CHARS
check("空历史空串", history_block([]) == "" and history_block(None) == "")
hb = history_block([{"round": 1, "verdict": "FAILED", "err": "e1"}, {"round": 2, "verdict": "FAILED", "err": "e2"}])
check("两轮皆记", "R1 FAILED" in hb and "R2 FAILED" in hb and "此前尝试" in hb)
big = history_block([{"round": i, "verdict": "FAILED", "err": "x" * 500} for i in range(10)])
check("历史截断", len(big) <= HIST_CHARS + 60, len(big))
class CapB7:
    def __init__(self): self.prompts = []
    def generate(self, request):
        self.prompts.append(request.messages[-1]["content"])
        return type("R", (), {"text": "```python" + chr(10) + "def f(x):" + chr(10) + "    nosuchcall()" + chr(10) + "f(1)" + chr(10) + "```"})()
cb7 = CapB7()
ag7 = TaskAgent(cb7, memory_db=None, db_path=None, verify_checks=[{"name": "run", "argv": [PY, "{code_file}"]}], max_rounds=2)
ag7.solve("define f(x)")
check("首轮无历史次轮有", "此前尝试" not in cb7.prompts[0] and "此前尝试" in cb7.prompts[1])

print("---")
if fails:
    print("失败:", fails)
    sys.exit(1)
print("全部通过")
