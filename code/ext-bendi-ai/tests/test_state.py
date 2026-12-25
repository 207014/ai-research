# -*- coding: utf-8 -*-
"""件1单测（无模型可跑）：StateLedger 单元＋TaskAgent 常驻注入集成。
门禁（D3§11）：每轮 prompt 首块即账本、跨轮决定不丢、上限截断生效。
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src", "shell"))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src", "shell", "context"))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src", "shell", "memory"))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src", "shell", "verify"))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src", "adapter"))

from state import StateLedger, BLOCK_TOKENS
from agent import TaskAgent

fails = []


def check(name, cond, info=""):
    print(("PASS " if cond else "FAIL ") + name + (" | " + str(info) if info and not cond else ""))
    if not cond:
        fails.append(name)


# 1. 空账本：四段固定格式，只含 goal
s = StateLedger(goal="do X")
r = s.render()
check("空账本四段", r.startswith("[STATE goal=do X]") and "decisions:" in r and "open:" in r and "constraints:" in r, r[:80])
check("空段写无", r.count("(无)") == 3, r)

# 2. 事件记账：VERIFIED 进 decisions，其余进 open；模型不写账本（无模型入参）
s.note(1, "VERIFIED", code="def f():")
s.note(2, "FAILED", error="assert boom")
snap = s.snapshot()
check("决定记一笔", len(snap["decisions"]) == 1 and snap["decisions"][0].startswith("R1过闸:"), snap)
check("未决记一笔", len(snap["open"]) == 1 and snap["open"][0].startswith("R2未过:"), snap)

# 3. 上限截断：decisions 只留新 5 条
s2 = StateLedger(goal="g")
for i in range(8):
    s2.note(i + 1, "VERIFIED", code="c" + str(i))
check("截断留新5", len(s2.snapshot()["decisions"]) == 5 and s2.snapshot()["decisions"][0].startswith("R4过闸:"), s2.snapshot())

# 4. 常驻块硬上限 300 tokens（goal 超长也压得住）
s3 = StateLedger(goal="g" + "x" * 5000)
for i in range(9):
    s3.note(i + 1, "FAILED", error="e" * 500)
tok = max(1, len(s3.render()) // 3)
check("块上限300", tok <= BLOCK_TOKENS, tok)
check("goal截断200", len(s3.snapshot()["goal"]) <= 200, len(s3.snapshot()["goal"]))

# 5. 约束只显式写
s4 = StateLedger(goal="g")
s4.add_constraint("no network")
check("约束显式", "no network" in s4.render(), s4.render()[:120])

# 6. 集成：TaskAgent 每轮 prompt 首块即账本，跨轮决定不丢
import tempfile
tmp = tempfile.TemporaryDirectory()
LEDGER = os.path.join(tmp.name, "verify.db")
PY = sys.executable


class CapBrain:
    def __init__(self, codes):
        self.codes = list(codes)
        self.prompts = []
    def generate(self, request):
        self.prompts.append(request.messages[-1]["content"])
        code = self.codes[min(len(self.prompts) - 1, len(self.codes) - 1)]
        return type("R", (), {"text": code})()


def block(code):
    return "```python" + chr(10) + code + chr(10) + "```"

GOOD = "def total(xs):" + chr(10) + "    return sum(xs)"
BAD = "def total(xs):" + chr(10) + "    return sum(xs)" + chr(10) + chr(10) + "raise ValueError(booom)"
cap = CapBrain([block(BAD), block(BAD), block(GOOD)])
ag = TaskAgent(cap, memory_db=None, db_path=LEDGER,
               verify_checks=[{"name": "run", "argv": [PY, "{code_file}"]}],
               max_rounds=3)
res = ag.solve("define total(xs)")
check("集成终局过闸", res.verdict == "VERIFIED" and res.rounds == 3, (res.verdict, res.rounds))
check("第三轮两笔未决不丢", "R1未过:" in cap.prompts[2] and "R2未过:" in cap.prompts[2], cap.prompts[2][:300])
check("首轮账本最前", cap.prompts[0].startswith("[STATE goal=define total(xs)]"), cap.prompts[0][:60])
check("次轮带R1未过", "R1未过:" in cap.prompts[1], cap.prompts[1][:200])
check("次轮账本仍最前", cap.prompts[1].startswith("[STATE"), cap.prompts[1][:60])

print("---")
if fails:
    print("失败:", fails)
    sys.exit(1)
print("全部通过")
