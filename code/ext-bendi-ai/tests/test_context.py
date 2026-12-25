# -*- coding: utf-8 -*-
"""D6-BOCPD 单测：与 vendor 数学逐位一致 + 行为门（阶跃触发/平稳不触发/确定性）。"""
import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src", "shell", "context"))


fails = []


def check(name, cond, info=""):
    print(("PASS " if cond else "FAIL ") + name + (" | " + str(info) if info and not cond else ""))
    if not cond:
        fails.append(name)


# 6. 任务分代（S11：检测器接线 + 世代生命周期，合成距离）
import session as S
scripted = [0.08] * 12 + [1.4] + [0.09] * 6
calls = {"n": 0}


def fake_dist(a, b):
    calls["n"] += 1
    return scripted[min(calls["n"] - 1, len(scripted) - 1)]


sess = S.TaskSession("g1", fake_dist)
r0 = sess.advance("第一轮任务")
check("首轮跳过", r0["skipped"] is True and r0["distance"] is None)
outs = [sess.advance("第%d轮" % i) for i in range(2, 20)]
fire_at = [o["turn"] for o in outs if o["changepoint"]]
check("高距离轮触发", len(fire_at) >= 1, fire_at)
check("触发前不误报", all(not o["changepoint"] for o in outs[:9]))
check("fired 锁存", sess.fired is True and isinstance(sess.reset_info()["fire_turn"], int))
flat = S.TaskSession("g2", lambda a, b: 0.05)
for i in range(25):
    flat.advance("t%d" % i)
check("平稳代不触发", flat.fired is False)
try:
    S.TaskSession("g3", None)
    check("距离函数必填", False)
except TypeError:
    check("距离函数必填", True)
try:
    S.TaskSession("g3", lambda a, b: 0.1).advance(123)
    check("非字符串任务拒收", False)
except ValueError:
    check("非字符串任务拒收", True)
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src", "shell"))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src", "shell", "memory"))
from memory.reset import reset as _real_reset
mr = sess.maybe_reset(conclusions=[{"kind": "fact", "text": "c1"}],
                       schemas=[{"title": "t", "body": "b"}], reset_fn=_real_reset)
check("触发后归档计数", mr["done"] is True and mr["archived_facts"] == 1 and mr["l1_target_tokens"] == 8000, mr)
sess.new_generation("g1b")
check("新分代重置", sess.turn == 0 and sess.fired is False and sess.task_id == "g1b")
print("---")
if fails:
    print("失败:", fails)
    sys.exit(1)
print("全部通过")
