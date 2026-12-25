"""只读：从每条臂【自己的事件】里量「留出相位的题，训练相位见过没有」。

为什么需要这一件：
  语料文件名不可靠。两条 invocation 读同一个文件时，游标是往前走的
  ⇒ 留出相位完全可能读到同一份文件里**没读过的**那一段题（`t73z-dfam-seen-1` 就疑似如此）。
  反过来，两份不同文件也不保证题目不重合（要另行核集合）。
  ⇒ **唯一可信的口径是她自己的事件：每条结算对应哪道题。**

口径（写死）：
  * 题身份：`production_independent_verifier` 的
    `payload.environment_verification.problem_id`（缺失时退回 `.statement`，并写明用的是哪个）。
  * 相位：按事件 `monotonic_ns` 排序后，用 `production_run_start` 切段（坑 14 硬条目）。
  * 「见过」的定义：该题身份出现在**本根第一个相位**里。
  * 读侧只在 `events/` 里找，不写任何文件，不跑臂。
"""

import collections
import glob
import json
import os
import sys

sys.stdout.reconfigure(encoding="utf-8")

ROOTS = [
    ("① t73s-blk-1", "data/t73s-blk-1"),
    ("no-live t73t-nolive-1", "data/t73t-nolive-1"),
    ("② t73v-newa-1", "data/t73v-newa-1"),
    ("③ t73v-dfam-1", "data/t73v-dfam-1"),
    ("④ t73z-dfam-seen-1", "data/t73z-dfam-seen-1"),
]


def load(root):
    """返回 [(mono_ns, kind, value)]，kind ∈ {run_start, settle}。"""
    rows = []
    for path in glob.glob(os.path.join(root, "events", "*.json")):
        try:
            with open(path, encoding="utf-8") as handle:
                event = json.load(handle)
        except Exception:
            continue
        payload = event.get("payload") or {}
        mono = event.get("monotonic_ns")
        if mono is None:
            mono = payload.get("monotonic_ns")
        if mono is None:
            continue
        source = event.get("source")
        if source == "production_run_start":
            rows.append((int(mono), "run_start", None))
        elif source == "production_independent_verifier":
            ev = payload.get("environment_verification")
            if isinstance(ev, dict):
                # ★ 必须是【题面内容】，不是 `problem_id`：
                #   `problem_id` 形如 `math-problem:<下标>:<内容哈希>`，是**逐次出现**的实例身份，
                #   游标一前进就换一个 ⇒ 拿它判"见过没有"会得到"永远全是新题"这种空答案。
                value = ev.get("statement")
                rows.append((int(mono), "settle", value))
    rows.sort(key=lambda r: r[0])
    return rows


def split_phases(rows):
    phases = []
    current = None
    for mono, kind, value in rows:
        if kind == "run_start":
            current = []
            phases.append(current)
            continue
        if current is None:
            current = []
            phases.append(current)
        if kind == "settle":
            current.append(value)
    return phases


def main():
    for label, root in ROOTS:
        if not os.path.isdir(root):
            print("=" * 74)
            print(label, "-> 根不存在:", root)
            continue
        phases = split_phases(load(root))
        print("=" * 74)
        print("%s   (%s)" % (label, root))
        print("  相位段数 = %d   各段结算数 = %s" % (len(phases), [len(p) for p in phases]))
        if not phases:
            continue
        train = phases[0]
        train_set = set(x for x in train if x is not None)
        print("  相位0（训练）：结算 %d 条，**不同题 %d 个**" % (len(train), len(train_set)))
        for idx in range(1, len(phases)):
            ph = phases[idx]
            known = set(x for x in ph if x is not None)
            seen = sum(1 for x in ph if x in train_set)
            fresh = len(ph) - seen
            overlap = known & train_set
            print("  相位%d（留出）：结算 %d 条，不同题 %d 个；"
                  "**其中相位0 见过的结算 = %d（%.4f）**，没见过的 = %d"
                  % (idx, len(ph), len(known), seen, seen / len(ph) if ph else float("nan"), fresh))
            print("     题集合交集 = %d 个（留出侧唯 %d 个 ⇒ 新题占 %.4f）"
                  % (len(overlap), len(known),
                     (len(known) - len(overlap)) / len(known) if known else float("nan")))
            if overlap:
                print("     交集样例:", sorted(overlap)[:4])
        missing = sum(1 for _l, r in ROOTS for _ in [0])  # placeholder, kept simple
        _ = missing


if __name__ == "__main__":
    main()
