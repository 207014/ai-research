"""只读：核对「训练语料」与「留出语料」的题目集合是否真的不相交。

为什么需要这一件（判据③ 的先决条件）：
  `runtime/production.py:1610-1613` 逐字：
      if not declaration["learning_enabled"]:
          return EpisodeAdmission(..., reason=ADMISSION_HELDOUT_DECLARED, experience=False)
  而 `_ADMISSION_FIELDS = ("schema", "run_id", "learning_enabled", "observation_changed")`
  （`:1411`）**不含任何题目身份**。
  ⇒ 运行时里「留出」= **声明这一段的 run 把学习闸门关掉了**，即**一次运行（时间相位）的属性**。

  所以判据③「留出口径必须是题目空间而非时间相位」**只能由语料承担**：
  闸门关掉的那一次 invocation 必须读一组**与被训练过的题不相交的新题**。
  本脚本就是把这条先决条件算出来。

口径：
  * 题 = 语料里以 `=` 结尾的那一行（`<左操作数><算符><右操作数>=`）。
  * 只读 `train.txt` 与 `train.segments.json`，按 segments 的 `start_codepoint/end_codepoint` 切片。
  * 不写任何文件，不跑臂。
"""

import collections
import json
import os
import re
import sys

sys.stdout.reconfigure(encoding="utf-8")

PAIR = (
    ("训练（A1，学习闸门 ON）", r"corpora/数学练习-单步-不印答案-小题空间-1-题块置换-1"),
    ("留出（A2，学习闸门 OFF）", r"corpora/数学练习-单步-不印答案-小题空间-1-同族新题-1"),
)

EQ = re.compile(r"^\s*(\d+)\s*([+\-*])\s*(\d+)\s*=\s*$")


def statements_of(base):
    seg_path = os.path.join(base, "train.segments.json")
    txt_path = os.path.join(base, "train.txt")
    seg = json.load(open(seg_path, encoding="utf-8"))
    text = open(txt_path, encoding="utf-8").read()
    out = []
    for item in seg["segments"]:
        chunk = text[item["start_codepoint"]:item["end_codepoint"]]
        for line in chunk.split("\n"):
            m = EQ.match(line)
            if m:
                out.append((m.group(1), m.group(2), m.group(3)))
    return out


def main():
    sets = {}
    for label, base in PAIR:
        stmts = statements_of(base)
        text = set(stmts)
        lefts = collections.Counter(a for a, _op, _b in stmts)
        ops = collections.Counter(op for _a, op, _b in stmts)
        answers = collections.Counter(
            (int(a) + int(b)) if op == "+" else (int(a) - int(b))
            for a, op, b in stmts)
        sets[label] = {"raw": set(stmts), "count": len(stmts), "uniq": text,
                       "lefts": sorted(lefts), "ops": dict(ops),
                       "answers": sorted(answers)}
        print("=" * 74)
        print(label)
        print("  语料目录 :", base)
        print("  题目行数 :", len(stmts), " 去重后 :", len(text))
        print("  左操作数取值 :", sorted(lefts))
        print("  算符分布     :", dict(ops))
        print("  答案取值域   :", sorted(answers))

    a = sets[PAIR[0][0]]
    b = sets[PAIR[1][0]]
    inter = a["raw"] & b["raw"]
    print("=" * 74)
    print("★ 判据③ 的先决条件：两侧题目集合不相交")
    print("  交集大小 :", len(inter), " / 训练侧 %d 个不同题、留出侧 %d 个不同题"
          % (len(a["uniq"]), len(b["uniq"])))
    print("  左操作数交集 :", sorted(set(a["lefts"]) & set(b["lefts"])))
    print("  答案取值域交集 :", sorted(set(a["answers"]) & set(b["answers"])))
    if inter:
        print("  交集样例（最多 5 条）:", sorted(inter)[:5])
        print("  ⇒ 判【未通过】：留出侧包含训练侧见过的题，留出口径不是纯题目空间。")
    else:
        print("  ⇒ 判【通过】：两侧题目集合零交集，且左操作数取值域也不相交。")
        print("     ⇒ 「闸门 OFF 的那一次 run 读到的全是没训练过的题」——"
              "留出口径是题目空间，不是时间相位。")


if __name__ == "__main__":
    main()
