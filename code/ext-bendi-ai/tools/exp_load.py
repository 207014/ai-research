import json
import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src", "shell", "memory"))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src", "shell"))
from l3_store import add_fact

db, src = sys.argv[1], sys.argv[2]
items = json.load(open(src, encoding="utf-8"))["items"]
# 2026-10-03 修：原先把所有条目一律写成 kind="exp"，丢掉原始类型（lesson/fact/pitfall/...），
# 结果是归纳（只读 kind=lesson）看不见语料。类型是源的属性，必须原样保留（铁律 5）。
n = 0
for it in items:
    kind = it.get("kind") or "fact"
    add_fact(db, kind, it["text"], verdict="VERIFIED", task_id="exp-corpus")
    n += 1
print("入库 %d 条 -> %s" % (n, db))
