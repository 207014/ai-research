import sys
import os
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if ROOT not in sys.path: sys.path.insert(0, ROOT)
path = sys.argv[1]
ns = {"__name__": "candidate"}
with open(path, encoding="utf-8") as f: exec(compile(f.read(), path, "exec"), ns)
fn = ns.get("find_gaps")
assert callable(fn), "must define find_gaps"
assert fn([{"seq": 1}, {"seq": 2}, {"seq": 3}]) == [], "no gaps"
assert fn([]) == [], "empty ok"
assert fn([{"seq": 1}, {"seq": 3}, {"seq": 4}]) == [2], "one gap"
assert fn([{"seq": 2}, {"seq": 5}]) == [1, 3, 4], "head gap plus middle"
assert fn([{"seq": 3}, {"seq": 1}]) == [2], "order independent"
print("VERIFIED: gap detection correct")