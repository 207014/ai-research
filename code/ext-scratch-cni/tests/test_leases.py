import sys
import os
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if ROOT not in sys.path: sys.path.insert(0, ROOT)
path = sys.argv[1]
ns = {"__name__": "candidate"}
with open(path, encoding="utf-8") as f: exec(compile(f.read(), path, "exec"), ns)
fn = ns.get("run_leases")
assert callable(fn), "must define run_leases"
ops = [("i-a", 1), ("i-a", 1), ("i-b", 1), ("i-b", 2), ("i-a", 2), ("i-c", 5)]
assert fn(0, None, ops) == [True, True, False, True, False, True], "lease sequence"
assert fn(3, "i-x", []) == [], "empty ops"
print("VERIFIED: lease sequence correct")