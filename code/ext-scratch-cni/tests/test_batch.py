import sys
import os
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if ROOT not in sys.path: sys.path.insert(0, ROOT)
path = sys.argv[1]
ns = {"__name__": "candidate"}
with open(path, encoding="utf-8") as f: exec(compile(f.read(), path, "exec"), ns)
fn = ns.get("append_batch")
assert callable(fn), "must define append_batch"
ev = [{"seq": 1}]
n = fn(ev, [{"event_type": "a"}, {"event_type": "b"}])
assert n == 2 and len(ev) == 3, "append 2"
assert [r["seq"] for r in ev] == [1, 2, 3], "seqs positional"
before = [dict(r) for r in ev]
try: fn(ev, [{"event_type": "c"}, {"no_type": 1}])
except ValueError: pass
else: raise AssertionError("bad batch must raise")
assert ev == before, "failed batch must leave chain untouched (atomic)"
assert fn([], []) == 0, "empty batch ok"
print("VERIFIED: batch atomicity correct")