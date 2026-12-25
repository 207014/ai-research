import sys
import os
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if ROOT not in sys.path: sys.path.insert(0, ROOT)
path = sys.argv[1]
ns = {"__name__": "candidate"}
with open(path, encoding="utf-8") as f: exec(compile(f.read(), path, "exec"), ns)
fn = ns.get("check_seq")
assert callable(fn), "must define check_seq"
assert fn([]) is True, "empty ok"
assert fn([{"seq": 1}, {"seq": 2}, {"seq": 3}]) is True, "positional ok"
for bad in [[{"seq": 2}], [{"seq": 1}, {"seq": 1}], [{"seq": 1}, {"seq": 3}], [{"seq": 0}], [{"n": 1}]]:
    try:
        r = fn(bad)
    except ValueError:
        continue
    if r is not True:
        continue
    raise AssertionError("must reject or return non-True: %r" % (bad,))
print("VERIFIED: seq check correct")