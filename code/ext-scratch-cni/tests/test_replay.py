import sys, os, hashlib, copy
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if ROOT not in sys.path: sys.path.insert(0, ROOT)
path = sys.argv[1]
ns = {"__name__": "candidate"}
with open(path, encoding="utf-8") as f: exec(compile(f.read(), path, "exec"), ns)
for name in ("replay", "append_idem"): assert name in ns, "must define " + name
rp, ap = ns["replay"], ns["append_idem"]
ev = []
r1 = ap(ev, "a", {"x": 1}, "k-1")
r2 = ap(ev, "b", {"y": 2}, "k-2")
assert len(ev) == 2, "two appends"
s1 = rp(ev)
assert s1["count"] == 2 and s1["by_type"] == {"a": 1, "b": 1}, "replay counts"
assert s1["last_hash"] == r2["event_hash"], "replay head"
s2 = rp([])
assert s2["count"] == 0 and s2["by_type"] == {} and s2["last_hash"] is None, "empty replay"
n0 = len(ev)
rdup = ap(ev, "a-CHANGED", {"x": 999}, "k-1")
assert len(ev) == n0, "idem key must not append twice"
assert rdup["seq"] == r1["seq"] and rdup["event_hash"] == r1["event_hash"], "idem returns original"
assert rdup["event_type"] == "a" and rdup["payload"] == {"x": 1}, "original untouched by dup call"
r3 = ap(ev, "c", {"z": 3}, "k-3")
assert len(ev) == 3 and r3["seq"] == 3, "new key appends"
s3 = rp(ev)
for bad in [("a", "x"), ("a", {}, "")]:
    try: ap([], *bad)
    except (ValueError, TypeError): pass
    else: raise AssertionError("bad idem call must raise")
assert s3["count"] == 3 and s3["last_hash"] == r3["event_hash"], "replay after dup"
print("VERIFIED: replay and idempotency correct")