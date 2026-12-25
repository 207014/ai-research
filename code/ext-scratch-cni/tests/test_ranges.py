import sys
import os
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if ROOT not in sys.path: sys.path.insert(0, ROOT)
path = sys.argv[1]
ns = {"__name__": "candidate"}
with open(path, encoding="utf-8") as f: exec(compile(f.read(), path, "exec"), ns)
fn = ns.get("check_scores")
assert callable(fn), "must define check_scores"
assert fn({"importance": 0.0, "confidence": 1.0}) is True, "edges inclusive"
assert fn({"importance": 0.5, "confidence": 0.5}) is True
for bad in ({"importance": -0.1, "confidence": 0.5}, {"importance": 0.5, "confidence": 1.5}, {"importance": "high", "confidence": 0.5}, {"importance": float("nan"), "confidence": 0.5}, {"importance": 0.5}, {"confidence": 0.5}):
    r = fn(bad)
    assert r is False, "must be False (never raise): %r" % (bad,)
print("VERIFIED: score ranges correct")