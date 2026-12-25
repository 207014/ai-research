import sys
import os
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if ROOT not in sys.path: sys.path.insert(0, ROOT)
path = sys.argv[1]
ns = {"__name__": "candidate"}
with open(path, encoding="utf-8") as f: exec(compile(f.read(), path, "exec"), ns)
fn = ns.get("link_cause")
assert callable(fn), "must define link_cause"
e0 = {"event_id": "e0", "causation_id": None, "correlation_id": "c-root"}
e1 = fn(e0, "e1")
assert e1["causation_id"] == "e0", "cause points at parent"
assert e1["correlation_id"] == "c-root", "correlation propagates"
assert e1["event_id"] == "e1" and e0["correlation_id"] == "c-root", "no mutation of parent"
e2 = fn(e1, "e2")
assert e2["causation_id"] == "e1" and e2["correlation_id"] == "c-root", "chain of 2"
try: fn({"event_id": "x"}, "y")
except (KeyError, ValueError, TypeError): pass
else: raise AssertionError("parent without correlation must raise")
print("VERIFIED: causation chain correct")