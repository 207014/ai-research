import sys, os, hashlib
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if ROOT not in sys.path: sys.path.insert(0, ROOT)
path = sys.argv[1]
ns = {"__name__": "candidate"}
with open(path, encoding="utf-8") as f: exec(compile(f.read(), path, "exec"), ns)
fn = ns.get("build_record")
assert callable(fn), "must define build_record"
sys.path.insert(0, ROOT)
from ref_canonical import canonical
r = fn(3, "runtime.started", {"i": "x-1"}, "h-prev", "k-7")
assert r["seq"] == 3 and r["event_type"] == "runtime.started", "shape"
assert r["prev_event_hash"] == "h-prev" and r["idempotency_key"] == "k-7", "linkage"
assert r["payload_hash"] == hashlib.sha256(canonical({"i": "x-1"})).hexdigest(), "payload hash"
assert r["event_hash"] == hashlib.sha256(canonical({k: r[k] for k in ("seq","event_type","payload","prev_event_hash","payload_hash","idempotency_key")})).hexdigest(), "event hash"
assert isinstance(r["event_id"], str) and len(r["event_id"]) >= 8, "event_id present"
for bad in [("x", "t", {}, "h", "k"), (1, "", {}, "h", "k"), (1, "t", {}, 123, "k"), (1, "t", {}, "h", "")]:
    try: fn(*bad)
    except (ValueError, TypeError): pass
    else: raise AssertionError("must reject %r" % (bad,))
print("VERIFIED: record builder correct")