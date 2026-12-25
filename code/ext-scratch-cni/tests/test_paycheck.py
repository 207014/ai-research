import sys, os, hashlib
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if ROOT not in sys.path: sys.path.insert(0, ROOT)
path = sys.argv[1]
ns = {"__name__": "candidate"}
with open(path, encoding="utf-8") as f: exec(compile(f.read(), path, "exec"), ns)
fn = ns.get("check_payload")
assert callable(fn), "must define check_payload"
sys.path.insert(0, ROOT)
from ref_canonical import canonical
good = {"payload": {"a": [1, 2]}, "payload_hash": hashlib.sha256(canonical({"a": [1, 2]})).hexdigest()}
assert fn(good) is True, "honest record"
bad = dict(good); bad["payload"] = {"a": [1, 3]}
assert fn(bad) is False, "tampered payload"
bad2 = dict(good); bad2["payload_hash"] = "0"*64
assert fn(bad2) is False, "wrong hash"
assert fn({}) is False, "missing fields"
print("VERIFIED: payload check correct")