import sys, os, hashlib
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if ROOT not in sys.path: sys.path.insert(0, ROOT)
path = sys.argv[1]
ns = {"__name__": "candidate"}
with open(path, encoding="utf-8") as f: exec(compile(f.read(), path, "exec"), ns)
for name in ("apply_event", "rebuild", "state_hash"): assert name in ns, "must define " + name
ap, rb, sh = ns["apply_event"], ns["rebuild"], ns["state_hash"]
sys.path.insert(0, ROOT)
from ref_canonical import canonical
ev = [{"seq": 1, "event_type": "kv_set", "payload": {"k": "a", "v": 1}}, {"seq": 2, "event_type": "kv_set", "payload": {"k": "b", "v": 2}}, {"seq": 3, "event_type": "counter_add", "payload": {"n": 5}}]
st = {}
for e in ev: st = ap(st, e)
assert st == {"kv": {"a": 1, "b": 2}, "counter": 5}, "materialize"
assert sh(st) == hashlib.sha256(canonical(st)).hexdigest(), "state hash canonical"
r2 = rb(ev, 2)
assert r2 == {"kv": {"b": 2}, "counter": 5}, "rebuild from 2"
assert sh(rb(ev, 1)) == sh(st), "rebuild equals online"
assert rb([], 1) == {}, "empty rebuild"
for bad in [(ev, 0), (ev, 5), ([{"seq": 2}], 1)]:
    try: rb(*bad)
    except (ValueError, KeyError, IndexError): pass
    else: raise AssertionError("bad rebuild must raise")
print("VERIFIED: materializer correct")