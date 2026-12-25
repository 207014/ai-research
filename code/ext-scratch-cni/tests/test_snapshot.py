import sys, os, hashlib
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if ROOT not in sys.path: sys.path.insert(0, ROOT)
path = sys.argv[1]
ns = {"__name__": "candidate"}
with open(path, encoding="utf-8") as f: exec(compile(f.read(), path, "exec"), ns)
for name in ("take_snapshot", "restore"): assert name in ns, "must define " + name
ts, rs = ns["take_snapshot"], ns["restore"]
ev = [{"seq": 1, "event_type": "kv_set", "payload": {"k": "a", "v": 1}}, {"seq": 2, "event_type": "counter_add", "payload": {"n": 5}}]
man = ts(ev)
assert man["at_seq"] == 2 and isinstance(man["state_hash"], str) and isinstance(man["events_hash"], str), "manifest shape"
st = rs(ev, man)
assert st == {"kv": {"a": 1}, "counter": 5}, "restore ok"
bad = dict(man); bad["at_seq"] = 1
try: rs(ev, bad)
except (ValueError, TypeError): pass
else: raise AssertionError("seq mismatch must raise")
ev2 = [dict(e) for e in ev]; ev2[0]["payload"] = {"k": "X"}
try: rs(ev2, man)
except (ValueError, TypeError): pass
else: raise AssertionError("tampered events must raise")
print("VERIFIED: snapshot correct")