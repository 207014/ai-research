import sys, hashlib, copy
import os
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if ROOT not in sys.path: sys.path.insert(0, ROOT)
path = sys.argv[1]
ns = {"__name__": "candidate"}
with open(path, encoding="utf-8") as f: exec(compile(f.read(), path, "exec"), ns)
fn = ns.get("append_event")
assert callable(fn), "must define append_event"
GENESIS = hashlib.sha256(b"CNI-X:event-chain:genesis").hexdigest()
# 1) 空链: seq=1, prev=GENESIS
r1 = fn([], {"event_type": "identity.created", "payload": {"a": 1}})
assert r1["seq"] == 1, "empty chain seq must be 1"
assert r1["prev_event_hash"] == GENESIS, "empty chain prev must be GENESIS"
# 2) 非空链: seq 追加, prev=链尾 event_hash
chain = [{"seq": 1, "event_hash": "h1"}, {"seq": 2, "event_hash": "h2"}]
snap = copy.deepcopy(chain)
req = {"event_type": "runtime.started", "payload": {"instance_id": "i-9"}}
req_snap = copy.deepcopy(req)
r2 = fn(chain, req)
assert r2["seq"] == 3, "seq must append"
assert r2["prev_event_hash"] == "h2", "prev must be tail hash"
# 3) 输入不得被改动 (深拷贝)
assert chain == snap, "input chain must not be mutated"
assert req == req_snap, "input request must not be mutated"
# 4) 返回值必须是深拷贝 (改返回值不得回写输入)
try:
    r2["payload"]["instance_id"] = "MUTATED"
except Exception:
    pass
assert req["payload"]["instance_id"] == "i-9", "returned payload must be a deep copy"
# 5) EventRequest 不得携带 seq/prev_event_hash/event_hash
for bad in ("seq", "prev_event_hash", "event_hash"):
    try:
        fn([], {"event_type": "x", "payload": {}, bad: 1})
    except ValueError:
        pass
    else:
        raise AssertionError("must reject request carrying %s" % bad)
print("VERIFIED: event append contract correct")