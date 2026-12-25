import sys, os, hashlib, copy
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if ROOT not in sys.path: sys.path.insert(0, ROOT)
path = sys.argv[1]
ns = {"__name__": "candidate"}
with open(path, encoding="utf-8") as f: exec(compile(f.read(), path, "exec"), ns)
GENESIS = hashlib.sha256(b"CNI-X:event-chain:genesis").hexdigest()
for name in ("GENESIS_HASH", "append_event", "verify_chain"):
    assert name in ns, "must define " + name
assert ns["GENESIS_HASH"] == GENESIS, "genesis constant wrong"
ap, vf = ns["append_event"], ns["verify_chain"]
ev = []
r1 = ap(ev, "identity.created", {"runtime_id": "r1"})
assert r1["seq"] == 1 and r1["prev_event_hash"] == GENESIS, "genesis link"
assert ev == [r1] and len(ev) == 1, "appended in place"
r2 = ap(ev, "runtime.started", {"instance_id": "i-9"})
assert r2["seq"] == 2 and r2["prev_event_hash"] == r1["event_hash"], "prev linkage"
assert ev[0] == r1, "old records untouched"
pl = {"a": [1, {"b": 2}]}
snap = copy.deepcopy(pl)
ap(ev, "t3", pl)
assert pl == snap, "payload input must not be mutated"
assert vf([]) is True, "empty chain verifies"
assert vf(ev) is True, "honest chain verifies"
bad = copy.deepcopy(ev); bad[0]["payload"] = {"hacked": 1}
assert vf(bad) is not True, "tampered payload must fail"
bad2 = copy.deepcopy(ev); bad2[1]["prev_event_hash"] = "0"*64
assert vf(bad2) is not True, "broken link must fail"
bad3 = copy.deepcopy(ev); bad3[1]["event_hash"] = bad3[0]["event_hash"]
assert vf(bad3) is not True, "forged hash must fail"
print("VERIFIED: hash chain contract correct")