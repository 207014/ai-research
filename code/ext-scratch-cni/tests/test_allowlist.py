import sys
import os
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if ROOT not in sys.path: sys.path.insert(0, ROOT)
path = sys.argv[1]
ns = {"__name__": "candidate"}
with open(path, encoding="utf-8") as f: exec(compile(f.read(), path, "exec"), ns)
fn = ns.get("check_type")
assert callable(fn), "must define check_type"
ALLOW = ("identity.created", "runtime.started", "snapshot.sealed")
assert fn("runtime.started", ALLOW) is True
for bad in ("Runtime.Started", "runtime-started", "", "runtime.started ", "RUNTIME.STARTED"):
    assert fn(bad, ALLOW) is False, "must reject %r" % bad
assert fn("identity.created", ()) is False, "empty allowlist rejects"
print("VERIFIED: allowlist correct")