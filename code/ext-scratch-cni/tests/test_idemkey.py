import sys
import os
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if ROOT not in sys.path: sys.path.insert(0, ROOT)
path = sys.argv[1]
ns = {"__name__": "candidate"}
with open(path, encoding="utf-8") as f: exec(compile(f.read(), path, "exec"), ns)
fn = ns.get("idem_key")
assert callable(fn), "must define idem_key"
import hashlib
exp = hashlib.sha256(b"a|b|c").hexdigest()
assert fn("a", "b", b"c") == exp, "exact format: type|source|payload joined by single |"
assert fn("a", "b", b"c") == fn("a", "b", b"c"), "deterministic"
assert fn("a", "b", b"c") != fn("a", "b", b"d"), "payload sensitive"
assert fn("a", "b", b"c") != fn("a", "x", b"c"), "source sensitive"
assert len(fn("a", "b", b"")) == 64, "hex length"
for bad in [("", "b", b"c"), ("a", "", b"c"), ("a", "b", "notbytes")]:
    try: fn(*bad)
    except (ValueError, TypeError): pass
    else: raise AssertionError("must reject %r" % (bad,))
print("VERIFIED: idempotency key correct")