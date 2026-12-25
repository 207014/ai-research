import sys
import os
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if ROOT not in sys.path: sys.path.insert(0, ROOT)
path = sys.argv[1]
ns = {"__name__": "candidate"}
with open(path, encoding="utf-8") as f: exec(compile(f.read(), path, "exec"), ns)
fn = ns.get("check_anchor")
assert callable(fn), "must define check_anchor"
A = lambda *a: fn(*a)
mk = lambda s, h: {"seq": s, "event_hash": h}
ev = [mk(1, "h1"), mk(2, "h2"), mk(3, "h3")]
assert A(ev, 2, "h2") == "REPLAY_SUFFIX", "longer chain with matching prefix"
assert A(ev[:2], 2, "h2") == "OK", "exact anchor match"
assert A(ev[:1], 2, "h2") == "CHAIN_CORRUPT", "missing before anchor"
assert A(ev, 2, "WRONG") == "CHAIN_CORRUPT", "hash mismatch at anchor"
assert A([], 0, "") == "OK", "empty chain zero anchor"
assert A(ev, 5, "h5") == "CHAIN_CORRUPT", "anchor beyond head"
assert A(ev, 1, "h1") == "REPLAY_SUFFIX", "anchor at head with suffix"
print("VERIFIED: anchor rules correct")