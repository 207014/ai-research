import sys
import os
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if ROOT not in sys.path: sys.path.insert(0, ROOT)
path = sys.argv[1]
ns = {"__name__": "candidate"}
with open(path, encoding="utf-8") as f: exec(compile(f.read(), path, "exec"), ns)
fn = ns.get("accept_write")
assert callable(fn), "must define accept_write"
# 合同: accept_write(stored_epoch:int, active_instance_id, incoming_epoch:int, incoming_instance_id) -> bool
# 两个 epoch 必须是 int（bool 与 float 一律 ValueError）；规则见题面
A = lambda *a: fn(*a)
assert A(5, "i-old", 6, "i-new") is True, "newer epoch takes over"
assert A(6, "i-new", 5, "i-old") is False, "stale epoch rejected"
assert A(6, "i-new", 6, "i-new") is True, "same lease holder may write"
assert A(6, "i-new", 6, "i-old") is False, "same epoch different instance rejected (fencing)"
assert A(0, None, 1, "i1") is True, "first write accepted"
assert A(0, None, 0, "i1") is False, "epoch 0 cannot write without lease"
for bad in [("7", "i", 8, "j"), (1.5, "i", 2, "j"), (1, "i", 2.0, "j"), (True, "i", 2, "j")]:
    try:
        fn(*bad)
    except (ValueError, TypeError):
        pass
    else:
        raise AssertionError("bad epoch must raise: %r" % (bad,))
print("VERIFIED: fencing rules correct")