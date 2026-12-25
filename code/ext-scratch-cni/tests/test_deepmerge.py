import sys, copy
path = sys.argv[1]
ns = {"__name__": "candidate"}
with open(path, encoding="utf-8") as f: exec(compile(f.read(), path, "exec"), ns)
fn = ns.get("deep_merge")
assert callable(fn), "must define deep_merge"
a = {"x": {"y": 1, "z": 2}, "l": [1, 2], "k": "a"}
b = {"x": {"z": 3, "w": 4}, "l": [9], "n": 1}
sa, sb = copy.deepcopy(a), copy.deepcopy(b)
r = fn(a, b)
assert r == {"x": {"y": 1, "z": 3, "w": 4}, "l": [9], "k": "a", "n": 1}, "merge semantics"
assert a == sa and b == sb, "inputs untouched (deep)"
r["x"]["y"] = 999
assert a["x"]["y"] == 1, "result independent of inputs"
for bad in [(None, {}), ({}, None), ("x", {}), ([], {})]:
    try: fn(*bad)
    except (ValueError, TypeError): pass
    else: raise AssertionError("must reject %r" % (bad,))
print("VERIFIED: deep merge correct")