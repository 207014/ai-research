import sys
path = sys.argv[1]
ns = {"__name__": "candidate"}
with open(path, encoding="utf-8") as f: exec(compile(f.read(), path, "exec"), ns)
for name in ("can_chain", "find_cycle"): assert name in ns, "must define " + name
cc, fc = ns["can_chain"], ns["find_cycle"]
a = {"name": "a", "in": {"x": "int"}, "out": {"y": "str"}, "effects": ["read"]}
b = {"name": "b", "in": {"y": "str"}, "out": {"z": "int"}, "effects": ["write"]}
c = {"name": "c", "in": {"y": "int"}, "out": {"z": "int"}, "effects": []}
assert cc(a, b) is True, "matching chain"
assert cc(a, c) is False, "type mismatch"
deps = {"a": ["b"], "b": ["c"], "c": []}
assert fc(deps) is None, "acyclic"
cyc = {"a": ["b"], "b": ["c"], "c": ["a"]}
r = fc(cyc)
assert isinstance(r, list) and set(r) == {"a", "b", "c"}, "cycle found"
self = {"a": ["a"]}
assert fc(self) == ["a"], "self loop"
print("VERIFIED: composition guard correct")