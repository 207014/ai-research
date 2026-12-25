import sys
path = sys.argv[1]
ns = {"__name__": "candidate"}
with open(path, encoding="utf-8") as f: exec(compile(f.read(), path, "exec"), ns)
fn = ns.get("append_journal")
assert callable(fn), "must define append_journal"
ev = [{"seq": 1}]
ok, info = fn(ev, [{"event_type": "a"}, {"event_type": "b"}])
assert ok is True and info == {"appended": 2, "failed_index": None}, "clean batch"
assert [r["seq"] for r in ev] == [1, 2, 3], "seqs"
ok2, info2 = fn(ev, [{"event_type": "c"}, {"bad": 1}, {"event_type": "d"}])
assert ok2 is False and info2["failed_index"] == 1, "report failing index"
assert len(ev) == 3, "rollback all on any failure"
ok3, info3 = fn([], [])
assert ok3 is True and info3 == {"appended": 0, "failed_index": None}, "empty ok"
print("VERIFIED: journal correct")