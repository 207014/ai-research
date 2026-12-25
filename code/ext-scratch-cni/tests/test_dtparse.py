import sys, datetime
path = sys.argv[1]
ns = {"__name__": "candidate"}
with open(path, encoding="utf-8") as f: exec(compile(f.read(), path, "exec"), ns)
fn = ns.get("parse_time")
assert callable(fn), "must define parse_time"
UTC = datetime.timezone.utc
assert fn("2026-01-02T03:04:05Z") == datetime.datetime(2026,1,2,3,4,5,tzinfo=UTC), "Zulu"
assert fn("2026-01-02T11:04:05+08:00") == datetime.datetime(2026,1,2,3,4,5,tzinfo=UTC), "offset convert"
assert fn("2026-01-02 03:04:05") == datetime.datetime(2026,1,2,3,4,5,tzinfo=UTC), "naive assumed UTC"
assert fn("2026-01-02T03:04:05.123456Z") == datetime.datetime(2026,1,2,3,4,5,tzinfo=UTC), "micros dropped"
for bad in ("", "not-a-time", "2026-13-02T03:04:05Z", "2026-01-02", None, 12345):
    try: fn(bad)
    except (ValueError, TypeError): pass
    else: raise AssertionError("must reject %r" % (bad,))
print("VERIFIED: datetime parse correct")