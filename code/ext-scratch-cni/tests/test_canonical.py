import sys, json, math, datetime
import os
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if ROOT not in sys.path: sys.path.insert(0, ROOT)
path = sys.argv[1]
ns = {"__name__": "candidate"}
with open(path, encoding="utf-8") as f: exec(compile(f.read(), path, "exec"), ns)
canon = ns.get("canonical")
assert callable(canon), "must define canonical(obj)"
def sha(b):
    import hashlib
    return hashlib.sha256(b).hexdigest()
assert canon({"b": 1, "a": 2}) == b'{"a":2,"b":1}', "keys sorted"
assert canon({"z": {"d": 4, "c": 3}}) == b'{"z":{"c":3,"d":4}}', "nested sorted"
assert canon([3, 2]) == b'[3,2]', "list order kept"
dt = datetime.datetime(2026, 1, 2, 3, 4, 5, tzinfo=datetime.timezone.utc)
assert canon({"t": dt}) == b'{"t":"2026-01-02T03:04:05Z"}', "UTC RFC3339"
dt2 = datetime.datetime(2026, 1, 2, 11, 4, 5, tzinfo=datetime.timezone(datetime.timedelta(hours=8)))
assert canon({"t": dt2}) == canon({"t": dt}), "tz normalized to UTC"
assert canon({"n": 10}) == b'{"n":10}', "decimal integer"
assert b"." not in canon({"n": 10}), "integer has no decimal point"
for bad in (float("inf"), float("-inf"), float("nan")):
    try:
        canon({"x": bad})
    except (ValueError, OverflowError):
        pass
    else:
        raise AssertionError("non-finite float must raise: %r" % (bad,))
assert isinstance(canon({"a": 1}), bytes), "returns bytes (UTF-8)"
assert canon({"s": "中文"}) == b'{"s":"' + "中文".encode("utf-8") + b'"}', "UTF-8 CJK"
print("VERIFIED: canonical matches CNI-X contract")