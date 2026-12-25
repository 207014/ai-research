import sys, os, hashlib, tempfile
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
path = sys.argv[1]
ns = {"__name__": "candidate"}
with open(path, encoding="utf-8") as f: exec(compile(f.read(), path, "exec"), ns)
for name in ("blob_put", "blob_get"): assert name in ns, "must define " + name
put, get = ns["blob_put"], ns["blob_get"]
d = tempfile.mkdtemp(prefix="blobtest")
data = b"hello event store" + bytes(range(256))
ref = put(d, data)
assert ref == hashlib.sha256(data).hexdigest(), "ref is sha256 hex"
assert get(d, ref) == data, "roundtrip"
ref2 = put(d, data)
assert ref2 == ref, "same data same ref (no duplicate write needed)"
assert get(d, ref) == data, "still readable"
try:
    get(d, "0"*64)
except (KeyError, FileNotFoundError):
    pass
else:
    raise AssertionError("missing ref must raise")
fp = os.path.join(d, ref)
with open(fp, "r+b") as f: f.write(b"X")
try:
    get(d, ref)
except ValueError:
    pass
else:
    raise AssertionError("corrupted blob must raise ValueError")
print("VERIFIED: blob store correct")