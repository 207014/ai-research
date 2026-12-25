"""Which sources did stage 1 actually read? Replay load_texts()'s exact traversal order
(same files, same order, same witness hashing, same stop rule) and count docs per source dir
up to limit=20000. Read-only. ASCII-safe: dirs are reported by their leading number."""
import sys, json, collections
from pathlib import Path
sys.path.insert(0, "D:/研究/life")
from life.train.data import _approved_files, is_witness_doc

ROOT = Path("D:/语料/四类预训练语料_最终整理")
LIMIT, WIT_MOD = 20000, 10

cnt = collections.Counter()      # source number -> docs (train + witness)
chars = collections.Counter()    # source number -> characters
seen = 0
last_file = None
for p in _approved_files(ROOT, "01_中文语料"):
    num = p.parent.name.split("_")[0]
    with open(p, encoding="utf-8") as fh:
        for line in fh:
            try:
                t = json.loads(line).get("text", "")
            except Exception:
                continue
            if not t:
                continue
            cnt[num] += 1
            chars[num] += len(t)
            seen += 1
            if seen >= LIMIT:                       # load_texts: len(train)+len(wit) >= limit -> return
                break
    if seen >= LIMIT:
        last_file = p
        break

print("docs counted:", seen)
print("stopped at file:", str(last_file.name).encode("ascii", "backslashreplace").decode()[:50],
      "| in dir:", last_file.parent.name.split("_")[0])
print("\nsource#  docs    share   Mchars  Mtokens(est)")
TOT = max(seen, 1)
for num in sorted(cnt, key=lambda k: int(k) if k.isdigit() else 999):
    print(f"  {num:>4s}  {cnt[num]:6d}  {cnt[num]/TOT:6.1%}  {chars[num]/1e6:7.1f}  {chars[num]/1e6*0.7:8.2f}")
dialog = sum(cnt[n] for n in ("19", "20", "21", "22"))
print("\ndialog sources (19,20,21,22):", dialog, f"docs = {dialog/TOT:.1%}",
      "| chars:", f"{sum(chars[n] for n in ('19','20','21','22'))/1e6:.1f}M")
