"""Split the two extracted timelines into three stage files at given timestamps.
Usage: python -I split_handoff.py <timeline_1.txt> <timeline_2.txt> <out_dir>"""
import re, sys, os

t1, t2, out = sys.argv[1], sys.argv[2], sys.argv[3]
os.makedirs(out, exist_ok=True)
HEAD = re.compile(r"^(===== 负责人|----- 我的回答) \[(\d\d-\d\d) (\d\d):(\d\d)\] =====?$", re.M)


def load(path):
    s = open(path, encoding="utf-8").read()
    marks = [(m.start(), m.group(2), int(m.group(3)) * 60 + int(m.group(4))) for m in HEAD.finditer(s)]
    chunks = []
    for i, (pos, d, t) in enumerate(marks):
        end = marks[i + 1][0] if i + 1 < len(marks) else len(s)
        chunks.append((d, t, s[pos:end]))
    return chunks


def key(d, t):
    return (0 if d.startswith("11-") else 1) * 100000 + t


allc = sorted(load(t1) + load(t2), key=lambda c: key(c[0], c[1]))
CUT1 = ("11-30", 15 * 60 + 51)      # "开始准备大量训练吧"
CUT2 = ("12-01", 3 * 60 + 28)       # "把数据整理好" (the archive step that froze wrong conclusions)
names = ["1-设计与实现", "2-五门课与睡眠实验", "3-发现真相与讨论"]
bounds = [(None, CUT1), (CUT1, CUT2), (CUT2, None)]
for name, (lo, hi) in zip(names, bounds):
    sel = [c for c in allc if (lo is None or key(*c[:2]) >= key(*lo)) and (hi is None or key(*c[:2]) < key(*hi))]
    n_owner = sum(1 for c in sel if c[2].startswith("===== 负责人"))
    with open(os.path.join(out, f"时间线-{name}.txt"), "w", encoding="utf-8") as g:
        g.write("".join(c[2] for c in sel))
    span = f"{sel[0][0]} {sel[0][1]//60:02d}:{sel[0][1]%60:02d} -> {sel[-1][0]} {sel[-1][1]//60:02d}:{sel[-1][1]%60:02d}" if sel else "(empty)"
    print(f"{name}: {len(sel):4d} 条（负责人 {n_owner}），{span}")
