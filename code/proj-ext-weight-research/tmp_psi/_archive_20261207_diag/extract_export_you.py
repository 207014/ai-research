"""按已验证读法抽导出文件里的负责人原话：### **You** 到下一个 ### ** 之间。
不用「下个标题减当前」推导（会把助手回复算进去）。"""
import re
from pathlib import Path

SRC = Path(r"C:\Users\<user>\Downloads\权重原语_2026-12-07_01-38.md")
OUT = Path(r"C:\权重研究\tmp_psi\export_you_lines.txt")

lines = SRC.read_text(encoding="utf-8", errors="replace").splitlines()
heads = [(i, l) for i, l in enumerate(lines) if l.startswith("### **")]
you = []
for k, (i, l) in enumerate(heads):
    if l.startswith("### **You**"):
        end = heads[k + 1][0] if k + 1 < len(heads) else len(lines)
        body = "\n".join(lines[i + 1:end]).strip()
        you.append((i + 1, end, body))

with OUT.open("w", encoding="utf-8") as f:
    for n, (s, e, b) in enumerate(you, 1):
        f.write(f"\n----- YOU #{n}  (lines {s}..{e}) -----\n{b}\n")
print("you blocks:", len(you), "total chars:", sum(len(b) for _, _, b in you))
print("saved", OUT)