# -*- coding: utf-8 -*-
"""K4 题集自洽性校验 v2（修正：T3 的问句不是例子）"""
import json
from pathlib import Path
G = Path(r"C:\本地AI\spec\gen")
def load(n): return [json.loads(l) for l in (G / ("items_%s.jsonl" % n)).open(encoding="utf-8")]
def parse_pairs(s):
    d = {}
    for tok in s.strip().split():
        if "=" in tok:
            k, v = tok.split("=", 1)
            if v: d[k] = v
    return d
ok = True
for name in ("T1", "T2", "T4", "T6"):
    rows = load(name); bad = 0
    for r in rows:
        p = r["prompt"].strip(); qk = p[:-1].split()[-1]
        if parse_pairs(p).get(qk) != r["expect"]:
            bad += 1
            if bad <= 2: print("   [BAD] %s %s q=%r expect=%r" % (name, r["id"], qk, r["expect"]))
    print("%-3s %3d items, pair errors %d" % (name, len(rows), bad)); ok &= bad == 0

rows = load("T3"); bad = 0
for r in rows:
    toks = r["prompt"].strip().split()
    for tok in toks[:-1]:                      # 除最后一个问句外，都是例子
        a, b = tok.split(">")
        if b != chr((ord(a) - 97 + 2) % 26 + 97): bad += 1
    q = toks[-1][:-1]
    if chr((ord(q) - 97 + 2) % 26 + 97) != r["expect"]: bad += 1
print("%-3s %3d items, rule errors %d" % ("T3", len(rows), bad)); ok &= bad == 0

rows = load("T5"); bad = 0
for r in rows:
    for key, ex in (("prompt", "expect"), ("pair_second", "expect_second")):
        p = r[key].strip(); qk = p[:-1].split()[-1]
        if parse_pairs(p).get(qk) != r[ex]: bad += 1
print("%-3s %3d items, dual errors %d" % ("T5", len(rows), bad)); ok &= bad == 0

rows = load("T6"); bad = sum(1 for r in rows if r["prompt"] == r["prompt_clean"])
print("%-3s %3d items, no-noise %d" % ("T6", len(rows), bad)); ok &= bad == 0

tot = sum(len(load(n)) for n in ("T1","T2","T3","T4","T5","T6"))
print()
print("TOTAL %d items | RESULT: %s" % (tot, "ALL-CONSISTENT" if ok else "HAS-ERRORS"))
