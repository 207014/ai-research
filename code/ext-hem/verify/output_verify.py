#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Independent semantic check of output.jsonl rows against input.jsonl.

The B0 oracle (from the artefacts themselves, not from project code):
  row.seq          == input.seq
  row.counter      == input.seq
  row.task_id      == input.task_id
  row.running_sum  == cumulative sum of input.value over seq 1..seq
Digest equality with baseline proves only inter-run consistency; this proves the
stream is the correct function of the inputs.

Also checks whether events.jsonl is byte-identical to input.jsonl.
"""
import hashlib
import json
import os
import collections

RUNS_ROOT = os.environ.get("B0_RUNS_ROOT") or r"D:\嵌合\work\runs"
OUT_DIR = r"D:\嵌合\work\verify"


def rj(p):
    with open(p, "r", encoding="utf-8") as f:
        return json.load(f)


def rjl(p):
    out = []
    with open(p, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def dirs():
    for suite in ("b0b", "b0d"):
        for seed in (0, 1, 2):
            base = os.path.join(RUNS_ROOT, suite, "seed%d" % seed)
            if not os.path.isdir(base):
                continue
            names = ["baseline"] + sorted(n for n in os.listdir(base)
                                          if n != "baseline" and os.path.isdir(os.path.join(base, n)))
            for name in names:
                yield (suite, seed, name, os.path.join(base, name))


def main():
    problems = []
    rows_report = []
    events_equals_input = collections.Counter()
    for suite, seed, name, d in dirs():
        if not os.path.isdir(d):
            continue
        inputs = {r["seq"]: r for r in rjl(os.path.join(d, "input.jsonl"))}
        outputs = rjl(os.path.join(d, "output.jsonl"))
        cum = 0
        cummap = {}
        for s in sorted(inputs):
            cum += inputs[s]["value"]
            cummap[s] = cum
        run_issues = []
        prev_seq = None
        for row in outputs:
            s = row.get("seq")
            if s not in inputs:
                run_issues.append("output seq %s has no matching input" % s)
                continue
            inp = inputs[s]
            exp = {"counter": s, "task_id": inp["task_id"], "running_sum": cummap[s]}
            for k, v in exp.items():
                if row.get(k) != v:
                    run_issues.append("seq %s: %s=%r expected %r" % (s, k, row.get(k), v))
            if prev_seq is not None and s != prev_seq + 1:
                run_issues.append("seq jump %s -> %s" % (prev_seq, s))
            prev_seq = s
        # input order must be 1..30 ascending
        if sorted(inputs) != list(range(1, 31)):
            run_issues.append("input.jsonl seq coverage = %s" % sorted(inputs))
        ip = os.path.join(d, "input.jsonl")
        ep = os.path.join(d, "events.jsonl")
        if os.path.isfile(ep):
            same = hashlib.sha256(open(ip, "rb").read()).hexdigest() == \
                   hashlib.sha256(open(ep, "rb").read()).hexdigest()
            events_equals_input[same] += 1
            if not same:
                run_issues.append("events.jsonl != input.jsonl")
        if run_issues:
            problems.append({"run": "%s/seed%d/%s" % (suite, seed, name), "dir": d,
                             "issues": run_issues})
        rows_report.append({"run": "%s/seed%d/%s" % (suite, seed, name),
                            "output_rows": len(outputs),
                            "ok": not run_issues})
    out = {"runs_checked": len(rows_report), "runs_with_issues": len(problems),
           "events_jsonl_equals_input_jsonl": dict(events_equals_input),
           "problems": problems}
    with open(os.path.join(OUT_DIR, "output_verify.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print(json.dumps({"runs_checked": out["runs_checked"],
                      "runs_with_issues": out["runs_with_issues"],
                      "events_equals_input": out["events_jsonl_equals_input_jsonl"]},
                     ensure_ascii=False, indent=1))
    for p in problems:
        print("PROBLEM", p["run"])
        for m in p["issues"][:20]:
            print("   ", m)


if __name__ == "__main__":
    main()
