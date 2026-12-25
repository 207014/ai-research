# -*- coding: utf-8 -*-
"""回归批量驱动（loop 版；对照 tools/t57_model.py 裸跑）：数据集每题走 TaskAgent 真实链
（L3 检索→Brain 生成→子进程闸→报错改写→账本→自动沉淀），候选再经 t57_run 复核打分。
用法: python tools/eval_loop.py <dataset.json> <expdb> <out.json> [--brain NAME] [--max-rounds N]
记忆库即 L3 db（auto_persist 写回同库）；账本落 <out>.verify.db。
"""
import json
import os
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in (os.path.join(ROOT, "src"), os.path.join(ROOT, "src", "adapter"),
          os.path.join(ROOT, "src", "shell"), os.path.join(ROOT, "src", "shell", "verify"),
          os.path.join(ROOT, "src", "shell", "memory"), os.path.join(ROOT, "tools")):
    if p not in sys.path:
        sys.path.insert(0, p)

import manifest as MANIFEST
from brain_llamacpp import LlamaCppBrain
from agent import TaskAgent
import t57_run

WRAPPER = "import sys, json" + chr(10)
WRAPPER += "spec = json.load(open(sys.argv[2], encoding=" + chr(34) + "utf-8" + chr(34) + "))" + chr(10)
TOOLDIR = os.path.dirname(os.path.abspath(__file__)).replace(chr(92), chr(47))
WRAPPER += "sys.path.insert(0, " + chr(34) + TOOLDIR + chr(34) + ")" + chr(10)
WRAPPER += "import t57_run" + chr(10)
WRAPPER += "lines = open(sys.argv[1], encoding=" + chr(34) + "utf-8" + chr(34) + ").read().split(chr(10))" + chr(10)
WRAPPER += "ok, msg = t57_run.run_python(lines, spec[" + chr(34) + "test_lines" + chr(34) + "], spec.get(" + chr(34) + "setup_lines" + chr(34) + "))" + chr(10)
WRAPPER += "print(msg or " + chr(34) + "PASS" + chr(34) + ")" + chr(10)
WRAPPER += "sys.exit(0 if ok else 1)" + chr(10)


def main():
    args = sys.argv[1:]
    dataset, expdb, out = args[0], args[1], args[2]
    brain_name = None
    max_rounds = 3
    assoc = False
    only = None
    i = 3
    while i < len(args):
        if args[i] == "--brain":
            brain_name = args[i + 1]; i += 2
        elif args[i] == "--max-rounds":
            max_rounds = int(args[i + 1]); i += 2
        elif args[i] == "--associate":
            assoc = True; i += 1
        elif args[i] == "--only":
            only = args[i + 1].split(","); i += 2
        else:
            i += 1
    registry, current = MANIFEST.load_registry(os.path.join(ROOT, "config", "brains.yaml"))
    brain = LlamaCppBrain(registry[brain_name or current])
    if not brain.alive():
        print("brain 未运行，先起服务")
        return 2
    tasks = t57_run.load(dataset)
    if only:
        tasks = [t for t in tasks if t["id"] in only]
    tmpd = tempfile.mkdtemp(prefix="evloop")
    wpath = os.path.join(tmpd, "check.py")
    open(wpath, "w", encoding="utf-8").write(WRAPPER)
    ledger = out + ".verify.db"
    rows = []
    for t in tasks:
        spec = os.path.join(tmpd, t["id"] + ".json")
        json.dump({"test_lines": t["test_lines"], "setup_lines": t.get("setup_lines")},
                  open(spec, "w", encoding="utf-8"))
        checks = [{"name": "gate", "argv": [sys.executable, wpath, "{code_file}", spec]}]
        ag = TaskAgent(brain, memory_db=expdb, db_path=ledger, verify_checks=checks,
                       max_rounds=max_rounds, code_suffix=".py" if t.get("lang", "python") == "python" else ".js", associate=assoc)
        try:
            res = ag.solve(t["prompt"], task_id=t["id"])
        except Exception as e:
            rows.append({"id": t["id"], "pass": False, "verdict": "ERROR", "msg": str(e)[:200]})
            print(t["id"] + " ERROR " + str(e)[:120])
            continue
        ok, msg = t57_run.run_python((res.code or "").split(chr(10)), t["test_lines"], t.get("setup_lines"))
        rows.append({"id": t["id"], "pass": bool(ok), "verdict": res.verdict, "rounds": res.rounds,
                     "hint_used": res.hint_used, "persisted": res.persisted, "fell_back": res.fell_back, "msg": (msg or "")[:200]})
        print(t["id"] + " pass=" + str(bool(ok)) + " verdict=" + res.verdict + " rounds=" + str(res.rounds))
        part = {"rows": rows, "pass_rate": sum(1 for r in rows if r["pass"]) / max(len(rows), 1), "partial": True}
        json.dump(part, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    rep = {"rows": rows, "pass_rate": sum(1 for r in rows if r["pass"]) / max(len(rows), 1)}
    json.dump(rep, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("pass_rate=%.2f wrote %s" % (rep["pass_rate"], out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
