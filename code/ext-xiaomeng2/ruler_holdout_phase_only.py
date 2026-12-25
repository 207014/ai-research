"""只读：把 ② 的【留出相位】事件单独取出来喂给本仓尺子，拿一等判据在题目空间留出上的读数。

为什么需要这一件：
  尺子的"侧"是【文件名派生的】（`report_measurement_protocol.py:265-269` 的
  `Path(path).stem.lower()`），而 ② 的留出语料文件名也叫 `train.txt`
  ⇒ 两个相位被贴成同一个 `train` 侧并合池（实测 `by_side = ['all','train']`，没有 `heldout`）。
  所以**尺子自己切不开**。本件用"只喂留出相位的那些事件"这个等价手段把它切开。

口径（写死）：
  * 相位边界：事件按 `monotonic_ns` 排序，用 `production_run_start` 切段（坑 14 硬条目）。
  * 取**最后一段**（= 留出相位；A2 是后跑的那次 invocation）+ 它自己的 `production_run_start` 事件。
  * 复制目标：`<scratch_root>/events/`（scratch 根**不放 data/ 下**，不动任何既有根）。
  * 只复制，不改任何原文件；不跑臂。
"""

import glob
import json
import os
import shutil
import subprocess
import sys

sys.stdout.reconfigure(encoding="utf-8")

PY = r"C:/Users/<user>/AppData/Local/Programs/Python/Python310/python.exe"
SRC = "data/t73v-newa-1"
SCRATCH = "reports/CMDR-RULER/newa-holdout-only"


def load_rows():
    rows = []
    for path in sorted(glob.glob(os.path.join(SRC, "events", "*.json"))):
        try:
            with open(path, encoding="utf-8") as handle:
                event = json.load(handle)
        except Exception:
            continue
        payload = event.get("payload") or {}
        mono = event.get("monotonic_ns")
        if mono is None:
            mono = payload.get("monotonic_ns")
        if mono is None:
            continue
        rows.append((int(mono), event.get("source"), path))
    rows.sort(key=lambda r: r[0])
    return rows


def main():
    rows = load_rows()
    # 找到全部 production_run_start 的下标
    starts = [i for i, (_m, s, _p) in enumerate(rows) if s == "production_run_start"]
    print("事件总数 %d，production_run_start 个数 %d（下标 %s）"
          % (len(rows), len(starts), starts))
    if not starts:
        print("没有 run_start，无法切相位 ⇒ 停手")
        return 1
    last = starts[-1]
    picked = [p for (_m, _s, p) in rows[last:]]
    print("取最后一段：从下标 %d 起，共 %d 个事件文件" % (last, len(picked)))

    if os.path.isdir(SCRATCH):
        shutil.rmtree(SCRATCH)
    os.makedirs(os.path.join(SCRATCH, "events"))
    for path in picked:
        shutil.copy2(path, os.path.join(SCRATCH, "events", os.path.basename(path)))
    print("已复制到 %s/events/" % SCRATCH)

    out = "reports/CMDR-RULER/ruler-newa-holdout-only.json"
    env = dict(os.environ)
    env.update({"PYTHONPATH": "src", "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1"})
    proc = subprocess.run([PY, "scripts/report_measurement_protocol.py",
                           "--root", SCRATCH, "--out", out],
                          capture_output=True, text=True, encoding="utf-8",
                          errors="replace", env=env)
    print("尺子 exit =", proc.returncode)
    if proc.returncode != 0:
        print("stderr 尾:", (proc.stderr or "")[-400:])
        return 1
    doc = json.load(open(out, encoding="utf-8"))

    def walk(node, path=""):
        if isinstance(node, dict):
            if "input_dependence" in node and isinstance(node["input_dependence"], dict):
                blk = node["input_dependence"]
                null = blk.get("null_majority_share") or {}
                prox = blk.get("proximity_control") or {}
                print("=" * 74)
                print("[%s]" % (path or "/"))
                print("  verdict            = %s" % blk.get("verdict"))
                print("  阳性对照           = %s" % blk.get("positive_control_verdict"))
                print("  实测一致率         = %s" % blk.get("observed_majority_share"))
                print("  零 mean / max      = %s / %s" % (null.get("null_mean"), null.get("null_max")))
                print("  p                  = %s" % blk.get("p_value"))
                print("  problems_repeated  = %s" % blk.get("problems_repeated"))
                print("  时间近邻控制通过   = %s" % prox.get("exceeds_proximity_control"))
            for key, value in node.items():
                walk(value, path + "/" + str(key))
        elif isinstance(node, list):
            for i, value in enumerate(node):
                walk(value, path + "/%d" % i)

    walk(doc)
    return 0


if __name__ == "__main__":
    sys.exit(main())
