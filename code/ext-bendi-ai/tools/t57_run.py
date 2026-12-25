# -*- coding: utf-8 -*-
"""T57 运行器（HumanEval 等效）：exec 参考解跑隐藏测试。
--check-harness：跑 ref（期望全过，证明题面有效；TS 包 async main）。
--score out.json：给候选代码打分 {id: code}，写 reports/t57-score.json。
setup_lines（可选）：fake 世界搭建，与候选同命名空间先执行（gap 集用）。
"""
import json
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "eval", "t57.json")
PY = sys.executable

NODE = None
for _p in (r"C:\Program Files\nodejs\node.exe",):
    if os.path.isfile(_p):
        NODE = _p
        break


def load(data_path=None):
    with open(data_path or DATA, encoding="utf-8") as f:
        return json.load(f)["tasks"]


RUN_TIMEOUT_S = 20  # 候选代码硬超时（模型输出属不可信输入）


def run_python(ref_lines, test_lines, setup_lines=None):
    """候选代码在**子进程**里跑（带硬超时）。

    2026-10-02 设计修正：原实现在 harness 进程内 exec，无超时无隔离，
    模型生成 while True / input() 即整轮永久挂死（症状：python 0 CPU + 服务端空闲）。
    与 S8 验证门同一纪律：不可信代码必须隔离执行 + 硬超时。
    """
    parts = []
    if setup_lines:
        parts.append(chr(10).join(setup_lines))
    parts.append(chr(10).join(ref_lines))
    parts.append(chr(10).join(test_lines))
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as f:
        f.write(chr(10).join(parts))
        path = f.name
    try:
        p = subprocess.run([PY, path], capture_output=True, text=True,
                           timeout=RUN_TIMEOUT_S)
    except subprocess.TimeoutExpired:
        return False, "timeout %ds（候选代码未退出）" % RUN_TIMEOUT_S
    except Exception as e:
        return False, type(e).__name__ + ": " + str(e)[:150]
    finally:
        try:
            os.unlink(path)
        except Exception:
            pass
    if p.returncode == 0:
        return True, ""
    err = (p.stderr or p.stdout or "").strip().splitlines()
    msg = err[-1][:200] if err else ("exit " + str(p.returncode))
    if "AssertionError" in msg:
        msg = "assert: " + msg.split("AssertionError:", 1)[-1].strip()
    return False, msg


def run_ts(ref_lines, test_lines, setup_lines=None):
    if NODE is None:
        return None, "无 node，跳过"
    body = chr(10).join(ref_lines) + chr(10) + chr(10).join(test_lines)
    wrapped = "(async () => {" + chr(10) + body + chr(10) + "})().then(() => {}, (e) => { console.error(e.message || e); process.exit(1); });"
    with tempfile.NamedTemporaryFile("w", suffix=".js", delete=False, encoding="utf-8") as f:
        f.write(wrapped)
        path = f.name
    try:
        p = subprocess.run([NODE, path], capture_output=True, text=True, timeout=120)
        if p.returncode == 0:
            return True, ""
        return False, (p.stderr.strip() or p.stdout.strip())[:200]
    except Exception as e:
        return False, type(e).__name__
    finally:
        try:
            os.unlink(path)
        except Exception:
            pass


def check_harness(data_path=None):
    passed, failed, skipped = [], [], []
    for t in load(data_path):
        fn = run_python if t["lang"] == "python" else run_ts
        ok, msg = fn(t["ref_lines"], t["test_lines"], t.get("setup_lines"))
        if ok is None:
            skipped.append(t["id"])
        elif ok:
            passed.append(t["id"])
        else:
            failed.append((t["id"], msg))
    return passed, failed, skipped


def score(cands, out=None, data_path=None):
    rows = []
    for t in load(data_path):
        code = (cands or {}).get(t["id"])
        if code is None:
            rows.append({"id": t["id"], "pass": None, "msg": "无候选"})
            continue
        lines = code.split(chr(10)) if isinstance(code, str) else code
        fn = run_python if t["lang"] == "python" else run_ts
        ok, msg = fn(lines, t["test_lines"], t.get("setup_lines"))
        rows.append({"id": t["id"], "pass": ok, "msg": msg})
    rep = {"rows": rows,
           "pass_rate": sum(1 for r in rows if r["pass"] is True) / max(len(rows), 1)}
    if out:
        with open(out, "w", encoding="utf-8") as f:
            json.dump(rep, f, ensure_ascii=False, indent=2)
    return rep


if __name__ == "__main__":
    args = sys.argv[1:]
    data_path = None
    if "--data" in args:
        i = args.index("--data")
        data_path = args[i + 1]
        args = args[:i] + args[i + 2:]
    if args and args[0] == "--score":
        src = args[1] if len(args) > 1 else None
        dst = args[2] if len(args) > 2 else None
        cands = {}
        if src:
            with open(src, encoding="utf-8") as f:
                cands = json.load(f)
        rep = score(cands, dst, data_path)
        print("pass_rate=%.2f" % rep["pass_rate"])
        for r in rep["rows"]:
            if r["pass"] is not True:
                print("MISS", r["id"], r["msg"])
    else:
        passed, failed, skipped = check_harness(data_path)
        print("通过 %d ｜ 失败 %d ｜ 跳过 %d" % (len(passed), len(failed), len(skipped)))
        for i, m in failed:
            print("FAIL", i, m)
        for s in skipped:
            print("SKIP", s)
        sys.exit(1 if failed else 0)
