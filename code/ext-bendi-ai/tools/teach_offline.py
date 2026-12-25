# -*- coding: utf-8 -*-
"""离线教师（唯一实现）：扫账本 FAILED→跳过已有教师课→限量调教师→入库。
热路径不参战；熔断照旧；--limit 控 quota。"""
import argparse
import json
import os
import sqlite3
import sys

TOOLS = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, TOOLS)
sys.path.insert(0, os.path.join(os.path.dirname(TOOLS), "src", "adapter"))

import teach as T


def failed_tasks(ledger_path, limit=20):
    """账本里去重 FAILED task_id（由近及远）。"""
    cx = None
    try:
        cx = sqlite3.connect(ledger_path)
        return [r[0] for r in cx.execute(
            "SELECT task_id FROM records WHERE verdict = 'FAILED'"
            " GROUP BY task_id ORDER BY MAX(created_at) DESC LIMIT ?", (limit,)).fetchall()]
    except Exception:
        return []
    finally:
        try:
            if cx is not None:
                cx.close()
        except Exception:
            pass


def covered_tasks(memory_db):
    """已有教师课覆盖的来源 task（后缀链）。"""
    out = set()
    try:
        cx = sqlite3.connect(memory_db)
        for (tid,) in cx.execute("SELECT task_id FROM facts WHERE task_id LIKE 'teacher-%'").fetchall():
            if ":" in (tid or ""):
                out.add(tid.split(":", 1)[1])
        return out
    except Exception:
        return set()
    finally:
        try:
            cx.close()
        except Exception:
            pass


def last_failure(ledger_path, task_id):
    """该 task 最近一次 FAILED 的 code/证据（code 取候选文件已无存：用 evidence＋空 code；诚实起见 code 传空）。"""
    cx = sqlite3.connect(ledger_path)
    try:
        r = cx.execute("SELECT raw_output FROM records WHERE task_id = ? AND verdict = 'FAILED'"
                       " ORDER BY created_at DESC LIMIT 1", (task_id,)).fetchone()
        return {"code": "", "error": (r[0] if r else "") or ""}
    finally:
        cx.close()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--ledger", required=True)
    ap.add_argument("--memory", required=True)
    ap.add_argument("--teacher", required=True)
    ap.add_argument("--limit", type=int, default=3)
    ap.add_argument("--task-text", default="", help="题面（账本无存，需调用方给；为空则跳过该 task）")
    ap.add_argument("--code-file", default="", help="失败代码文件（单任务全保真；批量模式账本无 code，用 error-only 降级）")
    args = ap.parse_args(argv)
    from brain_api import ApiBrain
    import manifest as MANIFEST
    reg, _ = MANIFEST.load_registry(os.path.join(os.path.dirname(TOOLS), "..", "config", "brains.yaml"))
    tbrain = ApiBrain(reg[args.teacher])
    if not tbrain.alive():
        print("teacher 不可用（缺 key），退出")
        return 2
    if T.fuse_tripped(args.memory):
        print("teach fuse 熔断中，退出（--teacher-force 在 do_task 侧，离线批处理不设旁路）")
        return 3
    covered = covered_tasks(args.memory)
    todo = [t for t in failed_tasks(args.ledger, 50) if t not in covered][:args.limit]
    print("待补课 FAILED: %d" % len(todo))
    done = 0
    for tid in todo:
        if not args.task_text:
            print("跳过 %s：无题面（账本只存 id）" % tid)
            continue
        f = last_failure(args.ledger, tid)
        if args.code_file:
            try:
                f["code"] = open(args.code_file, encoding="utf-8").read()[:1500]
            except Exception:
                pass
        fid, usage = T.maybe_teach(args.task_text, f["code"], f["error"], tbrain,
                                   args.memory, args.teacher, args.ledger, src_task=tid)
        print("teach %s -> %s usage=%s" % (tid, fid, json.dumps(usage, ensure_ascii=False)))
        done += 1 if fid else 0
    print("入库 %d" % done)
    return 0


if __name__ == "__main__":
    import sys as _s
    _s.exit(main())
