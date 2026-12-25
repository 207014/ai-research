# -*- coding: utf-8 -*-
"""L2 归纳 CLI（显式触发）：VERIFIED lesson→Brain 提案→merge 去重→candidate。不自动晋升。
用法: python tools/induce.py --db-l3 L3.db --db-l2 L2.db [--task-kind K] [--min-episodes 3] [--brain NAME]
无 Brain 活着则拒跑（exit 2）。
"""
import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in (os.path.join(ROOT, "src", "shell", "govern"), os.path.join(ROOT, "src", "shell", "memory"),
          os.path.join(ROOT, "src", "adapter"), os.path.join(ROOT, "src")):
    if p not in sys.path:
        sys.path.insert(0, p)

import govern as GOV
import manifest as MANIFEST
from brain_llamacpp import LlamaCppBrain
from brain import PromptRequest


class _Brain:
    def __init__(self, inner):
        self.inner = inner
    def generate(self, text):
        return self.inner.generate(PromptRequest([{"role": "user", "content": text}]))


def marker_path(l2_db):
    """触发水位 sidecar（与 L2 同目录；只记 last_max_lesson_id）。"""
    return (l2_db or "") + ".induce.json"


def _read_marker(l2_db):
    try:
        return json.load(open(marker_path(l2_db), encoding="utf-8")).get("last_max_lesson_id", 0) or 0
    except Exception:
        return 0


def _write_marker(l2_db, max_id):
    try:
        json.dump({"last_max_lesson_id": max_id}, open(marker_path(l2_db), "w", encoding="utf-8"))
    except Exception:
        pass


def new_lesson_window(memory_db, since_id, limit=20):
    """取上次归纳之后新增的 VERIFIED lesson（id 倒序）；返回 (rows, max_id)。"""
    import sqlite3
    cx = sqlite3.connect(memory_db)
    try:
        rows = cx.execute("SELECT id, text FROM facts WHERE kind = 'lesson' AND verdict = 'VERIFIED'"
                          " AND id > ? ORDER BY id DESC LIMIT ?", (since_id, limit)).fetchall()
        mx = cx.execute("SELECT COALESCE(MAX(id), 0) FROM facts WHERE kind = 'lesson'").fetchone()[0]
        return rows, mx
    except Exception:
        return [], 0
    finally:
        cx.close()


def maybe_auto_induce(memory_db, l2_db, brain_text, every=3, task_kind=None):
    """触发式归纳：新增 lesson>=every 跑一次 induce；无论成败都推进水位（尝试本身有成本，不空转）。
    返回 (ran: bool, result or None)。"""
    if not memory_db or not l2_db:
        return False, None
    since = _read_marker(l2_db)
    rows, mx = new_lesson_window(memory_db, since)
    if len(rows) < every:
        return False, None
    res = GOV.induce(memory_db, l2_db, brain_text, task_kind=task_kind)
    _write_marker(l2_db, mx)
    return True, res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db-l3", required=True)
    ap.add_argument("--db-l2", required=True)
    ap.add_argument("--task-kind", default=None)
    ap.add_argument("--min-episodes", type=int, default=3)
    ap.add_argument("--brain", default=None)
    args = ap.parse_args()
    registry, current = MANIFEST.load_registry(os.path.join(ROOT, "config", "brains.yaml"))
    brain = LlamaCppBrain(registry[args.brain or current])
    if not brain.alive():
        print("brain 未运行，拒跑")
        return 2
    res = GOV.induce(args.db_l3, args.db_l2, _Brain(brain), task_kind=args.task_kind, min_episodes=args.min_episodes)
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0 if res else 1


if __name__ == "__main__":
    sys.exit(main())
