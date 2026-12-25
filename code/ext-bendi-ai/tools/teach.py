# -*- coding: utf-8 -*-
"""教师流程（唯一实现）：FAILED 现场 → 英文教训（≤150 词，800 字硬截）。
只在调用方显式要求时跑；教训 verdict=VERIFIED＋task_id=teacher-<brain>，靠现有 [unverified] 标记保诚实（无账本记录即未复验）。
"""
import json
import os
import sys
import time

TEACH_MAX_CHARS = 800

TEACH_PROMPT =(
    "Output ONLY the lesson paragraph (one paragraph, at most 150 words, plain ASCII English, no preamble, no analysis, no step-by-step). "
    "State the trap and the exact correct shape (copy-verbatim snippet allowed inline). "
    "Task:{task}" + chr(10) + "Failed code:{code}" + chr(10) + "Error:{error}" + chr(10)
)


def build_prompt(task_text, code, error):
    return TEACH_PROMPT.format(task=(task_text or "")[:1500], code=(code or "")[:2000],
                               error=(error or "")[:800])


def clean_lesson(text):
    """截断＋ASCII 化（教训进 L3 注入链的格式纪律；超长截断不断词 coop）。"""
    s = "".join(c if ord(c) < 128 else " " for c in (text or ""))
    s = " ".join(s.split())
    if len(s) <= TEACH_MAX_CHARS:
        return s
    cut = s[:TEACH_MAX_CHARS].rsplit(" ", 1)[0]
    return cut if cut else s[:TEACH_MAX_CHARS]


def teach(task_text, code, error, brain):
    """调一次 teacher brain；返回 {lesson, usage}（usage 可能是 None）。"""
    from brain import PromptRequest
    res = brain.generate(PromptRequest([{"role": "user", "content": build_prompt(task_text, code, error)}]))
    return {"lesson": clean_lesson(getattr(res, "text", "") or ""),
            "usage": getattr(res, "usage_tokens", None)}


FUSE_STRIKES = 5  # 熔断线：初值（待复核）
FUSE_MIN_SHOWN = 3  # 曝光下限：初值（没被捞出来过的不算失败）


def fuse_tripped(memory_db, strikes=FUSE_STRIKES, min_shown=FUSE_MIN_SHOWN):
    """熔断判定（唯一实现）：教师 lesson 里 shown>=下限且 adopted==0 的记 strike，满线即停。
    成功的不计数；库无 sidecar 表/无教师 lesson 直接返回 False（证据不足不停）。"""
    import sqlite3
    try:
        cx = sqlite3.connect(memory_db)
    except Exception:
        return False
    try:
        cols = [r[1] for r in cx.execute("PRAGMA table_info(fact_use)").fetchall()]
        if "adopted" not in cols:
            return False
        rows = cx.execute("SELECT f.id FROM facts f LEFT JOIN fact_use u ON u.fact_id = f.id"
                          " WHERE f.kind = 'lesson' AND f.task_id LIKE 'teacher-%'"
                          " AND COALESCE(u.shown, 0) >= ? AND COALESCE(u.adopted, 0) = 0"
                          " ORDER BY f.id DESC LIMIT ?", (min_shown, strikes)).fetchall()
        return len(rows) >= strikes
    except Exception:
        return False
    finally:
        try:
            cx.close()
        except Exception:
            pass


def log_usage(ledger_path, record):
    """用量双报之落盘 half：<ledger>.teacher.jsonl 追加一行（失败不抛）。"""
    if not ledger_path:
        return False
    try:
        with open(str(ledger_path) + ".teacher.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + chr(10))
        return True
    except Exception:
        return False


def maybe_teach(task_text, code, error, brain, memory_db, brain_name, ledger_path=None, src_task=""):
    """FAILED 终局钩子（do_task 调用）：teach→入库→用量双报。返回 (fact_id|None, usage|None)。"""
    taught = teach(task_text, code, error, brain)
    lesson = taught.get("lesson") or ""
    if not lesson:
        return None, taught.get("usage")
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src", "shell", "memory"))
    import l3_store
    tag = "teacher-" + (brain_name or "?") + (":" + src_task if src_task else "")
    fid = l3_store.add_fact(memory_db, "lesson", lesson, verdict="VERIFIED",
                            task_id=tag)
    usage = taught.get("usage") or {}
    rec = {"task_id": "teacher-call", "model": brain_name, "at": time.time(), "src_task": src_task or None,
           "prompt_tokens": usage.get("prompt_tokens"), "completion_tokens": usage.get("completion_tokens")}
    log_usage(ledger_path, rec)
    return fid, taught.get("usage")
