# -*- coding: utf-8 -*-
"""SessionStart 钩子：会话开始时自动把项目记忆注入上下文（模型无需主动检索）。

契约（dsh-hooks-claude-code）：stdin 收 JSON payload，stdout 打印
{"hookSpecificOutput":{"hookEventName":"SessionStart","additionalContext":"..."}}
退出码 0；输出上限约 2.5KB，避免撑大前缀。
"""
import io
import json
import os
import sqlite3
import sys
import time

DB = os.environ.get("BENDIAI_MEMORY_DB") or "C:/scratch/cni-x-proto/memory/prod-l3.db"
MAX_CHARS = int(os.environ.get("BENDIAI_CONTEXT_MAX_CHARS", "2500"))


def norm(p):
    p = (p or "").strip().replace("\\", "/").rstrip("/")
    if len(p) > 1 and p[1] == ":":
        p = p[0].lower() + p[1:]
    return ("proj:" + p) if p else ""


def when(ts):
    try:
        return time.strftime("%m-%d %H:%M", time.localtime(ts))
    except Exception:
        return "?"


def fetch(project, limit, kinds=None):
    rows = []
    try:
        cx = sqlite3.connect(DB)
        sql = "SELECT kind, text, created_at FROM facts WHERE task_id=?"
        args = [project]
        if kinds:
            sql += " AND kind IN (%s)" % ",".join("?" * len(kinds))
            args += list(kinds)
        sql += " ORDER BY created_at DESC LIMIT ?"
        args.append(limit)
        rows = cx.execute(sql, args).fetchall()
        cx.close()
    except Exception:
        pass
    return rows


def main():
    payload = {}
    try:
        raw = sys.stdin.read()
        if raw.strip():
            payload = json.loads(raw)
    except Exception:
        payload = {}
    cwd = payload.get("cwd") or os.environ.get("CLAUDE_PROJECT_DIR") or os.getcwd()
    project = norm(cwd)
    parts = []
    # 1) 本项目最近的决定/改动/教训（最相关）
    mine = fetch(project, 8, kinds=("decision", "change", "lesson"))
    if mine:
        parts.append("【本项目记忆 %s 最近 %d 条】" % (cwd, len(mine)))
        for k, t, ts in mine:
            parts.append("- [%s] %s %s" % (when(ts), k, " ".join((t or "").split())[:150]))
    # 2) 全库最近改动（跨项目，提示"别的项目刚做了什么"）
    try:
        cx = sqlite3.connect(DB)
        others = cx.execute(
            "SELECT kind, text, created_at, task_id FROM facts WHERE kind IN ('change','decision')"
            " AND task_id<>? ORDER BY created_at DESC LIMIT 5", (project,)).fetchall()
        cx.close()
    except Exception:
        others = []
    if others:
        parts.append("")
        parts.append("【其他项目最近改动】")
        for k, t, ts, task in others:
            tag = (task or "")[5:] if (task or "").startswith("proj:") else (task or "?")
            parts.append("- [%s] %s %s（%s）" % (when(ts), k, " ".join((t or "").split())[:110], tag))
    if not parts:
        text = "（bendiAI 记忆库暂无本项目记录；用 memory_add 记下决定与改动，下次会话会自动带出来）"
    else:
        text = ("bendiAI 长期记忆（自动注入，供参考，不必重复确认）：" + chr(10) + chr(10)
                + chr(10).join(parts))
    text = text[:MAX_CHARS]
    sys.stdout.write(json.dumps({"hookSpecificOutput": {
        "hookEventName": "SessionStart", "additionalContext": text}}, ensure_ascii=False))
    sys.stdout.flush()
    return 0


if __name__ == "__main__":
    try:
        sys.stdin.reconfigure(encoding="utf-8", errors="replace")
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    raise SystemExit(main())
