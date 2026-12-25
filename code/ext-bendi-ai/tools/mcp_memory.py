# -*- coding: utf-8 -*-
"""bendiAI 经验记忆 MCP 服务器（stdio，标准 JSON-RPC 2.0）。

用途：把 bendiAI 的 L2 图式 / L3 事实记忆作为工具挂给现成的 agent（DeepSeek Harness），
而不是自己手搓 agent 循环。工具名会被 Harness 命名空间化为 mcp__<serverName>__<tool>。

协议：stdio + 换行分隔 JSON（MCP 标准）。支持 initialize / tools/list / tools/call / ping。
"""
import io
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for _p in (os.path.join(ROOT, "src", "shell", "memory"), os.path.join(ROOT, "src", "shell")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

try:  # MCP 走 UTF-8：必须固定，否则宿主（Harness）读到的中文会乱码
    sys.stdin.reconfigure(encoding="utf-8", errors="replace")
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

LEGACY_DB = "C:/scratch/cni-x-proto/memory/prod-l3.db"  # 旧项目积累的真实经验库（1034 条）


def _default_db():
    local = os.path.join(ROOT, "memory", "experience.db")
    if os.path.isfile(LEGACY_DB):
        return LEGACY_DB
    return local


DB = os.environ.get("BENDIAI_MEMORY_DB") or _default_db()
PROTOCOL = "2026-07-28"
SERVER_INFO = {"name": "bendiai-memory", "version": "1.0.0"}
INSTRUCTIONS = (
    "bendiAI 经验记忆（低成本，随手用）：" + chr(10) +
    "1) 接到非平凡任务（改代码/改配置/查项目/排查问题）时，先 memory_brief(project=当前项目绝对路径) 看这个项目以前做过什么、什么时候改的；" + chr(10) +
    "2) 动手前若涉及历史决定、约定、踩过的坑，用 memory_recall(query, project=当前项目路径) 查；" + chr(10) +
    "3) 做出决定、改了东西、踩了坑之后，用 memory_add(text, kind, project=当前项目路径) 记一条（一句话：背景→结论/做法）；" + chr(10) +
    "4) 不确定该不该查就直接查，调用很便宜；不要凭记忆猜历史。" + chr(10) +
    "只记真正值得复用的要点，不要把流水账写进去。"
)


def _ensure_db():
    os.makedirs(os.path.dirname(DB), exist_ok=True)
    return DB


def _query_tokens(q):
    """查询切词：ASCII 词＋中文双字（中文 FTS 分词不可靠，自己切更稳）。"""
    import re as _re
    toks = [w.lower() for w in _re.findall(r"[A-Za-z_][A-Za-z0-9_]{1,}", q or "")]
    for run in _re.findall(r"[\u4e00-\u9fff]+", q or ""):
        if len(run) <= 3:
            toks.append(run)
        toks += [run[i:i + 2] for i in range(max(1, len(run) - 1))]
    out = []
    for t in toks:
        if t and t not in out:
            out.append(t)
    return out


LAST_PROJECT_FILE = os.path.join(ROOT, "memory", "last_project.txt")


def _remember_project(tag):
    try:
        os.makedirs(os.path.dirname(LAST_PROJECT_FILE), exist_ok=True)
        with io.open(LAST_PROJECT_FILE, "w", encoding="utf-8") as f:
            f.write(tag)
    except Exception:
        pass


def _last_project():
    try:
        with io.open(LAST_PROJECT_FILE, encoding="utf-8") as f:
            return f.read().strip()
    except Exception:
        return ""


def _norm_project(p):
    """项目标签：绝对路径归一（统一正斜杠、小写盘符），存进 task_id。"""
    p = (p or "").strip().replace("\\", "/").rstrip("/")
    if len(p) > 1 and p[1] == ":":
        p = p[0].lower() + p[1:]
    return ("proj:" + p) if p else ""


def _resolve_project(p):
    """project 省略时回退到最近使用的项目（并记住这次传的）。"""
    tag = _norm_project(p)
    if tag:
        _remember_project(tag)
        return tag
    return _last_project()


def _scan_facts(db, limit=3000):
    """直接读事实表（kind/text/verdict/task_id），供关键词打分与项目过滤用。"""
    import sqlite3
    rows = []
    try:
        cx = sqlite3.connect(db)
        cur = cx.cursor()
        for t in ("facts", "l3_facts"):
            try:
                rows = cur.execute("SELECT kind, text, verdict, task_id FROM %s ORDER BY rowid DESC LIMIT %d" % (t, limit)).fetchall()
                break
            except Exception:
                continue
        cx.close()
    except Exception:
        pass
    return rows


MAX_OUT_CHARS = int(os.environ.get("BENDIAI_MEM_MAX_CHARS", "4000"))  # 检索/简报输出上限（防上下文被记忆撑爆）


def _fmt_rows(scored, limit=5, per_line=300):
    out = []
    used = 0
    for row in scored[:limit]:
        score, kind, txt, verdict, task = row
        tag = ""
        if task and task.startswith("proj:"):
            tag = "{%s}" % task[5:]
        line = "- [%s|%.2f]%s %s" % (kind or "fact", score, tag, " ".join((txt or "").split())[:per_line])
        if used + len(line) > MAX_OUT_CHARS:
            out.append("…（输出已达上限 %d 字，可用 query 缩小范围或加 top_k 精确查询）" % MAX_OUT_CHARS)
            break
        out.append(line)
        used += len(line)
    return out


def _score(rows, toks):
    import math
    df = {}
    for t in toks:
        df[t] = sum(1 for _k, txt, _v, _t in rows if t in (txt or "").lower()) or 0
    scored = []
    for k, txt, v, task in rows:
        low = (txt or "").lower()
        s = 0.0
        for t in toks:
            if t in low:
                s += 1.0 / math.log(2.0 + df.get(t, 0))
        if s > 0:
            if (k or "") == "episode" and len(txt or "") > 1200:
                s *= 0.6  # 超长会话档案降权，让精确事实优先
            scored.append((s, k, txt, v, task))
    scored.sort(key=lambda x: -x[0])
    return scored


def _tool_recall(args):
    a = args or {}
    q = (a.get("query") or "").strip()
    top_k = int(a.get("top_k") or 5)
    project = _resolve_project(a.get("project"))
    if not q:
        return "缺少 query"
    db = _ensure_db()
    rows = _scan_facts(db)
    if not rows:
        return "（记忆库为空或无法读取）"
    toks = _query_tokens(q)
    if not toks:
        return "（查询太短，换点关键词）"
    scored = _score(rows, toks)
    if not scored:
        return "（没找到相关经验：%s）" % "、".join(toks[:6])
    proj_hits, other_hits = [], []
    for s in scored:
        task = s[4] or ""
        if project and task == project:
            proj_hits.append(s)
        else:
            other_hits.append(s)
    parts = []
    if proj_hits:
        parts.append("【本项目】" + chr(10) + chr(10).join(_fmt_rows(proj_hits, top_k)))
    if other_hits:
        parts.append("【通用/其他项目】" + chr(10) + chr(10).join(_fmt_rows(other_hits, max(1, top_k - len(proj_hits)))))
    return "命中 %d 条（库内共 %d 条）：" % (len(scored), len(rows)) + chr(10) + chr(10) + (chr(10) + chr(10)).join(parts)


def _tool_brief(args):
    """项目简报：这个项目以前做过什么、什么时候改的（按时间倒序）。"""
    import time
    a = args or {}
    project = _resolve_project(a.get("project"))
    limit = int(a.get("limit") or 12)
    if not project:
        return "缺少 project（传当前项目绝对路径）"
    db = _ensure_db()
    import sqlite3
    rows = []
    try:
        cx = sqlite3.connect(db)
        rows = cx.execute(
            "SELECT kind, text, created_at FROM facts WHERE task_id=? ORDER BY created_at DESC LIMIT ?",
            (project, limit)).fetchall()
        total = cx.execute("SELECT COUNT(*) FROM facts WHERE task_id=?", (project,)).fetchone()[0]
        cx.close()
    except Exception as e:
        return "读取项目记忆失败：%s" % str(e)[:200]
    if not rows:
        return "本项目暂无记忆（%s）。干活过程中用 memory_add 记下决定与改动，之后就能自动捞回来。" % project[5:]
    lines = []
    used = 0
    for kind, text, ts in rows:
        try:
            when = time.strftime("%Y-%m-%d %H:%M", time.localtime(ts))
        except Exception:
            when = "?"
        line = "- [%s] %s %s" % (when, kind or "fact", " ".join((text or "").split())[:260])
        if used + len(line) > MAX_OUT_CHARS:
            lines.append("…（简报已达输出上限 %d 字；需要细节用 memory_recall 精确查，或用 memory_timeline 翻更早）" % MAX_OUT_CHARS)
            break
        lines.append(line)
        used += len(line)
    return "项目 %s 共 %d 条记忆，最近 %d 条：" % (project[5:], total, len(lines)) + chr(10) + chr(10).join(lines)


def _tool_add(args):
    import l3_store
    a = args or {}
    text = (a.get("text") or "").strip()
    if not text:
        return "缺少 text"
    kind = a.get("kind") or "lesson"
    db = _ensure_db()
    task_id = a.get("task_id") or _resolve_project(a.get("project")) or "mcp"
    when = a.get("when")  # 可选：补记历史（如 "2026-10-03"），存进正文便于时间线阅读
    if when and not text.startswith("["):
        text = "[%s] %s" % (when, text)
    try:
        fid = l3_store.add_fact(db, kind, text, verdict=a.get("verdict") or "VERIFIED",
                                task_id=task_id)
        return "已记住（kind=%s, project=%s, id=%s）：%s" % (kind, task_id, fid, text[:200])
    except Exception as e:
        return "写入失败：%s" % str(e)[:200]


def _tool_schemas(args):
    import l2_schema
    db = _ensure_db()
    try:
        rows = l2_schema.top_schemas(db, task_kind=(args or {}).get("task_kind"), limit=10)
    except Exception as e:
        return "读取图式失败：%s" % str(e)[:200]
    if not rows:
        return "（暂无已激活图式）"
    out = []
    for r in rows:
        if isinstance(r, dict):
            out.append("- %s：%s" % (r.get("title"), str(r.get("body"))[:300]))
        else:
            out.append("- %s" % str(r)[:300])
    return chr(10).join(out)


def _tool_stats(args):
    import sqlite3
    db = _ensure_db()
    try:
        cx = sqlite3.connect(db)
        cur = cx.cursor()
        res = {}
        for table in ("l3_facts", "facts", "l2_schemas", "lessons"):
            try:
                res[table] = cur.execute("SELECT COUNT(*) FROM %s" % table).fetchone()[0]
            except Exception:
                pass
        cx.close()
        return "记忆库 %s：%s" % (db, json.dumps(res, ensure_ascii=False))
    except Exception as e:
        return "统计失败：%s" % str(e)[:200]


def _tool_timeline(args):
    import l3_store
    db = _ensure_db()
    try:
        rows = l3_store.timeline(db, limit=int((args or {}).get("limit") or 10)) or []
    except Exception as e:
        return "读取时间线失败：%s" % str(e)[:200]
    return chr(10).join("- %s" % str(r)[:300] for r in rows) or "（空）"


TOOLS = [
    {"name": "memory_brief",
     "description": "项目简报：这个项目以前做过什么、什么时候改的。开工（改代码/改配置/排查）前先调用，用来接上被上下文丢掉的细节；project 省略则用最近用过的项目",
     "inputSchema": {"type": "object", "properties": {
         "project": {"type": "string", "description": "项目绝对路径，如 C:/bendiAI"},
         "limit": {"type": "integer", "description": "返回条数，默认 12"}},
         "required": ["project"]}},
    {"name": "memory_recall",
     "description": "检索经验记忆：过去验证过的做法与失败教训。动手前涉及历史决定/约定/坑时调用，或不确定时直接调用（很便宜）",
     "inputSchema": {"type": "object", "properties": {
         "query": {"type": "string", "description": "当前任务或问题的描述"},
         "top_k": {"type": "integer", "description": "返回条数，默认 5"},
         "project": {"type": "string", "description": "当前项目绝对路径（用于优先本项目记忆）"}},
         "required": ["query"]}},
    {"name": "memory_add",
     "description": "把一条经验/教训/决定写进记忆（做出决定、改了东西、踩了坑之后立刻记录；越用越准）",
     "inputSchema": {"type": "object", "properties": {
         "text": {"type": "string", "description": "经验内容（一句话说清：什么情况→怎么做→结果）"},
         "kind": {"type": "string", "description": "lesson/fact/change/decision，默认 lesson"},
         "project": {"type": "string", "description": "项目绝对路径（强烈建议带上，之后按项目检索）"},
         "task_id": {"type": "string", "description": "关联任务标识（可选）"}},
         "required": ["text"]}},
    {"name": "memory_schemas",
     "description": "列出已激活的 L2 图式（可复用的做事套路）",
     "inputSchema": {"type": "object", "properties": {"task_kind": {"type": "string"}}}},
    {"name": "memory_stats",
     "description": "记忆库规模统计（事实/图式条数）",
     "inputSchema": {"type": "object", "properties": {}}},
    {"name": "memory_timeline",
     "description": "最近写入的记忆时间线",
     "inputSchema": {"type": "object", "properties": {"limit": {"type": "integer"}}}},
]

HANDLERS = {"memory_brief": _tool_brief, "memory_recall": _tool_recall, "memory_add": _tool_add,
            "memory_schemas": _tool_schemas, "memory_stats": _tool_stats,
            "memory_timeline": _tool_timeline}


CALL_LOG = os.path.join(ROOT, "reports", "mcp_calls.log")


def _log_call(tool, args, result_head):
    """记录每次工具调用：用于验证"干活时模型是否真的自己来查"。"""
    try:
        os.makedirs(os.path.dirname(CALL_LOG), exist_ok=True)
        import datetime
        with io.open(CALL_LOG, "a", encoding="utf-8") as f:
            f.write(json.dumps({"at": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                                "tool": tool,
                                "args": {k: (str(v)[:100] if k != "text" else str(v)[:60]) for k, v in (args or {}).items()},
                                "result_head": (result_head or "")[:120]}, ensure_ascii=False) + chr(10))
    except Exception:
        pass


def _send(obj):
    sys.stdout.write(json.dumps(obj, ensure_ascii=False) + chr(10))
    sys.stdout.flush()


def _result(mid, result):
    _send({"jsonrpc": "2.0", "id": mid, "result": result})


def _error(mid, code, message):
    _send({"jsonrpc": "2.0", "id": mid, "error": {"code": code, "message": message}})


def handle(msg):
    method = msg.get("method")
    mid = msg.get("id")
    params = msg.get("params") or {}
    if method == "initialize":
        client_pv = (params.get("protocolVersion") or PROTOCOL)
        _result(mid, {"protocolVersion": client_pv if client_pv else PROTOCOL,
                      "capabilities": {"tools": {}},
                      "serverInfo": SERVER_INFO,
                      "instructions": INSTRUCTIONS})
        return
    if method in ("notifications/initialized", "initialized", "notifications/cancelled"):
        return
    if method == "ping":
        _result(mid, {})
        return
    if method == "tools/list":
        _result(mid, {"tools": TOOLS})
        return
    if method == "tools/call":
        name = params.get("name")
        args = params.get("arguments") or {}
        fn = HANDLERS.get(name)
        if fn is None:
            _error(mid, -32602, "未知工具：%s" % name)
            return
        try:
            text = fn(args)
        except Exception as e:
            text = "工具执行异常：%s" % str(e)[:200]
        _log_call(name, args, text)
        _result(mid, {"content": [{"type": "text", "text": text}], "isError": False})
        return
    if method in ("resources/list", "prompts/list"):
        _result(mid, {"resources": []} if "resources" in method else {"prompts": []})
        return
    if mid is not None:
        _error(mid, -32601, "不支持的方法：%s" % method)


def main():
    _ensure_db()
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except Exception:
            continue
        try:
            handle(msg)
        except Exception as e:
            if msg.get("id") is not None:
                _error(msg.get("id"), -32603, str(e)[:200])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
