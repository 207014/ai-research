# -*- coding: utf-8 -*-
"""L2 图式层（D3 §2/§6）：抽象规则 + Beta 置信度。
红线（T11）：精确事实永不进 L2——本模块只存抽象文本，调用方负责。
"""
import os
import sqlite3
import time

GATE_THRESHOLD = 0.5  # S9-v1 默认门控线（D3 未编号，调用方可覆盖）

_SCHEMA = """
CREATE TABLE IF NOT EXISTS schemas (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  title TEXT NOT NULL,
  body TEXT NOT NULL,
  task_kind TEXT,
  success INTEGER NOT NULL DEFAULT 0,
  fail INTEGER NOT NULL DEFAULT 0,
  updated_at REAL NOT NULL,
  status TEXT NOT NULL DEFAULT 'candidate',
  status_note TEXT NOT NULL DEFAULT '',
  trials INTEGER NOT NULL DEFAULT 0
);
"""


def _connect(db_path):
    parent = os.path.dirname(os.path.abspath(db_path))
    if parent and not os.path.isdir(parent):
        os.makedirs(parent, exist_ok=True)
    cx = sqlite3.connect(db_path)
    cx.executescript(_SCHEMA)
    cols = [r[1] for r in cx.execute("PRAGMA table_info(schemas)").fetchall()]
    if "status" not in cols:
        cx.execute("ALTER TABLE schemas ADD COLUMN status TEXT NOT NULL DEFAULT 'candidate'")
        cx.execute("ALTER TABLE schemas ADD COLUMN status_note TEXT NOT NULL DEFAULT ''")
        cx.execute("UPDATE schemas SET status='active'")
        cx.commit()
    if "trials" not in [r[1] for r in cx.execute("PRAGMA table_info(schemas)").fetchall()]:
        cx.execute("ALTER TABLE schemas ADD COLUMN trials INTEGER NOT NULL DEFAULT 0")
        cx.commit()
    return cx


def confidence(success, fail):
    return (success + 1) / (success + fail + 2)


def add_schema(db_path, title, body, task_kind=None, status="candidate"):
    if not isinstance(title, str) or not title.strip():
        raise ValueError("title 不能为空")
    if not isinstance(body, str) or not body.strip():
        raise ValueError("body 不能为空（抽象，不是原文摘抄）")
    cx = _connect(db_path)
    try:
        if status not in ("candidate", "active", "rolled-back"):
            raise ValueError("非法 status: " + str(status))
        cur = cx.execute(
            "INSERT INTO schemas (title, body, task_kind, success, fail, updated_at, status)"
            " VALUES (?,?,?,?,?,?,?)",
            (title.strip(), body.strip(), task_kind, 0, 0, time.time(), status))
        cx.commit()
        return cur.lastrowid
    finally:
        cx.close()


def record_outcome(db_path, schema_id, ok):
    cx = _connect(db_path)
    try:
        row = cx.execute("SELECT success, fail FROM schemas WHERE id = ?", (schema_id,)).fetchone()
        if row is None:
            raise KeyError("无此图式: " + str(schema_id))
        s, f = row
        if ok:
            s += 1
        else:
            f += 1
        cx.execute("UPDATE schemas SET success = ?, fail = ?, updated_at = ? WHERE id = ?",
                   (s, f, time.time(), schema_id))
        cx.commit()
        return confidence(s, f)
    finally:
        cx.close()


def get_schema(db_path, schema_id):
    cx = _connect(db_path)
    try:
        cx.row_factory = sqlite3.Row
        row = cx.execute("SELECT * FROM schemas WHERE id = ?", (schema_id,)).fetchone()
        if row is None:
            return None
        d = dict(row)
        d["confidence"] = confidence(d["success"], d["fail"])
        return d
    finally:
        cx.close()


STATUSES = ("candidate", "active", "rolled-back")


def set_status(db_path, schema_id, status, note=""):
    """状态迁移（晋升/回滚唯一入口）；未知 id 抛 KeyError，历史永存。"""
    if status not in STATUSES:
        raise ValueError("非法 status: " + str(status))
    cx = _connect(db_path)
    try:
        row = cx.execute("SELECT id FROM schemas WHERE id = ?", (schema_id,)).fetchone()
        if row is None:
            raise KeyError("无此图式: " + str(schema_id))
        cx.execute("UPDATE schemas SET status = ?, status_note = ?, updated_at = ? WHERE id = ?",
                   (status, (note or "")[:200], time.time(), schema_id))
        cx.commit()
    finally:
        cx.close()
    return status


def bump_trials(db_path, schema_id, n=1):
    """试用计数＋1（反馈环用；未知 id 抛 KeyError）。返回新值。"""
    cx = _connect(db_path)
    try:
        row = cx.execute("SELECT trials FROM schemas WHERE id = ?", (schema_id,)).fetchone()
        if row is None:
            raise KeyError("无此图式: " + str(schema_id))
        v = (row[0] or 0) + n
        cx.execute("UPDATE schemas SET trials = ?, updated_at = ? WHERE id = ?",
                   (v, time.time(), schema_id))
        cx.commit()
        return v
    finally:
        cx.close()


def top_schemas(db_path, task_kind=None, limit=10, status="active"):
    cx = _connect(db_path)
    try:
        cx.row_factory = sqlite3.Row
        if status is not None and status not in STATUSES:
            raise ValueError("非法 status: " + str(status))
        q = "SELECT * FROM schemas"
        args = []
        conds = []
        if task_kind is not None:
            conds.append("task_kind = ?")
            args.append(task_kind)
        if status is not None:
            conds.append("status = ?")
            args.append(status)
        if conds:
            q += " WHERE " + " AND ".join(conds)
        rows = cx.execute(q, args).fetchall()
        ds = [dict(r) for r in rows]
        for d in ds:
            d["confidence"] = confidence(d["success"], d["fail"])
        ds.sort(key=lambda d: (-d["confidence"], d["id"]))
        return ds[:limit]
    finally:
        cx.close()


def gate(schema_or_conf, threshold=GATE_THRESHOLD):
    c = schema_or_conf.get("confidence", 0) if isinstance(schema_or_conf, dict) else float(schema_or_conf)
    return c >= threshold
