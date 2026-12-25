# -*- coding: utf-8 -*-
"""轨迹池（SQLite，只追加不改不删）+ 指纹校验 + 闸3 结算（D2 §4/§7）。
结算=追加 settlement 行，永不 UPDATE 原记录（历史不可改写）。
"""
import os
import sqlite3
import time

from gate import validate_record, MissingFingerprintError, UNRESOLVED

_SCHEMA = """
CREATE TABLE IF NOT EXISTS records (
  record_id TEXT PRIMARY KEY,
  task_id TEXT NOT NULL,
  object_fingerprint TEXT NOT NULL,
  gate INTEGER NOT NULL,
  verdict TEXT NOT NULL,
  raw_output TEXT,
  prediction TEXT,
  created_at REAL NOT NULL,
  settled_at REAL,
  producer TEXT,
  candidate_id TEXT
);
CREATE TABLE IF NOT EXISTS settlements (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  record_id TEXT NOT NULL,
  verdict TEXT NOT NULL,
  evidence TEXT,
  object_fingerprint TEXT,
  reason TEXT,
  settled_at REAL NOT NULL
);
"""


def _connect(db_path):
    parent = os.path.dirname(os.path.abspath(db_path))
    if parent and not os.path.isdir(parent):
        os.makedirs(parent, exist_ok=True)
    cx = sqlite3.connect(db_path)
    cx.executescript(_SCHEMA)
    return cx


def append_record(db_path, rec):
    validate_record(rec)
    cx = _connect(db_path)
    try:
        cx.execute(
            "INSERT INTO records (record_id, task_id, object_fingerprint, gate,"
            " verdict, raw_output, prediction, created_at, settled_at, producer, candidate_id)"
            " VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            (rec["record_id"], rec["task_id"], rec["object_fingerprint"], rec["gate"],
             rec["verdict"], rec.get("raw_output", ""), rec.get("prediction"),
             rec["created_at"], rec.get("settled_at"), rec.get("producer", ""),
             rec.get("candidate_id")))
        cx.commit()
    finally:
        cx.close()
    return rec["record_id"]


def get_record(db_path, record_id):
    cx = _connect(db_path)
    try:
        cx.row_factory = sqlite3.Row
        row = cx.execute("SELECT * FROM records WHERE record_id = ?", (record_id,)).fetchone()
        return dict(row) if row else None
    finally:
        cx.close()


def list_by_task(db_path, task_id):
    cx = _connect(db_path)
    try:
        cx.row_factory = sqlite3.Row
        rows = cx.execute("SELECT * FROM records WHERE task_id = ? ORDER BY created_at", (task_id,)).fetchall()
        return [dict(r) for r in rows]
    finally:
        cx.close()


def settle(db_path, record_id, verdict, evidence="", object_fingerprint=None):
    """闸3 结算。object_fingerprint 与记录不符 → 强制 UNRESOLVED（拒收过期判定）。"""
    rec = get_record(db_path, record_id)
    if rec is None:
        raise KeyError("无此记录: " + str(record_id))
    reason = ""
    if object_fingerprint is not None and object_fingerprint != rec["object_fingerprint"]:
        verdict = UNRESOLVED
        reason = "指纹不匹配（内容已变，旧判定过期）"
    cx = _connect(db_path)
    try:
        cur = cx.execute(
            "INSERT INTO settlements (record_id, verdict, evidence, object_fingerprint, reason, settled_at)"
            " VALUES (?,?,?,?,?,?)",
            (record_id, verdict, evidence, object_fingerprint, reason, time.time()))
        cx.commit()
        return verdict, cur.lastrowid
    finally:
        cx.close()


def settlements_of(db_path, record_id):
    cx = _connect(db_path)
    try:
        cx.row_factory = sqlite3.Row
        rows = cx.execute("SELECT * FROM settlements WHERE record_id = ? ORDER BY id", (record_id,)).fetchall()
        return [dict(r) for r in rows]
    finally:
        cx.close()



def _iso(ts):
    import datetime
    try:
        return datetime.datetime.fromtimestamp(float(ts or 0)).strftime("%Y-%m-%d %H:%M:%S")
    except Exception:
        return "?"


def timeline(db_path, since_ts=None, limit=50):
    """线性时间线（读口）：验证事件按时间正序；since_ts 过滤；ISO 可读时间。"""
    cx = _connect(db_path)
    try:
        cx.row_factory = sqlite3.Row
        q = "SELECT task_id, verdict, created_at, substr(raw_output, 1, 120) FROM records"
        args = []
        if since_ts is not None:
            q += " WHERE created_at >= ?"
            args.append(since_ts)
        q += " ORDER BY created_at ASC LIMIT ?"
        args.append(limit)
        return [{"at": _iso(r[2]), "ts": r[2], "task_id": r[0], "verdict": r[1],
                "summary": (r[3] or "")[:120]} for r in cx.execute(q, args).fetchall()]
    finally:
        cx.close()