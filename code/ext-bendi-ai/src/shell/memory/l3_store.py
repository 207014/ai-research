# -*- coding: utf-8 -*-
"""L3 无损库（D3 §2 唯一实现）：精确事实原文存取，只追加不改不删。
召回：FTS5 BM25 为主 + LIKE 子串安全网（CJK/子串兜底；向量就位后复核）+ RRF k=60 融合。
"""
import os
import re
import sqlite3

RRF_K = 60

_SCHEMA = """
CREATE TABLE IF NOT EXISTS facts (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  kind TEXT NOT NULL,
  text TEXT NOT NULL,
  verdict TEXT NOT NULL DEFAULT 'VERIFIED',
  source_record_id TEXT,
  task_id TEXT,
  created_at REAL NOT NULL
);
CREATE VIRTUAL TABLE IF NOT EXISTS facts_fts USING fts5(text);
CREATE TRIGGER IF NOT EXISTS facts_ai AFTER INSERT ON facts BEGIN
  INSERT INTO facts_fts(rowid, text) VALUES (new.id, new.text);
END;
"""

_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+|[\u4e00-\u9fff]+", re.UNICODE)


_USE_SCHEMA = """
CREATE TABLE IF NOT EXISTS fact_use (
  fact_id INTEGER PRIMARY KEY,
  shown INTEGER NOT NULL DEFAULT 0,
  adopted INTEGER NOT NULL DEFAULT 0
);
"""


EDGE_JACCARD = 0.5  # 正文边阈值（初值：归一化防 boilerplate 团块；待生产复核，与 0.9 同批）
EDGE_TASK_LINK_CAP = 20  # 单条沉淀向前连边上限（确定性：id 倒序最新）
EXPAND_CAP = 2  # 扩散独立配额（不挤精确位）


_EDGE_SCHEMA = """
CREATE TABLE IF NOT EXISTS fact_edges (
  a_id INTEGER NOT NULL,
  b_id INTEGER NOT NULL,
  kind TEXT NOT NULL,
  PRIMARY KEY (a_id, b_id, kind)
);
"""


def _link_pair(cx, a, b, kind):
    if a and b and a != b:
        x, y = (a, b) if a < b else (b, a)
        cx.execute("INSERT OR IGNORE INTO fact_edges (a_id, b_id, kind) VALUES (?,?,?)", (x, y, kind))


def _link_task(cx, task_id, new_id, cap=EDGE_TASK_LINK_CAP):
    """沉淀增量建边：新事实与同 task 最新 N 条连 task 边（store 层维护，调用方不管）。"""
    if not task_id or not new_id:
        return 0
    rows = cx.execute("SELECT id FROM facts WHERE task_id = ? AND id != ? ORDER BY id DESC LIMIT ?", (task_id, new_id, cap)).fetchall()
    for (oid,) in rows:
        _link_pair(cx, new_id, oid, "task")
    return len(rows)


def build_edges(db_path):
    """全量建边（回填/审计用；n≤500 规模，超限调用方分批——此处注明不静默截断）。"""
    cx = _connect(db_path)
    try:
        cx.executescript(_EDGE_SCHEMA)
        cx.row_factory = sqlite3.Row
        rows = cx.execute("SELECT * FROM facts ORDER BY id").fetchall()
        n = 0
        for i in range(len(rows)):
            for j in range(i + 1, len(rows)):
                a, b = rows[i], rows[j]
                if a["task_id"] and a["task_id"] == b["task_id"]:
                    _link_pair(cx, a["id"], b["id"], "task"); n += 1
                if a["source_record_id"] and a["source_record_id"] == b["source_record_id"]:
                    _link_pair(cx, a["id"], b["id"], "source"); n += 1
                if abs(a["id"] - b["id"]) == 1:
                    _link_pair(cx, a["id"], b["id"], "adj"); n += 1
                ta = set(t.lower() for t in _TOKEN_RE.findall(a["text"] or "") if len(t) > 2)
                tb = set(t.lower() for t in _TOKEN_RE.findall(b["text"] or "") if len(t) > 2)
                if ta and tb and len(ta & tb) / len(ta | tb) >= EDGE_JACCARD:
                    _link_pair(cx, a["id"], b["id"], "jaccard"); n += 1
        cx.commit()
        return n
    finally:
        cx.close()


def list_texts(db_path, kind="lesson", verdict="VERIFIED", limit=20):
    """按 kind/verdict 取原文（归纳唯一读取口；倒序最新）。"""
    cx = _connect(db_path)
    try:
        cx.row_factory = sqlite3.Row
        rows = cx.execute("SELECT text FROM facts WHERE kind = ? AND verdict = ? ORDER BY id DESC LIMIT ?", (kind, verdict, limit)).fetchall()
        return [r["text"] for r in rows]
    finally:
        cx.close()


def expand(db_path, seed_ids, cap=EXPAND_CAP):
    """1 跳扩散：邻居去重，去 seed，去 FAILED；超 cap 按 id 截断（确定性）。返回 [fact dict]。"""
    seeds = [s for s in (seed_ids or []) if s]
    if not seeds:
        return []
    cx = _connect(db_path)
    try:
        cx.executescript(_EDGE_SCHEMA)
        cx.row_factory = sqlite3.Row
        got = {}
        for s in seeds:
            rows = cx.execute("SELECT a_id, b_id FROM fact_edges WHERE a_id = ? OR b_id = ?", (s, s)).fetchall()
            for r in rows:
                o = r["b_id"] if r["a_id"] == s else r["a_id"]
                if o not in seeds:
                    got[o] = True
        out = []
        for fid in sorted(got):
            row = cx.execute("SELECT * FROM facts WHERE id = ?", (fid,)).fetchone()
            if row and row["verdict"] != "FAILED":
                d = dict(row)
                d["score"] = 0.0
                d["fts_hit"] = False
                out.append(d)
                if len(out) >= cap:
                    break
        return out
    finally:
        cx.close()

def _record_shown(cx, fact_ids):
    """同连接内记 shown（recall 出口唯一调用处；facts 表不动）。"""
    for fid in fact_ids or []:
        cx.execute("INSERT INTO fact_use (fact_id, shown) VALUES (?, 1)"
                   " ON CONFLICT(fact_id) DO UPDATE SET shown = shown + 1",
                   (fid,))


def record_shown(db_path, fact_ids):
    """非 recall 调用方记 shown（公开 API；返回计数）。"""
    cx = _connect(db_path)
    try:
        ids = list(fact_ids or [])
        _record_shown(cx, ids)
        cx.commit()
        return len(ids)
    finally:
        cx.close()


def record_adopted(db_path, fact_ids):
    """VERIFIED 归因：采用过的 hint adopted+1（只奖不罚；公开 API）。"""
    cx = _connect(db_path)
    try:
        ids = list(fact_ids or [])
        for fid in ids:
            cx.execute("INSERT INTO fact_use (fact_id, shown, adopted) VALUES (?, 0, 1)"
                       " ON CONFLICT(fact_id) DO UPDATE SET adopted = adopted + 1",
                       (fid,))
        cx.commit()
        return len(ids)
    finally:
        cx.close()


def audit_unused(db_path, limit=50):
    """零 shown 事实（只报不删）：[(id, kind, head80)]。"""
    cx = _connect(db_path)
    try:
        rows = cx.execute("SELECT f.id, f.kind, substr(f.text, 1, 80) FROM facts f"
                          " LEFT JOIN fact_use u ON u.fact_id = f.id"
                          " WHERE COALESCE(u.shown, 0) = 0 ORDER BY f.id LIMIT ?",
                          (limit,)).fetchall()
        return [{"id": r[0], "kind": r[1], "head": r[2]} for r in rows]
    finally:
        cx.close()

def _connect(db_path):
    parent = os.path.dirname(os.path.abspath(db_path))
    if parent and not os.path.isdir(parent):
        os.makedirs(parent, exist_ok=True)
    cx = sqlite3.connect(db_path)
    cx.executescript(_SCHEMA)
    cx.executescript(_USE_SCHEMA)
    cx.executescript(_EDGE_SCHEMA)
    ucols = [r[1] for r in cx.execute("PRAGMA table_info(fact_use)").fetchall()]
    if "adopted" not in ucols:
        cx.execute("ALTER TABLE fact_use ADD COLUMN adopted INTEGER NOT NULL DEFAULT 0")
        cx.commit()
    return cx


def add_fact(db_path, kind, text, verdict="VERIFIED", source_record_id=None, task_id=None):
    import time
    if not isinstance(text, str) or not text.strip():
        raise ValueError("事实文本不能为空")
    if verdict not in ("VERIFIED", "FAILED"):
        raise ValueError("非法 verdict")
    if not kind or not isinstance(kind, str):
        raise ValueError("kind 不能为空")
    cx = _connect(db_path)
    try:
        cur = cx.execute(
            "INSERT INTO facts (kind, text, verdict, source_record_id, task_id, created_at)"
            " VALUES (?,?,?,?,?,?)",
            (kind, text, verdict, source_record_id, task_id, time.time()))
        _link_task(cx, task_id, cur.lastrowid)
        cx.commit()
        return cur.lastrowid
    finally:
        cx.close()


def exists_exact(db_path, text):
    """整句精确存在性检查（自动沉淀去重用；LIKE 转义 %, _, \\, 大小写敏感原文比对）。"""
    cx = _connect(db_path)
    try:
        esc = (text or "").replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
        row = cx.execute("SELECT id FROM facts WHERE text LIKE ? ESCAPE '\\'", (esc,)).fetchone()
        if row is None:
            return None
        cand = get_fact(db_path, row[0])
        return row[0] if cand is not None and cand["text"] == text else None
    finally:
        cx.close()


def find_by_header(db_path, header):
    """按原文前缀整批取回（结构化写回的去重键查询用；LIKE 转义，原文比对）。"""
    cx = _connect(db_path)
    try:
        esc = (header or "").replace(chr(92), chr(92) + chr(92)).replace("%", chr(92) + "%").replace("_", chr(92) + "_")
        rows = cx.execute("SELECT text FROM facts WHERE text LIKE ? ESCAPE " + chr(39) + chr(92) + chr(39), (esc + "%",)).fetchall()
        return [r[0] for r in rows]
    finally:
        cx.close()


def get_fact(db_path, fact_id):
    cx = _connect(db_path)
    try:
        cx.row_factory = sqlite3.Row
        row = cx.execute("SELECT * FROM facts WHERE id = ?", (fact_id,)).fetchone()
        return dict(row) if row else None
    finally:
        cx.close()


def token_jaccard(a, b):
    """文本相似度唯一实现（govern 合并与 _persist 近重共用）：词符集合 Jaccard，小写；双空=1.0，单空=0.0。"""
    sa = set(t.lower() for t in _TOKEN_RE.findall(a or ""))
    sb = set(t.lower() for t in _TOKEN_RE.findall(b or ""))
    if not sa and not sb:
        return 1.0
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


def _tokens(q):
    return _TOKEN_RE.findall(q or "")


def _fts_rows(db_path, match, limit):
    cx = _connect(db_path)
    try:
        return cx.execute(
            "SELECT rowid, text FROM facts_fts WHERE facts_fts MATCH ?"
            " ORDER BY rank LIMIT ?", (match, limit)).fetchall()
    except sqlite3.OperationalError:
        return []
    finally:
        cx.close()


def _like_rows(db_path, substr, limit):
    cx = _connect(db_path)
    try:
        return cx.execute(
            "SELECT id, text FROM facts WHERE text LIKE ? LIMIT ?",
            ("%" + substr + "%", limit)).fetchall()
    finally:
        cx.close()


_DF_CACHE = {}
LIKE_WEIGHT = 0.5


def _doc_freqs(db_path):
    """文档频率表（按 facts 行数缓存；L3 只增不改，行数即版本）。"""
    cx = _connect(db_path)
    try:
        n = cx.execute("SELECT COUNT(*) FROM facts").fetchone()[0]
    finally:
        cx.close()
    key = (os.path.abspath(db_path), n)
    hit = _DF_CACHE.get(key)
    if hit is not None:
        return hit
    cx = _connect(db_path)
    try:
        cx.row_factory = sqlite3.Row
        rows = cx.execute("SELECT text FROM facts").fetchall()
    finally:
        cx.close()
    df = {}
    for r in rows:
        for tok in set(t.lower() for t in _tokens(r["text"])):
            df[tok] = df.get(tok, 0) + 1
    _DF_CACHE.clear()
    _DF_CACHE[key] = (n, df)
    return n, df


def recall(db_path, queries, top_k=10, rrf_k=RRF_K):
    """IDF 加权召回（2026-10-02 定）：得分 = 命中词的 idf 之和。

    为什么不用 RRF：RRF 只看排名位置，把 function/task/api 这类高频词和
    emit_counter 这类专属词一视同仁，专属碎片被噪音淹没（gap 集实测 0/6）。
    IDF 让专属词自动浮上来（实测 6/6，且不需要改写）。
    LIKE 子串网只做兜底（CJK/整串命中），权重减半。
    长度归一（2026-10-04 定）：终分 = 原始分 / sqrt(事实词数)，cosine 式，无参数。
    原因：长任务文本靠词数堆总量，系统性淹没短小陷阱教训（tz 轮证据）；归一后比的是"单位密度"，不是"总吨位"。
    """
    if isinstance(queries, str):
        queries = [queries]
    n_docs, df = _doc_freqs(db_path)

    def idf(tok):
        import math
        return math.log((n_docs + 1) / (df.get(tok, 0) + 1)) + 1.0

    scores = {}
    fts_hit = set()
    for q in queries or []:
        if not isinstance(q, str):
            continue
        for tok in set(t.lower() for t in _tokens(q)):
            match = '"' + tok.replace('"', '""') + '"'
            w = idf(tok)
            for rid, _text in _fts_rows(db_path, match, 200):
                scores[rid] = scores.get(rid, 0.0) + w
                fts_hit.add(rid)
        if q.strip():
            for rid, _text in _like_rows(db_path, q.strip(), top_k * 2):
                scores[rid] = scores.get(rid, 0.0) + LIKE_WEIGHT
    cx = _connect(db_path)
    try:
        cx.row_factory = sqlite3.Row
        out = []
        ranked = []
        for rid, raw in scores.items():
            row = cx.execute("SELECT * FROM facts WHERE id = ?", (rid,)).fetchone()
            if not row:
                continue
            n_tok = max(len(_tokens(row["text"] or "")), 1)
            import math as _m
            normed = raw / _m.sqrt(n_tok)
            ranked.append((normed, raw, rid, row))
        ranked.sort(key=lambda t: (-t[0], t[2]))
        for normed, raw, rid, row in ranked[:top_k]:
            d = dict(row)
            d["score"] = normed
            d["score_raw"] = raw
            d["fts_hit"] = rid in fts_hit
            u = cx.execute("SELECT shown, adopted FROM fact_use WHERE fact_id = ?", (rid,)).fetchone()
            d["shown"], d["adopted"] = (u[0], u[1]) if u else (0, 0)
            out.append(d)
        if out:
            _record_shown(cx, [d["id"] for d in out])
            cx.commit()
        return out
    finally:
        cx.close()



def timeline(db_path, since_ts=None, limit=50):
    """线性时间线（读口）：lesson/沉淀按时间正序；since_ts 过滤；ISO 可读时间。"""
    import datetime
    cx = _connect(db_path)
    try:
        q = "SELECT id, kind, verdict, task_id, created_at, substr(text, 1, 80) FROM facts"
        args = []
        if since_ts is not None:
            q += " WHERE created_at >= ?"
            args.append(since_ts)
        q += " ORDER BY created_at ASC, id ASC LIMIT ?"
        args.append(limit)
        out = []
        for fid, kind, verdict, tid, ts, head in cx.execute(q, args).fetchall():
            try:
                at = datetime.datetime.fromtimestamp(float(ts or 0)).strftime("%Y-%m-%d %H:%M:%S")
            except Exception:
                at = "?"
            out.append({"at": at, "ts": ts, "id": fid, "kind": kind, "verdict": verdict,
                        "task_id": tid, "head": head})
        return out
    finally:
        cx.close()