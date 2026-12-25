# -*- coding: utf-8 -*-
"""learning_store_client.py — 学习经验存储写入契约层 + recall 第 6 路接入（阶段2-2.4，新建独立模块）

来源：
  - 设计_独立可扩展学习存储_2026-08-20.md §8（契约：record_event/product/experience/log_change/query_*）
  - 施工方案 v0.2 阶段2.4（recall 第 6 路接入 + 消费返回值，断点4"检索结果被丢弃"的存储侧修复）
  - 对账报告_存储记忆链路（断点4：main.py 只取 latency 不消费结果——本模块在存储侧提供可消费的第 6 路能力）
  - 决策点 D2：首期用模态特征向量（visual 64d / audio 192d / 文本特征）做相似度，384d 语义向量接口预留

职责：
  1. 写入契约：record_event(evt)→写 experience 事件表；record_product(product)→products 表（图式/技能）；
     log_change(变更)；query_* 检索口（内部调关键词 + 模态特征向量 + 时间过滤 + RRF 融合）
  2. 第 6 路：把"经验(expeience 事件) + 图式/技能(products) + 知识(knowledge_base.db 真实词条)"做 RRF+tanh
     融合检索，返回 UnifiedRecall 同构结果，给 main.py 消费口（本任务只实现能力，main.py 消费接线由主链任务在阶段2收口统一接）
  3. 向量嵌入：模态特征向量（visual 64 / audio 192 / 文本特征）；384d 语义向量接口预留（不阻塞）

复用（不重写、不修改现有模块）：
  - memory_persist/recall.py 的 RRF+tanh 融合算法（K=60 类、场景权重、γ=0.25、_compute_fused 思路）——本模块自研复制同款
  - knowledge_base.db 真实知识词条（第 6 路"知识"子路直接 sqlite 只读查询）
  - event_stream（阶段0-A，新文件）做 Event v1 校验（可选）
  - 设计 §3.2 的 events/products 表结构（最小可用单库，分片/老化属阶段2-2.1 experience_store 主责）

红线：
  - 本文件为新增文件，不 import / 不修改任何现有模块（除同为新文件的 event_stream）；不改 main.py
  - 不 import torch（验收④）；全自研（无 faiss/hnswlib）；不重复造轮子（融合复用 recall 算法思想）

接口：
    from learning_store_client import LearningStoreClient
    client = LearningStoreClient(db_path=None)          # None → ~/.dsh/experience/learning.db
    client.record_event(evt)                             # Event v1 dict → events 表
    client.record_product(product_dict)                  # 图式/技能 to_dict() → products 表
    client.log_change(kind, target_type, target_id, delta)
    client.query_keywords(q, top_k) / client.query_products(kind, top_k)
    client.search(q, top_k, scene) -> UnifiedExperienceResult   # 第 6 路融合
    learning_search(q, **kw)                             # 顶层便捷入口（main.py 消费口）
"""

import os
import time
import json
import math
import sqlite3
import hashlib
import threading
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

# ── 常量 ──────────────────────────────────────────────────────────
DEFAULT_DB_DIR = os.path.join(os.path.expanduser("~"), ".dsh", "experience")
DEFAULT_DB_PATH = os.path.join(DEFAULT_DB_DIR, "learning.db")
KNOWLEDGE_DB = os.path.join(os.path.dirname(os.path.abspath(__file__)), "knowledge_base.db")

# 模态特征向量维度（D2 首期）
DIM_VISUAL = 64
DIM_AUDIO = 192
DIM_TEXT = 128
DIM_SEMANTIC = 384            # 384d 语义向量接口预留（D2 二期）

# 第6路 RRF 常数（复用 recall.py 同款 K=60 类）
RRF_K = {"experience": 60, "product": 60, "knowledge": 60}
W_TYPE_BASE = {"experience": 0.50, "product": 0.30, "knowledge": 0.20}
TANH_GAMMA = 0.25


# =====================================================================
# 特征向量（D2：模态特征向量，纯确定性 numpy，可 JSON/可哈希，无神经网络）
# =====================================================================

def text_features(text: str, dim: int = DIM_TEXT) -> list:
    """文本→确定性特征向量：byte n-gram 哈希袋（0/1 计数 → 归一化）。
    纯数学、确定性、无外部嵌入模型；中文/英文通用。"""
    v = np.zeros(dim, dtype=np.float32)
    if not text:
        return v.tolist()
    s = text.strip().lower()
    grams = set()
    for n in (1, 2, 3):
        for i in range(len(s) - n + 1):
            grams.add(s[i:i + n])
    for g in grams:
        h = int(hashlib.md5(g.encode("utf-8")).hexdigest()[:8], 16)
        v[h % dim] += 1.0
    nz = v.sum()
    if nz > 0:
        v = v / nz
    return v.tolist()


def features_to_vec(features: Optional[dict], modality: str) -> list:
    """模态特征值 → 特征向量（D2 首期）。
    audio: 用 rms/peak_db/spectral_centroid/bandwidth/zcr/子带 拼 192d；
    visual: 用 64d（如无现成直方图则确定性哈希填充）；
    其余/空: 确定性文本特征或零向量。"""
    f = features or {}
    if modality == "audio":
        base = [
            float(f.get("rms", 0)), float(f.get("peak_db", -60)),
            float(f.get("spectral_centroid_hz", 0)), float(f.get("spectral_bandwidth_hz", 0)),
            float(f.get("zero_crossing_rate", 0)),
        ]
        mel = f.get("mel_stats") or [0.0] * 6
        seq = base + [float(x) for x in mel]
        if len(seq) < DIM_AUDIO:
            seq += [0.0] * (DIM_AUDIO - len(seq))
        return (np.asarray(seq, dtype=np.float32) / (np.linalg.norm(seq) + 1e-9)).tolist()
    if modality in ("visual", "video_file", "screen"):
        if isinstance(f.get("histogram"), (list, tuple)):
            h = [float(x) for x in f["histogram"]][:DIM_VISUAL]
        else:
            h = [0.0] * DIM_VISUAL
        if len(h) < DIM_VISUAL:
            h += [float(f.get("motion_energy", 0))] + [0.0] * (DIM_VISUAL - len(h) - 1)
        return (np.asarray(h, dtype=np.float32) / (np.linalg.norm(h) + 1e-9)).tolist()
    # 文本/默认：从 summary 推确定性文本特征
    summary = f.get("summary") or json.dumps(f, ensure_ascii=False, sort_keys=True)[:200]
    return text_features(summary, DIM_TEXT)


def _cosine(a: list, b: list) -> float:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if a.size == 0 or b.size == 0 or a.size != b.size:
        return 0.0
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na < 1e-12 or nb < 1e-12:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


# =====================================================================
# 最小可用的独立学习经验存储（SQLite 单库；分片/老化属阶段2-2.1 experience_store 主责）
# =====================================================================

_SCHEMA = """
CREATE TABLE IF NOT EXISTS events (
    seq_id        INTEGER PRIMARY KEY AUTOINCREMENT,
    event_id      TEXT UNIQUE NOT NULL,
    parent_id     TEXT,
    ts_wall       REAL NOT NULL,
    modality      TEXT NOT NULL,
    event_type    TEXT NOT NULL,
    payload       TEXT NOT NULL,
    summary       TEXT,
    surprise      REAL DEFAULT 0,
    confidence    REAL DEFAULT 0.5,
    importance    REAL DEFAULT 0,
    hits          INTEGER DEFAULT 0,
    last_used     REAL DEFAULT 0,
    source        TEXT,
    modal_emb     BLOB,
    version_seq   INTEGER DEFAULT 1,
    status        TEXT DEFAULT 'active',
    created_at    TEXT DEFAULT (datetime('now'))
);
CREATE INDEX IF NOT EXISTS idx_events_ts      ON events(ts_wall);
CREATE INDEX IF NOT EXISTS idx_events_eventid ON events(event_id);
CREATE INDEX IF NOT EXISTS idx_events_modality ON events(modality);

CREATE TABLE IF NOT EXISTS products (
    seq_id       INTEGER PRIMARY KEY AUTOINCREMENT,
    product_type TEXT NOT NULL,
    product_id   TEXT UNIQUE NOT NULL,
    product_json TEXT NOT NULL,
    label        TEXT,
    embedding    BLOB,
    c_schema     REAL DEFAULT 0,
    created_at   TEXT DEFAULT (datetime('now'))
);
CREATE INDEX IF NOT EXISTS idx_products_type ON products(product_type);

CREATE TABLE IF NOT EXISTS changes (
    seq_id     INTEGER PRIMARY KEY AUTOINCREMENT,
    change_ts  REAL NOT NULL,
    kind       TEXT NOT NULL,
    target_type TEXT NOT NULL,
    target_id  TEXT,
    delta      TEXT
);
"""


class MiniExperienceStore:
    """最小学习经验存储（events/products/changes 三表，线程安全连接，WAL）。"""

    def __init__(self, db_path: Optional[str] = None, auto_create: bool = True):
        self.db_path = db_path or DEFAULT_DB_PATH
        os.makedirs(os.path.dirname(self.db_path), exist_ok=True)
        self._local = threading.local()
        if auto_create:
            self._conn().executescript(_SCHEMA)
            self._conn().commit()

    def _conn(self):
        conn = getattr(self._local, "conn", None)
        if conn is None:
            conn = sqlite3.connect(self.db_path, check_same_thread=False)
            conn.execute("PRAGMA journal_mode=WAL")
            self._local.conn = conn
        return conn

    # ── 写入 ──────────────────────────────────────────────────────
    def record_event(self, evt: dict, modal_emb: Optional[list] = None) -> dict:
        payload = json.dumps(evt, ensure_ascii=False, default=str)
        summary = evt.get("content", {}).get("summary") if isinstance(evt.get("content"), dict) else None
        if not summary:
            summary = (evt.get("content", {}).get("asr_text")
                       if isinstance(evt.get("content"), dict) else None)
        if not summary:
            summary = json.dumps(evt.get("features", {}), ensure_ascii=False)
        modal_emb = modal_emb if modal_emb is not None else features_to_vec(
            evt.get("features"), evt.get("modality", ""))
        cur = self._conn().execute(
            """INSERT INTO events (event_id, parent_id, ts_wall, modality, event_type,
               payload, summary, source, modal_emb, surprise, confidence)
               VALUES (?,?,?,?,?,?,?,?,?,?,?) RETURNING seq_id""",
            (evt.get("event_id"), evt.get("parent_id"),
             evt.get("ts", time.time()), evt.get("modality", ""),
             evt.get("event_type", "observation"), payload, summary,
             evt.get("sub_source") or evt.get("source"),
             self._blob(modal_emb),
             evt.get("meta", {}).get("surprise", 0.0) if isinstance(evt.get("meta"), dict) else 0.0,
             evt.get("meta", {}).get("confidence", 0.5) if isinstance(evt.get("meta"), dict) else 0.5,
             ))
        seq_id = cur.fetchone()[0]   # 先消费 RETURNING 结果再 commit
        self._conn().commit()
        return {"seq_id": seq_id, "event_id": evt.get("event_id"), "status": "written"}

    def record_product(self, product: dict) -> dict:
        emb_list = product.get("embedding") or product.get("feature_vector") or []
        cur = self._conn().execute(
            """INSERT INTO products (product_type, product_id, product_json, label, embedding, c_schema)
               VALUES (?,?,?,?,?,?)
               ON CONFLICT(product_id) DO UPDATE SET
                 product_json=excluded.product_json, c_schema=excluded.c_schema,
                 embedding=excluded.embedding
               RETURNING seq_id""",
            (product.get("product_type", "schema"), product.get("product_id"),
             json.dumps(product, ensure_ascii=False, default=str),
             product.get("label", ""), self._blob(emb_list),
             float(product.get("c_schema", 0.0))))
        seq_id = cur.fetchone()[0]   # 先消费 RETURNING 结果再 commit
        self._conn().commit()
        return {"seq_id": seq_id, "product_id": product.get("product_id"),
                "status": "written"}

    def log_change(self, kind: str, target_type: str, target_id: Optional[str] = None,
                   delta: Optional[dict] = None) -> dict:
        cur = self._conn().execute(
            "INSERT INTO changes (change_ts, kind, target_type, target_id, delta) VALUES (?,?,?,?,?)",
            (time.time(), kind, target_type, target_id,
             json.dumps(delta or {}, ensure_ascii=False)))
        cid = cur.lastrowid
        self._conn().commit()
        return {"change_id": cid}

    @staticmethod
    def _blob(vec: list) -> bytes:
        if not vec:
            return None
        return np.asarray(vec, dtype=np.float32).tobytes()

    # ── 检索原语 ─────────────────────────────────────────────────
    def query_keywords(self, q: str, top_k: int = 10, modalities=None) -> list:
        """按摘要/载荷关键词 LIKE 检索（中文友好；多词按 OR 拆分召回；FTS n-gram 属 2.2 索引）。"""
        import re
        terms = [x for x in re.split(r"[\s,，.。;；、/]+", q) if x][:6] or [q]
        where_parts, args = [], []
        for term in terms:
            like = f"%{term}%"
            where_parts.append("(summary LIKE ? OR payload LIKE ?)")
            args += [like, like]
        where = " OR ".join(where_parts)
        sql = ("SELECT seq_id, event_id, modality, event_type, summary, payload, modal_emb, "
               "confidence FROM events WHERE (%s) AND status='active'" % where)
        if modalities:
            sql += " AND modality IN (%s)" % ",".join("?" * len(modalities))
            args += list(modalities)
        sql += " ORDER BY ts_wall DESC LIMIT ?"
        args.append(top_k)
        rows = self._conn().execute(sql, args).fetchall()
        out = []
        for r in rows:
            out.append({
                "seq_id": r[0], "event_id": r[1], "modality": r[2], "event_type": r[3],
                "summary": r[4], "_channel": "experience", "confidence": r[7],
                "modal_emb": np.frombuffer(r[6], dtype=np.float32).tolist() if r[6] else [],
            })
        return out

    def query_vectors(self, emb: list, top_k: int = 10, modalities=None) -> list:
        """模态特征向量余弦检索（暴力，起步规模；IVF 属 2.2 索引）。"""
        if not emb:
            return []
        rows = self._conn().execute(
            "SELECT seq_id, event_id, modality, event_type, summary, modal_emb, confidence "
            "FROM events WHERE modal_emb IS NOT NULL LIMIT 5000").fetchall()
        scored = []
        for r in rows:
            v = np.frombuffer(r[5], dtype=np.float32).tolist() if r[5] else []
            if not v:
                continue
            c = _cosine(emb, v)
            scored.append((c, {
                "seq_id": r[0], "event_id": r[1], "modality": r[2], "event_type": r[3],
                "summary": r[4], "_channel": "experience", "confidence": r[6],
                "similarity": round(c, 4),
            }))
        scored.sort(key=lambda x: -x[0])
        return [s[1] for s in scored[:top_k]]

    def query_products(self, kind: Optional[str] = None, top_k: int = 20) -> list:
        sql = "SELECT product_type, product_id, product_json, label, c_schema FROM products"
        args = []
        if kind:
            sql += " WHERE product_type = ?"
            args.append(kind)
        sql += " ORDER BY rowid DESC LIMIT ?"
        args.append(top_k)
        rows = self._conn().execute(sql, args).fetchall()
        return [{
            "product_type": r[0], "product_id": r[1], "product_json": json.loads(r[2]),
            "label": r[3], "c_schema": r[4], "_channel": "product",
        } for r in rows]

    def count_events(self) -> int:
        return self._conn().execute("SELECT COUNT(*) FROM events").fetchone()[0]

    def count_products(self) -> int:
        return self._conn().execute("SELECT COUNT(*) FROM products").fetchone()[0]

    def roundtrip(self, event_id: str):
        """按 event_id 精确取回（roundtrip 验收用）。"""
        r = self._conn().execute(
            "SELECT seq_id, event_id, payload FROM events WHERE event_id = ?", (event_id,)).fetchone()
        if not r:
            return None
        return {"seq_id": r[0], "event_id": r[1], "payload": json.loads(r[2])}


# =====================================================================
# 真实知识检索（第 6 路"知识"子路；只读 knowledge_base.db，不 import knowledge_retriever）
# =====================================================================

def _knowledge_query(q: str, top_k: int = 5) -> list:
    """从 knowledge_base.db 真实知识词条检索（FTS5 phrase + LIKE 兜底，只读）。"""
    if not os.path.exists(KNOWLEDGE_DB):
        return []
    out = []
    try:
        conn = sqlite3.connect(f"file:{KNOWLEDGE_DB}?mode=ro", uri=True)
        try:
            rows = conn.execute(
                "SELECT k.id, k.name, k.zh_name, k.content, k.subject, k.confidence "
                "FROM knowledge_fts f JOIN knowledge k ON k.id = f.rowid "
                "WHERE knowledge_fts MATCH ? ORDER BY rank LIMIT ?",
                ("\"" + q + "\"", top_k)).fetchall()
        except Exception:
            rows = []
        if not rows:
            rows = conn.execute(
                "SELECT id, name, zh_name, content, subject, confidence FROM knowledge "
                "WHERE name LIKE ? OR zh_name LIKE ? OR content LIKE ? LIMIT ?",
                ("%" + q + "%", "%" + q + "%", "%" + q + "%", top_k)).fetchall()
        for r in rows:
            out.append({
                "knowledge_id": r[0], "name": r[1], "zh_name": r[2],
                "content": (r[3] or "")[:200], "subject": r[4], "confidence": r[5],
                "_channel": "knowledge",
            })
        conn.close()
    except Exception:
        pass
    return out


# =====================================================================
# 第 6 路融合（RRF + tanh，复用 recall.py 算法，自研复制）
# =====================================================================

def _rrf_score(item: dict, channel_ranks: dict, weights: dict, confidences: dict) -> float:
    """RRF(k) + tanh 置信度调制的单条融合得分（同 recall._compute_fused 思路）。"""
    ch = item.get("_channel")
    rank = item.get("_rank_in_channel", 1)
    k = RRF_K.get(ch, 60)
    rrf = 1.0 / (k + rank)
    w = weights.get(ch, 0.2)
    conf = confidences.get(ch, 0.5)
    item_conf = item.get("confidence", 0.5) if isinstance(item.get("confidence", 0.5), (int, float)) else 0.5
    mod = math.tanh(TANH_GAMMA * (item_conf - 0.5) + 1e-9)
    return w * rrf * (1.0 + mod)


def _compute_fused(all_results: dict, top_k: int, scene: str = "decision") -> list:
    """跨子路（experience/product/knowledge）融合排序，返回 top-k。"""
    weights = dict(W_TYPE_BASE)
    ranks = {ch: [] for ch in weights}
    all_items = []
    for ch, items in all_results.items():
        for i, item in enumerate(items):
            item = dict(item)
            item["_channel"] = ch
            item["_rank_in_channel"] = i + 1
            ranks[ch].append(i + 1)
            all_items.append(item)
    confidences = {ch: 0.5}
    for ch, items in all_results.items():
        if items:
            confidences[ch] = sum(float(it.get("confidence", 0.5)) for it in items) / len(items)
    for item in all_items:
        item["fusion_score"] = _rrf_score(item, ranks, weights, confidences)
    all_items.sort(key=lambda x: -x["fusion_score"])
    return all_items[:top_k]


# =====================================================================
# 统一结果类型（UnifiedRecall 同构 + 第6路字段）
# =====================================================================

@dataclass
class UnifiedExperienceResult:
    """第 6 路统一检索结果（UnifiedRecall 同构，含第6路专属字段供 main.py 消费）。"""
    experiences: list = field(default_factory=list)   # 经验事件
    products: list = field(default_factory=list)      # 图式/技能产物
    knowledge: list = field(default_factory=list)     # 真实知识词条
    fused: list = field(default_factory=list)         # 跨子路融合排序
    meta: dict = field(default_factory=lambda: {
        "latency_ms": 0.0, "sources_hit": 0, "degraded_channels": [], "scene": "decision",
    })

    def to_dict(self) -> dict:
        return {
            "experiences": self.experiences, "products": self.products,
            "knowledge": self.knowledge, "fused": self.fused, "meta": self.meta,
        }


# =====================================================================
# LearningStoreClient（契约层 + 第 6 路检索）
# =====================================================================

class LearningStoreClient:
    """学习经验存储客户端（写入契约 + 第 6 路 RRF 融合检索）。"""

    def __init__(self, db_path: Optional[str] = None,
                 experience_store: Optional[MiniExperienceStore] = None):
        self.store = experience_store or MiniExperienceStore(db_path=db_path)
        # 阶段2-2.1 ExperienceStore（三层库）旁路写入桥：record_* 时同步落 experience_store
        # （仲裁5/7：学习产物/新记录写 experience 库）。查询仍走 self.store。
        self.experience_store = None

    def set_experience_store(self, exp_store) -> None:
        """对接 ExperienceStore（阶段2.1 三层库）：record_event/record_product 旁路写入。
        接口不兼容时自动跳过（容错），不破坏主 store 查询路径。"""
        self.experience_store = exp_store

    # ── 写入契约 ─────────────────────────────────────────────────
    def record_event(self, evt: dict) -> dict:
        """写入一条 Event v1（可选过 validate_event）。返回 {seq_id, event_id}。"""
        try:
            from event_stream import validate_event
            ok, errs = validate_event(evt)
            if not ok:
                raise ValueError(f"Event v1 校验失败: {errs}")
        except ImportError:
            pass
        r = self.store.record_event(evt)
        # 旁路：同步写 ExperienceStore（若已对接）
        exp = getattr(self, "experience_store", None)
        if exp is not None:
            try:
                exp.store(evt)
            except Exception:
                pass  # 旁路失败不影响主写入
        return r

    def record_product(self, product: dict) -> dict:
        """写入图式/技能产物（observational_learner.LearningProduct.to_dict() 兼容）。"""
        r = self.store.record_product(product)
        exp = getattr(self, "experience_store", None)
        if exp is not None:
            try:
                if hasattr(exp, "add_product"):
                    exp.add_product(product)
                else:
                    exp.store(product)
            except Exception:
                pass  # 旁路失败不影响主写入
        return r

    def record_all(self, events: list, products: list = None) -> dict:
        """批量写入事件+可选产物。"""
        ev_written = [self.record_event(e) for e in events]
        pr_written = [self.record_product(p) for p in (products or [])]
        return {"events": len(ev_written), "products": len(pr_written)}

    def log_change(self, kind: str, target_type: str, target_id: str = None,
                   delta: dict = None) -> dict:
        return self.store.log_change(kind, target_type, target_id, delta)

    # ── 检索口（query_*） ────────────────────────────────────────
    def query_keywords(self, q: str, top_k: int = 10, modalities=None) -> list:
        return self.store.query_keywords(q, top_k, modalities)

    def query_products(self, kind: str = None, top_k: int = 20) -> list:
        return self.store.query_products(kind, top_k)

    def query_vectors(self, emb: list, top_k: int = 10, modalities=None) -> list:
        return self.store.query_vectors(emb, top_k, modalities)

    # ── 第 6 路融合检索 ─────────────────────────────────────────
    def search(self, q: str = "", embedding: list = None, top_k: int = 10,
               scene: str = "decision", modalities=None) -> UnifiedExperienceResult:
        """
        第 6 路统一检索：经验(events) + 图式/技能(products) + 真实知识(knowledge) RRF+tanh 融合。
        q: 关键词（经验/知识路）；embedding: 视觉/音频/语义特征向量（可选，增强经验路）。
        Returns: UnifiedExperienceResult（含 fused 混合排序，供 main.py 消费）。
        """
        t0 = time.perf_counter()
        result = UnifiedExperienceResult(meta={"latency_ms": 0.0, "sources_hit": 0,
                                               "degraded_channels": [], "scene": scene})

        # 子路1：经验（关键词 + 向量）
        experiences = []
        if q:
            experiences = self.store.query_keywords(q, top_k, modalities)
        if embedding:
            vec_matches = self.store.query_vectors(embedding, top_k, modalities)
            experiences = _merge_dedup(experiences, vec_matches, "event_id", top_k)
        result.experiences = experiences

        # 子路2：图式/技能产物（关键词打 label 相似度，取全部候选）
        products = self.store.query_products(None, min(50, top_k * 3))
        if q and products:
            qvec = text_features(q, DIM_TEXT)
            scored = []
            for p in products:
                label_vec = text_features((p.get("label") or ""), DIM_TEXT)
                c = _cosine(qvec, label_vec)
                scored.append((c, p))
            scored.sort(key=lambda x: -x[0])
            products = [p for _, p in scored[:top_k]]
        result.products = products

        # 子路3：真实知识
        knowledge = _knowledge_query(q, top_k) if q else []
        result.knowledge = knowledge

        # 融合
        all_res = {
            "experience": experiences,
            "product": products,
            "knowledge": knowledge,
        }
        try:
            result.fused = _compute_fused(all_res, top_k, scene)
        except Exception:
            result.meta["degraded_channels"].append("fusion")

        result.meta["latency_ms"] = round((time.perf_counter() - t0) * 1000, 3)
        result.meta["sources_hit"] = sum(1 for lst in all_res.values() if lst)
        return result

    # ── 状态 ─────────────────────────────────────────────────────
    def stats(self) -> dict:
        return {
            "events": self.store.count_events(),
            "products": self.store.count_products(),
            "db_path": self.store.db_path,
        }


def _merge_dedup(new_items: list, extra: list, key: str, top_k: int) -> list:
    """去重合并两路经验候选（按 key 去重，保顺序，截断 top_k）。"""
    seen = set()
    out = []
    for it in new_items + extra:
        k = it.get(key)
        if k in seen:
            continue
        seen.add(k)
        out.append(it)
        if len(out) >= top_k:
            break
    return out


# =====================================================================
# 顶层便捷入口（main.py 消费口；本任务只提供能力，不接 main.py）
# =====================================================================

_singleton_lock = threading.Lock()
_singleton: Optional[LearningStoreClient] = None


def get_client(db_path: Optional[str] = None) -> LearningStoreClient:
    """进程内单例（默认库路径）。"""
    global _singleton
    with _singleton_lock:
        if _singleton is None:
            _singleton = LearningStoreClient(db_path=db_path)
        return _singleton


def learning_search(q: str = "", embedding: list = None, top_k: int = 10,
                    scene: str = "decision") -> UnifiedExperienceResult:
    """顶层第 6 路检索便捷入口。"""
    return get_client().search(q=q, embedding=embedding, top_k=top_k, scene=scene)


# =====================================================================
# 自测
# =====================================================================

def _test():
    """自测：写入→roundtrip→第6路融合（用临时库，不污染默认库）。"""
    import sys as _sys
    import tempfile
    print("\n[TEST] learning_store_client.py — 学习存储契约 + 第6路 自测")
    failures = []

    def t(name, cond, detail=""):
        print(f"  [{'PASS' if cond else 'FAIL'}] {name}" + (f" -- {detail}" if detail and not cond else ""))
        if not cond:
            failures.append(name)

    # 不 import torch（运行时行为）
    t("模块加载后进程无 torch 模块", "torch" not in _sys.modules,
      str([m for m in _sys.modules if 'torch' in m]))

    tmp = os.path.join(tempfile.gettempdir(), "t27_selftest.db")
    if os.path.exists(tmp):
        os.remove(tmp)
    client = LearningStoreClient(db_path=tmp)

    evts = [
        {"event_id": "evt_t_1", "ts": time.time(), "modality": "audio", "event_type": "observation",
         "source": "system", "sub_source": "loopback",
         "features": {"rms": 0.07, "spectral_centroid_hz": 900, "zero_crossing_rate": 0.16},
         "content": {"summary": "440Hz 音乐片段回环捕获"}},
        {"event_id": "evt_t_2", "ts": time.time(), "modality": "visual", "event_type": "observation",
         "source": "system", "sub_source": "screen", "features": {"histogram": [0.1, 0.2, 0.7]},
         "content": {"summary": "游戏画面截取"}},
        {"event_id": "evt_t_3", "ts": time.time(), "modality": "text", "event_type": "observation",
         "source": "self", "sub_source": "on_response", "features": {"summary": "你好我是小梦"},
         "content": {"summary": "自我回读文本"}},
    ]
    for e in evts:
        client.record_event(e)
    t("写入 3 条真实事件", client.stats()["events"] == 3)
    rt = client.store.roundtrip("evt_t_1")
    t("roundtrip: 按 event_id 取回一致", rt is not None and rt["payload"]["event_id"] == "evt_t_1")

    products = [
        {"product_type": "schema", "product_id": "sch_t_1", "label": "听见音乐",
         "description": "播放音乐时loopback捕获", "c_schema": 0.8},
        {"product_type": "skill", "product_id": "sk_t_1", "label": "播放音乐回环学习",
         "c_schema": 0.6},
    ]
    for p in products:
        client.record_product(p)
    t("写入图式/技能产物", client.stats()["products"] == 2)

    client.log_change("product_added", "products", "sch_t_1", {"by": "t27_selftest"})
    qk = client.query_keywords("音乐")
    t("关键词检索到经验", any("音乐" in (it.get("summary") or "") for it in qk), str(qk))

    res = client.search("音乐", top_k=5)
    t("第6路融合返回经验+产物混合", len(res.experiences) > 0 and len(res.products) > 0
      and len(res.fused) > 0, f"exp={len(res.experiences)} prod={len(res.products)} kno={len(res.knowledge)} fused={len(res.fused)}")
    kinds = {it["_channel"] for it in res.fused}
    t("融合覆盖经验/产物（knowledge 视库可用）", "experience" in kinds and "product" in kinds, str(kinds))
    t("融合结果可解释（各条含 fusion_score+channel）",
      all("fusion_score" in it and "_channel" in it for it in res.fused))

    print(f"\n  summary: {len(failures)} failed")
    return failures


if __name__ == "__main__":
    import sys
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    f = _test()
    if f:
        print("FAILED:", f)
        sys.exit(1)
    print("ALL PASS")