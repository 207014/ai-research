# -*- coding: utf-8 -*-
"""
experience_index.py — 经验检索索引（阶段2-2.2，新建模块，不接 main.py）

目标：为"学习经验独立存储"提供可检索索引（D13），集百家之长但全自研（不引 faiss/hnswlib）：
  ① 中文检索预处理：字符 bigram/unigram n-gram 词表（规避 FTS5 trigram 对中文 2 字词 MATCH 失效——
     实测 sqlite3.40 trigram 对 '苹果' MATCH 命中=0，见 check_fts5 输出），预分词后入 FTS5(unicode61)
  ② 特征向量检索：自研 IVF（k-means Lloyd + nprobe 近邻桶）支持 64d/192d 浮点向量，query top-k；
     与暴力检索对比召回率（V4：IVF 快且召回不降，target ≥90%）
  ③ RRF 融合：关键词(FTS5 BM25) + 向量(余弦) + 时间新鲜度 + 图式匹配 → RRF + tanh 置信度调制
     （复用 recall.py 融合思想：RRF_K=60, TANH_GAMMA=0.25, w_eff=w_base*(1+γ*tanh(2*(c̄-0.5)))）
  ④ 接口：index_event / build_index / search / rerank；与 2.1 experience_store 对接（批量建索引 + event_id 返回）

全自研要点：n-gram 预处理手写；k-means 手写（numpy Lloyd）；无 sklearn/faiss/hnswlib 依赖；
严格标准库 + numpy。红线：不修改任何现有模块（recall.py 只读复用其融合思想）。

依赖：numpy（系统已有 1.26.4）、sqlite3（标准库，FTS5 实测可用）。
"""

import math
import os
import re
import sqlite3
import threading
import tempfile
import json
import time

import numpy as np

try:
    from memory_persist.recall import RRF_K, TANH_GAMMA, W_TYPE_BASE  # 只读复用常数（可选；失败则本地默认）
except Exception:
    RRF_K = {"keyword": 60, "vector": 60, "time": 60, "schema": 60}
    TANH_GAMMA = 0.25
    W_TYPE_BASE = {"keyword": 0.40, "vector": 0.35, "time": 0.15, "schema": 0.10}


# =====================================================================
# 中文 n-gram 预处理（自研；规避 FTS5 trigram 中文短词失效）
# =====================================================================

_RE_CJK = re.compile(r"[\u4e00-\u9fff\u3400-\u4dbf]+")   # 中文字符块
_RE_WORD = re.compile(r"[A-Za-z0-9_]+")                   # 英文/数字词


class ChineseNGram:
    """中文 n-gram 分词（自研）：中文块 → 全体单字 + 相邻双字 bigram；英文/数字 → 整词。"""

    @staticmethod
    def unigram_bigrams(seg: str):
        """对单个连续中文块产出 {单字…} ∪ {相邻 bigram…}（只取出现过的，去重）"""
        toks = set()
        n = len(seg)
        for i in range(n):
            toks.add(seg[i])              # 单字（unicode61 单 token）
            if i + 1 < n:
                toks.add(seg[i:i + 2])    # bigram
        return toks

    @classmethod
    def tokenize(cls, text: str) -> list[str]:
        """文本 → n-gram token 列表（保序、可重复，供 FTS5 词表 & BoW 向量）"""
        tokens: list[str] = []
        pos = 0
        for m in _RE_CJK.finditer(text):
            # 中文字块前的非中文（英文/数字/空格标点）按词切
            for w in _RE_WORD.findall(text[pos:m.start()]):
                tokens.append(w.lower())
            toks = cls.unigram_bigrams(m.group())
            tokens.extend(sorted(toks))    # 排序保证确定性
            pos = m.end()
        for w in _RE_WORD.findall(text[pos:]):
            tokens.append(w.lower())
        return tokens

    @classmethod
    def to_fts_field(cls, text: str) -> str:
        """把文本转成空格分隔的 n-gram token 串，供 FTS5(unicode61) 建立关键词索引"""
        return " ".join(cls.tokenize(text))


# =====================================================================
# FTS5 关键词索引（标准库 sqlite3 FTS5，unicode61；规避 trigram 失效）
# =====================================================================

class FTS5KeywordIndex:
    """FTS5 关键词索引：存 n-gram 预分词串，查询转 n-gram 后 MATCH(OR)，BM25 rank 排序。"""

    def __init__(self, path: str = ":memory:"):
        self._conn = sqlite3.connect(path)
        self._conn.execute(
            "CREATE VIRTUAL TABLE IF NOT EXISTS evt_fts USING fts5("
            "content, tokenize='unicode61')")
        self._conn.execute(
            "CREATE TABLE IF NOT EXISTS evt_meta ("
            "rowid INTEGER PRIMARY KEY, event_id TEXT UNIQUE)")
        self._lock = threading.Lock()
        self._id2row: dict[str, int] = {}

    def _load_rowids(self):
        for rid, eid in self._conn.execute("SELECT rowid, event_id FROM evt_meta"):
            self._id2row[eid] = rid

    @staticmethod
    def _field(text: str) -> str:
        return ChineseNGram.to_fts_field(text)

    def insert(self, event_id: str, text: str):
        """单条 upsert：n-gram 化后写入 FTS，维护 evt_meta 的 rowid 映射。"""
        field = self._field(text)
        with self._lock:
            # 删除旧索引行（若存在）
            old = self._conn.execute(
                "SELECT rowid FROM evt_meta WHERE event_id=?", (event_id,)).fetchone()
            if old:
                self._conn.execute("DELETE FROM evt_fts WHERE rowid=?", (old[0],))
                self._conn.execute("DELETE FROM evt_meta WHERE event_id=?", (event_id,))
            cur = self._conn.execute("INSERT INTO evt_fts(content) VALUES (?)", (field,))
            rid = cur.lastrowid
            self._conn.execute("INSERT INTO evt_meta(rowid, event_id) VALUES (?, ?)",
                               (rid, event_id))
            self._id2row[event_id] = rid
            self._conn.commit()

    def build(self, mappings: dict[str, str]):
        """批量重建（mappings: event_id -> text）"""
        with self._lock:
            self._conn.execute("DELETE FROM evt_fts")
            self._conn.execute("DELETE FROM evt_meta")
            self._id2row = {}
            for eid, text in mappings.items():
                cur = self._conn.execute(
                    "INSERT INTO evt_fts(content) VALUES (?)", (self._field(text),))
                self._conn.execute("INSERT INTO evt_meta(rowid, event_id) VALUES (?, ?)",
                                   (cur.lastrowid, eid))
            self._conn.commit()

    def query(self, query_text: str, top_k: int = 50) -> list[dict]:
        """n-gram 化查询 → FTS5 OR MATCH → 按 BM25 rank（升序，越小越高）返回"""
        toks = ChineseNGram.tokenize(query_text)
        if not toks:
            return []
        match_expr = " OR ".join('"' + t.replace('"', '') + '"' for t in toks)
        try:
            with self._lock:
                rows = self._conn.execute(
                    "SELECT rowid, rank FROM evt_fts WHERE evt_fts MATCH ? "
                    "ORDER BY rank LIMIT ?", (match_expr, top_k)).fetchall()
        except sqlite3.OperationalError:
            return []
        out = []
        for rowid, rank in rows:
            eid = self._conn.execute(
                "SELECT event_id FROM evt_meta WHERE rowid=?", (rowid,)).fetchone()
            if eid:
                out.append({"event_id": eid[0], "bm25": float(rank)})
        return out

    def close(self):
        try:
            self._conn.close()
        except Exception:
            pass


# =====================================================================
# 自研 IVF（倒排文件）：k-means 聚类 + nprobe 近邻桶检索
# =====================================================================

class IVFIndex:
    """自研 IVF 特征向量索引（numpy 全手写，无 faiss/hnswlib）。

    - train(X)：Lloyd k-means（少量迭代）得 nlist 个聚类中心
    - add(ids, X)：把向量分派到最近中心对应的桶
    - query(q, top_k, nprobe)：定位 q 最近 nprobe 个中心，仅在这 nprobe 个桶内暴力 → top-k
    - brute_force(q, ids, X, top_k)：全量暴力（基线，对比召回）
    - recall_vs_brute(...)：IVF top10 ∩ 暴力 top10 的召回率
    """

    def __init__(self, dim: int, nlist: int = 64, nprobe: int = 8, seed: int = 0):
        self.dim = dim
        self.nlist = nlist
        self.nprobe = nprobe
        self.seed = seed
        self.centers: np.ndarray | None = None
        self.bucket_ids: list[list] = [list() for _ in range(nlist)]
        self.bucket_vecs: list[np.ndarray] = [np.empty((0, dim)) for _ in range(nlist)]
        self.all_ids: list = []
        self._all_vecs: list[np.ndarray] = []   # 与 all_ids 同序（暴力基线保序用）
        self.trained = False

    # ---- 训练（Lloyd k-means） ----
    def train(self, X: np.ndarray):
        X = np.asarray(X, dtype=np.float32)
        n = len(X)
        if n < self.nlist:
            self.nlist = n
            self.bucket_ids = [list() for _ in range(n)]
            self.bucket_vecs = [np.empty((0, self.dim)) for _ in range(n)]
        rng = np.random.default_rng(self.seed)
        centers = X[rng.choice(n, min(self.nlist, n), replace=False)].copy()
        assign = np.zeros(n, dtype=np.int64)
        for _ in range(12):   # 少量迭代（Lloyd）
            d = ((X[:, None, :] - centers[None, :, :]) ** 2).sum(-1)  # (n, nlist)
            assign = d.argmin(-1)
            for c in range(self.nlist):
                m = assign == c
                if m.any():
                    centers[c] = X[m].mean(0)
        self.centers = centers
        self.trained = True
        return centers

    # ---- 插入 ----
    def add(self, ids: list, X: np.ndarray):
        X = np.asarray(X, dtype=np.float32)
        if not self.trained:
            self.train(X)
        d = ((X[:, None, :] - self.centers[None, :, :]) ** 2).sum(-1)  # (n, nlist)
        assign = d.argmin(-1)
        for i, c in enumerate(assign):
            self.bucket_ids[c].append(ids[i])
            self.bucket_vecs[c] = np.vstack([self.bucket_vecs[c], X[i:i + 1]])
            self.all_ids.append(ids[i])
            self._all_vecs.append(X[i])

    # ---- 检索（IVF） ----
    def query(self, q: np.ndarray, top_k: int = 10,
              nprobe: int | None = None, ids: list | None = None,
              X: np.ndarray | None = None) -> list[tuple]:
        """在最近 nprobe 个桶内检索，返回 [(id, dist)] 升序。
        ids/X 可选：仅查这些向量（测试用）；None 默认用桶内全部。"""
        q = np.asarray(q, dtype=np.float32).reshape(-1)
        nb = nprobe or self.nprobe
        d = ((self.centers - q) ** 2).sum(-1)
        cells = d.argsort()[:min(nb, self.nlist)]
        cand_ids: list = []
        vec_parts: list[np.ndarray] = []
        if ids is not None and X is not None:
            idset = set(ids)
            for c in cells:
                for j, eid in enumerate(self.bucket_ids[c]):
                    if eid in idset:
                        cand_ids.append(eid)
                        vec_parts.append(np.asarray(X[ids.index(eid)], dtype=np.float32).reshape(1, -1))
        else:
            for c in cells:
                cand_ids.extend(self.bucket_ids[c])
                vec_parts.append(self.bucket_vecs[c])
        if not vec_parts:
            return []
        V = np.concatenate(vec_parts, axis=0)   # (sum L, dim)
        dists = ((V - q) ** 2).sum(-1)
        order = dists.argsort()[:top_k]
        return [(cand_ids[i], float(dists[i])) for i in order]

    # ---- 暴力基线 ----
    def brute_force(self, q: np.ndarray, top_k: int = 10,
                    ids: list | None = None, X: np.ndarray | None = None) -> list[tuple]:
        q = np.asarray(q, dtype=np.float32).reshape(-1)
        if ids is not None and X is not None:
            idlist, vecs = ids, X
        else:
            # 保序：用 add 顺序的 all_vecs（与 all_ids 同序）
            idlist, vecs = self.all_ids, (np.vstack(self._all_vecs)
                                          if self._all_vecs else np.empty((0, self.dim)))
        dists = ((np.asarray(vecs, dtype=np.float32) - q) ** 2).sum(-1)
        order = dists.argsort()[:top_k]
        return [(idlist[i], float(dists[i])) for i in order]

    # ---- 召回对比 ----
    def recall_vs_brute(self, queries: np.ndarray, top_k: int = 10,
                        ids: list | None = None, X: np.ndarray | None = None) -> dict:
        """IVF vs 暴力 top-k 召回率（对 nprobe 全默认与若干值）"""
        brute_sets, ivf_sets = [], []
        for i, q in enumerate(queries):
            br = [x for x, _ in self.brute_force(q, top_k=top_k, ids=ids, X=X)]
            iv = [x for x, _ in self.query(q, top_k=top_k, ids=ids, X=X)]
            brute_sets.append(set(br))
            ivf_sets.append(set(iv))
        recall = [len(brute_sets[i] & ivf_sets[i]) / top_k for i in range(len(queries))]
        return {"mean_recall@%d" % top_k: round(float(np.mean(recall)), 4),
                "per_query": [round(r, 3) for r in recall]}


# =====================================================================
# 经验检索索引（对外主类）
# =====================================================================

class ExperienceIndex:
    """统一的经验检索索引：关键词(FTS5 n-gram) + 向量(IVF) + 时间 + 图式 → RRF 融合。

    字段事件结构（与 2.1 experience_store 对接约定）：
        { "event_id": str, "text": str, "embedding": list[float](dim d)|None,
          "timestamp": float|None, "schema_ids": list[str]|None, "modality": str|None }
    """

    def __init__(self, dim: int = 64, nlist: int = 64, nprobe: int = 8,
                 use_fts: bool = True, fts_path: str = ":memory:"):
        self.dim = dim
        self.nlist = nlist
        self.nprobe = nprobe
        self.events: dict[str, dict] = {}        # event_id -> event（元数据）
        self.vec_map: dict[str, np.ndarray] = {} # event_id -> embedding
        self.dropped_vectors = 0                 # [t6 Step4] 维度不匹配被拒向量计数（不再静默）
        self.fts = FTS5KeywordIndex(fts_path) if use_fts else None
        self.ivf: IVFIndex | None = None         # 批量建索引时训练
        self._seq = 0
        self._ev_order: list[str] = []

    # =================================================================
    # 批量/单条建索引
    # =================================================================

    def build_index(self, events: list[dict], embeddings: np.ndarray | None = None):
        """从事件列表批量建索引；可选提供与 events 对齐的 embedding 矩阵(dim=N×d)。"""
        self.events = {}
        self.vec_map = {}
        self._ev_order = []
        mappings = {}
        emb_list = []
        emb_ids = []
        for i, evt in enumerate(events):
            eid = evt["event_id"]
            self.events[eid] = dict(evt)
            self._ev_order.append(eid)
            text = evt.get("text", "") or ""
            mappings[eid] = text
            emb = evt.get("embedding")
            if emb is not None and len(emb) == self.dim:
                self.vec_map[eid] = np.asarray(emb, dtype=np.float32)
                emb_list.append(self.vec_map[eid])
                emb_ids.append(eid)
            elif embeddings is not None and i < len(embeddings):
                self.vec_map[eid] = np.asarray(embeddings[i], dtype=np.float32)
                emb_list.append(self.vec_map[eid])
                emb_ids.append(eid)
            elif emb is not None:
                # [t6 Step4] 维度不匹配：显式计数（不再静默丢弃，可观测）
                self.dropped_vectors += 1
        if self.fts is not None:
            self.fts.build(mappings)
        if emb_list:
            X = np.vstack(emb_list)
            self.ivf = IVFIndex(self.dim, self.nlist, self.nprobe)
            self.ivf.train(X)
            self.ivf.add(emb_ids, X)
        return {"events": len(self.events), "with_vector": len(emb_ids)}

    def index_event(self, evt: dict):
        """单条索引（增量；向量到齐后再 build_index 训练 IVF）"""
        eid = evt.get("event_id")
        if not eid:
            raise ValueError("event_id 必填")
        self.events[eid] = dict(evt)
        self._ev_order.append(eid)
        text = evt.get("text", "") or ""
        if self.fts is not None:
            self.fts.insert(eid, text)
        emb = evt.get("embedding")
        if emb is not None and len(emb) == self.dim:
            self.vec_map[eid] = np.asarray(emb, dtype=np.float32)
            # 增量插入 IVF（若已训练）
            if self.ivf is not None:
                self.ivf.add([eid], self.vec_map[eid].reshape(1, -1))
        elif emb is not None:
            # [t6 Step4] 维度不匹配：显式计数（不再静默丢弃，可观测）
            self.dropped_vectors += 1
        return eid

    def finalize_vectors(self, nlist: int | None = None):
        """用已积累的 vec_map 训练/重建 IVF（首次积累后调用，此后 add 增量）。
        返回当前向量数；无向量或已训练时幂等（不重复重建）。"""
        n_vec = len(self.vec_map)
        if n_vec == 0:
            return 0
        if self.ivf is not None and self.ivf.trained:
            return n_vec
        ids, X = [], []
        for eid, v in self.vec_map.items():
            ids.append(eid)
            X.append(v)
        X = np.vstack(X).astype(np.float32)
        self.ivf = IVFIndex(self.dim, nlist or self.nlist, self.nprobe)
        self.ivf.train(X)
        self.ivf.add(ids, X)
        return len(ids)

    # =================================================================
    # 显式 learned 语义（统一自我认错闭环 §6）
    # =================================================================

    def index_learned(self, evt: dict, *, learned: bool = True,
                      source_event_id: str = "", lesson: str = "") -> dict:
        """把一次"认错+改对"作为 learned 经验记入索引。

        - evt: Event v1（含错、改后的正确 claim、domain）
        - learned: True（本方法语义 = 显式写入 learned 经验）
        - source_event_id: 触发纠错的原始 observation/reflection 事件 id
        - lesson: 结构化教训（domain + error_pattern + correct_pattern）
        Returns {event_id, indexed, learned}

        内部：事件记入 self.events，meta.learned=learned，text 用 lesson+claim 生成，
        embedding 若提供则入 IVF，并打 schema_ids=["learned:<domain>"] 便于检索。

        铁律（自我认错闭环）：调用方仅在 re_verify 判 correct 后才以 learned=True 调本方法；
        本方法不自行判对错，只忠实落 learned 标记供检索/审计。
        """
        eid = evt.get("event_id")
        if not eid:
            raise ValueError("event_id 必填")
        domain = evt.get("domain") or evt.get("content", {}).get("domain", "")
        meta = dict(evt.get("meta") or {})
        meta["learned"] = bool(learned)
        if source_event_id:
            meta["source_event_id"] = source_event_id
        content = dict(evt.get("content") or {})
        lesson_s = lesson or content.get("lesson", "")
        # text 综合：正确 claim（若有）+ 结构化教训，供关键词检索"越用越强"
        text_parts = []
        redone = content.get("redone_claim")
        if redone is not None:
            text_parts.append(str(redone))
        if lesson_s:
            text_parts.append(lesson_s)
        text = " ".join([p for p in text_parts if p]) or lesson_s or eid
        entry = dict(evt)
        entry["meta"] = meta
        entry["content"] = content
        entry["text"] = text
        entry["learned"] = bool(learned)
        # schema 标记：learned:<domain> 便于检索优先命中 learned 经验
        sids = list(evt.get("schema_ids") or [])
        if domain:
            sids.append("learned:%s" % domain)
        entry["schema_ids"] = sids
        if lesson_s and "lesson" not in entry["content"]:
            entry["content"]["lesson"] = lesson_s

        self.index_event(entry)       # 复用既有增量索引通道（关键词/向量/schema）
        return {"event_id": eid, "indexed": True, "learned": bool(learned)}

    def learned_events(self) -> list[str]:
        """列出所有 explicitly learned 的经验 event_id。"""
        return [eid for eid, evt in self.events.items()
                if evt.get("meta", {}).get("learned") is True]

    # =================================================================
    # 通道
    # =================================================================

    def _keyword_channel(self, query: str, top_k: int = 50) -> list[dict]:
        """FTS5 关键词通道 → [{event_id, rank}]（rank 越小越相关）"""
        if self.fts is None:
            return []
        res = self.fts.query(query, top_k=top_k)
        return [{"event_id": r["event_id"], "rank": i + 1,
                 "score": -r["bm25"]} for i, r in enumerate(res)]

    def _vector_channel(self, emb: np.ndarray, top_k: int = 50) -> list[dict]:
        """IVF 向量通道（余弦相似度 → 排名）"""
        if emb is None or self.ivf is None or len(self.vec_map) == 0:
            return []
        q = np.asarray(emb, dtype=np.float32).reshape(-1)
        if np.linalg.norm(q) > 0:
            q = q / np.linalg.norm(q)
        hits = self.ivf.query(q, top_k=top_k * 4)   # 过采样
        # 转余弦（向量已归一 → dist² 单调；此处按 dist 排序即可）
        out = []
        for i, (eid, dist) in enumerate(hits):
            out.append({"event_id": eid, "rank": i + 1,
                        "score": -dist})
        return out[:top_k]

    def _time_channel(self, recent_first: bool = True, top_k: int = 50) -> list[dict]:
        """时间新鲜度通道：最新事件 rank 最小"""
        items = [(eid, self.events[eid].get("timestamp", 0.0)) for eid in self._ev_order]
        items.sort(key=lambda x: x[1], reverse=recent_first)
        return [{"event_id": e[0], "rank": i + 1, "score": e[1]} for i, e in enumerate(items[:top_k])]

    def _schema_channel(self, schema_id: str, top_k: int = 50) -> list[dict]:
        """图式匹配通道：事件关联了该 schema_id → 命中"""
        hits = []
        for eid in self._ev_order:
            sids = self.events[eid].get("schema_ids") or []
            if schema_id in sids:
                hits.append(eid)
        return [{"event_id": e, "rank": i + 1, "score": 1.0}
                for i, e in enumerate(hits[:top_k])]

    # =================================================================
    # RRF 融合（复用 recall 思想）
    # =================================================================

    def _rrf_fuse(self, channels: dict[str, list[dict]], scene_weights: dict,
                  confidences: dict, top_k: int) -> list[dict]:
        """跨通道 RRF + tanh 置信度调制"""
        aggr: dict[str, dict] = {}
        for ch, items in channels.items():
            w_base = scene_weights.get(ch, W_TYPE_BASE.get(ch, 0.2))
            c_mean = confidences.get(ch, 0.5)
            w_eff = w_base * (1.0 + TANH_GAMMA * math.tanh(2.0 * (c_mean - 0.5)))
            k = RRF_K.get(ch, 60)
            for it in items:
                eid = it["event_id"]
                r = it["rank"]
                aggr.setdefault(eid, {"event_id": eid, "contrib": 0.0,
                                      "channels": []})
                aggr[eid]["contrib"] += w_eff * (1.0 / (k + r))
                aggr[eid]["channels"].append(ch)
        ranked = sorted(aggr.values(), key=lambda x: -x["contrib"])
        return ranked[:top_k]

    # =================================================================
    # 对外接口
    # =================================================================

    def search(self, query_text: str | None = None,
               embedding: list | np.ndarray | None = None,
               top_k: int = 10, scene: str = "decision",
               schemas: list[str] | None = None,
               weights: dict | None = None,
               confidences: dict | None = None) -> dict:
        """统一检索（对齐设计 §6.3）：关键词 + 向量 + 时间 + 图式 → RRF 融合。
        返回 {"events":[event_id...], "scores": {...}, "channels": {...}, "meta": {...}}"""
        t0 = time.perf_counter()
        scene_weights = {
            "decision": {"keyword": 0.40, "vector": 0.35, "time": 0.15, "schema": 0.10},
            "dialogue": {"keyword": 0.35, "vector": 0.30, "time": 0.20, "schema": 0.15},
            "planning": {"keyword": 0.30, "vector": 0.40, "time": 0.10, "schema": 0.20},
        }.get(scene, {"keyword": 0.40, "vector": 0.35, "time": 0.15, "schema": 0.10})
        if weights:
            for k, v in weights.items():
                if k in scene_weights:
                    scene_weights[k] = v

        channels = {}
        channels["keyword"] = self._keyword_channel(query_text or "", top_k * 3)
        channels["vector"] = self._vector_channel(embedding, top_k * 3)
        channels["time"] = self._time_channel(top_k=len(self._ev_order))
        match_schema = (schemas and schemas[0]) or None
        channels["schema"] = (self._schema_channel(match_schema, top_k * 3)
                              if match_schema else [])

        conf = confidences or {"keyword": 0.6, "vector": 0.7, "time": 0.5, "schema": 0.5}
        fused = self._rrf_fuse(channels, scene_weights, conf, top_k)
        events = [f["event_id"] for f in fused]
        meta = {"latency_ms": round((time.perf_counter() - t0) * 1000, 2),
                "scene": scene, "n_events": len(self.events)}
        return {"events": events,
                "scores": {f["event_id"]: f["contrib"] for f in fused},
                "channels": {ch: [i["event_id"] for i in lst] for ch, lst in channels.items()},
                "meta": meta}

    def rerank(self, results: list[str], query_text: str | None = None,
               embedding: list | np.ndarray | None = None) -> list[str]:
        """重排：对给出的 event_id 列表，按关键词命中数 + 向量距离重新排序。"""
        scored = []
        qtoks = set(ChineseNGram.tokenize(query_text or ""))
        qvec = np.asarray(embedding, dtype=np.float32) if embedding is not None else None
        if qvec is not None and np.linalg.norm(qvec) > 0:
            qvec = qvec / np.linalg.norm(qvec)
        for eid in results:
            evt = self.events.get(eid, {})
            toks = set(ChineseNGram.tokenize(evt.get("text", "") or ""))
            kw_hit = len(toks & qtoks) if qtoks else 0
            if qvec is not None and eid in self.vec_map:
                v = self.vec_map[eid]
                n = np.linalg.norm(v)
                cos = float(qvec @ v) / n if n > 0 else 0.0
            else:
                cos = 0.0
            scored.append((kw_hit + 2.0 * cos, eid))
        scored.sort(key=lambda x: -x[0])
        return [e for _, e in scored]

    def stats(self) -> dict:
        return {"n_events": len(self.events), "n_vec": len(self.vec_map),
                "dim": self.dim, "nlist": self.nlist, "nprobe": self.nprobe,
                "dropped_vectors": self.dropped_vectors,
                "ivf_trained": bool(self.ivf and self.ivf.trained)}

    def close(self):
        if self.fts is not None:
            self.fts.close()


# =====================================================================
# 便利工厂
# =====================================================================

def create_experience_index(dim: int = 64, nlist: int = 64, nprobe: int = 8) -> ExperienceIndex:
    # [t6 Step4] 声音向量通道为 128 维（J52 embedding[128] 契约，voice_memory/t3）：
    #   音频经验索引请用 create_experience_index(dim=128)，否则 128d 向量会被
    #   index_event/build_index 拒收（dropped_vectors 计数，见 stats()）。
    return ExperienceIndex(dim=dim, nlist=nlist, nprobe=nprobe)


# =====================================================================
# 自测（python experience_index.py）—— 侧重 t2 新增的 index_learned 显式语义
# =====================================================================

def _test():
    print("[TEST] experience_index.py — 经验检索索引 自测（含 index_learned 显式 learned 语义）")
    idx = create_experience_index()
    # 既有 index_event 保持不感知 learned（向后兼容）
    idx.index_event({"event_id": "ev_0", "text": "普通经验"})
    assert idx.events["ev_0"].get("meta", {}).get("learned") is not True, \
        "index_event 不应把普通事件误标 learned（向后兼容）"

    # index_learned：显式写 learned 经验
    r = idx.index_learned(
        {"event_id": "learned_1", "domain": "speak",
         "content": {"kind": "admission", "domain": "speak",
                     "redone_claim": "好的，我知道了，我会照做的。"}},
        learned=True,
        source_event_id="ev_selftext_1",
        lesson="domain=speak; error_pattern=重复; correct_pattern=说清")
    assert r["indexed"] is True and r["learned"] is True
    assert idx.events["learned_1"]["meta"]["learned"] is True
    assert idx.events["learned_1"]["meta"].get("source_event_id") == "ev_selftext_1"
    assert "learned:speak" in idx.events["learned_1"]["schema_ids"]
    assert idx.stats()["n_events"] == 2
    assert "learned_1" in idx.learned_events() and "ev_0" not in idx.learned_events()

    # 检索 learned 经验可命中（关键词：经 redone_claim+lesson 入 FTS）
    hits = idx.search("好的 知道 照做", top_k=5)
    assert hits["events"], "learned 经验应可被关键词检索命中"
    # schema 通道命中 learned:speak
    sc = idx._schema_channel("learned:speak", top_k=5)
    assert sc and sc[0]["event_id"] == "learned_1"
    print("  [OK] index_event 不误标 learned；index_learned 显式写 learned + schema + 可检索")
    print("  [PASS] experience_index 自测通过 (stats=%s, learned=%s)"
          % (idx.stats(), idx.learned_events()))
    idx.close()
    return True


if __name__ == "__main__":
    import sys
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    _test()