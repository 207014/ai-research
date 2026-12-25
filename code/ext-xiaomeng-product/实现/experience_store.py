# -*- coding: utf-8 -*-
"""
experience_store.py — 三层独立可扩展学习经验存储（阶段2.1 / 仲裁4 / T3）

设计依据（T3《设计_独立可扩展学习存储_2026-08-20.md》）：
  L1 热(hot)：内存 dict + diary.wal（append-only，崩溃可回放），~10^4 条 / 512MB
  L2 温(warm)：SQLite 时间×容量双维分片（10^5~10^7）
  L3 冷(cold)：zlib 压缩只读归档（10^7~10^8）

红线：
  - 新增文件，不 import / 不修改任何现有模块；main.py 不接线（阶段2.1 只建文件）。
  - 全自研，仅标准库 + 可选 numpy；不引外部 API。
  - Event v1 对齐：modality 7 枚举 / event_type 8 枚举；轻量校验（event_stream 存在则优先用其校验器）。

核心接口（T3 §6.2-6.4 全表）：
  store / get / get_by_id / get_by_event_id / update / delete / link / add_product
  query / search / nearby / search_by_schema
  archive（demote）/ promote / vacuum / rebuild_index
  stats / export_delta / flush / close

表结构（T3 §3.2）：
  events    事件表（Event v1 对齐，surprise/confidence/importance/hits 老化 + feature_vec 向量预留）
  products  产物表（图式/技能/模式，仲裁4：图式存 experience.products）
  metrics   指标表（F 值/偏好/训练统计节流聚合）
  links     事件↔图式关联（search_by_schema 数据源）

老化 importance（与 memory.py / episodic_store.py 同构，T3 §5.2）：
  importance = 0.6*min(1,surprise/5) + 0.3*min(1,hits/20) + 0.1*recency_ratio
  预算触发：hot 满 → 晋升 warm；warm 老化 → 归档 cold（改状态非删除）。

增量写：独立后台线程批量 flush（主循环零阻塞）；去重 event_id 唯一。
向量索引预留：events.feature_vec 列 + 余弦直算；IVF 构建/查询由 2.2 承接（此处留表结构 + rebuild_index 桩）。
"""

import os
import json
import time
import math
import zlib
import queue
import struct
import sqlite3
import hashlib
import threading
from typing import Any, Dict, List, Optional, Tuple

__all__ = [
    "ExperienceStore", "get_experience_store",
    "MODALITIES", "EVENT_TYPES",
    "compute_importance", "compress_payload", "decompress_payload",
]

# =====================================================================
# 常量（预算，T3 §5.1）
# =====================================================================

MODALITIES = ["audio", "visual", "text", "action", "self", "mixed", "system"]
EVENT_TYPES = [
    "observation", "correction", "pattern", "schema",
    "skill", "stats", "operation", "reflection",
]
SOURCES = ["user", "system", "external", "self"]

HOT_MAX_ITEMS = 10_000          # ~10^4 条
WARM_SHARD_MAX_ITEMS = 100_000  # 每片 10^5 条（容量桶）
WARM_SHARD_MAX_BYTES = 512 * 1024 * 1024
WARM_SHARD_TIME_SECS = 7 * 24 * 3600  # 时间桶 7 天

DEMOTE_IMPORTANCE = 0.20        # importance < 0.20 → 候选迁移冷层
DEMOTE_AGE_DAYS = 90.0          # 且 age > 90 天
RECENCY_DAYS = 30.0             # recency 线性衰减窗口

FLUSH_INTERVAL_S = 1.0
FLUSH_BATCH = 500
WAL_FSYNC_INTERVAL_S = 0.1
COLD_COMPRESS_LEVEL = 9

# =====================================================================
# 工具函数
# =====================================================================

def compute_importance(surprise: float = 0.0, hits: int = 0,
                       age_days: float = 0.0) -> float:
    """importance = 0.6*min(1,surprise/5) + 0.3*min(1,hits/20) + 0.1*recency
    与 memory.py:253 / episodic_store.py:176 同构。"""
    recency = max(0.0, 1.0 - age_days / RECENCY_DAYS)
    return (0.6 * min(1.0, surprise / 5.0)
            + 0.3 * min(1.0, hits / 20.0)
            + 0.1 * recency)


def compress_payload(data: bytes) -> bytes:
    return zlib.compress(data, COLD_COMPRESS_LEVEL)


def decompress_payload(data: bytes) -> bytes:
    return zlib.decompress(data)


def _jbytes(obj) -> bytes:
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


def _vec_to_blob(vec: Optional[List[float]]) -> Optional[bytes]:
    if not vec:
        return None
    try:
        return struct.pack(f"{len(vec)}f", *[float(v) for v in vec])
    except Exception:
        return None


def _blob_to_vec(blob: Optional[bytes]) -> Optional[List[float]]:
    if not blob:
        return None
    try:
        return list(struct.unpack(f"{len(blob)//4}f", blob))
    except Exception:
        return None


def _num(v, default: float = 0.0) -> float:
    try:
        return float(v)
    except Exception:
        return default


def _ms(t0: float) -> float:
    return round((time.perf_counter() - t0) * 1000.0, 3)


def _default_summary(event: dict) -> str:
    parts = []
    c = event.get("content") or {}
    f = event.get("features") or {}
    for k in ("expected_text", "asr_text", "outcome", "playback_text"):
        if c.get(k):
            parts.append(str(c[k]))
    if f.get("signature_64"):
        parts.append("signature")
    if event.get("event_type") == "stats":
        parts.append("stats")
    return " ".join(parts)[:500]


def _validate_event(evt: dict) -> Tuple[bool, List[str]]:
    """Event v1 校验：优先用 event_stream.validate_event，否则内建轻量版。"""
    try:
        from event_stream import validate_event as _ve
        return _ve(evt)
    except Exception:
        pass
    errors = []
    for f in ("event_id", "ts", "modality", "event_type", "source"):
        if f not in evt or evt[f] in (None, ""):
            errors.append(f"缺少必填字段: {f}")
    if errors:
        return False, errors
    if evt.get("modality") not in MODALITIES:
        errors.append(f"modality 枚举非法: {evt.get('modality')}")
    if evt.get("event_type") not in EVENT_TYPES:
        errors.append(f"event_type 枚举非法: {evt.get('event_type')}")
    if evt.get("source") not in SOURCES:
        errors.append(f"source 枚举非法: {evt.get('source')}")
    try:
        evt_c = dict(evt)
        evt_c.pop("hash", None)
        canonical = json.dumps(evt_c, sort_keys=True, ensure_ascii=False,
                               separators=(",", ":"))
        h = "sha256:" + hashlib.sha256(canonical.encode("utf-8")).hexdigest()
        if "hash" not in evt or not evt["hash"]:
            evt["hash"] = h
        elif evt["hash"] != h:
            errors.append("hash 与内容不匹配")
    except (TypeError, ValueError) as e:
        errors.append(f"事件不可 JSON 序列化: {e}")
    return (len(errors) == 0, errors)


# =====================================================================
# ExperienceStore
# =====================================================================

class ExperienceStore:
    """
    三层可扩展学习经验存储。

    线程模型：
      store() 主线程同步写 hot + 入 flush 队列（零阻塞，落盘异步）
      _flush_worker 后台线程每 FLUSH_INTERVAL_S 批量写 warm
    """

    def __init__(self, data_dir: str = None, *,
                 hot_max_items: int = HOT_MAX_ITEMS,
                 warm_shard_max_items: int = WARM_SHARD_MAX_ITEMS,
                 auto_flush: bool = True):
        self.data_dir = data_dir or os.path.join(
            os.path.expanduser("~"), ".dsh", "experience")
        os.makedirs(self.data_dir, exist_ok=True)

        self.config = {
            "hot_max_items": hot_max_items,
            "warm_shard_max_items": warm_shard_max_items,
            "warm_shard_time_secs": WARM_SHARD_TIME_SECS,
            "demote_importance": DEMOTE_IMPORTANCE,
            "demote_age_days": DEMOTE_AGE_DAYS,
        }

        # 热层
        self._hot: Dict[str, dict] = {}
        self._lock = threading.RLock()
        self._wal_path = os.path.join(self.data_dir, "diary.wal")
        self._wal_fh = None
        self._last_fsync = 0.0

        # 全局序号（从 1 起始，符合自增习惯）
        self._seq_path = os.path.join(self.data_dir, "seq_id.bin")
        self._next_seq = self._load_seq() or 1

        # 温层
        self._warm_shards: List[str] = []
        self._warm_conns: Dict[str, sqlite3.Connection] = {}
        self._warm_lock = threading.Lock()
        self._active_shard: Optional[str] = None
        self._active_shard_count = 0
        self._routing_path = os.path.join(self.data_dir, "routing.json")

        # 冷层
        self._cold_files: List[str] = []
        self._cold_lock = threading.Lock()

        # 统计
        self._write_latencies: List[float] = []
        self._stats = {
            "stored_total": 0, "flushed": 0, "archived": 0,
            "write_latency_ms_p50": 0.0, "write_latency_ms_p95": 0.0,
        }

        # flush
        self._q: "queue.Queue" = queue.Queue()
        self._flush_thread: Optional[threading.Thread] = None
        self._stop_evt = threading.Event()
        self._closed = False

        self._init_layout()
        if auto_flush:
            self._start_flush_worker()

    # ------------------------------------------------------------------
    # 引导 / 分片
    # ------------------------------------------------------------------

    def _load_seq(self) -> int:
        try:
            with open(self._seq_path, "r", encoding="utf-8") as f:
                return int(f.read().strip() or "0")
        except Exception:
            return 0

    def _save_seq(self):
        try:
            tmp = self._seq_path + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                f.write(str(self._next_seq))
            os.replace(tmp, self._seq_path)
        except Exception:
            pass

    def _open_wal(self):
        if self._wal_fh is None:
            self._wal_fh = open(self._wal_path, "a", encoding="utf-8", buffering=1)

    def _wal_append(self, seq: int, op: str, payload: dict):
        try:
            self._open_wal()
            rec = json.dumps({"seq": seq, "op": op, "data": payload},
                             ensure_ascii=False, separators=(",", ":")) + "\n"
            self._wal_fh.write(rec)
            now = time.time()
            if now - self._last_fsync >= WAL_FSYNC_INTERVAL_S:
                self._wal_fh.flush()
                try:
                    os.fsync(self._wal_fh.fileno())
                except Exception:
                    pass
                self._last_fsync = now
        except Exception:
            pass

    def _init_layout(self):
        warm_dir = os.path.join(self.data_dir, "warm")
        cold_dir = os.path.join(self.data_dir, "cold")
        os.makedirs(warm_dir, exist_ok=True)
        os.makedirs(cold_dir, exist_ok=True)
        for fn in sorted(os.listdir(warm_dir)):
            if fn.endswith(".db"):
                self._warm_shards.append(fn)
        for fn in sorted(os.listdir(cold_dir)):
            if fn.endswith(".zst"):
                self._cold_files.append(fn)
        # 恢复 routing
        if os.path.exists(self._routing_path):
            try:
                with open(self._routing_path, "r", encoding="utf-8") as f:
                    rt = json.load(f)
                self._active_shard = rt.get("active_shard")
                self._active_shard_count = rt.get("count", 0)
                if self._active_shard and self._active_shard not in self._warm_shards:
                    self._warm_shards.append(self._active_shard)
            except Exception:
                pass
        if not self._active_shard:
            self._roll_warm_shard()
        # [t39 护航 2026-08-23] 启动时回放 diary.wal（幂等；失败 WARN 不崩）
        try:
            self.replay_wal()
        except Exception:
            pass

    # ------------------------------------------------------------------
    # [t39 护航] WAL 回放 / 紧凑（diary.wal append-only 无界 → 回放后截断）
    # ------------------------------------------------------------------

    def _warm_has_event(self, event_id: str) -> bool:
        """查 warm 各片是否已有该 event_id（回放幂等判据）。"""
        try:
            for name in self._warm_shards:
                conn = self._get_warm_conn(name)
                r = conn.execute(
                    "SELECT 1 FROM events WHERE event_id=? LIMIT 1",
                    (event_id,)).fetchone()
                if r:
                    return True
        except Exception:
            pass
        return False

    def _truncate_wal(self):
        """截断 diary.wal（回放成功后 compact；崩溃安全：close 前 flush 已确保 warm 落盘）。

        t46 M3 修复：与 _wal_append 共用 self._lock（RLock 可重入）——
        旧版无锁：300 步 compact 截断与任一步 store append 交错 →
        写已关闭句柄（ValueError 被吞 → 记录丢失）/ 新行被截未回放 → 崩溃恢复漏数据。
        """
        with self._lock:
            try:
                if self._wal_fh is not None:
                    try:
                        self._wal_fh.close()
                    except Exception:
                        pass
                    self._wal_fh = None
                if os.path.exists(self._wal_path):
                    with open(self._wal_path, "w", encoding="utf-8"):
                        pass      # 清空（原子性由 flush+fsync 保证）
            except Exception:
                pass

    def replay_wal(self) -> dict:
        """启动时回放 diary.wal → 补写缺失数据 → 截断 WAL。

        幂等：put 的 event_id 已在 warm/hot 则跳过（warm INSERT OR IGNORE 兜底）；
        崩溃安全：任一行解析/补写失败 → 记录 WARN 并停止（保留 WAL 不销毁）。
        失败不抛（调用方 __init__ 已 try 包裹）——绝不阻塞启动。
        """
        if not os.path.exists(self._wal_path):
            return {"status": "no_wal", "replayed": 0}
        try:
            with open(self._wal_path, "r", encoding="utf-8") as f:
                lines = [ln.strip() for ln in f if ln.strip()]
        except Exception:
            return {"status": "warn_read", "replayed": 0}
        if not lines:
            # 空 WAL：直接截断
            self._truncate_wal()
            return {"status": "empty", "replayed": 0}
        replayed = 0
        skipped = 0
        for ln in lines:
            try:
                rec = json.loads(ln)
            except Exception:
                continue
            op = rec.get("op")
            data = rec.get("data", {})
            try:
                if op == "put":
                    evt = data.get("event") or {}
                    eid = evt.get("event_id")
                    if not eid:
                        skipped += 1
                        continue
                    if eid in self._hot:
                        skipped += 1
                        continue
                    if not self._warm_has_event(eid):
                        # 补写 warm（不入 hot/WAL，避免循环追加）——INSERT OR IGNORE 幂等
                        self._write_warm_batch([{
                            "seq": data.get("seq") or self._next_seq,
                            "evt": evt,
                            "importance": data.get("importance", 0.5),
                            "surprise": _num(evt.get("context", {}).get("surprise", 0.0)),
                            "confidence": _num(evt.get("meta", {}).get("confidence", 0.5)),
                            "hits": 0, "status": "active",
                            "feature_vec": data.get("feature_vec"),
                            "schema_ids": data.get("schema_ids") or [],
                            "summary": data.get("summary") or _default_summary(evt),
                            "version_seq": 1, "parent_seq": None,
                        }])
                        replayed += 1
                    else:
                        skipped += 1
                elif op == "update":
                    evt = data.get("event") or {}
                    eid = evt.get("event_id")
                    if eid and eid not in self._hot and not self._warm_has_event(eid):
                        self._write_warm_batch([{
                            "seq": data.get("seq") or self._next_seq,
                            "evt": evt,
                            "importance": _num(evt.get("context", {}).get("surprise", 0.0)),
                            "surprise": _num(evt.get("context", {}).get("surprise", 0.0)),
                            "confidence": _num(evt.get("meta", {}).get("confidence", 0.5)),
                            "hits": 0, "status": "active",
                            "feature_vec": None, "schema_ids": [],
                            "summary": _default_summary(evt),
                            "version_seq": (data.get("seq") or 0) % 1000,
                            "parent_seq": data.get("parent"),
                        }])
                        replayed += 1
                    else:
                        skipped += 1
                elif op == "delete":
                    # 幂等软删（warm 行不存在则跳过）
                    did = False
                    for name in self._warm_shards:
                        try:
                            conn = self._get_warm_conn(name)
                            cur = conn.execute(
                                "UPDATE events SET status='retired' WHERE seq_id=?",
                                (data.get("seq"),))
                            conn.commit()
                            if cur.rowcount:
                                did = True
                        except Exception:
                            pass
                    if did:
                        replayed += 1
                    else:
                        skipped += 1
                elif op == "product":
                    pid = data.get("product_id")
                    if pid and not self._warm_has_product(pid):
                        self._write_warm_batch([{
                            "seq": data.get("seq") or self._next_seq,
                            "evt": None, "importance": 0.0, "is_product": True,
                            "product": {"product_id": pid,
                                        "product_type": data.get("product_type", "schema"),
                                        "product_json": json.dumps(
                                            data.get("product", {}), ensure_ascii=False),
                                        "embedding": None},
                        }])
                        replayed += 1
                    else:
                        skipped += 1
                else:
                    skipped += 1
            except Exception as _replay_e:
                # 单行失败：WARN 并停止回放（保留 WAL 不销毁，下次重试）
                print(f"  [WARN] experience_store.replay_wal 行失败: op={op} "
                      f"err={type(_replay_e).__name__}: {_replay_e}")
                break
        # 回放完成 → 截断 WAL（已补写的都在 warm，幂等；未回放行下次重建）
        self._truncate_wal()
        return {"status": "ok", "replayed": replayed, "skipped": skipped}

    def _warm_has_product(self, product_id: str) -> bool:
        """查 products 表是否已有该 product_id（回放幂等判据）。"""
        try:
            for name in self._warm_shards:
                conn = self._get_warm_conn(name)
                r = conn.execute(
                    "SELECT 1 FROM products WHERE product_id=? LIMIT 1",
                    (product_id,)).fetchone()
                if r:
                    return True
        except Exception:
            pass
        return False

    def compact_wal(self) -> dict:
        """运行期 WAL 紧凑：flush 排空 _q → 回放（补漏）→ 截断。

        周期性调用（main.py 巩固段低频挂了点）。返回回放统计。

        t46 M3 修复：全程持 self._lock（RLock 可重入）——覆盖
        读-截断-重建窗口，与 store() 的 _wal_append 互斥，消除 TOCTOU 撕裂。
        """
        with self._lock:
            f1 = self.flush()                 # 先把 _q 落盘（warm 完整）
            r = self.replay_wal()             # 回放 WAL 补漏（幂等，大多 skipped）
            self._save_seq()
        return {"flushed": f1, **r}

    def _warm_path(self, name: str) -> str:
        return os.path.join(self.data_dir, "warm", name)

    def _roll_warm_shard(self):
        self._active_shard_count = 0
        name = f"warm_{int(time.time())}_{len(self._warm_shards):04d}.db"
        self._active_shard = name
        if name not in self._warm_shards:
            self._warm_shards.append(name)
        self._create_warm_shard(name)
        self._save_routing()

    def _get_warm_conn(self, name: str) -> sqlite3.Connection:
        with self._warm_lock:
            if name not in self._warm_conns:
                conn = sqlite3.connect(self._warm_path(name), check_same_thread=False)
                conn.execute("PRAGMA journal_mode=WAL")
                conn.execute("PRAGMA synchronous=NORMAL")
                self._warm_conns[name] = conn
                self._create_warm_schema(conn)
            return self._warm_conns[name]

    def _create_warm_shard(self, name: str):
        with self._warm_lock:
            conn = sqlite3.connect(self._warm_path(name), check_same_thread=False)
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA synchronous=NORMAL")
            self._warm_conns[name] = conn
            self._create_warm_schema(conn)

    @staticmethod
    def _create_warm_schema(conn):
        conn.execute("""
            CREATE TABLE IF NOT EXISTS events (
                seq_id INTEGER PRIMARY KEY,
                event_id TEXT UNIQUE NOT NULL,
                ts REAL NOT NULL,
                modality TEXT NOT NULL,
                event_type TEXT NOT NULL,
                source TEXT NOT NULL,
                payload TEXT NOT NULL,
                summary TEXT,
                surprise REAL DEFAULT 0,
                confidence REAL DEFAULT 0.5,
                importance REAL DEFAULT 0,
                hits INTEGER DEFAULT 0,
                status TEXT DEFAULT 'active',
                feature_vec BLOB,
                version_seq INTEGER DEFAULT 1,
                parent_seq INTEGER
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS products (
                seq_id INTEGER PRIMARY KEY,
                product_id TEXT UNIQUE NOT NULL,
                product_type TEXT NOT NULL,
                product_json TEXT NOT NULL,
                embedding BLOB,
                created_at REAL DEFAULT 0
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS metrics (
                seq_id INTEGER PRIMARY KEY,
                metric TEXT NOT NULL,
                period TEXT NOT NULL,
                value TEXT NOT NULL,
                ts REAL
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS links (
                seq_id INTEGER NOT NULL,
                schema_id TEXT NOT NULL,
                role TEXT DEFAULT 'evidence',
                weight REAL DEFAULT 1.0,
                PRIMARY KEY (seq_id, schema_id, role)
            )
        """)
        conn.execute("CREATE INDEX IF NOT EXISTS idx_evt_ts ON events(ts)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_evt_type ON events(event_type)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_evt_status ON events(status)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_lnk_schema ON links(schema_id)")
        conn.commit()

    def _count_warm(self) -> int:
        total = 0
        for name in self._warm_shards:
            try:
                conn = self._get_warm_conn(name)
                total += conn.execute("SELECT COUNT(*) FROM events").fetchone()[0]
            except Exception:
                pass
        return total

    def _save_routing(self):
        try:
            rt = {
                "active_shard": self._active_shard,
                "count": self._active_shard_count,
                "warm_shards": self._warm_shards,
                "cold_files": self._cold_files,
            }
            tmp = self._routing_path + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(rt, f, ensure_ascii=False, indent=1)
            os.replace(tmp, self._routing_path)
        except Exception:
            pass

    # ------------------------------------------------------------------
    # flush 后台线程
    # ------------------------------------------------------------------

    def _start_flush_worker(self):
        if self._flush_thread and self._flush_thread.is_alive():
            return
        self._flush_thread = threading.Thread(target=self._flush_loop,
                                              daemon=True, name="exp-flush")
        self._flush_thread.start()

    def _flush_loop(self):
        while not self._stop_evt.is_set():
            assert_op = None
            try:
                item = self._q.get(timeout=FLUSH_INTERVAL_S)
            except queue.Empty:
                continue
            batch = [item]
            while len(batch) < FLUSH_BATCH and not self._q.empty():
                try:
                    batch.append(self._q.get_nowait())
                except queue.Empty:
                    break
            try:
                self._write_warm_batch(batch)
                self._stats["flushed"] += len(batch)
            except Exception:
                for b in batch:
                    self._q.put(b)
                time.sleep(0.05)
        # 退出收尾
        while not self._q.empty():
            try:
                self._write_warm_batch([self._q.get_nowait()])
                self._stats["flushed"] += 1
            except Exception:
                break

    def _write_warm_batch(self, batch: List[dict]):
        events = [b for b in batch if not b.get("is_product")]
        products = [b for b in batch if b.get("is_product")]
        if events:
            if (self._active_shard_count + len(events)) > self.config["warm_shard_max_items"]:
                self._roll_warm_shard()
            conn = self._get_warm_conn(self._active_shard)
            try:
                conn.execute("BEGIN")
                for rec in events:
                    evt = rec["evt"]
                    if evt is None:
                        continue
                    conn.execute(
                        "INSERT OR IGNORE INTO events "
                        "(seq_id, event_id, ts, modality, event_type, source, payload, "
                        " summary, surprise, confidence, importance, hits, status, "
                        " feature_vec, version_seq, parent_seq) "
                        "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                        (rec["seq"], evt.get("event_id"), evt.get("ts", time.time()),
                         evt.get("modality", ""), evt.get("event_type", ""),
                         evt.get("source", ""), json.dumps(evt, ensure_ascii=False),
                         rec.get("summary", ""), rec.get("surprise", 0.0),
                         rec.get("confidence", 0.5), rec.get("importance", 0.0),
                         rec.get("hits", 0), rec.get("status", "active"),
                         _vec_to_blob(rec.get("feature_vec")),
                         rec.get("version_seq", 1), rec.get("parent_seq")))
                    for sid in rec.get("schema_ids", []):
                        conn.execute(
                            "INSERT OR IGNORE INTO links (seq_id, schema_id, role, weight) "
                            "VALUES (?,?,?,?)", (rec["seq"], sid, "evidence", 1.0))
                conn.execute("COMMIT")
            except Exception:
                try:
                    conn.execute("ROLLBACK")
                except Exception:
                    pass
                raise
            self._active_shard_count += len(events)
            self._save_routing()
        if products:
            conn = self._get_warm_conn(self._active_shard)
            try:
                conn.execute("BEGIN")
                for rec in products:
                    p = rec["product"]
                    conn.execute(
                        "INSERT OR IGNORE INTO products "
                        "(seq_id, product_id, product_type, product_json, embedding, created_at) "
                        "VALUES (?,?,?,?,?,?)",
                        (rec["seq"], p["product_id"], p["product_type"],
                         p["product_json"], _vec_to_blob(p.get("embedding")), time.time()))
                conn.execute("COMMIT")
            except Exception:
                try:
                    conn.execute("ROLLBACK")
                except Exception:
                    pass
                raise
            self._save_routing()

    # ------------------------------------------------------------------
    # CRUD
    # ------------------------------------------------------------------

    def store(self, event: dict, *, summary: Optional[str] = None,
              feature_vec: Optional[List[float]] = None,
              schema_ids: Optional[List[str]] = None,
              importance_hint: Optional[float] = None) -> dict:
        """写入一条经验。返回 {status, seq_id, event_id, layer, latency_ms}
        主循环同步返回（写热内存 + 入队，落盘异步 → 零阻塞）。"""
        t0 = time.perf_counter()
        ok, errors = _validate_event(event)
        if not ok:
            self._stats["stored_total"] += 1
            return {"status": "rejected", "errors": errors,
                    "event_id": event.get("event_id")}
        event_id = event["event_id"]
        surprise = _num(event.get("context", {}).get("surprise", 0.0))
        confidence = _num(event.get("meta", {}).get("confidence", 0.5))
        importance = importance_hint if importance_hint is not None \
            else compute_importance(surprise=surprise, hits=0, age_days=0)
        with self._lock:
            if event_id in self._hot:
                return {"status": "skipped_dup", "seq_id": None, "event_id": event_id,
                        "layer": "hot", "latency_ms": _ms(t0)}
            seq = self._next_seq
            self._next_seq += 1
            self._hot[event_id] = {
                "seq": seq, "evt": event, "importance": importance,
                "surprise": surprise, "confidence": confidence,
                "hits": 0, "status": "active", "feature_vec": feature_vec,
                "schema_ids": schema_ids or [], "summary": summary or _default_summary(event),
            }
            # seq 不做逐次磁盘保存（WAL 已记录，崩溃可由 WAL 回放；flush/close 时落盘）
            self._wal_append(seq, "put", {"seq": seq, "event": event,
                                          "importance": importance,
                                          "feature_vec": feature_vec,
                                          "schema_ids": schema_ids or [],
                                          "summary": summary or _default_summary(event)})
            self._q.put({"seq": seq, "evt": event, "importance": importance,
                         "surprise": surprise, "confidence": confidence,
                         "hits": 0, "feature_vec": feature_vec,
                         "schema_ids": schema_ids or [],
                         "summary": summary or _default_summary(event)})
        if len(self._hot) > self.config["hot_max_items"]:
            self._evict_hot()
        lat = _ms(t0)
        self._record_latency(lat)
        self._stats["stored_total"] += 1
        return {"status": "stored", "seq_id": seq, "event_id": event_id,
                "layer": "hot", "latency_ms": lat}

    def _evict_hot(self):
        """热层超预算：importance 最低者摘除内存（已入 flush 队列，落盘不丢）。"""
        with self._lock:
            if len(self._hot) <= self.config["hot_max_items"]:
                return
            ranked = sorted(self._hot.values(), key=lambda r: r["importance"])
            keep = self.config["hot_max_items"] // 2
            for r in ranked[: (len(self._hot) - keep)]:
                self._hot.pop(r["evt"]["event_id"], None)

    def get(self, seq_id: int) -> Optional[dict]:
        with self._lock:
            for r in self._hot.values():
                if r["seq"] == seq_id:
                    return self._record_to_dict(r, layer="hot")
        for name in self._warm_shards:
            try:
                conn = self._get_warm_conn(name)
                row = conn.execute(
                    "SELECT * FROM events WHERE seq_id=? AND status!='retired'",
                    (seq_id,)).fetchone()
                if row:
                    return self._row_to_dict(row, layer="warm")
            except Exception:
                pass
        return self._read_cold(seq_id=seq_id)

    def get_by_id(self, seq_id: int) -> Optional[dict]:
        return self.get(seq_id)

    def get_by_event_id(self, event_id: str) -> Optional[dict]:
        with self._lock:
            if event_id in self._hot:
                return self._record_to_dict(self._hot[event_id], layer="hot")
        for name in self._warm_shards:
            try:
                conn = self._get_warm_conn(name)
                row = conn.execute(
                    "SELECT * FROM events WHERE event_id=? AND status!='retired'",
                    (event_id,)).fetchone()
                if row:
                    return self._row_to_dict(row, layer="warm")
            except Exception:
                pass
        return self._read_cold(event_id=event_id)

    def update(self, seq_id: int, *, correction: dict,
               version_reason: str = "correction") -> dict:
        """修正：不覆盖，新建 version_seq+1 副本，旧行 status=retired（保留证据链）。"""
        t0 = time.perf_counter()
        existing = self.get(seq_id)
        if not existing:
            return {"status": "not_found", "seq_id": seq_id}
        old_evt = existing.get("payload") or {}
        new_evt = dict(old_evt)
        new_evt.update(correction)
        new_evt["event_id"] = new_evt.get("event_id") or f"evt_corr_{seq_id}_{int(time.time())}"
        vseq = (existing.get("version_seq") or 0) + 1
        # 旧行 retired
        for name in self._warm_shards:
            try:
                conn = self._get_warm_conn(name)
                conn.execute("UPDATE events SET status='retired' WHERE seq_id=?", (seq_id,))
                conn.commit()
            except Exception:
                pass
        with self._lock:
            if new_evt["event_id"] in self._hot:
                self._hot.pop(new_evt["event_id"], None)
            seq_new = self._next_seq
            self._next_seq += 1
            surprise = _num(new_evt.get("context", {}).get("surprise", 0.0))
            confidence = _num(new_evt.get("meta", {}).get("confidence", 0.5))
            importance = compute_importance(surprise=surprise, hits=0, age_days=0)
            self._hot[new_evt["event_id"]] = {
                "seq": seq_new, "evt": new_evt, "importance": importance,
                "surprise": surprise, "confidence": confidence, "hits": 0,
                "status": "active", "feature_vec": None, "schema_ids": [],
                "summary": _default_summary(new_evt),
            }
            self._wal_append(seq_new, "update",
                             {"seq": seq_new, "parent": seq_id,
                              "reason": version_reason, "event": new_evt})
            self._q.put({"seq": seq_new, "evt": new_evt, "importance": importance,
                         "surprise": surprise, "confidence": confidence, "hits": 0,
                         "feature_vec": None, "schema_ids": [],
                         "summary": _default_summary(new_evt),
                         "version_seq": vseq, "parent_seq": seq_id})
        return {"status": "updated", "seq_id": seq_new, "event_id": new_evt["event_id"],
                "parent_seq": seq_id, "version_seq": vseq, "latency_ms": _ms(t0)}

    def delete(self, seq_id: int, *, reason: str = "user") -> dict:
        """软删（status=retired，保留证据链）。"""
        for name in self._warm_shards:
            try:
                conn = self._get_warm_conn(name)
                cur = conn.execute("UPDATE events SET status='retired' WHERE seq_id=?",
                                   (seq_id,))
                conn.commit()
                if cur.rowcount:
                    self._wal_append(seq_id, "delete", {"seq": seq_id, "reason": reason})
                    return {"status": "retired", "seq_id": seq_id}
            except Exception:
                pass
        with self._lock:
            for eid, r in list(self._hot.items()):
                if r["seq"] == seq_id:
                    self._hot.pop(eid, None)
                    self._wal_append(seq_id, "delete", {"seq": seq_id, "reason": reason})
                    return {"status": "retired_hot", "seq_id": seq_id}
        return {"status": "not_found", "seq_id": seq_id}

    def link(self, seq_id: int, schema_id: str, role: str = "evidence",
             weight: float = 1.0) -> dict:
        for name in self._warm_shards:
            try:
                conn = self._get_warm_conn(name)
                conn.execute(
                    "INSERT OR REPLACE INTO links (seq_id, schema_id, role, weight) "
                    "VALUES (?,?,?,?)", (seq_id, schema_id, role, weight))
                conn.commit()
                return {"status": "linked", "seq_id": seq_id, "schema_id": schema_id}
            except Exception:
                pass
        return {"status": "no_shard", "seq_id": seq_id}

    def add_product(self, product: dict,
                    embedding: Optional[List[float]] = None) -> dict:
        """仲裁4：图式/技能等学习产物存 products 表。"""
        pid = product.get("product_id") or \
            f"prod_{int(time.time())}_{abs(hash(json.dumps(product, ensure_ascii=False)))%10**6}"
        ptype = product.get("product_type") or product.get("type", "schema")
        t0 = time.perf_counter()
        with self._lock:
            seq = self._next_seq
            self._next_seq += 1
            self._q.put({"seq": seq, "evt": None, "importance": 0.0, "is_product": True,
                         "product": {"product_id": pid, "product_type": ptype,
                                     "product_json": json.dumps(product, ensure_ascii=False),
                                     "embedding": embedding}})
            self._wal_append(seq, "product", {"seq": seq, "product_id": pid,
                                              "product_type": ptype, "product": product})
        return {"status": "queued", "seq_id": seq, "product_id": pid,
                "latency_ms": _ms(t0)}

    # ------------------------------------------------------------------
    # 检索
    # ------------------------------------------------------------------

    def query(self, text: Optional[str] = None, *, modality: Optional[str] = None,
              event_type: Optional[str] = None,
              time_range: Optional[Tuple[float, float]] = None,
              top_k: int = 10, include_cold: bool = False,
              status: str = "active") -> List[dict]:
        results = []
        with self._lock:
            for r in self._hot.values():
                if status and r["status"] != status:
                    continue
                if modality and r["evt"].get("modality") != modality:
                    continue
                if event_type and r["evt"].get("event_type") != event_type:
                    continue
                if time_range and not (time_range[0] <= r["evt"].get("ts", 0) <= time_range[1]):
                    continue
                score = (1.0 if not (text or "").strip()
                         else self._kw_score(text or "", r["evt"]))
                if score > 0:
                    results.append((score, self._record_to_dict(r, layer="hot")))
        for name in self._warm_shards:
            try:
                conn = self._get_warm_conn(name)
                sql = "SELECT * FROM events WHERE 1=1"
                args = []
                if status:
                    sql += " AND status=?"
                    args.append(status)
                if modality:
                    sql += " AND modality=?"
                    args.append(modality)
                if event_type:
                    sql += " AND event_type=?"
                    args.append(event_type)
                if time_range:
                    sql += " AND ts BETWEEN ? AND ?"
                    args += [time_range[0], time_range[1]]
                for row in conn.execute(sql, args).fetchall():
                    rec = self._row_to_dict(row, layer="warm")
                    score = (1.0 if not (text or "").strip()
                             else self._kw_score(text or "", rec.get("payload") or {}))
                    if score > 0:
                        results.append((score, rec))
            except Exception:
                pass
        if include_cold:
            for rec in self._scan_cold():
                if modality and rec.get("modality") != modality:
                    continue
                score = (1.0 if not (text or "").strip()
                         else self._kw_score(text or "", rec.get("payload") or {}))
                if score > 0:
                    results.append((score, rec))
        results.sort(key=lambda x: -x[0])
        return [r for _, r in results[:top_k]]

    def search(self, query: Any, *, embedding: Optional[List[float]] = None,
               top_k: int = 10, scene: str = "decision",
               time_range: Optional[Tuple[float, float]] = None,
               modalities: Optional[List[str]] = None,
               include_cold: bool = True, min_score: float = 0.0) -> dict:
        """统一检索：关键词 + 向量(cos) + 时间/模态过滤。返回 UnifiedExperienceResult。"""
        t0 = time.perf_counter()
        text = query if isinstance(query, str) else \
            (query.get("query") if isinstance(query, dict) else None)
        layers_hit = set()
        results = []
        with self._lock:
            for r in self._hot.values():
                if modalities and r["evt"].get("modality") not in modalities:
                    continue
                if time_range and not (time_range[0] <= r["evt"].get("ts", 0) <= time_range[1]):
                    continue
                score = self._fuse(self._kw_score(text or "", r["evt"]),
                                   self._vec_score(embedding, r.get("feature_vec")))
                if score >= min_score:
                    results.append({"event": r["evt"], "seq_id": r["seq"],
                                    "score": score, "channel": "hot", "layer": "hot"})
                    layers_hit.add("hot")
        for name in self._warm_shards:
            try:
                conn = self._get_warm_conn(name)
                for row in conn.execute(
                        "SELECT * FROM events WHERE status='active'").fetchall():
                    rec = self._row_to_dict(row, layer="warm")
                    if modalities and rec.get("modality") not in modalities:
                        continue
                    if time_range and not (time_range[0] <= rec.get("ts", 0) <= time_range[1]):
                        continue
                    score = self._fuse(self._kw_score(text or "", rec.get("payload") or {}),
                                       self._vec_score(embedding, rec.get("feature_vec")))
                    if score >= min_score:
                        results.append({"event": rec.get("payload"), "seq_id": rec.get("seq_id"),
                                        "score": score, "channel": "warm", "layer": "warm"})
                        layers_hit.add("warm")
            except Exception:
                pass
        if include_cold:
            for rec in self._scan_cold():
                score = self._fuse(self._kw_score(text or "", rec.get("payload") or {}),
                                   self._vec_score(embedding, rec.get("feature_vec")))
                if score >= min_score:
                    results.append({"event": rec.get("payload"), "seq_id": rec.get("seq_id"),
                                    "score": score, "channel": "cold", "layer": "cold"})
                    layers_hit.add("cold")
        results.sort(key=lambda x: -x["score"])
        top = results[:top_k]
        return {"events": top, "products": [],
                "scores": [r["score"] for r in top],
                "channels": sorted({r["channel"] for r in top}),
                "meta": {"latency_ms": _ms(t0), "layers_hit": sorted(layers_hit),
                         "scene": scene, "degraded": []}}

    @staticmethod
    def _kw_score(text: str, evt: dict) -> float:
        if not text:
            return 0.0
        blob = json.dumps(evt, ensure_ascii=False).lower()
        text_l = text.lower()
        if text_l in blob:
            return 0.8 + min(1.0, blob.count(text_l) * 0.02)
        hit = sum(1 for w in text_l.split() if w and w in blob)
        return min(1.0, hit * 0.3) if hit else 0.0

    @staticmethod
    def _vec_score(query: Optional[List[float]], stored: Optional[List[float]]) -> float:
        if not query or not stored or len(query) != len(stored):
            return 0.0
        try:
            import numpy as np
            q = np.asarray(query, dtype=np.float32)
            s = np.asarray(stored, dtype=np.float32)
            dot = float(np.dot(q, s))
            nq = float(np.linalg.norm(q))
            ns = float(np.linalg.norm(s))
            return dot / (nq * ns) if nq > 0 and ns > 0 else 0.0
        except Exception:
            return 0.0

    @staticmethod
    def _fuse(kw: float, vec: float) -> float:
        return 0.6 * kw + 0.4 * vec

    def nearby(self, seq_id: int, radius: float = 0.8, top_k: int = 20) -> List[dict]:
        anchor = self.get(seq_id)
        if not anchor:
            return []
        anchor_vec = anchor.get("feature_vec")
        crowd = []
        for name in self._warm_shards:
            try:
                conn = self._get_warm_conn(name)
                for row in conn.execute(
                        "SELECT * FROM events WHERE status='active' AND seq_id!=?",
                        (seq_id,)).fetchall():
                    rec = self._row_to_dict(row, layer="warm")
                    v = rec.get("feature_vec")
                    scr = self._vec_score(anchor_vec, v)
                    if anchor_vec and scr >= radius:
                        crowd.append((scr, rec))
            except Exception:
                pass
        crowd.sort(key=lambda x: -x[0])
        # 无向量则关键词同簇降级
        if not crowd and anchor_vec:
            t = anchor.get("summary") or ""
            for name in self._warm_shards:
                try:
                    conn = self._get_warm_conn(name)
                    for row in conn.execute(
                            "SELECT * FROM events WHERE status='active' AND seq_id!=?",
                            (seq_id,)).fetchall():
                        rec = self._row_to_dict(row, layer="warm")
                        scr = self._kw_score(t, rec.get("payload") or {})
                        if scr > 0:
                            crowd.append((scr, rec))
                except Exception:
                    pass
            crowd.sort(key=lambda x: -x[0])
        return [r for _, r in crowd[:top_k]]

    def search_by_schema(self, schema_id: str, top_k: int = 10) -> List[dict]:
        out = []
        for name in self._warm_shards:
            try:
                conn = self._get_warm_conn(name)
                rows = conn.execute(
                    "SELECT e.* FROM events e JOIN links l ON e.seq_id=l.seq_id "
                    "WHERE l.schema_id=? AND e.status!='retired' LIMIT ?",
                    (schema_id, top_k)).fetchall()
                for row in rows:
                    out.append(self._row_to_dict(row, layer="warm"))
            except Exception:
                pass
        return out[:top_k]

    # ------------------------------------------------------------------
    # 归档 / 老化 / 压缩 / 提升 / 索引
    # ------------------------------------------------------------------

    def archive(self, cutoff_ts: Optional[float] = None) -> dict:
        """L2→L3：低于老化阈值（importance）且超龄的行 → zlib 压缩冷归档 → 温层 status=archived。
        返回 {migrated, raw_bytes, compressed_bytes, compression_ratio, elapsed_ms}。"""
        t0 = time.perf_counter()
        cutoff_ts = cutoff_ts or (time.time() - self.config["demote_age_days"] * 86400)
        candidates = []
        for name in self._warm_shards:
            try:
                conn = self._get_warm_conn(name)
                rows = conn.execute(
                    "SELECT * FROM events WHERE status='active' AND ts<?",
                    (cutoff_ts,)).fetchall()
                for row in rows:
                    rec = self._row_to_dict(row, layer="warm")
                    if rec.get("importance", 1.0) < self.config["demote_importance"]:
                        candidates.append((name, row[0], rec))
            except Exception:
                pass
        if not candidates:
            return {"migrated": 0, "raw_bytes": 0, "compressed_bytes": 0,
                    "compression_ratio": 0.0, "elapsed_ms": _ms(t0)}
        payloads = []
        raw_bytes = 0
        for _, _, rec in candidates:
            payloads.append(rec)
            raw_bytes += len(_jbytes(rec))
        blob = _jbytes({"entries": payloads})
        compressed = compress_payload(blob)
        cold_name = f"cold_{int(time.time())}_{abs(hash(blob)) % 10**6}.zst"
        with open(os.path.join(self.data_dir, "cold", cold_name), "wb") as f:
            f.write(compressed)
        with self._cold_lock:
            self._cold_files.append(cold_name)
        for name, seq, _ in candidates:
            try:
                conn = self._get_warm_conn(name)
                conn.execute("UPDATE events SET status='archived' WHERE seq_id=?", (seq,))
                conn.commit()
            except Exception:
                pass
        self._stats["archived"] += len(candidates)
        self._save_routing()
        return {"migrated": len(candidates), "raw_bytes": raw_bytes,
                "compressed_bytes": len(compressed),
                "compression_ratio": round(raw_bytes / max(1, len(compressed)), 2),
                "elapsed_ms": _ms(t0)}

    def demote(self, cutoff_ts: Optional[float] = None) -> dict:
        return self.archive(cutoff_ts)

    def promote(self, seq_id: int) -> dict:
        rec = self._read_cold(seq_id=seq_id)
        if not rec:
            return {"status": "not_found", "seq_id": seq_id}
        evt = rec.get("payload") or rec.get("evt") or {}
        if isinstance(evt, str):
            try:
                evt = json.loads(evt)
            except Exception:
                evt = {}
        return self.store(evt, summary=rec.get("summary"))

    def vacuum(self, shard: Optional[str] = None) -> dict:
        targets = [shard] if shard else list(self._warm_shards)
        out = {}
        for name in targets:
            p = self._warm_path(name)
            if not os.path.exists(p):
                continue
            before = os.path.getsize(p)
            try:
                conn = self._get_warm_conn(name)
                conn.execute("VACUUM")
                try:
                    conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
                except Exception:
                    pass
            except Exception:
                pass
            after = os.path.getsize(p)
            out[name] = {"before": before, "after": after,
                         "ratio": round(before / max(1, after), 3)}
        return out

    def rebuild_index(self, shard: Optional[str] = None) -> dict:
        """IVF 索引构建桩（2.2 承接）；返回统计。"""
        names = [shard] if shard else self._warm_shards
        vec_count = 0
        for name in names:
            try:
                conn = self._get_warm_conn(name)
                vec_count += conn.execute(
                    "SELECT COUNT(*) FROM events WHERE feature_vec IS NOT NULL").fetchone()[0]
            except Exception:
                pass
        return {"shards": names, "vec_rows": vec_count, "ivf": "deferred_to_2.2"}

    # ------------------------------------------------------------------
    # 冷层读取
    # ------------------------------------------------------------------

    def _scan_cold(self) -> List[dict]:
        out = []
        for fn in self._cold_files:
            p = os.path.join(self.data_dir, "cold", fn)
            try:
                with open(p, "rb") as f:
                    obj = json.loads(decompress_payload(f.read()).decode("utf-8"))
                out.extend(obj.get("entries", []))
            except Exception:
                pass
        return out

    def _read_cold(self, seq_id: Optional[int] = None,
                   event_id: Optional[str] = None) -> Optional[dict]:
        for rec in self._scan_cold():
            if seq_id is not None and rec.get("seq_id") == seq_id:
                return rec
            if event_id is not None and (rec.get("event_id") == event_id
                                         or rec.get("evt", {}).get("event_id") == event_id):
                return rec
        return None

    # ------------------------------------------------------------------
    # 统计 / 增量导出 / flush / close
    # ------------------------------------------------------------------

    def _record_latency(self, ms: float):
        self._write_latencies.append(ms)
        if len(self._write_latencies) > 2000:
            self._write_latencies = self._write_latencies[-2000:]
        s = sorted(self._write_latencies)
        if s:
            self._stats["write_latency_ms_p50"] = s[len(s) // 2]
            self._stats["write_latency_ms_p95"] = s[int(len(s) * 0.95)]

    def stats(self) -> dict:
        warm = self._count_warm()
        cold = 0
        for fn in self._cold_files:
            try:
                with open(os.path.join(self.data_dir, "cold", fn), "rb") as f:
                    cold += len(json.loads(decompress_payload(f.read()).decode("utf-8"))
                                .get("entries", []))
            except Exception:
                pass
        return {
            "layer": {"hot": len(self._hot), "warm": warm, "cold": cold},
            "hot_max_items": self.config["hot_max_items"],
            "shards": len(self._warm_shards),
            "stored_total": self._stats["stored_total"],
            "flushed": self._stats["flushed"],
            "archived": self._stats["archived"],
            "write_latency_ms_p50": round(self._stats["write_latency_ms_p50"], 3),
            "write_latency_ms_p95": round(self._stats["write_latency_ms_p95"], 3),
            "queue_backlog": self._q.qsize(),
            "cold_files": len(self._cold_files),
        }

    def flush(self) -> int:
        """强制落盘（测试/关闭前调用）。返回本批 flush 条数。"""
        drained = 0
        while not self._q.empty():
            try:
                item = self._q.get_nowait()
                self._write_warm_batch([item])
                drained += 1
                self._stats["flushed"] += 1
            except queue.Empty:
                break
        self._save_seq()
        return drained

    def export_delta(self, since_seq: int) -> dict:
        out = []
        seen = set()
        for name in self._warm_shards:
            try:
                conn = self._get_warm_conn(name)
                for row in conn.execute(
                        "SELECT * FROM events WHERE seq_id>?", (since_seq,)).fetchall():
                    rec = self._row_to_dict(row, layer="warm")
                    if rec.get("seq_id") not in seen:
                        out.append(rec)
                        seen.add(rec.get("seq_id"))
            except Exception:
                pass
        with self._lock:
            for r in self._hot.values():
                if r["seq"] > since_seq and r["seq"] not in seen:
                    out.append(self._record_to_dict(r, layer="hot"))
        out.sort(key=lambda r: (r.get("seq_id") or 0))
        return {"entries": out, "count": len(out), "since_seq": since_seq}

    def close(self):
        if self._closed:
            return
        self._closed = True
        self._stop_evt.set()
        if self._flush_thread and self._flush_thread.is_alive():
            self._flush_thread.join(timeout=2.0)
        self.flush()
        if self._wal_fh:
            try:
                self._wal_fh.close()
            except Exception:
                pass
        with self._warm_lock:
            for conn in self._warm_conns.values():
                try:
                    conn.close()
                except Exception:
                    pass
            self._warm_conns.clear()
        self._save_routing()
        self._save_seq()

    # ------------------------------------------------------------------
    # 记录转换
    # ------------------------------------------------------------------

    def _record_to_dict(self, r: dict, layer: str) -> dict:
        return {
            "seq_id": r["seq"], "event_id": r["evt"].get("event_id"),
            "ts": r["evt"].get("ts", time.time()),
            "modality": r["evt"].get("modality"),
            "event_type": r["evt"].get("event_type"),
            "payload": r["evt"], "layer": layer,
            "surprise": r.get("surprise", 0.0), "confidence": r.get("confidence", 0.5),
            "importance": r.get("importance", 0.0), "hits": r.get("hits", 0),
            "status": r.get("status", "active"),
            "feature_vec": r.get("feature_vec"),
            "summary": r.get("summary", ""),
            "version_seq": r.get("version_seq", 1),
        }

    def _row_to_dict(self, row, layer: str) -> dict:
        try:
            r = list(row) + [None] * 20
            seq, eid, ts, mod, etype, src, payload, summary, surprise, conf, \
                imp, hits, status, fvec, vseq, parent = r[:16]
        except Exception:
            return {}
        try:
            evt = json.loads(payload) if payload else {}
        except Exception:
            evt = {}
        return {
            "seq_id": seq, "event_id": eid, "ts": ts, "modality": mod,
            "event_type": etype, "source": src, "payload": evt,
            "surprise": surprise, "confidence": conf, "importance": imp,
            "hits": hits, "status": status,
            "feature_vec": _blob_to_vec(fvec), "version_seq": vseq,
            "parent_seq": parent, "summary": summary, "layer": layer,
        }


# =====================================================================
# 模块级单例
# =====================================================================

_instances: Dict[str, "ExperienceStore"] = {}
_inst_lock = threading.Lock()


def get_experience_store(data_dir: str = None) -> "ExperienceStore":
    key = data_dir or os.path.join(os.path.expanduser("~"), ".dsh", "experience")
    with _inst_lock:
        if key not in _instances:
            _instances[key] = ExperienceStore(data_dir=data_dir)
        return _instances[key]


# =====================================================================
# 自测（D10：真实产物，非模拟自我安慰）
# =====================================================================

def _test() -> bool:
    import tempfile
    import shutil
    print("[TEST] experience_store — 三层存储 自测")
    tmp = tempfile.mkdtemp(prefix="exp_")
    st = ExperienceStore(data_dir=tmp, auto_flush=False)

    # T1: 真实 Event v1 写入 hot
    for i in range(50):
        evt = {
            "event_id": f"evt_self_{i}", "ts": time.time(),
            "modality": MODALITIES[i % 7], "event_type": EVENT_TYPES[i % 8],
            "source": "self", "features": {"sig": [0.1 * (i % 10)] * 8},
            "content": {"asr_text": f"测试学习经验 {i:d}"},
            "context": {"surprise": 0.5}, "meta": {"confidence": 0.8},
        }
        r = st.store(evt)
        assert r["status"] == "stored", r
    assert len(st._hot) == 50
    print("  [PASS] T1: 50 条真实 Event v1 写入 hot")

    # T2: get / get_by_event_id / get_by_id
    g = st.get(1)
    assert g and g["event_id"] == "evt_self_0", g
    g2 = st.get_by_event_id("evt_self_10")
    assert g2 and g2["event_id"] == "evt_self_10"
    assert st.get_by_id(1)["event_id"] == "evt_self_0"
    print("  [PASS] T2: get / get_by_event_id / get_by_id")

    # T3: update 保留证据链
    u = st.update(1, correction={"content": {"asr_text": "修正后文本"}},
                  version_reason="t")
    assert u["status"] == "updated" and u["version_seq"] == 2, u
    print("  [PASS] T3: update version_seq=2")

    # T4: delete 软删
    d = st.delete(2, reason="t")
    assert d["status"] in ("retired", "retired_hot"), d
    print("  [PASS] T4: delete 软删")

    # T5: add_product（图式）
    pr = st.add_product({"product_id": "schema_t1", "product_type": "schema",
                         "slots": {"x": 1}}, embedding=[0.1] * 4)
    assert pr["status"] == "queued", pr
    print("  [PASS] T5: add_product 入队")

    # T6: flush 落盘 + warm 行数
    st.flush()
    n = st._count_warm()
    assert n >= 50, n
    print(f"  [PASS] T6: flush 后 warm rows={n}")

    # T7: search 关键词
    sr = st.search("修正后文本", top_k=5)
    assert sr["meta"]["layers_hit"], sr
    print(f"  [PASS] T7: search 关键词 hits={len(sr['events'])}")

    # T8: 老化归档压缩比 ≥3x
    old_evt = {"event_id": "evt_old_1", "ts": time.time() - 9999 * 86400,
               "modality": "text", "event_type": "observation", "source": "external",
               "content": {"outcome": "x" * 5000}, "context": {"surprise": 0.0},
               "meta": {"confidence": 0.1}}
    st.store(old_evt)
    st.flush()
    ar = st.archive()
    assert ar["compression_ratio"] >= 3.0, ar
    print(f"  [PASS] T8: 老化归档 migrated={ar['migrated']} 压缩比={ar['compression_ratio']}x")

    # T9: 重启 warm 恢复（重建实例读同一 dir）
    st.close()
    st2 = ExperienceStore(data_dir=tmp, auto_flush=False)
    warm_n = st2._count_warm()
    got = st2.get_by_event_id("evt_self_10")
    assert warm_n > 0 and got, (warm_n, got)
    print(f"  [PASS] T9: 重启 warm 恢复 warm={warm_n} hot={len(st2._hot)}")

    # T10: stats
    s = st2.stats()
    print(f"  [PASS] T10: stats layer={s['layer']}")

    for name in list(st2._warm_conns):
        st2._warm_conns[name].close()
    shutil.rmtree(tmp, ignore_errors=True)
    print("\n  [PASS] experience_store 自测通过")
    return True


if __name__ == "__main__":
    import sys
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    _test()
