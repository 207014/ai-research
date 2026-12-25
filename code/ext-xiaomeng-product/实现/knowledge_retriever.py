# -*- coding: utf-8 -*-
"""knowledge_retriever.py - K12 知识库混合检索器 (V2 Final)
BM25 (FTS5 phrase) + LIKE fallback + 语义向量 (sqlite-vec) + RRF 融合
"""
import sqlite3, json, glob, os, re, logging, numpy as np
from typing import Optional

logger = logging.getLogger("knowledge_retriever")

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))          # 核心模块#
PROJECT_DIR = os.path.dirname(SCRIPT_DIR)                         # 通用智能#
KNOWLEDGE_DIR = os.path.join(PROJECT_DIR, "training_inbox", "knowledge")
DEFAULT_DB_PATH = os.path.join(SCRIPT_DIR, "knowledge_base.db")   # 保持指向核心模块#（29MB 完整 DB）
EMBEDDING_DIM = 384

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS knowledge (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    subject TEXT NOT NULL DEFAULT '',
    knowledge_type TEXT NOT NULL DEFAULT 'concept',
    name TEXT NOT NULL DEFAULT '',
    zh_name TEXT NOT NULL DEFAULT '',
    content TEXT NOT NULL DEFAULT '',
    confidence REAL DEFAULT 1.0,
    source_file TEXT DEFAULT '',
    created_at TEXT DEFAULT (datetime('now'))
);
CREATE VIRTUAL TABLE IF NOT EXISTS knowledge_fts USING fts5(
    name, zh_name, content, subject, knowledge_type,
    content=knowledge, content_rowid=id
);
CREATE TRIGGER IF NOT EXISTS knowledge_ai AFTER INSERT ON knowledge BEGIN
    INSERT INTO knowledge_fts(rowid, name, zh_name, content, subject, knowledge_type)
    VALUES (new.id, new.name, new.zh_name, new.content, new.subject, new.knowledge_type);
END;
CREATE TRIGGER IF NOT EXISTS knowledge_ad AFTER DELETE ON knowledge BEGIN
    INSERT INTO knowledge_fts(knowledge_fts, rowid, name, zh_name, content, subject, knowledge_type)
    VALUES ('delete', old.id, old.name, old.zh_name, old.content, old.subject, old.knowledge_type);
END;
CREATE TRIGGER IF NOT EXISTS knowledge_au AFTER UPDATE ON knowledge BEGIN
    INSERT INTO knowledge_fts(knowledge_fts, rowid, name, zh_name, content, subject, knowledge_type)
    VALUES ('delete', old.id, old.name, old.zh_name, old.content, old.subject, old.knowledge_type);
    INSERT INTO knowledge_fts(rowid, name, zh_name, content, subject, knowledge_type)
    VALUES (new.id, new.name, new.zh_name, new.content, new.subject, new.knowledge_type);
END;
"""
_VEC0_SQL = "CREATE VIRTUAL TABLE IF NOT EXISTS knowledge_vec USING vec0(id INTEGER PRIMARY KEY, embedding FLOAT[384])"

_RE_CJK = re.compile(r"[\u4e00-\u9fff]+")

def extract_knowledge(filepath):
    try:
        with open(filepath, "r", encoding="utf-8") as f:
            data = json.load(f)
    except:
        return None
    c = data.get("content")
    if not c:
        return None
    inner = c.get("content", {})
    sn = inner.get("semantic_node", {})
    schema = inner.get("schema", {})
    name = c.get("name", "")
    zh_name = c.get("labels", {}).get("zh", "")
    domain = c.get("domain", "")
    ktype = c.get("type", "concept")
    conf = c.get("confidence", 0.8)
    definition = sn.get("definition", "")
    invariants = schema.get("invariants", [])
    content_text = definition or (" ".join(invariants) if invariants else zh_name)
    if not content_text and not name:
        return None
    subject = domain.split(":")[0] if ":" in domain else (domain or "unknown")
    return {"subject": subject, "knowledge_type": ktype, "name": name,
            "zh_name": zh_name, "content": content_text, "confidence": conf,
            "source_file": os.path.basename(filepath)}

def _get_model():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer("all-MiniLM-L6-v2")

def _to_bytes(vec):
    return np.asarray(vec, dtype=np.float32).tobytes()

def _rrf_fuse(rankings, k=60):
    scores = {}
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking, 1):
            scores[doc_id] = scores.get(doc_id, 0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda x: -x[1])

class KnowledgeRetriever:
    def __init__(self, db_path=None):
        self.db_path = db_path or DEFAULT_DB_PATH
        self._db = None
        self._model = None
        self._vec = False
        self._connect()

    def _connect(self):
        # check_same_thread=False: J58 recall 的 knowledge 通道运行在线程池
        # （ThreadPoolExecutor），跨线程只读检索需要共享连接；实测主线程
        # retrieve 非空而线程内为空（异常被 hybrid_search 每路 except 吞掉）。
        self._db = sqlite3.connect(self.db_path, check_same_thread=False)
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.execute("PRAGMA synchronous=NORMAL")
        self._db.execute("PRAGMA cache_size=-64000")
        try:
            import sqlite_vec
            self._db.enable_load_extension(True)
            sqlite_vec.load(self._db)
            self._db.enable_load_extension(False)
            self._vec = True
        except Exception as e:
            self._vec = False

    @property
    def model(self):
        if self._model is None:
            self._model = _get_model()
        return self._model

    @property
    def db(self):
        if self._db is None:
            self._connect()
        return self._db

    def init_db(self):
        db = self.db
        try:
            db.executescript(_SCHEMA_SQL)
        except sqlite3.OperationalError as e:
            if "already exists" not in str(e):
                raise
        if self._vec:
            try:
                db.executescript(_VEC0_SQL)
            except sqlite3.OperationalError as e:
                if "already exists" not in str(e):
                    raise
        db.commit()

    def count_knowledge(self):
        r = self.db.execute("SELECT COUNT(*) FROM knowledge").fetchone()
        return r[0] if r else 0

    def batch_import(self, knowledge_dir=None, batch_size=100, reindex=False):
        knowledge_dir = knowledge_dir or KNOWLEDGE_DIR
        db = self.db
        if reindex:
            for t in ["knowledge", "knowledge_vec"]:
                try:
                    db.execute("DELETE FROM " + t)
                except:
                    pass
            db.commit()
        existing = self.count_knowledge()
        if existing > 0 and not reindex:
            return existing
        files = sorted(glob.glob(os.path.join(knowledge_dir, "*.json")))
        if not files:
            return 0
        if self._vec:
            _ = self.model
        inserted = 0
        skipped = 0
        batch_rows = []
        batch_texts = []
        for i, fp in enumerate(files):
            rec = extract_knowledge(fp)
            if rec is None:
                skipped += 1
                continue
            batch_rows.append((rec["subject"], rec["knowledge_type"], rec["name"],
                               rec["zh_name"], rec["content"], rec["confidence"], rec["source_file"]))
            if self._vec:
                batch_texts.append(rec["zh_name"] or rec["content"][:512])
            if len(batch_rows) >= batch_size:
                self._flush(db, batch_rows, batch_texts)
                inserted += len(batch_rows)
                batch_rows = []
                batch_texts = []
            if (i + 1) % 1000 == 0:
                logger.info("Progress: %d/%d (%d inserted)", i + 1, len(files), inserted)
        # Flush remaining batch (last files may be skipped by extract_knowledge)
        if batch_rows:
            self._flush(db, batch_rows, batch_texts)
            inserted += len(batch_rows)
        db.commit()
        cnt = self.count_knowledge()
        # Rebuild FTS index at end
        try:
            db.execute("INSERT INTO knowledge_fts(knowledge_fts) VALUES('rebuild')")
            db.commit()
        except:
            pass
        return cnt

    def _flush(self, db, rows, texts):
        db.executemany(
            "INSERT INTO knowledge (subject, knowledge_type, name, zh_name, content, confidence, source_file) VALUES (?, ?, ?, ?, ?, ?, ?)",
            rows)
        if not self._vec or not texts:
            return
        last = db.execute("SELECT last_insert_rowid()").fetchone()[0]
        first = last - len(rows) + 1
        embs = self.model.encode(texts, show_progress_bar=False)
        for idx in range(len(rows)):
            try:
                db.execute("INSERT INTO knowledge_vec(rowid, embedding) VALUES (?, ?)",
                           [first + idx, _to_bytes(embs[idx])])
            except sqlite3.OperationalError:
                pass

    # ------------------------------------------------------------------
    # 混合检索核心
    # ------------------------------------------------------------------

    _QUERY_STOP_SUFFIXES = ("是什么", "是啥", "是什么东西", "是什么意思", "吗", "呢", "谁", "哪里", "哪儿", "什么时候", "为什么", "怎么回事", "吧", "啊", "呀", "怎么")

    def preprocess_query(self, query: str) -> str:
        """查询预处理：循环剥离常见疑问词后缀，提升"名词+疑问词"整句查询的 FTS 命中率。
        例："企鹅是什么" → "企鹅"；"柚子是什么呀" → "柚子"。剥离后为空则回退原查询。"""
        if not query:
            return query
        q = query.strip()
        changed = True
        while changed and q:
            changed = False
            for suffix in self._QUERY_STOP_SUFFIXES:
                if q.endswith(suffix):
                    q = q[: -len(suffix)].strip()
                    changed = True
                    break
        return q if q else query.strip()

    def hybrid_search(self, query, top_k=5):
        """
        三路混合检索：
        1. FTS5 短语匹配（精确匹配中文短语）
        2. SQL LIKE 模糊匹配（单字/短词）
        3. sqlite-vec 语义搜索
        然后 RRF 融合。
        """
        query = self.preprocess_query(query)
        db = self.db
        fetch_k = top_k * 2

        all_doc_ids = set()  # track unique doc IDs across all methods
        all_results = []     # (doc_id, score, method_rank)

        # ── Method 1: FTS5 phrase search ──
        # Try the full query as a phrase
        try:
            fts_rows = db.execute(
                "SELECT k.id, k.name, k.zh_name, k.content, k.subject, k.knowledge_type, k.confidence, rank "
                "FROM knowledge_fts f JOIN knowledge k ON k.id = f.rowid "
                "WHERE knowledge_fts MATCH ? ORDER BY rank LIMIT ?",
                ['"' + query + '"', fetch_k]
            ).fetchall()
            for r in fts_rows:
                all_doc_ids.add(r[0])
                all_results.append({
                    'id': r[0], 'name': r[1], 'zh_name': r[2], 'content': r[3],
                    'subject': r[4], 'knowledge_type': r[5], 'confidence': r[6],
                    'fts5_rank': len(all_results) + 1, 'like_rank': None, 'vec_rank': None,
                    'distance': None, 'method': 'fts5'
                })
        except Exception as e:
            logger.debug("FTS5 phrase search failed: %s", e)

        # ── Method 2: LIKE broad search ──
        # For Chinese queries, search each character
        cjk_chars = _RE_CJK.findall(query)
        if cjk_chars:
            chars = list("".join(cjk_chars))
            # Build LIKE conditions: every char must appear in zh_name or content
            like_conditions = []
            for c in chars:
                like_conditions.append("(zh_name LIKE '%%" + c + "%%' OR content LIKE '%%" + c + "%%')")
            # Also add bigram and full-text conditions
            cjk_text = "".join(cjk_chars)
            if len(cjk_text) >= 2:
                like_conditions.append("(zh_name LIKE '%%" + cjk_text + "%%' OR content LIKE '%%" + cjk_text + "%%')")
            where_clause = " OR ".join(like_conditions)

            try:
                like_rows = db.execute(
                    "SELECT id, name, zh_name, content, subject, knowledge_type, confidence "
                    "FROM knowledge WHERE " + where_clause + " LIMIT ?",
                    [fetch_k]
                ).fetchall()
                for r in like_rows:
                    is_new = r[0] not in all_doc_ids
                    if is_new:
                        all_doc_ids.add(r[0])
                    # Calculate relevance: count matching chars
                    match_count = sum(1 for c in chars if c in (r[2] or "") or c in (r[3] or ""))
                    score = match_count / max(len(chars), 1)
                    if cjk_text and (cjk_text in (r[2] or "") or cjk_text in (r[3] or "")):
                        score *= 1.5  # boost for full phrase match
                    all_results.append({
                        'id': r[0], 'name': r[1], 'zh_name': r[2], 'content': r[3],
                        'subject': r[4], 'knowledge_type': r[5], 'confidence': r[6],
                        'fts5_rank': None, 'like_rank': len([x for x in all_results if x.get('like_rank')]) + 1,
                        'vec_rank': None, 'distance': None, 'method': 'like',
                        'like_score': score
                    })
            except Exception as e:
                logger.debug("LIKE search failed: %s", e)

        # ── Method 3: Vector search (sqlite-vec) ──
        if self._vec:
            try:
                qv = _to_bytes(self.model.encode(query))
                vec_rows = db.execute(
                    "SELECT v.id, v.distance, k.name, k.zh_name, k.content, k.subject, k.knowledge_type, k.confidence "
                    "FROM knowledge_vec v JOIN knowledge k ON k.id = v.id "
                    "WHERE v.embedding MATCH ? AND k=?",
                    [qv, fetch_k]
                ).fetchall()
                for r in vec_rows:
                    is_new = r[0] not in all_doc_ids
                    if is_new:
                        all_doc_ids.add(r[0])
                    results_with_vec = [x for x in all_results if x.get('vec_rank')]
                    all_results.append({
                        'id': r[0], 'name': r[1], 'zh_name': r[2], 'content': r[3],
                        'subject': r[4], 'knowledge_type': r[5], 'confidence': r[6],
                        'fts5_rank': None, 'like_rank': None,
                        'vec_rank': len(results_with_vec) + 1,
                        'distance': r[1], 'method': 'vec'
                    })
            except Exception as e:
                logger.debug("Vector search failed: %s", e)

        # ── RRF Fusion ──
        # Build ranked lists per method
        fts5_ids = [r['id'] for r in all_results if r['method'] == 'fts5']
        like_ids = [r['id'] for r in all_results if r['method'] == 'like']
        vec_ids = [r['id'] for r in all_results if r['method'] == 'vec']

        rankings = []
        if fts5_ids:
            rankings.append(fts5_ids)
        if like_ids:
            rankings.append(like_ids)
        if vec_ids:
            rankings.append(vec_ids)

        if not rankings:
            return []

        fused = _rrf_fuse(rankings, k=60)

        # Build record lookup
        records = {}
        for r in all_results:
            rid = r['id']
            if rid not in records:
                r_copy = dict(r)
                r_copy['fts5_rank'] = fts5_ids.index(rid) + 1 if rid in fts5_ids else None
                r_copy['like_rank'] = like_ids.index(rid) + 1 if rid in like_ids else None
                r_copy['vec_rank'] = vec_ids.index(rid) + 1 if rid in vec_ids else None
                records[rid] = r_copy

        # Final ranking
        final = []
        for doc_id, score in fused[:top_k]:
            if doc_id in records:
                rec = dict(records[doc_id])
                rec['score'] = round(score, 4)
                final.append(rec)

        return final

    def retrieve(self, query):
        # 判断题/疑问语气（X是Y吗/呢/吧）不返回知识条目——由图式/模型判断，
        # 检索散字会把"企鹅是动物吗"匹配到"119火警"等噪声（2026-08-29 实测乱答）。
        if query:
            _q = query.strip().rstrip("，。！？、?!.,；; ")
            if _q.endswith(("吗", "呢", "吧")):
                return None
        results = self.hybrid_search(query, top_k=3)
        if not results or results[0].get("score", 0) < 0.005:
            return None
        best = results[0]
        zh_name = best.get("zh_name") or best.get("name", "")
        subject = best.get("subject", "")
        ktype = best.get("knowledge_type", "concept")
        raw_conf = float(best.get("confidence", 0.5))
        rrf_score = best.get("score", 0)

        # Normalize RRF score to [0, 1]
        # Count how many methods actually contributed (FTS5 may return 0 for Chinese without tokenizer)
        n_lists = sum(1 for f in ['fts5_rank', 'like_rank', 'vec_rank'] if best.get(f) is not None)
        n_lists = max(n_lists, 1)  # avoid division by zero
        rrf_max = n_lists / (60 + 1)
        normed_rrf = min(1.0, rrf_score / rrf_max) if rrf_max > 0 else 0
        combined_confidence = raw_conf * normed_rrf

        if combined_confidence < 0.05:  # 即使置信度低也返回，由调用方决定阈值
            pass

        # 格式化回答
        parts = [f"【{zh_name}】"]
        subject_map = {
            "math:k12": "数学（K12）", "physics:k12": "物理（K12）",
            "chemistry:k12": "化学（K12）", "biology:k12": "生物（K12）",
            "chinese:k12": "语文（K12）", "english:k12": "英语（K12）",
            "history:k12": "历史（K12）", "geography:k12": "地理（K12）",
        }
        domain_zh = subject_map.get(subject, subject) if subject else ""
        if domain_zh:
            parts.append(f"学科：{domain_zh}")

        raw_content = best.get("content", "")
        if raw_content and len(raw_content.strip()) > 2:
            parts.append(f"内容：{raw_content[:200]}")

        stars = "*" * round(raw_conf * 5) + "." * (5 - round(raw_conf * 5))
        parts.append(f"可信度：{stars}")

        return {
            "answer": "\n".join(parts),
            "name": zh_name,
            "subject": domain_zh if domain_zh else subject,
            "knowledge_type": ktype,
            "confidence": round(combined_confidence, 2),
        }

    def close(self):
        if self._db:
            self._db.close()
            self._db = None

    def __del__(self):
        self.close()

def create_knowledge_retriever(db_path=None, auto_import=False):
    kr = KnowledgeRetriever(db_path)
    kr.init_db()
    cnt = kr.count_knowledge()
    if cnt == 0 and auto_import:
        kr.batch_import()
    return kr

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    import sys
    db_path = DEFAULT_DB_PATH
    if "--db" in sys.argv:
        db_path = sys.argv[sys.argv.index("--db") + 1]
    reindex = "--reindex" in sys.argv
    kr = create_knowledge_retriever(db_path, auto_import=False)
    cnt = kr.count_knowledge()
    if cnt == 0 or reindex:
        cnt = kr.batch_import(reindex=reindex)
    # Rebuild FTS index
    try:
        kr.db.execute("INSERT INTO knowledge_fts(knowledge_fts) VALUES('rebuild')")
        kr.db.commit()
    except:
        pass
    test_queries = ["勾股定理", "水的化学式", "光合作用", "一元二次方程求根公式", "牛顿第一定律"]
    for q in test_queries:
        r = kr.retrieve(q)
        if r:
            a = r["answer"][:80].replace("\n", " ")
            print("  [%s] conf=%.4f -> %s..." % (q, r["confidence"], a))
        else:
            print("  [%s] NOT FOUND" % q)
    kr.close()
