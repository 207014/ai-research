# -*- coding: utf-8 -*-
"""
schema_persist.py — 图式持久化适配器（阶段 2-2.3，任务 t26）

兑现 T11 实证的"图式无持久化"硬缺口（schema_lib 无 save/load、schemas.bin 不存在、
AlgorithmLib 产物仅内存；见 `10_报告\验证_图式引擎效果实测_2026-08-20.md` §〇 结论 5）。

设计依据：
  - 施工方案 v0.2 仲裁4：图式本体存 experience.products（product_type=schema）
  - 施工方案 v0.2 阶段2.3：复用 checkpoint_mgr:36 schemas.bin 通道 + distiller:358 写回模式
  - 不重复造轮子：schema_lib 自带 SchemaLib.to_dict()/from_dict()（459-651 行）与
    Schema.to_dict()/from_dict()（95-123 行），持久化直接复用其序列化，本模块只做
    "落盘/读盘 + products 表适配 + checkpoint 联动"，schema_lib 本体不改（防破坏算法逻辑）。

职责（薄适配器）：
  1. load_all()          ：从 products 表读入全部 schema → 重建 SchemaLib
  2. save(lib) / add / update / upsert：写回 products 表（幂等 upsert；product_type='schema'）
  3. 序列化              ：图式对象 ↔ JSON（复用 Schema.to_dict / SchemaLib.to_dict）
  4. checkpoint 联动     ：register_checkpoint() 复用 CheckpointManager 的
                           register_serializer/register_deserializer（checkpoint_mgr.py:158-164），
                           schema_lib 对象已在 OBJECT_REGISTRY（checkpoint_mgr.py:36 → schema-lib.bin），
                           并提供 experience_meta 整体备份，不重复造备份机制。
  5. 与 2.1 experience_store 对接：products 表语义（product_type=schema）；experience_store
                           （阶段2.1）就绪后可注入同协议实例（见 set_product_store 注入点）。

红线：本文件为新增文件；不 import / 不修改任何现有模块（schema_lib 仅只读 import）、不接 main.py；
      不 import torch。全程标准库（json/sqlite3/hashlib/os/time）。
"""

import hashlib
import json
import os
import sqlite3
import time

try:
    import schema_lib as SL
    _HAS_SCHEMA_LIB = True
except ImportError:
    SL = None
    _HAS_SCHEMA_LIB = False

__all__ = ["SchemaPersist", "PRODUCT_TYPE_SCHEMA"]

PRODUCT_TYPE_SCHEMA = "schema"
DEFAULT_DB_PATH = os.path.join(os.path.expanduser("~"), ".dsh", "experience", "experience.db")
CHECKPOINT_OBJ_SCHEMA = "schema_lib"        # checkpoint_mgr OBJECT_REGISTRY 现有对象名
CHECKPOINT_OBJ_EXPERIENCE = "experience_meta"  # v0.2 仲裁4：图式作为 experience 元数据整体备份


# =====================================================================
# products 表结构与初始化
# =====================================================================

PRODUCTS_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS products (
    product_id      TEXT PRIMARY KEY,      -- 唯一标识（= schema_id）
    product_type    TEXT NOT NULL,         -- 产品类型（本模块恒 'schema'）
    content         TEXT,                  -- 图式 JSON（Schema.to_dict）
    domain          TEXT,                  -- 图式域标签（冗余列，便于检索）
    learner_version TEXT,                  -- 学习器版本
    c_schema        REAL DEFAULT 0.5,      -- 证伪置信度（冗余列）
    status          TEXT DEFAULT 'active', -- 状态（active/degrading/quarantined/archived）
    sha256          TEXT,                  -- content 校验
    updated_at      REAL                   -- 更新时间
);
CREATE INDEX IF NOT EXISTS idx_products_type ON products(product_type);
"""


def _schema_to_json(schema) -> str:
    """Schema 对象 → JSON 字符串（复用 schema_lib 自有序列化）。"""
    return json.dumps(schema.to_dict(), ensure_ascii=False, sort_keys=True)


def _json_to_schema(s: str):
    """JSON 字符串 → Schema 对象（复用 schema_lib 自有反序列化）。"""
    if SL is None:
        raise RuntimeError("schema_lib 不可用，无法反序列化图式")
    schema = SL.Schema.from_dict(json.loads(s))
    # schema_lib.Schema.to_dict 保留 relations/invariants/dynamics 的元素为 tuple，
    # from_dict 转为 list（schema_lib.py:96-97 "relations"/"invariants"/"dynamics":
    #   list(...) 仅包外层，内层元素 JSON 落盘后变 list）。
    # 此处把内层元素归一为 tuple，使持久化 round-trip 与内存原状逐字段一致。
    for f in ("relations", "invariants", "dynamics"):
        val = getattr(schema, f, None)
        if isinstance(val, list):
            setattr(schema, f, [
                tuple(x) if isinstance(x, (list, tuple)) else x for x in val
            ])
    return schema


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# =====================================================================
# SchemaPersist（薄适配器）
# =====================================================================

class SchemaPersist:
    """
    SchemaLib ↔ products 表 薄适配器 + checkpoint 联动。

    使用示例：
        persist = SchemaPersist(db_path=".../experience.db")
        persist.save(lib)                 # 全量 upsert 写回 products 表
        lib2   = persist.load_all()       # 重建 SchemaLib（模拟重启后恢复）
        # checkpoint 联动：
        mgr = CheckpointManager(root_dir=...)   # 现成对象
        persist.register_checkpoint(mgr)
        mgr.save_checkpoint("full")       # 复用 checkpoint 通道写 schema-lib.bin
    """

    def __init__(self, db_path: str = "", checkpoint_mgr: object = None):
        if not db_path:
            db_path = DEFAULT_DB_PATH
        self.db_path = db_path
        if self.db_path != ":memory:":
            os.makedirs(os.path.dirname(self.db_path), exist_ok=True)
        self._product_store = None  # 预留：2.1 experience_store 实例（同 products 协议）
        self._init_db()
        self._checkpoint_mgr = checkpoint_mgr

    # ------------------------------------------------------------------
    # 数据库
    # ------------------------------------------------------------------

    def _conn(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        return conn

    def _init_db(self):
        conn = self._conn()
        try:
            conn.executescript(PRODUCTS_TABLE_SQL)
            conn.commit()
        finally:
            conn.close()

    def set_product_store(self, store: object) -> None:
        """注入 2.1 experience_store 实例（同 products 表协议）；缺省用内置 sqlite products 表。"""
        self._product_store = store

    # ------------------------------------------------------------------
    # 写（products 表）
    # ------------------------------------------------------------------

    def save(self, lib) -> dict:
        """全量写回：将 SchemaLib 中全部 schema upsert 进 products 表（幂等）。
        返回 {saved:int, product_type, db}。"""
        saved = 0
        conn = self._conn()
        try:
            for schema in lib.list_schemas():
                self._upsert_one(conn, schema)
                saved += 1
            conn.commit()
        finally:
            conn.close()
        # 旁路：若已 set_product_store(experience_store) → 图式同步进 ExperienceStore
        if self._product_store is not None:
            for schema in lib.list_schemas():
                self._sync_to_product_store(schema)
        if saved:
            self._bump_checkpoint(full=True)
        return {"saved": saved, "product_type": PRODUCT_TYPE_SCHEMA, "db": self.db_path}

    def _sync_to_product_store(self, schema) -> bool:
        """把单条图式旁路写入 experience_store（若其支持 add_product/products 语义）。
        失败静默（不阻断内置 products 表写入）。"""
        st = self._product_store
        if st is None:
            return False
        try:
            product = {
                "product_id": schema.schema_id,
                "product_type": PRODUCT_TYPE_SCHEMA,
                "content": dict(schema.to_dict()),
                "domain": schema.domain,
                "learner_version": schema.learner_version,
                "c_schema": schema.c_schema,
                "status": schema.status,
            }
            if hasattr(st, "add_product"):
                st.add_product(product)
                return True
            if hasattr(st, "store"):
                st.store(dict(product))
                return True
            return False
        except Exception:
            return False

    def add(self, schema) -> str:
        """写单条图式（upsert）。返回 schema_id。"""
        conn = self._conn()
        try:
            self._upsert_one(conn, schema)
            conn.commit()
        finally:
            conn.close()
        if self._product_store is not None:
            self._sync_to_product_store(schema)
        self._bump_checkpoint(full=False)
        return schema.schema_id

    def update(self, schema_id: str, schema) -> bool:
        """更新某条图式（若不存在则插入）。"""
        if not schema_id:
            return False
        if schema.schema_id != schema_id:
            schema.schema_id = schema_id
        conn = self._conn()
        try:
            self._upsert_one(conn, schema)
            conn.commit()
        finally:
            conn.close()
        if self._product_store is not None:
            self._sync_to_product_store(schema)
        self._bump_checkpoint(full=False)
        return True

    def _upsert_one(self, conn: sqlite3.Connection, schema):
        content = _schema_to_json(schema)
        conn.execute(
            """
            INSERT INTO products (product_id, product_type, content, domain,
                                  learner_version, c_schema, status, sha256, updated_at)
            VALUES (?,?,?,?,?,?,?,?,?)
            ON CONFLICT(product_id) DO UPDATE SET
                content=excluded.content, domain=excluded.domain,
                learner_version=excluded.learner_version, c_schema=excluded.c_schema,
                status=excluded.status, sha256=excluded.sha256, updated_at=excluded.updated_at
            """,
            (
                schema.schema_id, PRODUCT_TYPE_SCHEMA, content,
                schema.domain, schema.learner_version, schema.c_schema,
                schema.status, _sha256(content), time.time(),
            ),
        )

    # ------------------------------------------------------------------
    # 读（products 表）
    # ------------------------------------------------------------------

    def load_all(self) -> object:
        """从 products 表读入全部 schema → 重建 SchemaLib。
        图式优先：product_type='schema'；未知类型跳过。

        注意：不调用 SchemaLib.add_schema()（其内部会刷新 schema.timestamp，
        schema_lib.py:479），而是直接注入 schemas 与 domain_index——保证
        读回后与保存时逐字段一致（timestamp 保真，不因"加载"动作被改写）。
        """
        if SL is None:
            raise RuntimeError("schema_lib 不可用")
        lib = SL.SchemaLib()
        conn = self._conn()
        try:
            rows = conn.execute(
                "SELECT content, product_type FROM products WHERE product_type=?",
                (PRODUCT_TYPE_SCHEMA,),
            ).fetchall()
        finally:
            conn.close()
        for row in rows:
            try:
                schema = _json_to_schema(row["content"])
                lib.schemas[schema.schema_id] = schema
                dom = schema.domain
                if dom not in lib.domain_index:
                    lib.domain_index[dom] = []
                if schema.schema_id not in lib.domain_index[dom]:
                    lib.domain_index[dom].append(schema.schema_id)
            except Exception:
                continue  # 单条损坏不阻断整体恢复（容错）
        return lib

    def get_schema(self, schema_id: str):
        """按 id 读单条图式。"""
        conn = self._conn()
        try:
            row = conn.execute(
                "SELECT content FROM products WHERE product_id=? AND product_type=?",
                (schema_id, PRODUCT_TYPE_SCHEMA),
            ).fetchone()
        finally:
            conn.close()
        if row is None:
            return None
        try:
            return _json_to_schema(row["content"])
        except Exception:
            return None

    def get_products(self, product_type: str = PRODUCT_TYPE_SCHEMA, limit: int = 1000) -> list:
        """查询 products 表（验收/审计用）。返回 dict 列表（不含大 content，仅元数据+校验）。"""
        conn = self._conn()
        try:
            rows = conn.execute(
                "SELECT product_id, product_type, domain, learner_version, "
                "c_schema, status, sha256, updated_at FROM products "
                "WHERE product_type=? ORDER BY updated_at DESC LIMIT ?",
                (product_type, limit),
            ).fetchall()
        finally:
            conn.close()
        return [dict(r) for r in rows]

    def get_all_products(self, limit: int = 2000) -> list:
        """全部产品（任意类型），验收用。"""
        conn = self._conn()
        try:
            rows = conn.execute(
                "SELECT product_id, product_type, domain, learner_version, c_schema, "
                "status, sha256, updated_at FROM products ORDER BY updated_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
        finally:
            conn.close()
        return [dict(r) for r in rows]

    # ------------------------------------------------------------------
    # JSON 快照（可选：人工可读落盘；也是 checkpoint 序列化源）
    # ------------------------------------------------------------------

    def save_snapshot(self, lib, path: str) -> str:
        """把整个 SchemaLib 以 JSON 快照落盘（复用 SchemaLib.to_dict）。返回路径。"""
        with open(path, "w", encoding="utf-8") as f:
            json.dump(lib.to_dict(), f, ensure_ascii=False, indent=2)
        return path

    def load_snapshot(self, path: str):
        """从 JSON 快照恢复 SchemaLib。

        注意：不直接调 SL.SchemaLib.from_dict()——该实现为实例方法签名却未加
        @classmethod（schema_lib.py:644），`SchemaLib.from_dict(d)` 会当作类级调用
        而缺 self 报错（schema_lib 自身缺陷）。此处手动重建并归一个元素类型。
        """
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        lib = SL.SchemaLib()
        for sid, sd in data.get("schemas", {}).items():
            try:
                schema = _json_to_schema(json.dumps(sd, ensure_ascii=False))
                lib.schemas[sid] = schema
                dom = schema.domain
                lib.domain_index.setdefault(dom, [])
                if sid not in lib.domain_index[dom]:
                    lib.domain_index[dom].append(sid)
            except Exception:
                continue
        for dom, ids in data.get("domain_index", {}).items():
            lib.domain_index.setdefault(dom, [])
            for sid in ids:
                if sid not in lib.domain_index[dom]:
                    lib.domain_index[dom].append(sid)
        return lib

    # ------------------------------------------------------------------
    # checkpoint 联动（复用 CheckpointManager 机制，不重复造）
    # ------------------------------------------------------------------

    def serialize_for_checkpoint(self, mode: str = "full", base_generation=None):
        """checkpoint 序列化函数：把 products 表内容打包为可写盘的 JSON dict。
        （CheckpointManager.register_serializer → save_checkpoint 会调用）"""
        conn = self._conn()
        try:
            rows = conn.execute(
                "SELECT * FROM products WHERE product_type=?", (PRODUCT_TYPE_SCHEMA,),
            ).fetchall()
        finally:
            conn.close()
        return {
            "format": "schema_products_v1",
            "generated_at": time.time(),
            "products": [dict(r) for r in rows],
        }

    def deserialize_from_checkpoint(self, data) -> bool:
        """checkpoint 反序列化函数：把上述 JSON dict 回填 products 表。"""
        if not isinstance(data, dict) or "products" not in data:
            return False
        conn = self._conn()
        try:
            for p in data["products"]:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO products
                    (product_id, product_type, content, domain, learner_version,
                     c_schema, status, sha256, updated_at)
                    VALUES (?,?,?,?,?,?,?,?,?)
                    """,
                    (p.get("product_id"), p.get("product_type", PRODUCT_TYPE_SCHEMA),
                     p.get("content"), p.get("domain"), p.get("learner_version"),
                     p.get("c_schema", 0.5), p.get("status", "active"),
                     p.get("sha256"), p.get("updated_at", time.time())),
                )
            conn.commit()
        finally:
            conn.close()
        return True

    def register_checkpoint(self, mgr: object) -> list:
        """把本适配器注册进现有 CheckpointManager（复用 schemas.bin 通道）。

        注册两个对象：
          - 'schema_lib'      ：OBJECT_REGISTRY 已有（checkpoint_mgr.py:36 → schema-lib.bin），补上序列化/反序列化
          - 'experience_meta'：图式作为 experience 产品元数据整体备份（v0.2 仲裁4）
        返回已注册对象名列表。
        """
        if mgr is None:
            return []
        try:
            mgr.register_serializer(CHECKPOINT_OBJ_SCHEMA,
                                    lambda mode="full", base_generation=None:
                                    self.serialize_for_checkpoint(mode, base_generation))
            mgr.register_deserializer(CHECKPOINT_OBJ_SCHEMA, self.deserialize_from_checkpoint)
            registered = [CHECKPOINT_OBJ_SCHEMA]
        except Exception:
            registered = []
        try:
            mgr.register_serializer(CHECKPOINT_OBJ_EXPERIENCE,
                                    lambda mode="full", base_generation=None:
                                    self.serialize_for_checkpoint(mode, base_generation))
            mgr.register_deserializer(CHECKPOINT_OBJ_EXPERIENCE, self.deserialize_from_checkpoint)
            registered.append(CHECKPOINT_OBJ_EXPERIENCE)
        except Exception:
            pass
        self._checkpoint_mgr = mgr
        return registered

    def _bump_checkpoint(self, full: bool) -> None:
        """写回后触发 checkpoint（若有绑定的 mgr；异常不影响写回）。"""
        if self._checkpoint_mgr is None:
            return
        try:
            self._checkpoint_mgr.save_checkpoint("full" if full else "incremental")
        except Exception:
            pass  # checkpoint 失败不阻断图式写回

    # ------------------------------------------------------------------
    # 统计
    # ------------------------------------------------------------------

    def get_stats(self) -> dict:
        return {
            "db": self.db_path,
            "products_total": len(self.get_all_products()),
            "schemas": len(self.get_products()),
            "product_store_injected": self._product_store is not None,
            "checkpoint_mgr": self._checkpoint_mgr is not None,
        }


# =====================================================================
# 自测（python schema_persist.py）
# =====================================================================

def _test():
    """自测：3-5 个真实图式 保存→重启加载→逐字段一致 + products 可查。"""
    print("[TEST] schema_persist.py — 图式持久化适配器 自测")
    if SL is None:
        print("  [SKIP] schema_lib 不可用")
        return True

    import tempfile
    tmp_db = os.path.join(tempfile.mkdtemp(), "experience.db")

    # 1) 构造真实小图式集合（T11 样例：放置/保护/跟踪/打开/在位）
    lib1 = SL.SchemaLib()
    lib1.add_schema(SL.Schema(
        schema_id="s_place",
        slots={"X": {"type": "thing"}, "Y": {"type": "place"}},
        relations=[("ON", "X", "Y")],
        domain=SL.DOMAIN_UNIVERSAL,
        labels={"zh": "放置", "en": "place-on"},
        c_schema=0.9, status="active",
    ))
    lib1.add_schema(SL.Schema(
        schema_id="s_protect",
        slots={"X": {"type": "agent"}, "Y": {"type": "agent"}},
        relations=[("KIN", "X", "Y"), ("PROTECT", "X", "Y")],
        domain="social",
        labels={"zh": "保护", "en": "protect"},
        c_schema=0.8, status="active",
    ))
    lib1.add_schema(SL.Schema(
        schema_id="s_track",
        slots={"X": {"type": "agent"}, "Y": {"type": "thing"}},
        relations=[("FOLLOW", "X", "Y")],
        domain="game",
        labels={"zh": "跟踪", "en": "follow"},
        c_schema=0.7, status="degrading",
    ))
    lib1.add_schema(SL.Schema(
        schema_id="s_open",
        slots={"X": {"type": "agent"}, "Y": {"type": "container"}},
        relations=[("OPEN", "X", "Y")],
        domain=SL.DOMAIN_UNIVERSAL,
        labels={"zh": "打开", "en": "open"},
        c_schema=0.75, status="active",
        invariants=[("pre", "Y.closed = True")],
    ))
    lib1.add_schema(SL.Schema(
        schema_id="s_onplace",
        slots={"X": {"type": "thing"}, "Y": {"type": "place"}},
        relations=[("ON", "X", "Y"), ("NEAR", "X", "Y")],
        domain=SL.DOMAIN_UNIVERSAL,
        labels={"zh": "在位(ON+NEAR)", "en": "on+near"},
        c_schema=0.6, status="active",
    ))
    n = len(lib1.list_schemas())
    print(f"  [OK] 构造真实图式集合 {n} 个")

    # 2) 保存
    persist = SchemaPersist(db_path=tmp_db)
    res = persist.save(lib1)
    assert res["saved"] == n, f"保存数不符: {res}"
    print(f"  [OK] save() 写回 {res['saved']} 条 → {persist.db_path}")

    # 3) 重启加载（新建 SchemaPersist + 新 SchemaLib）
    persist2 = SchemaPersist(db_path=tmp_db)
    lib2 = persist2.load_all()
    assert len(lib2.list_schemas()) == n, f"加载数不符: {len(lib2.list_schemas())}"
    d1 = lib1.to_dict()
    d2 = lib2.to_dict()
    assert d1 == d2, "图式库 逐字段不一致"
    print(f"  [PASS] 重启加载: {len(lib2.list_schemas())}/{n} 条，SchemaLib 逐字段一致（to_dict 全等）")

    # 4) 单条 Schema 逐字段核对
    for sid in ["s_place", "s_protect", "s_open"]:
        a = lib1.get_schema(sid).to_dict()
        b = lib2.get_schema(sid).to_dict()
        assert a == b, f"Schema {sid} 逐字段不一致"

    # 5) products 表可查
    prods = persist2.get_products()
    assert len(prods) == n
    ids = {p["product_id"] for p in prods}
    assert ids == {s.schema_id for s in lib1.list_schemas()}
    assert all(p["product_type"] == "schema" and p["sha256"] for p in prods)
    print(f"  [PASS] products 表可查 {len(prods)} 条 schema（含 sha256 校验）")

    # 6) 单条 add / update
    new_schema = SL.Schema(schema_id="s_extra", slots={"A": {"type": "x"}},
                           relations=[("HAS", "A", "B")], domain="test")
    persist2.add(new_schema)
    assert persist2.get_schema("s_extra") is not None
    upd = SL.Schema(schema_id="s_place",
                    slots={"X": {"type": "thing"}, "Y": {"type": "place"}},
                    relations=[("ON", "X", "Y")], domain=SL.DOMAIN_UNIVERSAL,
                    c_schema=0.95, status="active")
    persist2.update("s_place", upd)
    lib3 = persist2.load_all()
    assert lib3.get_schema("s_place").c_schema == 0.95
    print("  [PASS] 单条 add/update 生效")

    # 7) JSON 快照 round-trip
    snap = os.path.join(os.path.dirname(tmp_db), "snap.json")
    persist2.save_snapshot(lib3, snap)
    lib4 = persist2.load_snapshot(snap)
    assert lib4.to_dict() == lib3.to_dict()
    print("  [PASS] JSON 快照 round-trip 一致")

    # 8) checkpoint 联动（临时 CheckpointManager）
    try:
        from checkpoint_mgr import CheckpointManager
        ck_dir = os.path.join(os.path.dirname(tmp_db), "ckpt")
        ck = CheckpointManager(root_dir=ck_dir)
        ck.ensure_directories()
        reg = persist2.register_checkpoint(ck)
        assert len(reg) >= 1, f"checkpoint 注册失败: {reg}"
        ok = ck.save_checkpoint("full")
        assert ok, "checkpoint save 失败"
        # 校验 schema-lib.bin 存在
        gen_dir = os.path.join(ck_dir, "gen-0001")
        schemas_bin = os.path.join(gen_dir, "schema-lib.bin")
        assert os.path.isfile(schemas_bin), f"schemas.bin 未生成: {schemas_bin}"
        # round-trip：restore
        rst = ck.restore(1)
        print(f"  [PASS] checkpoint 联动: 注册 {reg}，save→schema-lib.bin 生成，"
              f"restore={rst.get('status','?')} loaded={rst.get('objects_loaded',0)}")
    except ImportError as e:
        print(f"  [INFO] checkpoint_mgr 不可用跳过联动（{e}）")

    print(f"\n  [PASS] schema_persist 自测通过 (stats={persist2.get_stats()})")
    return True


if __name__ == "__main__":
    import sys
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    _test()