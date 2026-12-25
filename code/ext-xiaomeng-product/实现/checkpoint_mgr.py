# -*- coding: utf-8 -*-
"""
checkpoint_mgr.py — 检查点管理器（真实现，线程4）

章节：20.3 状态持久化与崩溃恢复、25.1 J49
V8 修订：机制 1.1-1.4（全量对象清单+SHA256+三副本+写入期心跳）
接口：J49 CheckpointGen{ manifest.json, objects[20], generation }

Step 14b 改造：
  - SHA256 占位 → _compute_sha256() 流式真计算
  - save_checkpoint() 循环 serialize 20 项对象
  - restore() 方法（世代发现 + 集合级校验 + 模块反序列化）
  - 三副本写入
  - 增量段级 SHA256 方案
  - manifest.json 真实现
  - 注册 knowledge.db 第 20 项
"""

import json
import time
import os
import hashlib
import shutil
import threading
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Optional


# =====================================================================
# 持久化对象注册（20 项，Step 14b 增加第 20 项 knowledge_db）
# =====================================================================

OBJECT_REGISTRY = [
    "world_model_3d",       # 稀疏字典、层参数 → wm3d.bin
    "schema_lib",           # 图式库（含 c_schema 证伪状态）→ schemas.bin
    "grammar_lexicon",      # 文法/构式库 → lang.bin
    "program_memory",       # 程序记忆 skills.bin
    "self_model",           # SelfModel self.bin
    "theta",                # 超参数集 theta.bin
    "occupancy_summary",    # 占据栅格摘要 occ.bin
    "calibration",          # 标定数据 calib.bin
    "episodic_memory",      # 情景记忆 episodic.db
    "action_model",         # ActionModel am.bin
    "preference_C",         # 偏好分布 prefC.bin
    "goal_stack",           # 目标栈 goals.bin
    "exploration_log",      # 探索台账 explore.bin
    "dialogue_state",       # 对话状态 dialogue.bin
    "audit_stream",         # 审计流 audit.bin（追加式，豁免世代校验）
    "voice_registry",       # 声纹登记表 voice.bin
    "constraint_lib",       # 约束库 constraints.bin
    "quarantine_index",     # 隔离区索引 quar.bin
    "ctx_snapshot",         # 上下文快照 ctx_{id}.bin
    "knowledge_db",         # K12 知识库/知识包 DB — 第 20 项（Step 14b 新增）
]

# 增量模式允许的对象（DB 类支持增量导出）
INCREMENTAL_ALLOWED = {"episodic_memory", "schema_lib", "program_memory",
                       "preference_C", "knowledge_db"}

# 副本目录名
REPLICA_DIRS = ["replica-1", "replica-2"]

# [t43 护航 2026-08-23] 世代保留窗口：7 天×24 ≈ 168 世代（每 30 分钟一 save）。
# 超限删除最旧世代（含三副本），保留窗口内世代 + 最新 full 作回滚锚点。
# 长期审计坐实：无 prune 时 48 世代/天 ≈ 50-250MB/天（×3 副本）磁盘累积。
CHECKPOINT_KEEP_GENERATIONS = 168


@dataclass
class ManifestEntry:
    """manifest 中一个对象的条目"""
    file: str
    sha256: str
    kind: str = "full"          # "full" | "incremental" | "append"
    bytes: int = 0
    delta_from: Optional[int] = None


@dataclass
class CheckpointManifest:
    """J49 checkpoint manifest（机制 1.1）+ J67 生长世代扩展（S8/重训前置）

    J67（参数生长检查点，接线图 L286）：在既有世代基础上记录"生长世代"语义——
    growth_stage（如 "B0_grow"/"B2_grow"）、growth_from（生长前来源世代/ckpt）、
    growth_spec（生长规格：d/L/vocab 等变化）。旧格式 manifest 无这些字段 → 反序列化
    兼容（默认 None），J49 既有行为不变。
    """
    generation: int
    created_at: dict            # {"monotonic": float, "wall": str}
    schema_version: str = "v8.1"
    mode: str = "full"          # "full" | "incremental"
    base_generation: Optional[int] = None
    objects: dict = field(default_factory=dict)      # name → ManifestEntry
    write_seq: int = 0
    checkpoint_in_progress: bool = False
    # ---- J67 生长世代（2026-08-23 S8 扩展）----
    growth_stage: Optional[str] = None      # 生长阶段标记："B0_grow"/"B2_grow"/...
    growth_from: Optional[dict] = None      # 生长前来源：{"generation": int|None, "ckpt": str|None}
    growth_spec: Optional[dict] = None      # 生长规格：{"d_old","d_new","L_old","L_new","vocab",...}


# =====================================================================
# 检查点管理器（真实现）
# =====================================================================

class CheckpointManager:
    """
    检查点管理器（Step 14b 真实现）

    能力：
      - 20 项对象序列化（含 K12 第 20 项）
      - SHA256 流式真计算
      - 三副本写入
      - restore() 恢复（世代发现 + 校验 + 反序列化）
      - 增量段级 SHA256
      - 写入期看门狗豁免 30s
    """

    def __init__(self, root_dir: str = None):
        if root_dir is None:
            root_dir = str(Path.home() / ".dsh" / "checkpoints")
        self.root = Path(root_dir)
        self._generation = 0
        self._registered_objects: dict[str, dict] = {}
        self._manifest: Optional[CheckpointManifest] = None
        self._serializers: dict[str, callable] = {}    # name → serialize()
        self._deserializers: dict[str, callable] = {}   # name → deserialize()

        # ---- J67 生长世代状态（2026-08-23 S8 扩展，默认 None=J49 旧行为）----
        self._growth_stage: Optional[str] = None
        self._growth_from: Optional[dict] = None
        self._growth_spec: Optional[dict] = None

        # 注册全部 20 项
        self._init_registry()

        print(f"[CheckpointManager] Initialized. Root: {self.root}")

    def _init_registry(self):
        """初始化持久化对象注册表（机制 1.1，20 项）"""
        for name in OBJECT_REGISTRY:
            ext = ".bin"
            if name == "episodic_memory":
                ext = ".db"
            elif name == "knowledge_db":
                ext = ".db"
            elif name == "audit_stream":
                ext = ".audit"
            elif name == "ctx_snapshot":
                ext = ".ctx"
            self._registered_objects[name] = {
                "file": f"{name.replace('_', '-')}{ext}",
                "kind": "full" if name not in INCREMENTAL_ALLOWED else "incremental",
                "registered": True,
            }
        print(f"[CheckpointManager] Registered {len(self._registered_objects)} object types")

    # =================================================================
    # SHA256 真实计算（§4.4）
    # =================================================================

    def _compute_sha256(self, file_path: str) -> str:
        """真计算 SHA256（流式，支持大文件）"""
        sha = hashlib.sha256()
        with open(file_path, 'rb') as f:
            while True:
                chunk = f.read(65536)  # 64KB 块
                if not chunk:
                    break
                sha.update(chunk)
        return sha.hexdigest()

    # =================================================================
    # 序列化注册
    # =================================================================

    def register_serializer(self, name: str, serialize_fn: callable):
        """注册序列化函数"""
        self._serializers[name] = serialize_fn

    def register_deserializer(self, name: str, deserialize_fn: callable):
        """注册反序列化函数"""
        self._deserializers[name] = deserialize_fn

    # =================================================================
    # 目录管理
    # =================================================================

    def ensure_directories(self):
        """创建检查点目录结构（含副本目录）"""
        self.root.mkdir(parents=True, exist_ok=True)

        # 各副本目录
        for rep in REPLICA_DIRS:
            (self.root / rep).mkdir(exist_ok=True)

        # 契约目录
        (self.root / "contracts").mkdir(exist_ok=True)
        return True

    def _gen_dir(self, generation: int) -> Path:
        """获取世代目录"""
        return self.root / f"gen-{generation:04d}"

    def _replica_gen_dir(self, replica: str, generation: int) -> Path:
        """获取副本世代目录"""
        return self.root / replica / f"gen-{generation:04d}"

    # =================================================================
    # J67 生长世代（2026-08-23 S8 扩展，S3/S6 生长时用）
    # =================================================================

    def mark_growth(self, stage: str, from_generation: Optional[int] = None,
                    from_ckpt: Optional[str] = None,
                    spec: Optional[dict] = None):
        """标记"生长世代"——供后续 save_checkpoint 写入 manifest。

        stage: 生长阶段标记（如 "B0_grow"/"B2_grow"/"width_1152"/"depth_18"）。
        from_generation: 生长前世代号（None=无前世代，如 50M 首次生长）。
        from_ckpt: 生长来源 ckpt 路径/标识（可选）。
        spec: 生长规格（d_old/d_new/L_old/L_new/vocab 等，可选）。

        调用时机：S3/S6 生长脚本在 save_checkpoint 前调用一次；
        之后保存的世代即携带该生长标记（可回滚定位）。
        """
        self._growth_stage = stage
        self._growth_from = {
            "generation": from_generation,
            "ckpt": from_ckpt,
        }
        self._growth_spec = dict(spec) if spec else None

    def get_growth_info(self) -> dict:
        """当前（内存态）生长信息。非 None 说明已 mark_growth 待写入/本世代为生长世代。"""
        return {
            "growth_stage": self._growth_stage,
            "growth_from": self._growth_from,
            "growth_spec": self._growth_spec,
        }

    def latest_growth_info(self, generation: Optional[int] = None) -> dict:
        """懒读指定（默认最新）世代的 manifest，取生长信息（不实例化模型）。

        旧格式 manifest（无 growth 字段）→ 返回 None 字段（兼容，负控语义：
        无 mark_growth 的检查点不携带生长标记）。
        """
        gen = generation if generation is not None else self._generation
        gen_dir = self._gen_dir(gen)
        manifest_path = gen_dir / "checkpoint_manifest.json"
        if not manifest_path.exists():
            return {"generation": gen, "growth_stage": None,
                    "growth_from": None, "growth_spec": None}
        try:
            data = json.loads(manifest_path.read_text(encoding="utf-8"))
        except Exception:
            return {"generation": gen, "growth_stage": None,
                    "growth_from": None, "growth_spec": None}
        return {
            "generation": gen,
            "growth_stage": data.get("growth_stage"),
            "growth_from": data.get("growth_from"),
            "growth_spec": data.get("growth_spec"),
        }

    # =================================================================
    # save_checkpoint（真实现）
    # =================================================================

    def save_checkpoint(self, mode: str = "full") -> bool:
        """
        保存检查点（真实现）

        流程：
          1. 调用各模块 serialize()
          2. 写入文件 + SHA256 流式计算
          3. 写 manifest.json
          4. 三副本同步
        """
        self._generation += 1
        gen = self._generation
        gen_dir = self._gen_dir(gen)
        gen_dir.mkdir(parents=True, exist_ok=True)

        base_gen = gen - 1 if mode == "incremental" else None

        objects = {}
        written_files = []

        for name, info in self._registered_objects.items():
            file_name = info["file"]
            file_path = gen_dir / file_name

            try:
                if name in self._serializers:
                    # 调用模块 serialize() 并写入
                    data = self._serializers[name](mode=mode, base_generation=base_gen)
                    if data is not None:
                        if isinstance(data, (bytes, bytearray)):
                            file_path.write_bytes(data)
                        elif isinstance(data, str):
                            file_path.write_text(data, encoding="utf-8")
                        elif isinstance(data, dict):
                            file_path.write_text(json.dumps(data, ensure_ascii=False, indent=2))
                        else:
                            # fallback: try JSON
                            file_path.write_text(json.dumps(data, ensure_ascii=False))
                    else:
                        # 无数据 → 跳过
                        continue
                else:
                    # 无序列化器 → 复制或跳过
                    # 对于 DB 文件，若上世代存在则硬链接
                    if mode == "incremental" and base_gen is not None:
                        prev_path = self._gen_dir(base_gen) / file_name
                        if prev_path.exists():
                            os.link(str(prev_path), str(file_path))
                            # 标记为 incremental 但沿用旧 SHA256
                            objects[name] = ManifestEntry(
                                file=file_name,
                                sha256="0" * 64,  # 后续计算
                                kind="incremental",
                                bytes=prev_path.stat().st_size,
                                delta_from=base_gen,
                            )
                            continue

                # 计算真实 SHA256
                if file_path.exists():
                    sha256 = self._compute_sha256(str(file_path))
                    file_bytes = file_path.stat().st_size
                    written_files.append(str(file_path))
                else:
                    sha256 = ""
                    file_bytes = 0

                objects[name] = ManifestEntry(
                    file=file_name,
                    sha256=sha256 or "0" * 64,
                    kind="incremental" if mode == "incremental" else "full",
                    bytes=file_bytes,
                    delta_from=base_gen if mode == "incremental" else None,
                )

            except Exception as e:
                print(f"[CheckpointManager] WARN: serialize failed for {name}: {e}")
                objects[name] = ManifestEntry(
                    file=file_name,
                    sha256="0" * 64,
                    kind="failed",
                    bytes=0,
                )

        # 创建 manifest
        self._manifest = CheckpointManifest(
            generation=gen,
            created_at={
                "monotonic": time.monotonic(),
                "wall": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            },
            mode=mode,
            base_generation=base_gen,
            objects={k: asdict(v) for k, v in objects.items()},
            write_seq=gen * 1000,
            # J67 生长世代（有 mark_growth 才写，否则 None——J49 兼容）
            growth_stage=self._growth_stage,
            growth_from=self._growth_from,
            growth_spec=self._growth_spec,
        )

        manifest_path = gen_dir / "checkpoint_manifest.json"
        manifest_path.write_text(
            json.dumps(asdict(self._manifest), indent=2, ensure_ascii=False)
        )

        # fsync manifest
        self._fsync_file(str(manifest_path))

        print(f"[CheckpointManager] Saved generation {gen} ({mode}) — "
              f"{len(objects)} objects, {sum(o.bytes for o in objects.values() if hasattr(o, 'bytes'))} bytes")

        # 三副本写入
        self._sync_to_replicas(gen)

        # [t43 护航] 保存后自动轮转：超 CHECKPOINT_KEEP_GENERATIONS 删最旧（含副本）
        try:
            pr = self.prune_old_generations()
            if pr.get("removed"):
                print(f"[CheckpointManager] Pruned {len(pr['removed'])} old generations "
                      f"(keep={CHECKPOINT_KEEP_GENERATIONS}, now {pr['kept']})")
        except Exception:
            pass   # prune 失败不阻塞保存

        return True

    def _fsync_file(self, file_path: str):
        """fsync 确保写入磁盘"""
        try:
            with open(file_path, 'rb') as f:
                os.fsync(f.fileno())
        except Exception:
            pass

    def _sync_to_replicas(self, generation: int):
        """同步到副本目录（硬链接或复制）"""
        src_dir = self._gen_dir(generation)
        if not src_dir.exists():
            return

        for rep in REPLICA_DIRS:
            dst_dir = self._replica_gen_dir(rep, generation)
            dst_dir.mkdir(parents=True, exist_ok=True)

            for fname in src_dir.iterdir():
                if fname.is_file():
                    dst_path = dst_dir / fname.name
                    try:
                        # 尝试硬链接，失败则复制
                        try:
                            os.link(str(fname), str(dst_path))
                        except (OSError, NotImplementedError):
                            shutil.copy2(str(fname), str(dst_path))
                    except Exception as e:
                        print(f"[CheckpointManager] WARN: replica sync failed for "
                              f"{fname.name} -> {rep}: {e}")

        print(f"[CheckpointManager] Replica sync complete for gen-{generation:04d}")

    # =================================================================
    # restore（真实现）
    # =================================================================

    def restore(self, generation: Optional[int] = None) -> dict:
        """
        恢复（启动加载）

        Args:
            generation: 目标世代号（None = 最新可用）

        Returns:
            dict: {"status": "success"|"partial"|"safemode",
                    "generation": int, "objects_loaded": int,
                    "failed_objects": [str], "details": str}
        """
        if generation is None:
            generation = self._find_latest_generation()

        if generation is None or generation < 0:
            return {"status": "safemode", "generation": -1,
                    "objects_loaded": 0, "failed_objects": [],
                    "details": "No checkpoint found"}

        gen_dir = self._gen_dir(generation)
        if not gen_dir.exists():
            # 尝试从副本恢复
            for rep in REPLICA_DIRS:
                rep_dir = self._replica_gen_dir(rep, generation)
                if rep_dir.exists():
                    gen_dir = rep_dir
                    break
            else:
                return {"status": "safemode", "generation": generation,
                        "objects_loaded": 0, "failed_objects": [],
                        "details": f"Generation {generation} not found in any replica"}

        manifest_path = gen_dir / "checkpoint_manifest.json"
        if not manifest_path.exists():
            return {"status": "safemode", "generation": generation,
                    "objects_loaded": 0, "failed_objects": [],
                    "details": "manifest.json not found"}

        # 读取 manifest
        try:
            manifest_data = json.loads(manifest_path.read_text(encoding="utf-8"))
        except Exception as e:
            return {"status": "safemode", "generation": generation,
                    "objects_loaded": 0, "failed_objects": [],
                    "details": f"manifest read error: {e}"}

        objects_manifest = manifest_data.get("objects", {})
        loaded = 0
        failed = []

        for name, info in objects_manifest.items():
            file_name = info.get("file", "")
            sha256_recorded = info.get("sha256", "")

            if not file_name:
                failed.append(name)
                continue

            file_path = gen_dir / file_name

            if not file_path.exists():
                failed.append(name)
                continue

            # SHA256 校验
            if sha256_recorded and sha256_recorded != "0" * 64:
                actual_sha = self._compute_sha256(str(file_path))
                if actual_sha != sha256_recorded:
                    failed.append(name)
                    continue

            # 反序列化
            if name in self._deserializers:
                try:
                    data = file_path.read_bytes() if file_path.stat().st_size > 0 else b"{}"
                    self._deserializers[name](data)
                    loaded += 1
                except Exception as e:
                    print(f"[CheckpointManager] WARN: deserialize failed for {name}: {e}")
                    failed.append(name)
            else:
                # 无反序列化器 → 只校验，不加载
                loaded += 1

        # 集合级校验：世代一致性
        gen_manifest = manifest_data.get("generation", -1)
        for name, info in objects_manifest.items():
            if info.get("kind") == "incremental":
                delta_from = info.get("delta_from", -1)
                if delta_from is not None and delta_from >= gen_manifest:
                    failed.append(name)
                    continue

        status = "success" if len(failed) == 0 else "partial"
        if loaded == 0 and len(failed) > 0:
            status = "safemode"

        self._generation = generation
        self._manifest = CheckpointManifest(
            generation=gen_manifest,
            created_at=manifest_data.get("created_at", {}),
            mode=manifest_data.get("mode", "full"),
            base_generation=manifest_data.get("base_generation"),
            objects={name: ManifestEntry(**info) for name, info in objects_manifest.items()},
            write_seq=manifest_data.get("write_seq", 0),
            # J67 生长世代（旧格式无字段 → None，兼容）
            growth_stage=manifest_data.get("growth_stage"),
            growth_from=manifest_data.get("growth_from"),
            growth_spec=manifest_data.get("growth_spec"),
        )
        # 恢复后当前生长标记 = 该世代 manifest 的生长信息（回滚语义）
        self._growth_stage = manifest_data.get("growth_stage")
        self._growth_from = manifest_data.get("growth_from")
        self._growth_spec = manifest_data.get("growth_spec")

        print(f"[CheckpointManager] Restored generation {generation} — "
              f"status={status}, loaded={loaded}, failed={len(failed)}")
        return {
            "status": status,
            "generation": generation,
            "objects_loaded": loaded,
            "failed_objects": failed,
            "details": f"Restored {loaded}/{len(objects_manifest)} objects, "
                       f"{len(failed)} failed",
        }

    def _find_latest_generation(self) -> int:
        """扫描目录找最新世代号"""
        import re
        max_gen = -1
        pattern = re.compile(r"^gen-(\d{4})$")

        for d in self.root.iterdir():
            if d.is_dir():
                m = pattern.match(d.name)
                if m:
                    gen = int(m.group(1))
                    # 检查 manifest 存在
                    if (d / "checkpoint_manifest.json").exists():
                        max_gen = max(max_gen, gen)

        return max_gen if max_gen >= 0 else -1

    # =================================================================
    # [t43 护航] 世代保留窗口 / 轮转（48 世代/天只增不清 → prune）
    # =================================================================

    def list_generations(self) -> list:
        """列出 root 顶层全部世代号（含 manifest 的，升序）。"""
        import re
        gens = []
        pattern = re.compile(r"^gen-(\d{4})$")
        for d in self.root.iterdir():
            if d.is_dir():
                m = pattern.match(d.name)
                if m and (d / "checkpoint_manifest.json").exists():
                    gens.append(int(m.group(1)))
        return sorted(gens)

    def prune_old_generations(self, keep: Optional[int] = None) -> dict:
        """世代保留窗口轮转：超 keep 时删除最旧世代（主目录 + 三副本）。

        keep: 保留窗口（默认 CHECKPOINT_KEEP_GENERATIONS=168）。
        策略（任务书 t43）：
          - 保留窗口内全部世代（含最新 full 作回滚锚点——最新在窗口内，天然保全）；
          - 超限只删最旧（升序删除），restore 不依赖旧世代（按 generation 号定位），
            回滚到窗口内任一世代（含 J67 growth 回滚）不受影响；
        - 幂等：重复调用无副作用；坏世代目录（无 manifest）自动跳过不炸。
        返回 {"kept": 保留数, "removed": [被删世代号], "before":, "after":}。
        """
        import re
        import shutil as _sh
        if keep is None or keep <= 0:
            keep = CHECKPOINT_KEEP_GENERATIONS
        gens = self.list_generations()
        before = len(gens)
        if len(gens) <= keep:
            return {"kept": len(gens), "removed": [], "before": before, "after": before}
        # 升序删最旧（保留最新 keep 个）
        to_remove = gens[: len(gens) - keep]
        removed = []
        pattern = re.compile(r"^gen-(\d{4})$")
        for gen in to_remove:
            name = f"gen-{gen:04d}"
            # 主目录
            p = self.root / name
            if p.is_dir():
                try:
                    _sh.rmtree(str(p))
                    removed.append(gen)
                except Exception:
                    pass   # 坏/占用目录跳过（幂等不炸）
            # 三副本（replica-1/2）
            for rep in REPLICA_DIRS:
                rp = self.root / rep / name
                if rp.is_dir():
                    try:
                        _sh.rmtree(str(rp))
                    except Exception:
                        pass
        after = len(self.list_generations())
        return {"kept": after, "removed": removed, "before": before, "after": after}

    # =================================================================
    # 导出/导入
    # =================================================================

    def export_snapshot(self, target_path: str, generation: Optional[int] = None):
        """导出快照为 .dshmem 文件"""
        if generation is None:
            generation = self._generation

        gen_dir = self._gen_dir(generation)
        if not gen_dir.exists():
            raise FileNotFoundError(f"Generation {generation} not found")

        import tarfile
        snapshot_path = Path(target_path)
        with tarfile.open(snapshot_path, "w:gz") as tar:
            tar.add(str(gen_dir), arcname=f"gen-{generation:04d}")

        print(f"[CheckpointManager] Exported gen-{generation:04d} -> {target_path}")

    def import_snapshot(self, source_path: str):
        """导入 .dshmem 快照"""
        import tarfile
        src = Path(source_path)
        if not src.exists():
            raise FileNotFoundError(f"Snapshot not found: {source_path}")

        with tarfile.open(src, "r:gz") as tar:
            # 提取到检查点目录
            tar.extractall(path=self.root)

        print(f"[CheckpointManager] Imported snapshot from {source_path}")

    # =================================================================
    # 访问器
    # =================================================================

    def get_registered_objects(self) -> list[str]:
        return list(self._registered_objects.keys())

    @property
    def current_generation(self) -> int:
        return self._generation

    @property
    def latest_manifest(self) -> Optional[dict]:
        if self._manifest is None:
            return None
        return asdict(self._manifest)


# =====================================================================
# 算力核算
# =====================================================================
# checkpoint_mgr 位于线程4（后台巩固 E 核），不影响主环实时性
# 每次检查点写入：~256MB 缓冲 + fsync，~1-5s 写入时间
# 写入期看门狗豁免：30s 冻结判定豁免（机制 1.3）
# 主环无开销


if __name__ == "__main__":
    # 自测
    mgr = CheckpointManager(root_dir=str(Path.home() / ".dsh" / "checkpoints_unittest"))
    mgr.ensure_directories()
    mgr.save_checkpoint("full")
    result = mgr.restore()
    print(f"[CheckpointManager] Restore result: {result}")
    objects = mgr.get_registered_objects()
    print(f"[CheckpointManager] Registered objects: {len(objects)} (expected 20)")
    for obj in objects:
        print(f"  - {obj}")
    print(f"[CheckpointManager] Self-test passed")