# -*- coding: utf-8 -*-
"""
media_ingest.py — 素材摄入骨架（阶段0-D，新建模块，不接 main.py）

依据：
  - 施工方案 v0.2 阶段0.3：素材目录+侧车+队列（扫描骨架复用 training_inbox:214-297 模式，二进制解码扩展）
  - 设计《多模态自训练管线》§3.1/§4：双层目录约定、规范化上限（图片≤20MB 等）、三层去重、隔离区
  - 任务书 t18：四类子目录{视频,图片,音频,文档}、内存队列上限200、sidecar .json、隔离区 _quarantine

职责（本骨架阶段）：
  1. ensure_dirs()：幂等确认/创建素材根下四类子目录 + _quarantine 隔离区
  2. scan()：递归扫描四类目录 → 扩展名/大小/解析探测校验 → 生成 sidecar(.json) → 入内存队列（上限200）
  3. 三层去重骨架：①sha256 完全一致跳过 ②同目录同 size 不同 sha 记录候选 ③文件名归一化相似度≥0.9 标记可能重复
  4. 隔离区：非法文件（扩展名不支持/超大小/解析异常）移入 _quarantine\

红线：本文件为新建模块，不修改任何既有模块；不接 main.py（后续阶段接线）。
设计说明：素材文件在用户区保持原位（只读摄入），仅 sidecar 与队列条目由本模块产生；
          文件级移动（incoming/ 内部区）由后续 media_preprocessor / MediaWatcher 阶段负责。
"""

import hashlib
import json
import logging
import os
import shutil
import time
from typing import Optional

logger = logging.getLogger("media_ingest")

# =====================================================================
# 常量（可被环境变量覆盖，便于测试与部署）
# =====================================================================

# 素材根目录（用户区；实测存在且为空，2026-08-20）
DEFAULT_MEDIA_ROOT = r"C:\AI\训练资料"

# 四类子目录（任务书约定，中文名；目录创建幂等）
SUBDIRS = ["视频", "图片", "音频", "文档"]

# 每类支持扩展名
EXT_MAP = {
    "视频": {".mp4", ".avi", ".mov", ".mkv", ".flv", ".wmv", ".webm"},
    "图片": {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".gif"},
    "音频": {".wav", ".mp3", ".flac", ".m4a", ".ogg", ".aac"},
    "文档": {".txt", ".md", ".json", ".csv", ".pdf"},
}

# 每类大小上限（字节）
SIZE_LIMIT = {
    "视频": 500 * 1024 * 1024,   # ≤ 500MB（任务书）
    "图片": 20 * 1024 * 1024,    # ≤ 20MB（任务书/设计 §4.1）
    "音频": 200 * 1024 * 1024,   # ≤ 200MB（任务书）
    "文档": 10 * 1024 * 1024,    # ≤ 10MB（任务书）
}

# 待处理队列容量上限（任务书）
DEFAULT_QUEUE_CAPACITY = 200

# 隔离区目录名（位于素材根下）
QUARANTINE_DIR = "_quarantine"

# 侧车版本（sidecar schema 演进用）
SIDECAR_VERSION = 1

# 文件名相似度阈值：归一化相似度（1 - Levenshtein/maxlen）≥ 此值 → 标记"可能重复"
# （任务书表述"Levenshtein <0.9 视为可能重复"；语义按 相似度=1-距离/长度，
#   相似度 ≥0.9（即距离 ≤ 10% 长度）判为可能重复，符合"近重复"直觉）
DUPLICATE_NAME_SIMILARITY = 0.9


# =====================================================================
# 工具函数
# =====================================================================

def sha256_of(path: str) -> str:
    """流式计算文件 SHA-256（大文件安全）"""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def levenshtein(a: str, b: str) -> int:
    """Levenshtein 编辑距离（朴素 DP，文件名场景足够）"""
    if a == b:
        return 0
    la, lb = len(a), len(b)
    if la == 0:
        return lb
    if lb == 0:
        return la
    prev = list(range(lb + 1))
    for i in range(1, la + 1):
        cur = [i] + [0] * lb
        for j in range(1, lb + 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1,
                         prev[j - 1] + (0 if a[i - 1] == b[j - 1] else 1))
        prev = cur
    return prev[lb]


def name_similarity(a: str, b: str) -> float:
    """文件名归一化相似度（小写、去扩展名）：1 - dist/maxlen；空串对返回 0"""
    na = os.path.splitext(os.path.basename(a))[0].lower()
    nb = os.path.splitext(os.path.basename(b))[0].lower()
    m = max(len(na), len(nb))
    if m == 0:
        return 0.0
    return 1.0 - levenshtein(na, nb) / m


def probe_parse(path: str, ext: str) -> tuple[bool, str]:
    """
    轻量解析探测（骨架版）：magic bytes / 文本探测。
    返回 (ok, detail)。无法深度探测的格式按扩展名信任（ok=True, detail="trust-ext"）。
    """
    try:
        with open(path, "rb") as f:
            head = f.read(32)
    except OSError as e:
        return False, f"无法读取: {e}"
    if len(head) == 0:
        if ext in (".txt", ".md", ".json", ".csv"):
            return True, "empty-text-ok"      # 空文本文档可接受
        return False, "空文件"

    # 图片
    if ext == ".png":
        return (head.startswith(b"\x89PNG"), "png-magic")
    if ext in (".jpg", ".jpeg"):
        return (head.startswith(b"\xff\xd8\xff"), "jpeg-magic")
    if ext == ".bmp":
        return (head.startswith(b"BM"), "bmp-magic")
    if ext == ".webp":
        return (head[:4] == b"RIFF" and head[8:12] == b"WEBP", "webp-magic")
    if ext == ".gif":
        return (head.startswith(b"GIF8"), "gif-magic")
    # 音频
    if ext == ".wav":
        return (head[:4] == b"RIFF" and head[8:12] == b"WAVE", "wav-magic")
    if ext == ".mp3":
        return (head.startswith(b"ID3") or head[:2] in (b"\xff\xfb", b"\xff\xf3",
                                                        b"\xff\xf2", b"\xff\xfa"),
                "mp3-magic")
    if ext == ".flac":
        return (head.startswith(b"fLaC"), "flac-magic")
    if ext == ".ogg":
        return (head.startswith(b"OggS"), "ogg-magic")
    if ext in (".m4a", ".mp4", ".mov"):
        return (head[4:8] == b"ftyp", "isom-magic")
    if ext == ".mkv":
        return (head.startswith(b"\x1a\x45\xdf\xa3"), "mkv-magic")
    if ext == ".avi":
        return (head[:4] == b"RIFF" and head[8:12] == b"AVI ", "avi-magic")
    # 文档
    if ext == ".pdf":
        return (head.startswith(b"%PDF"), "pdf-magic")
    if ext in (".txt", ".md", ".json", ".csv"):
        # 文本探测：前 8KB 若无 NUL 且可近似 UTF-8 解码则视为文本
        with open(path, "rb") as f:
            sample = f.read(8192)
        if b"\x00" in sample:
            return False, "二进制内容伪装文本"
        try:
            sample.decode("utf-8")
            return True, "text-ok"
        except UnicodeDecodeError:
            return False, "非 UTF-8 文本"
    # 其余受支持扩展名：深度探测留待特征化阶段（骨架信任扩展名）
    return True, "trust-ext"


# =====================================================================
# 摄入器主类
# =====================================================================

class MediaIngest:
    """
    素材摄入器（骨架）。

    生命周期：
      ing = MediaIngest()          # 默认根 C:\\AI\\训练资料
      ing.ensure_dirs()            # 幂等创建四类目录+隔离区（首次调用）
      new_items = ing.scan()       # 扫描 + 校验 + 去重 + sidecar + 入队
      ing.get_stats()              # 统计（含三层去重计数）
    """

    def __init__(self, root: Optional[str] = None,
                 queue_capacity: int = DEFAULT_QUEUE_CAPACITY):
        self.root = os.environ.get("MEDIA_INGEST_ROOT") or root or DEFAULT_MEDIA_ROOT
        self.queue_capacity = int(queue_capacity)

        # 待处理队列（内存 list，上限 queue_capacity）
        self.queue: list[dict] = []
        self.rejected_log: list[dict] = []   # 拒收记录（超容量/隔离）

        # ---- 三层去重状态 ----
        self.seen_sha256: set[str] = set()                     # ① 精确去重
        self.size_index: dict[tuple, dict] = {}                # ② (分类,相对目录,size) -> {"sha": path}
        self._known_basenames: list[str] = []                  # ③ 已见文件名（相似度比对池）

        # ---- 统计 ----
        self.stats = {
            "scanned": 0, "accepted": 0, "duplicate_skip": 0,
            "possible_same_size_pairs": 0, "possible_name_dup": 0,
            "quarantined": 0, "rejected_queue_full": 0,
        }

    # =================================================================
    # 目录（幂等）
    # =================================================================

    def ensure_dirs(self) -> list[str]:
        """确认/创建素材根下四类子目录与隔离区；幂等（已存在则复用）"""
        created = []
        for d in SUBDIRS + [QUARANTINE_DIR]:
            p = os.path.join(self.root, d)
            os.makedirs(p, exist_ok=True)
            created.append(p)
        logger.info("[media_ingest] ensure_dirs 完成: %s", self.root)
        return created

    @property
    def quarantine_dir(self) -> str:
        return os.path.join(self.root, QUARANTINE_DIR)

    # =================================================================
    # 扫描入口
    # =================================================================

    def scan(self) -> list[dict]:
        """
        scan() — 扫描四类目录（递归），返回本次新入队条目列表。

        顺序：扩展名 → 大小 → 解析探测 → sha256 → 三层去重 → sidecar → 入队。
        非法文件移入隔离区；超容量拒收（文件留在原地，记日志）。
        """
        self.ensure_dirs()
        new_items: list[dict] = []

        for cat in SUBDIRS:
            cat_root = os.path.join(self.root, cat)
            if not os.path.isdir(cat_root):
                continue
            for dirpath, _dirnames, filenames in os.walk(cat_root):
                for fname in sorted(filenames):
                    fpath = os.path.join(dirpath, fname)
                    if fname.startswith(".") or fname.endswith(".tmp") \
                            or fname.endswith(".json"):
                        continue  # 隐藏/临时/侧车文件不摄入
                    item = self._process_file(cat, fpath)
                    if item is not None:
                        new_items.append(item)

        self._report_stats()
        return new_items

    # =================================================================
    # 单文件处理
    # =================================================================

    def _process_file(self, cat: str, fpath: str) -> Optional[dict]:
        self.stats["scanned"] += 1
        absf = os.path.abspath(fpath)
        ext = os.path.splitext(fpath)[1].lower()

        # ① 扩展名校验（不属于该分类支持集 → 隔离）
        if ext not in EXT_MAP.get(cat, set()):
            self._quarantine(absf, f"不支持扩展名 {ext!r}（分类 {cat}）")
            return None

        # ② 大小校验
        try:
            size = os.path.getsize(absf)
        except OSError as e:
            self._quarantine(absf, f"无法读取大小: {e}")
            return None
        limit = SIZE_LIMIT[cat]
        if size > limit:
            self._quarantine(absf, f"超大小上限: {size}B > {limit}B")
            return None

        # ③ 解析探测（magic bytes / 文本探测）
        ok, detail = probe_parse(absf, ext)
        if not ok:
            self._quarantine(absf, f"解析异常: {detail}")
            return None

        # ④ sha256（去重① 与 sidecar 的硬指纹）
        try:
            digest = sha256_of(absf)
        except OSError as e:
            self._quarantine(absf, f"SHA 计算失败: {e}")
            return None

        # ---- 三层去重 ----
        flags = {}
        if digest in self.seen_sha256:
            self.stats["duplicate_skip"] += 1
            logger.info("[media_ingest] 去重①(sha256 一致) 跳过: %s", fpath)
            return None
        self.seen_sha256.add(digest)

        # 去重②：同目录同 size 不同 sha → 记录候选（不拒收）
        rel_key = (cat, os.path.dirname(os.path.relpath(fpath, self.root)))
        skey = (rel_key, size)
        if skey in self.size_index:
            prev_sha = self.size_index[skey]["sha"]
            if prev_sha != digest:
                self.stats["possible_same_size_pairs"] += 1
                flags["same_size_different_sha"] = True
                logger.info(
                    "[media_ingest] 去重②候选: 同目录同size(%dB)不同sha — %s vs %s",
                    size, prev_sha, digest)
        else:
            self.size_index[skey] = {"sha": digest, "path": absf}

        # 去重③：文件名相似度比对（与已见文件名，相似度≥0.9 标记可能重复）
        dup_name = None
        for known in self._known_basenames:
            if name_similarity(fpath, known) >= DUPLICATE_NAME_SIMILARITY:
                dup_name = known
                break
        if dup_name is not None:
            self.stats["possible_name_dup"] += 1
            flags["possible_duplicate"] = True
            flags["similar_to"] = dup_name
            logger.info("[media_ingest] 去重③标记: %s 与 %s 文件名相似(≥%.2f)",
                        fpath, dup_name, DUPLICATE_NAME_SIMILARITY)
        self._known_basenames.append(fpath)

        # ---- 队列容量检查（超限拒收，文件留在原处） ----
        if len(self.queue) >= self.queue_capacity:
            self.stats["rejected_queue_full"] += 1
            entry = {"path": absf, "reason": f"队列满(>{self.queue_capacity})"}
            self.rejected_log.append(entry)
            logger.warning("[media_ingest] 队列已满(%d)，拒收: %s",
                           self.queue_capacity, fpath)
            return None

        # ---- sidecar 生成 ----
        queue_position = os.path.join(cat, os.path.basename(fpath))
        sidecar_path = self._write_sidecar(
            absf, cat, ext, size, digest, queue_position, flags)

        # ---- 入队 ----
        item = {
            "category": cat,
            "path": absf,
            "basename": os.path.basename(fpath),
            "ext": ext,
            "size": size,
            "sha256": digest,
            "queue_position": queue_position,
            "sidecar": sidecar_path,
            "added_at": time.time(),
            "flags": dict(flags),
        }
        self.queue.append(item)
        self.stats["accepted"] += 1
        logger.info("[media_ingest] 入队: %s (sha256=%s...)", fpath, digest[:12])
        return item

    # =================================================================
    # sidecar / 隔离 / 统计
    # =================================================================

    def _write_sidecar(self, fpath: str, cat: str, ext: str, size: int,
                       digest: str, queue_position: str,
                       flags: dict) -> str:
        """生成 sidecar .json（原文件同目录：<file>.<ext>.json），返回路径"""
        sidecar = {
            "sha256": digest,
            "size": size,
            "ext": ext,
            "category": cat,
            "queue_position": queue_position,   # 目标队列位置
            "source_path": fpath,
            "added_at": round(time.time(), 3),
            "possible_duplicate": bool(flags.get("possible_duplicate", False)),
            "flags": dict(flags),
            "ingest_version": SIDECAR_VERSION,
        }
        side_path = fpath + ".json"
        tmp = side_path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(sidecar, f, ensure_ascii=False, indent=2)
        os.replace(tmp, side_path)   # 原子写
        return side_path

    def _quarantine(self, fpath: str, reason: str):
        """非法/异常文件移入隔离区（同名冲突加时间戳后缀）"""
        os.makedirs(self.quarantine_dir, exist_ok=True)
        base = os.path.basename(fpath)
        dst = os.path.join(self.quarantine_dir, base)
        if os.path.exists(dst):
            stem, ext = os.path.splitext(base)
            dst = os.path.join(self.quarantine_dir,
                               f"{stem}_{int(time.time())}{ext}")
        try:
            shutil.move(fpath, dst)
            self.stats["quarantined"] += 1
            self.rejected_log.append({"path": fpath, "reason": reason,
                                      "quarantined_to": dst})
            logger.warning("[media_ingest] 隔离: %s（原因: %s）→ %s",
                           fpath, reason, dst)
        except OSError as e:
            self.rejected_log.append({"path": fpath, "reason": f"隔离移动失败: {e}"})
            logger.error("[media_ingest] 隔离移动失败 %s: %s", fpath, e)

    def _report_stats(self):
        logger.info("[media_ingest] stats: %s", json.dumps(self.stats, ensure_ascii=False))

    def get_stats(self) -> dict:
        """返回统计（含三层去重与隔离计数）"""
        return {
            "root": self.root,
            "queue_length": len(self.queue),
            "queue_capacity": self.queue_capacity,
            **dict(self.stats),
            "rejected_log_tail": list(self.rejected_log[-10:]),
        }


# =====================================================================
# 便捷工厂
# =====================================================================

def create_media_ingest(root: Optional[str] = None) -> MediaIngest:
    """创建标准配置的素材摄入器"""
    return MediaIngest(root=root)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s")
    ing = create_media_ingest()
    ing.ensure_dirs()
    items = ing.scan()
    print(json.dumps(ing.get_stats(), ensure_ascii=False, indent=2))
    print(f"新入队 {len(items)} 项")