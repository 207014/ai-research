# -*- coding: utf-8 -*-
"""
voice_register.py — 说话人登记（声纹特征持久化 + 分级识别）

接线点:
  J47a: 声纹标签 → ConversationHandler._process_speech_segment

本模块依赖 speaker_separator.py 的 SpeakerEmbedder（不变其公开接口），
在其之上增加持久化能力与三级识别分类（主人/已登记/unknown）。

规格:
  - 余弦相似度 ≥0.85 → 匹配（同 §26.3 验收阈值）
  - 相似度 <0.4 → 无匹配（噪音/非语音）
  - 持久化文件: {voice_library_dir}/voice_library.json
    含 base64 编码的 numpy 嵌入向量
"""

import os
import json
import base64
import threading
import logging
import numpy as np
from typing import Optional, Tuple, List

from speaker_separator import SpeakerEmbedder, SPEAKER_EMBEDDING_DIM

logger = logging.getLogger("voice_register")

# ── 常量 ──────────────────────────────────────────────────────────
DEFAULT_LIBRARY_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "voice_library.json",
)
IDENTIFY_THRESHOLD = 0.85       # §26.3 验收阈值
NOISE_FLOOR = 0.4                # 低于此值视为无匹配
MIN_AUDIO_SAMPLES = 4800         # 最少 0.3s @16kHz 才能提取嵌入


def _encode_embedding(emb: np.ndarray) -> str:
    """将 numpy float32 数组编码为 base64 字符串"""
    return base64.b64encode(emb.tobytes()).decode("ascii")


def _decode_embedding(data: str, dim: int) -> np.ndarray:
    """从 base64 字符串解码为 numpy float32 数组（可写副本）"""
    raw = base64.b64decode(data)
    arr = np.frombuffer(raw, dtype=np.float32).copy()  # .copy() → 可写
    if len(arr) != dim:
        if len(arr) > dim:
            arr = arr[:dim].copy()
        else:
            padded = np.zeros(dim, dtype=np.float32)
            padded[:len(arr)] = arr
            arr = padded
    # 归一化到单位长度
    norm = np.linalg.norm(arr)
    if norm > 0:
        arr /= norm
    return arr


# =====================================================================
# VoiceRegister — 说话人登记（持久化声纹库）
# =====================================================================

class VoiceRegister:
    """
    说话人登记：录入一段声音 → 提取声纹特征 → 持久化存储。

    提供三级识别结果：
      - "主人"：匹配到标记为"主人"/"master"/"owner"的登记，且相似度 ≥0.85
      - "已登记"：匹配到其他登记说话人，且相似度 ≥0.85
      - "unknown"：无匹配或相似度低于阈值

    Usage:
        vr = VoiceRegister()

        # 登记主人
        vr.register(audio_array, "主人")

        # 登记其他用户
        vr.register(audio_array_2, "张三")

        # 识别
        tier, name, sim = vr.identify(audio_input)
        # => ("主人", "主人", 0.92) 或 ("已登记", "张三", 0.88) 或 ("unknown", "unknown", 0.12)

        # 列出 & 删除
        vr.list_speakers()
        vr.remove("张三")
    """

    # 主人别名列表（任一匹配即视为"主人"级别）
    OWNER_ALIASES = frozenset({"主人", "master", "owner", "master_voice"})

    def __init__(self, library_path: Optional[str] = None):
        """
        Args:
            library_path: 声纹库 JSON 路径。默认 CORE_DIR/voice_library.json
        """
        self._library_path = library_path or DEFAULT_LIBRARY_PATH

        # 内部嵌入提取器（复用 SpeakerEmbedder）
        self._embedder = SpeakerEmbedder()

        # 强制使用 MFCC 嵌入路径（避免 torch 安装时返回随机向量）
        # 不修改 SpeakerEmbedder 类，仅设置此实例的标志位
        self._embedder._model = "cpu_fallback"

        # 线程安全
        self._lock = threading.Lock()
        self._dirty = False

        # 从磁盘加载已登记声纹
        self._load()

    # ------------------------------------------------------------------
    # 公开接口
    # ------------------------------------------------------------------

    def register(self, audio: np.ndarray, name: str):
        """
        登记一个说话人。

        Args:
            audio: 至少 3 秒的语音（形状 (N,) float32 16kHz）
            name: 说话人名字（使用 "主人" 标记主人身份）
        """
        if len(audio) < MIN_AUDIO_SAMPLES:
            raise ValueError(
                f"音频太短 ({len(audio)} 样本)，至少需要 {MIN_AUDIO_SAMPLES} "
                f"样本 ({MIN_AUDIO_SAMPLES/16000:.1f}s @16kHz)"
            )

        embedding = self._embedder.extract_embedding(audio)
        with self._lock:
            self._embedder._registry[name] = embedding
            self._dirty = True
        self._save()
        logger.info(f"Registered speaker: '{name}' (embedding dim={len(embedding)})")

    def identify(self, audio: np.ndarray,
                 threshold: float = IDENTIFY_THRESHOLD) -> Tuple[str, str, float]:
        """
        识别音频中的说话人。

        Args:
            audio: 输入音频 (N,) float32 16kHz
            threshold: 匹配阈值（默认 0.85）

        Returns:
            (tier, name, similarity)
            tier ∈ {"主人", "已登记", "unknown"}
        """
        if len(audio) < MIN_AUDIO_SAMPLES // 2:
            return ("unknown", "unknown", 0.0)

        # 提取嵌入
        embedding = self._embedder.extract_embedding(audio)

        with self._lock:
            registry = dict(self._embedder._registry)

        if not registry:
            return ("unknown", "unknown", 0.0)

        # 找最佳匹配
        best_name = "unknown"
        best_sim = -1.0
        for name, ref_emb in registry.items():
            sim = float(np.dot(embedding, ref_emb))
            if sim > best_sim:
                best_sim = sim
                best_name = name

        # 噪声/无匹配
        if best_sim < NOISE_FLOOR:
            return ("unknown", "unknown", best_sim)

        # 低于阈值 → unknown（但与噪声区分）
        if best_sim < threshold:
            return ("unknown", best_name, best_sim)

        # 达到阈值 → 判断级别
        if best_name in self.OWNER_ALIASES:
            return ("主人", best_name, best_sim)
        else:
            return ("已登记", best_name, best_sim)

    def list_speakers(self) -> List[dict]:
        """
        列出已登记说话人。

        Returns:
            [{"name": str, "is_owner": bool}, ...]
        """
        with self._lock:
            names = list(self._embedder._registry.keys())
        return [
            {"name": n, "is_owner": n in self.OWNER_ALIASES}
            for n in sorted(names)
        ]

    def remove(self, name: str) -> bool:
        """
        删除一个说话人登记。

        Returns:
            True 如果删除成功，False 如果名字不存在
        """
        with self._lock:
            if name not in self._embedder._registry:
                return False
            del self._embedder._registry[name]
            self._dirty = True
        self._save()
        logger.info(f"Removed speaker: '{name}'")
        return True

    def get_embedding(self, name: str) -> Optional[np.ndarray]:
        """获取指定说话人的嵌入向量"""
        with self._lock:
            return self._embedder._registry.get(name, None)

    @property
    def speaker_count(self) -> int:
        with self._lock:
            return len(self._embedder._registry)

    @property
    def has_owner(self) -> bool:
        """是否已登记主人"""
        with self._lock:
            return any(n in self.OWNER_ALIASES for n in self._embedder._registry)

    # ------------------------------------------------------------------
    # 持久化
    # ------------------------------------------------------------------

    def _save(self):
        """将声纹库写入 JSON 文件"""
        with self._lock:
            registry = dict(self._embedder._registry)
            self._dirty = False

        data = {
            "version": 1,
            "dimension": SPEAKER_EMBEDDING_DIM,
            "speakers": {},
        }
        for name, emb in registry.items():
            data["speakers"][name] = _encode_embedding(emb)

        # 原子写入：先写临时文件，再重命名
        tmp_path = self._library_path + ".tmp"
        try:
            with open(tmp_path, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
            os.replace(tmp_path, self._library_path)
        except Exception as e:
            logger.warning(f"Failed to save voice library: {e}")
            # 清理临时文件
            try:
                if os.path.exists(tmp_path):
                    os.remove(tmp_path)
            except Exception:
                pass

    def _load(self):
        """从 JSON 文件加载声纹库"""
        if not os.path.exists(self._library_path):
            logger.info(f"No voice library found at {self._library_path}, starting fresh")
            return

        try:
            with open(self._library_path, "r", encoding="utf-8") as f:
                data = json.load(f)
        except Exception as e:
            logger.warning(f"Failed to read voice library: {e}")
            return

        dim = data.get("dimension", SPEAKER_EMBEDDING_DIM)
        speakers = data.get("speakers", {})

        loaded = 0
        for name, encoded in speakers.items():
            try:
                emb = _decode_embedding(encoded, dim)
                self._embedder._registry[name] = emb
                loaded += 1
            except Exception as e:
                logger.warning(f"Failed to decode embedding for '{name}': {e}")

        logger.info(f"Loaded {loaded}/{len(speakers)} speaker embeddings from library")
        self._dirty = False

    def reload(self):
        """重新从磁盘加载声纹库（丢弃内存变更）"""
        with self._lock:
            self._embedder._registry.clear()
        self._load()


# =====================================================================
# 便捷工厂函数
# =====================================================================

def create_voice_register(library_path: Optional[str] = None) -> VoiceRegister:
    """创建并返回就绪的 VoiceRegister 实例"""
    return VoiceRegister(library_path=library_path)


# =====================================================================
# 自检
# =====================================================================

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    print("=" * 60)
    print("VoiceRegister 自检")
    print("=" * 60)

    vr = create_voice_register()

    # 生成合成测试音频（~3秒）
    t = np.linspace(0, 3, int(16000 * 3), endpoint=False)
    test_audio = (np.sin(2 * np.pi * 250 * t) * 0.5 +
                  np.sin(2 * np.pi * 350 * t) * 0.3).astype(np.float32)
    test_audio /= np.max(np.abs(test_audio))  # 归一化

    # 登记主人
    print("\n[1] 登记主人...")
    vr.register(test_audio, "主人")
    print(f"    speakers: {vr.list_speakers()}")

    # 识别（相同音频应匹配）
    print("\n[2] 用相同音频识别...")
    tier, name, sim = vr.identify(test_audio)
    print(f"    tier={tier}, name={name}, sim={sim:.4f}")
    assert tier == "主人", f"Expected 主人, got {tier}"

    # 识别（不同音频 → unknown）
    print("\n[3] 用不同音频识别...")
    diff_audio = np.random.randn(16000 * 1).astype(np.float32) * 0.3
    tier, name, sim = vr.identify(diff_audio)
    print(f"    tier={tier}, name={name}, sim={sim:.4f}")

    # 登记第二个说话人
    print("\n[4] 登记第二个说话人...")
    test_audio2 = (np.sin(2 * np.pi * 400 * t) * 0.4 +
                   np.sin(2 * np.pi * 550 * t) * 0.2).astype(np.float32)
    test_audio2 /= np.max(np.abs(test_audio2))
    vr.register(test_audio2, "张三")
    print(f"    speakers: {vr.list_speakers()}")

    # 识别第二个
    print("\n[5] 用第二人音频识别...")
    tier, name, sim = vr.identify(test_audio2)
    print(f"    tier={tier}, name={name}, sim={sim:.4f}")
    assert tier == "已登记", f"Expected 已登记, got {tier}"

    # 删除
    print("\n[6] 删除 '张三'...")
    vr.remove("张三")
    print(f"    speakers: {vr.list_speakers()}")

    # 持久化验证
    print("\n[7] 验证持久化...")
    lib_path = vr._library_path
    print(f"    library: {lib_path}")
    assert os.path.exists(lib_path), "Library file not found!"

    # 重新加载
    vr2 = create_voice_register()
    print(f"    reloaded speakers: {vr2.list_speakers()}")
    assert vr2.has_owner, "Owner not found after reload!"

    print("\n" + "=" * 60)
    print("自检全部通过！")
    print("=" * 60)