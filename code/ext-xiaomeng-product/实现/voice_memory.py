# -*- coding: utf-8 -*-
"""
voice_memory.py —— 记忆驱动的声音识别（"靠记忆认人"，不靠打标签）

方向铁律：识别 = 记忆检索（听到声音 → 128d 向量 → 在通用记忆里想起这是谁的/什么的声音）。
人声/物声/自声共用同一通道，识别归属认知内核的通用检索；voice_register 的"名→向量查表"
是打标签范式，本模块是记忆驱动的新入口（voice_register 本体不动）。

依赖（显式注入，避免 import 副作用/循环依赖）：
    set_stores(semantic_store, schema_lib, experience_store=None)

数据流（memory-driven-recognition.md Q4/Q6 Q4 数据流图）：
  登记 register_memory(name, audio)：
    audio → speech_embed.embed_audio（t3，128d）
    → semantic_store.add_vector(schema_id="person:<name>:sample<i>", embedding=128d, content=<name>)
    → schema_lib.add_schema(人物图式：person + has_voice voice_sample)
    → experience_store.store(modality=audio, event_type=correction, feature_vec=128d)（证据事件，可选）
  识别 recognize_by_memory(audio) -> (name, score)：
    audio → embed_audio → semantic_store.vec_search → top-1 余弦
    → 阈值门控（MATCH_THRESHOLD；未达标 → ("unknown", score)，陌生人走 P2 确认语义）

铁律（关键）：
  - 128 维固定（J52 契约 embedding[128]，手册 L5317）；写库前显式校验维度，错了抛错不静默
  - embedding/feature_vec 一律 List[float]（t4 实证：ndarray 使 WAL 静默丢 + flush 崩溃）
  - 不碰 recall 内部（认知层唯一检索入口 G2/G4）；识别走直接 vec_search + 自带门控
  - 不引入外部模型；向量来自 t3 speech_embed（纯数学，零训练）

阈值说明：MATCH_THRESHOLD = 0.85（voice_register 识别阈同款）。t3 统计嵌入下
220 与 440Hz 纯音 cos≈0.65：若用 0.6 会把"不同的声音"硬认成同一人（误认），
0.85 下不同音高 → unknown（红测 D3 构造性验证）。同音频 cos=1.0 稳定命中。
"""
import time

import numpy as np

from speech_embed import embed_audio, EMBED_DIM

# ---- 依赖注入（模块级单例） ----
_semantic_store = None
_schema_lib = None
_experience_store = None

MATCH_THRESHOLD = 0.85       # 识别命中阈（voice_register 0.85 协议；未达标 → unknown）
EMBED_DIM_CT = EMBED_DIM     # = 128（与 J52 契约 embedding[128] 对齐，勿改）
_schema_id_counters: dict = {}   # name → 样本序号（同一人多样本：person:<name>:sample<i>）


def set_stores(semantic_store=None, schema_lib=None, experience_store=None):
    """注入存储/图式实例（生产由 main.py 接线时调用）。"""
    global _semantic_store, _schema_lib, _experience_store
    _semantic_store = semantic_store
    _schema_lib = schema_lib
    _experience_store = experience_store


def _require_stores():
    if _semantic_store is None:
        raise RuntimeError("voice_memory: 未注入 semantic_store（先调 set_stores）")


def _to_list128(vec):
    """校验 128 维并转 List[float]。显式校验：维度错了抛错，绝不静默。"""
    vec = np.asarray(vec, dtype=np.float32)
    if vec.shape != (EMBED_DIM,):
        raise RuntimeError(
            f"voice_memory 需要 {EMBED_DIM} 维声音向量（J52 embedding[128] 契约），"
            f"实际 {vec.shape}——维度不一致会静默空结果，禁止"
        )
    return [float(v) for v in vec]


def register_memory(name: str, audio, sample_rate: int = 16000) -> dict:
    """登记一个人/一种声音：向量入库 + 人物图式 + 证据事件。

    name: 记忆条目名（如 "主人"）。audio: 16k float32 波形（≥10ms）。
    返回 {schema_ids, vector_ok, schema_ok, store_ok, sample_index}。
    """
    _require_stores()
    if not name or not str(name).strip():
        raise ValueError("voice_memory: name 不能为空")
    vec = embed_audio(audio, sample_rate)
    vec_list = _to_list128(vec)

    n = _schema_id_counters.get(name, 0) + 1
    _schema_id_counters[name] = n
    sample_schema = f"person:{name}:sample{n}"

    # ① 向量入语义记忆（content=名字 → 识别时 top-1 直接映射到名字）
    if not _semantic_store.add_vector(sample_schema, vec_list, content=name):
        raise RuntimeError(f"voice_memory: semantic_store.add_vector 失败: {sample_schema}")

    # ② 人物图式（person + has_voice voice_sample；结构对齐/弱类比 0.4 机制可复用）
    s_ok = False
    if _schema_lib is not None:
        try:
            from schema_lib import Schema
            _sch = Schema(
                schema_id=f"person:{name}",
                slots={"person": {"type": "string"},
                       "voice_sample": {"type": "string"}},
                relations=[("has_voice", "person", "voice_sample")],
                invariants=[],
                dynamics=[],
                domain="audio",
                evidence={"instance_count": n,
                          "first_seen": time.time(),
                          "last_seen": time.time(),
                          "source_domains": ["user"]},
                labels={"zh": name},
                timestamp=time.time(),
                c_schema=0.7,
                status="active",
                learner_version="voice_memory_v1")
            _schema_lib.add_schema(_sch)
            s_ok = True
        except Exception as e:
            print(f"  [voice_memory] add_schema 失败（不阻断登记）: {e}")

    # ③ 证据事件（可选注入；modality=audio + 128d feature_vec，event_id 唯一）
    st_ok = False
    if _experience_store is not None:
        try:
            _experience_store.store({
                "event_id": f"vm_register_{name}_{int(time.time()*1000)%1000000}",
                "ts": time.time(),
                "modality": "audio",
                "event_type": "correction",
                "source": "self",
                "features": {"person": str(name)},
            }, summary=f"记忆登记: {name}", feature_vec=vec_list)
            st_ok = True
        except Exception as e:
            print(f"  [voice_memory] experience_store 写入失败（不阻断登记）: {e}")

    return {"schema_ids": [sample_schema, f"person:{name}"], "vector_ok": True,
            "schema_ok": s_ok, "store_ok": st_ok, "sample_index": n}


def recognize_by_memory(audio, sample_rate: int = 16000, top_k: int = 1):
    """识别一段声音：向量检索 top-1 + 阈值门控（不碰 recall 内部）。

    返回 (name, score)：
      score ≥ MATCH_THRESHOLD → (命中名字, score)；
      否则 → ("unknown", score)（陌生人，由调用方走 P2 确认语义，手册 5.4 L1533）。
    """
    _require_stores()
    vec = embed_audio(audio, sample_rate)
    vec_list = _to_list128(vec)
    hits = _semantic_store.vec_search(vec_list, top_k=top_k)
    if not hits:
        return ("unknown", 0.0)
    best = hits[0]
    score = float(best.get("score", 0.0))
    if score >= MATCH_THRESHOLD:
        return (str(best.get("content") or "unknown"), score)
    return ("unknown", score)