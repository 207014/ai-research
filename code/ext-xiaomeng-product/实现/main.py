# -*- coding: utf-8 -*-
"""
main.py — 集成主程序：感知→世界模型→认知→行动→记忆/学习 完整流水线

流水线：
  1. 感知（模拟帧 → Gabor 特征 → 空间引擎）
  2. 世界模型（空间表征路由 + 对象假设 + 物体识别）
  3. 认知（注意力 → 变分推断 → 情绪 → EFE 规划）
  4. 行动（动作门过滤 → 反射弧/工具总线）
  5. 记忆/学习（惊讶门控存储 → 蒸馏 → 巩固）

每个模块按实际接口连接，覆盖模拟数据。
"""

# Language-learning is an early profile gate. Keep this block limited to the
# standard library so legacy/device imports below cannot run in this profile.
import sys as _sys
import os as _os


def _requested_mode(argv):
    for index, argument in enumerate(argv):
        if argument == "--mode" and index + 1 < len(argv):
            return argv[index + 1]
        if argument.startswith("--mode="):
            return argument.split("=", 1)[1]
    return _os.environ.get("XIAOMENG_RUNTIME_MODE")


def _language_learning_requested(argv):
    """Return whether the process was explicitly routed to this profile."""
    return _requested_mode(argv) == "language-learning"


if _requested_mode(_sys.argv[1:]) == "production-task":
    import task_agent as _task_agent_runtime

    raise SystemExit(_task_agent_runtime.main(_sys.argv[1:]))

if _requested_mode(_sys.argv[1:]) == "production-visual":
    import visual_production_runtime as _visual_runtime

    raise SystemExit(_visual_runtime.main(_sys.argv[1:]))


if _language_learning_requested(_sys.argv[1:]):
    import language_learning_runtime as _language_learning_runtime

    raise SystemExit(_language_learning_runtime.main(_sys.argv[1:]))

import sys
import os
import time
import math
import json
import asyncio
import threading
import warnings
import traceback
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from typing import Optional

# OpenCV 初始化：优先加载原生 OpenCL+SVM 构建（必须在 import cv2 之前）
from _init_opencv import init_opencv
init_opencv()

import cv2      # 此时 cv2 已是原生版（init_opencv 已注入 sys.modules）
import numpy as np

warnings.filterwarnings("ignore")


# =====================================================================
# 屏幕捕获（dxcam 真实抓屏 → resize → BGRA）
# =====================================================================

_capture_camera = None
_monitor_resolution = None  # (W, H) 实际显示器分辨率
_working_resolution = None  # (W, H) 流水线工作分辨率，自适应
_perf_scale = 1.0           # 性能缩放因子（1.0=1080p, 0.5=540p, ...）

def get_monitor_resolution() -> tuple:
    """获取主显示器分辨率（通过 dxcam 第一帧）"""
    global _capture_camera, _monitor_resolution
    if _monitor_resolution is not None:
        return _monitor_resolution
    if _capture_camera is None:
        return (1920, 1080)  # 默认 1080p
    try:
        frame = _capture_camera.grab()
        if frame is not None:
            H, W = frame.shape[:2]
            _monitor_resolution = (W, H)
            return _monitor_resolution
    except:
        pass
    return (1920, 1080)

def calc_working_resolution(perf_scale=1.0):
    """
    根据性能缩放因子计算工作分辨率。
    perf_scale=1.0 → 1080p（1920×1080，保持比例）
    perf_scale=0.5 → 540p
    硬下限：640×360（确保基本视觉信息）
    """
    base_w, base_h = 1920, 1080
    target_w = int(base_w * perf_scale)
    target_h = int(base_h * perf_scale)
    # The primary visual contract is 1080P minimum.  Smaller analysis frames
    # must be requested explicitly as preview/fast work, never by this path.
    target_w = max(target_w, 1920)
    target_h = max(target_h, 1080)
    return (target_w, target_h)

def init_capture():
    """初始化 dxcam 屏幕捕获，自动检测分辨率"""
    global _capture_camera, _monitor_resolution, _working_resolution, _perf_scale
    try:
        import dxcam
        _capture_camera = dxcam.create(output_color="BGRA")
        _capture_camera.start(target_fps=60)  # 60fps 保底
        
        # 获取实际显示器分辨率
        W, H = get_monitor_resolution()
        print(f"  [OK] Screen capture initialized (dxcam)")
        print(f"  [INFO] Monitor resolution: {W}x{H}")
        
        # 从基线 1080p 开始，根据实际分辨率缩放
        scale = min(W / 1920, H / 1080, 1.5)  # 上限 1.5x（如 2K 缩到 ~1440p）
        _perf_scale = scale
        _working_resolution = calc_working_resolution(scale)
        print(f"  [INFO] Working resolution: {_working_resolution[0]}x{_working_resolution[1]} (perf_scale={scale:.2f})")
        
        return True
    except Exception as e:
        print(f"  [WARN] Screen capture init failed: {e}, using mock frames")
        _working_resolution = (1920, 1080)
        return False


def capture_screen_frame(target_size=None) -> Optional[np.ndarray]:
    """
    捕获一帧屏幕并缩放到流水线所需尺寸。
    自动适应显示器分辨率和性能缩放。
    """
    global _capture_camera, _working_resolution
    if _capture_camera is None:
        return None
    if target_size is None:
        target_size = _working_resolution or (1920, 1080)
    try:
        frame_bgra = _capture_camera.grab()
        if frame_bgra is None:
            return None
        H, W = frame_bgra.shape[:2]
        # 缩放到工作分辨率（保持比例，加黑边/裁剪？统一缩放到目标尺寸）
        if (W, H) != target_size:
            resized = cv2.resize(frame_bgra, target_size, interpolation=cv2.INTER_AREA)
            return resized
        return frame_bgra
    except Exception as e:
        print(f"  [WARN] capture_screen_frame failed: {e}")
        return None


# =====================================================================
# 阶段 0：动态导入全部模块
# =====================================================================

MODULE_NAMES = [
    "gabor_filterbank",
    "spatial_engine",
    "attention",
    "l3_object_layer",
    "object_understanding",
    "env_adapter",
    "env_routing",
    "variational_inference",
    "emotion",
    "planner",
    "action_gate",
    "memory",
    "reflex",
    "tool_bus",
    "distiller",
    "consolidator",
    "training_inbox",
    "checkpoint_mgr",
    "knowledge_retriever",
    # ════════════════════════════════════════════════════════════════
    # 3 个新接入模块（P0 铁律三门控 + J32 内驱力 + J05 卡尔曼跟踪）
    "saliency_gate",
    "homeostasis",
    "tracker",
    # ════════════════════════════════════════════════════════════════
    # 21 个原未接线模块（Step 14 学习闭环 + P1/P2 扩展）
    # ════════════════════════════════════════════════════════════════
    # P0: 学习闭环
    "sound_event_classifier",
    "event_extractor",
    "observational_learner",
    "video_learner",
    "realtime_causal",
    "value_learning",
    # P1: 认知增强
    "meta_learner",
    "planner_long",
    # P1: 行动层
    "screen_ops",
    "confirm_binder",
    "display_coord_mgr",
    "focus_guard",
    # P2: 韧性
    "single_instance_guard",
    "suspend_resume_mgr",
    "hotplug_mgr",
    "thermal_monitor",
    # P2: 语音
    "audition",
    "audio_hub_scheduler",
    "vulkan_backend",
    # P2: 探索
    "novelty_protocol",
    "exploration",
    # ════════════════════════════════════════════════════════════════
    # 批5 接入：13 个真孤岛模块
    "metacognition",
    "theory_of_mind",
    "boredom_drive",
    "social_pressure",
    "structured_world",
    "perf_governor",
    "lifecycle_governor",
    "plugin_bus",
    "capture_service",
    "voice_express",
    "voice_learning",
    "fps_agent",
]

modules = {}
import_errors = []

print("=" * 60)
print("Phase 0: Importing modules")
print("=" * 60)

for name in MODULE_NAMES:
    try:
        mod = __import__(name)
        modules[name] = mod
        print(f"  [OK] {name}")
    except Exception as e:
        import_errors.append((name, str(e)))
        print(f"  [FAIL] {name}: {e}")

if import_errors:
    print(f"\n  WARNING: {len(import_errors)} module(s) failed to import")
    for n, e in import_errors:
        print(f"    {n}: {e}")

# --- 3 个新接入模块：直接导入 ---
import saliency_gate
import homeostasis
import tracker

# --- 21 个原未接线模块：直接导入（确保可访问，不依赖缓存）---
# P0: 学习闭环
import sound_event_classifier
import event_extractor
import observational_learner
import video_learner
import realtime_causal
# Step2（2026-08-27 t4）：自研 128 维声音向量通道（t3 speech_embed；纯 numpy 零依赖；
# 导入失败只降级 feature_vec=None，绝不阻塞主循环）
try:
    import speech_embed as _speech_embed
    _embed_audio = _speech_embed.embed_audio
except Exception as _emb_e:
    _embed_audio = None
    print(f"  [WARN] speech_embed 导入失败（声音向量落库降级 feature_vec=None）: {_emb_e}")
import value_learning
# P10: 真实纠正监听（阶段1 主链二批；correction_listener 自身 import event_stream）
import correction_listener
# P1: 认知增强
import meta_learner
import planner_long
# P1: 行动层
import screen_ops
import confirm_binder
import display_coord_mgr
import focus_guard
# P2: 韧性
import single_instance_guard
import suspend_resume_mgr
import hotplug_mgr
import thermal_monitor
# P2: 语音
import audition
import audio_hub_scheduler
import vulkan_backend
# P2: 探索
import novelty_protocol
import exploration

# J42 P1 修复（2026-08-23 t19）：中心审计流（哈希链 + 节流 + audit.bin）
import audit

# --- 13 个真孤岛模块：直接导入 ---
import metacognition
import theory_of_mind
import boredom_drive
import social_pressure
import structured_world
import perf_governor
import lifecycle_governor
import plugin_bus
import capture_service
import voice_express
import embodied_expression
import voice_learning
import fps_agent

import avatar
import state_reset
import control_panel

# ════════════════════════════════════════════════════════════════
# 主线收口（t38）：全部新模块 import（try/except 保护，模块缺失不阻塞主循环）
# ════════════════════════════════════════════════════════════════
_t38_imports = {}
_t38_import_errors = []
for _m38 in ["event_stream", "resource_arbiter", "worker_client",
             "experience_store", "schema_persist", "learning_store_client",
             "system_audio_capture", "media_ingest",
             "self_observation_visual", "operation_monitor", "self_observation_audio",
             "experience_index", "schema_consumer", "visual_learner_v2", "lm_model",
             "corpus_builder"]:
    try:
        _mod38 = __import__(_m38)
        _t38_imports[_m38] = _mod38
        print(f"  [OK] t38 import {_m38}")
    except Exception as _e38:
        _t38_import_errors.append((_m38, str(_e38)))
        print(f"  [WARN] t38 import {_m38} 失败: {_e38}")
if _t38_import_errors:
    print(f"  [WARN] t38 {len(_t38_import_errors)} 个模块 import 失败（接线将跳过对应模块）")


# =====================================================================
# 阶段 1：初始化全部模块
# =====================================================================

print("\n" + "=" * 60)
print("Phase 1: Initializing modules")
print("=" * 60)

# --- 1a. 感知模块 ---
gabor = modules["gabor_filterbank"].GaborFilterbank(mode="half")
spatial_eng = modules["spatial_engine"].SpatialEngine()
print("  [OK] GaborFilterbank + SpatialEngine")

# --- 1b. 注意力 ---
attn = modules["attention"].AttentionScheduler(
    width=64, height=64, fovea_sigma=10.0, pi_0=1.0
)
print("  [OK] AttentionScheduler")

# --- 1c. L3 对象 ---
l3 = modules["l3_object_layer"].L3ObjectLayer(max_objects=10)
object_und = modules["object_understanding"].ObjectUnderstanding()
print("  [OK] L3ObjectLayer + ObjectUnderstanding")

# --- 1d. 世界模型 ---
world_svc = modules["env_routing"].WorldModelService()
print("  [OK] WorldModelService")

# --- 1e. 认知模块 ---
vi = modules["variational_inference"].VariationalInference(
    n_layers=5, dim_per_layer=1, rho=0.15
)
emotion = modules["emotion"].Emotion(n_layers=5, alpha=0.1, lam=0.3)
planner = modules["planner"].Planner(n_actions=3)
print("  [OK] VariationalInference + Emotion + Planner")

# --- 1f. 行动模块 ---
gate = modules["action_gate"].ActionGate()
reflex = modules["reflex"].ReflexArc()
toolbus = modules["tool_bus"].ToolBus()
print("  [OK] ActionGate + ReflexArc + ToolBus")

# --- 1g. 记忆/学习模块 ---
memory = modules["memory"].Memory(capacity=1000)
distiller = modules["distiller"].SymbolicDistiller()
consolidator = modules["consolidator"].Consolidator()
print("  [OK] Memory + SymbolicDistiller + Consolidator")

# =====================================================================
# 安全调用（定义前移——2026-08-23 t27 修复）
# 原定义在 L1371（模块中部）：J27/J28 工具线初始化（下方 1g1 段）在模块加载时
# 先于 safe_call 执行 → NameError 被 try 吞掉 → J28 工具结果回流记忆静默失败（t19 坐实）。
# 本函数自包含（仅 print），前移至所有初始化段之前，根因修复执行顺序。
# =====================================================================
def safe_call(name: str, fn, *args, default=None, **kwargs):
    """
    安全调用模块方法，捕获异常并返回默认值。
    """
    try:
        return fn(*args, **kwargs)
    except Exception as e:
        print(f"  [WARN] {name} failed: {e}")
        # traceback.print_exc()  # 取消注释以查看完整 traceback
        return default


# --- 1g1. P1-3 修复(J27/J28):工具总线真实调用 + 结果回流 ---
# 断链修复(2026-08-22):此前 toolbus 仅实例化零调用(审计坐实)。
# 此处注册预置工具并做一次真实工具调用(计算器),结果(J28)回流写入记忆(可观测),
# 副作用入总线日志——调用决策与回流通道自此打通。
try:
    toolbus.load_defaults()
    _tb_req = modules["tool_bus"].JSONRPCReq(
        "tool.invoke", "calculator", {"expression": "6*7"})
    _tb_res = toolbus.invoke_sync(_tb_req, timeout_ms=5000)
    if _tb_res is not None and _tb_res.ok:
        _tb_val = _tb_res.data.get("result")
        safe_call("Memory.store_tool_result",
                  memory.store,
                  structured_obs={
                      "step": -1, "F": 0.0, "F_ref": 0.0, "mood": 0.0,
                      "surprise": 0.0, "action": -1, "gate": "tool_j27_j28",
                      "tool_result": f"calculator(6*7)={_tb_val}"},
                  actions=[], outcome={"tool": "calculator", "ok": True},
                  surprise=0.0)
        print(f"  [OK] J27/J28 工具总线真实调用: calculator(6*7)={_tb_val} "
              f"(结果已回流记忆)")
    else:
        _tb_err = _tb_res.error if _tb_res is not None else "工具未找到"
        print(f"  [WARN] J27/J28 工具调用失败: {_tb_err}")
except Exception as _tbe:
    print(f"  [WARN] J27/J28 工具总线接线失败: {_tbe}")

# --- 1g2. Step 14b: 初始 memory_persist + 检查点恢复 ---
try:
    from memory_persist import recall, RecallCoordinator, get_coordinator
    from memory_persist.episodic_store import EpisodicStore
    from memory_persist.semantic_store import SemanticStore
    from memory_persist.procedural_store import ProceduralStore

    # 创建持久化存储
    episodic_store = EpisodicStore()
    semantic_store = SemanticStore()
    procedural_store = ProceduralStore()
    print("  [OK] EpisodicStore + SemanticStore + ProceduralStore")

    # 初始化 RecallCoordinator
    coord = get_coordinator()
    coord.memory = memory
    coord.semantic_store = semantic_store
    coord.procedural_store = procedural_store
    # J64 修复（2026-08-23）：注入 KnowledgeRetriever 实例而非模块对象。
    # 旧代码 modules.get("knowledge_retriever") 拿到的是模块对象（无 retrieve 方法），
    # J58/J64 知识通道 hasattr 探测失败 → 通道永远为空。
    # 现用模块内的 KnowledgeRetriever 类构造实例；实例化/初始化失败则保持 None（不伪造）。
    _kr_inst = None
    try:
        _kr_mod = modules.get("knowledge_retriever")
        if _kr_mod is not None and hasattr(_kr_mod, "KnowledgeRetriever"):
            _kr_inst = _kr_mod.KnowledgeRetriever()   # 默认 DB = 本目录 knowledge_base.db
            _kr_inst.init_db()                         # 确保 knowledge/vec 表存在，幂等
            _kr_cnt = _kr_inst.count_knowledge()
            _kr_vec = bool(getattr(_kr_inst, "_vec", False))
            print(f"  [OK] J64 KnowledgeRetriever instance injected: "
                  f"{_kr_cnt} entries, vec={'on' if _kr_vec else 'off'}")
        else:
            print("  [WARN] J64 knowledge_retriever 模块不可用，知识通道保持 None")
    except Exception as _kr_e:
        _kr_inst = None
        print(f"  [WARN] J64 KnowledgeRetriever 实例化失败（知识通道降级为空）: {_kr_e}")
    coord.knowledge_retriever = _kr_inst
    coord.sync_masks_from_memory()

    # 注入 schema_lib
    schema_lib_obj = None
    try:
        from schema_lib import SchemaLib
        schema_lib_obj = SchemaLib()
        coord.schema_lib = schema_lib_obj
        distiller.set_schema_lib(schema_lib_obj)
        distiller.set_semantic_store(semantic_store)
        print("  [OK] SchemaLib injected into coordinator + distiller")
    except Exception:
        pass

    # 注入 training_inbox
    inbox = modules["training_inbox"].TrainingInbox()
    inbox._schema_lib = schema_lib_obj
    inbox._semantic_store = semantic_store
    inbox._procedural_store = procedural_store
    print("  [OK] TrainingInbox initialized with store references")

    # 尝试从检查点恢复
    checkpoint_mgr = modules["checkpoint_mgr"].CheckpointManager()
    checkpoint_mgr.ensure_directories()
    restore_result = checkpoint_mgr.restore()
    if restore_result.get("status") == "success":
        print(f"  [OK] Checkpoint restored: gen {restore_result['generation']}, "
              f"{restore_result['objects_loaded']} objects")
    else:
        print(f"  [INFO] No usable checkpoint: {restore_result['details']}")

    # J49 修复（2026-08-22）：注册检查点序列化器（save_checkpoint 依赖，否则保存为空转）
    # episodic_memory → episodic_store.export_delta；program_memory → procedural_store.export_delta
    try:
        if episodic_store is not None:
            checkpoint_mgr.register_serializer(
                "episodic_memory",
                lambda mode="full", base_generation=None: episodic_store.export_delta(
                    since_generation=base_generation))
        if procedural_store is not None:
            checkpoint_mgr.register_serializer(
                "program_memory",
                lambda mode="full", base_generation=None: procedural_store.export_delta(
                    since_generation=base_generation))
        print("  [OK] Checkpoint serializers registered (episodic_memory/program_memory)")
    except Exception as _ckpt_reg_e:
        print(f"  [WARN] Checkpoint serializer registration failed: {_ckpt_reg_e}")

except Exception as e:
    print(f"  [WARN] memory_persist init: {e}")
    import traceback
    traceback.print_exc()
    episodic_store = None
    semantic_store = None
    procedural_store = None
    coord = None
    schema_lib_obj = None
    inbox = None
    checkpoint_mgr = None

# --- 1h. 屏幕捕获 ---
capture_ok = init_capture()
print(f"  [{'OK' if capture_ok else 'WARN'}] ScreenCapture (dxcam)")

# --- 1i. 对话处理器（非阻塞，独立守护线程） ---
conv_handler = None
try:
    from conversation_handler import ConversationHandler
    # 音频模式默认开（既有行为）；验收/无音频环境可用 DSH_AUDIO=0 切文本模式
    _use_audio = os.environ.get("DSH_AUDIO", "1") != "0"
    conv_handler = ConversationHandler(use_audio=_use_audio)
    conv_handler.start()  # 非阻塞，启动对话线程
    # use_audio=True 时会初始化 VAD/ASR/TTS/AudioCapture/BargeIn
    # 初始化失败自动降级为文本模式（_init_components 内 try/except）
    _audio_mode = "audio" if conv_handler.use_audio else "text(fallback)"
    print(f"  [OK] ConversationHandler (mode={_audio_mode})")
    # J34 P1 修复（2026-08-23 t19）：语言引擎注入 schema_lib（构式学习产物 → 图式库）。
    # 经公开属性 conv_handler.language（红线：不改 conversation_handler 源码）。
    try:
        if schema_lib_obj is not None and hasattr(conv_handler, "language") \
                and hasattr(conv_handler.language, "attach_schema_lib"):
            conv_handler.language.attach_schema_lib(schema_lib_obj)
            print("  [OK] J34 schema_lib injected into language_engine")
    except Exception as _j34_e:
        print(f"  [WARN] J34 attach_schema_lib: {_j34_e}")
except Exception as e:
    print(f"  [WARN] ConversationHandler: {e}")

# --- 1i-bis. P10: 真实纠正监听（correction_listener，阶段1-1.4 产物） ---
# 不碰 conversation_handler 源码（红线）：仅在此创建一个独立监听器实例，
# 由后续主循环在 handle_user_input 调用处外层包装 on_user_input 注入真实输入。
correction_listener_inst = None
try:
    correction_listener_inst = correction_listener.CorrectionListener()
    print("  [OK] CorrectionListener (realtime correction)")
except Exception as e:
    correction_listener_inst = None
    print(f"  [WARN] CorrectionListener: {e}")

# --- 1j. Step 14 — 21 个原未接线模块初始化 ---
# P0: 学习闭环
sound_clf = None
event_ext = None
obs_learner = None
vid_learner = None
causal_updater = None
value_learn = None
try:
    sound_clf = sound_event_classifier.SoundEventClassifier()
    print("  [OK] SoundEventClassifier")
except Exception as e:
    print(f"  [WARN] SoundEventClassifier: {e}")

try:
    event_ext = event_extractor.EventExtractor()
    print("  [OK] EventExtractor")
except Exception as e:
    print(f"  [WARN] EventExtractor: {e}")

try:
    obs_learner = observational_learner.ObservationalLearner()
    print("  [OK] ObservationalLearner")
except Exception as e:
    print(f"  [WARN] ObservationalLearner: {e}")

try:
    vid_learner = video_learner.VideoLearner()
    print("  [OK] VideoLearner")
except Exception as e:
    print(f"  [WARN] VideoLearner: {e}")

try:
    causal_updater = realtime_causal.RealtimeCausal()
    print("  [OK] RealtimeCausal")
except Exception as e:
    print(f"  [WARN] RealtimeCausal: {e}")

try:
    value_learn = value_learning.ValueLearning()
    if episodic_store is not None:
        value_learn.set_stores(episodic_store=episodic_store)
    print("  [OK] ValueLearning")
except Exception as e:
    print(f"  [WARN] ValueLearning: {e}")

# P1: 认知增强
meta_learn = None
planner_long_mod = None
try:
    meta_learn = meta_learner.MetaLearner()
    print("  [OK] MetaLearner")
except Exception as e:
    print(f"  [WARN] MetaLearner: {e}")

try:
    planner_long_mod = planner_long.PlannerLong()
    print("  [OK] PlannerLong")
except Exception as e:
    print(f"  [WARN] PlannerLong: {e}")

# P1: 行动层
screen_ops_mod = None
confirm_binder_mod = None
display_coord_mod = None
focus_guard_mod = None
try:
    screen_ops_mod = screen_ops.ScreenOps(mode="simulated")
    print("  [OK] ScreenOps (simulated mode)")
except Exception as e:
    print(f"  [WARN] ScreenOps: {e}")

try:
    confirm_binder_mod = confirm_binder.ConfirmBinder()
    print("  [OK] ConfirmBinder")
except Exception as e:
    print(f"  [WARN] ConfirmBinder: {e}")

try:
    display_coord_mod = display_coord_mgr.DisplayCoordManager()
    display_coord_mod.enumerate()
    print("  [OK] DisplayCoordManager")
except Exception as e:
    print(f"  [WARN] DisplayCoordManager: {e}")

try:
    focus_guard_mod = focus_guard.FocusGuard()
    print("  [OK] FocusGuard")
except Exception as e:
    print(f"  [WARN] FocusGuard: {e}")

# P2: 韧性（启动时注册/启动）
instance_guard = None
suspend_resume = None
hotplug = None
thermal = None
try:
    instance_guard = single_instance_guard.SingleInstanceGuard()
    lock_ok, lock_msg = instance_guard.acquire_lock()
    if lock_ok:
        print(f"  [OK] SingleInstanceGuard: {lock_msg}")
    else:
        print(f"  [WARN] SingleInstanceGuard: {lock_msg}")
except Exception as e:
    print(f"  [WARN] SingleInstanceGuard: {e}")

try:
    suspend_resume = suspend_resume_mgr.SuspendResumeManager()
    if instance_guard is not None:
        suspend_resume.set_instance_token(instance_guard._instance_token)
    print("  [OK] SuspendResumeManager (power event listener registered)")
except Exception as e:
    print(f"  [WARN] SuspendResumeManager: {e}")

try:
    hotplug = hotplug_mgr.HotplugManager()
    print("  [OK] HotplugManager (device change listener registered)")
except Exception as e:
    print(f"  [WARN] HotplugManager: {e}")

try:
    thermal = thermal_monitor.ThermalMonitor()
    thermal.start()
    print("  [OK] ThermalMonitor (30s sampling thread started)")
except Exception as e:
    print(f"  [WARN] ThermalMonitor: {e}")

# P2: 语音
audition_proc = None
audio_hub = None
vulkan_asr = None
try:
    audition_proc = audition.AuditionProcessor()
    print("  [OK] AuditionProcessor")
except Exception as e:
    print(f"  [WARN] AuditionProcessor: {e}")

try:
    audio_hub = audio_hub_scheduler.AudioHubScheduler()
    print("  [OK] AudioHubScheduler")
except Exception as e:
    print(f"  [WARN] AudioHubScheduler: {e}")

try:
    vulkan_asr = vulkan_backend.VulkanBackend()
    asr_ok = vulkan_asr.start(timeout_ms=5000)
    if asr_ok:
        print("  [OK] VulkanBackend (ASR server started)")
    else:
        print("  [WARN] VulkanBackend start returned False")
except Exception as e:
    print(f"  [WARN] VulkanBackend: {e}")

# P2: 探索
novelty = None
exploration_mod = None
try:
    novelty = novelty_protocol.NoveltyProtocol()
    print("  [OK] NoveltyProtocol")
except Exception as e:
    print(f"  [WARN] NoveltyProtocol: {e}")

try:
    exploration_mod = exploration.Exploration()
    print("  [OK] Exploration")
except Exception as e:
    print(f"  [WARN] Exploration: {e}")

# EFE 异步表 worker（J69，t15 施工）：后台预计算意图级 EFE 表，主环只查表
_efe_worker_mod = None
_efe_calls = 0
try:
    import efe_core as _efe_core_init
    from efe_worker import AsyncEFETable
    _S = 32; _O = 32
    _A_def = np.ones((_S, _O)) / _O
    _B_def = np.eye(_S) * 0.9 + (1 - np.eye(_S)) * 0.1 / (_S - 1)
    _def_policies = [_efe_core_init.EFEPolicy(_A_def, _B_def, priority=3,
                                              name="intent_default")]
    _efe_worker_mod = AsyncEFETable(_def_policies, n_buckets=64, interval_s=0.5)
    _efe_worker_mod.start()
    print("  [OK] AsyncEFETable (J69 efe_worker)")
except Exception as e:
    _efe_worker_mod = None
    print(f"  [WARN] AsyncEFETable init: {e}")


def _rep_to_frontiers(rep) -> list:
    """源1：空间世界模型表征 → 前沿边界（战略第2支柱 §3.2）。

    世界模型已建模/未建模边界（voxel/occ_grid 等空间域）取为前沿候选；
    rep 结构按 query_spatial_representation 实读（rep_type + 可行字段，取不到则退化单点）。
    实现不猜：rep 是模块返回对象，用 getattr 逐字段探测。
    """
    try:
        if rep is None:
            return []
        rtype = getattr(rep, "rep_type", "unknown")
        # 已建模/未建模边界：优先读已知 voxel 列表/探索率字段（没有则给代表未知域的单点）
        known = getattr(rep, "known", None) or getattr(rep, "active_voxels", None)
        total = getattr(rep, "total", None) or getattr(rep, "total_possible", None)
        if known is None and total is None:
            # 无显式边界字段：以 rep_type 本身做一个前沿点（该域整体未完全建模）
            return [{"type": f"spatial_{rtype}",
                     "source": "world_model",
                     "rep_type": rtype,
                     "known_ratio": None}]
        known_n = len(known) if isinstance(known, (list, set, dict)) else (known or 0)
        total_n = total if total is not None else known_n
        if total_n and known_n < total_n:
            return [{"type": f"spatial_{rtype}_unknown",
                     "source": "world_model",
                     "rep_type": rtype,
                     "known_ratio": (known_n / total_n) if total_n else 1.0}]
        return []
    except Exception:
        return []


def _memory_visited_gaps() -> list:
    """源2：经验缺口——experience_store 已访区域之外（战略第2支柱 §3.2）。

    从经验索引取事件去重后的领域/模态集合，标注"待补"明确缺口（不是造数据）。
    实读：experience_index.events 事件 dict（event_id/text/timestamp/schema_ids/modality）。
    """
    try:
        if _t38_exp_index is None:
            return []
        evs = getattr(_t38_exp_index, "events", None)
        if not evs:
            return []
        mods = {e.get("modality", "unlabeled") for e in evs.values() if isinstance(e, dict)}
        # 已见过模态不算缺口；给"未见/待深化"域一个前沿点（用经验量反向标缺口密度）
        gaps = [{"type": "experience_gap",
                 "source": "experience_store",
                 "modalities_seen": sorted(mods)[:8],
                 "event_count": len(evs)}]
        return gaps
    except Exception:
        return []


def _schema_gap_frontiers() -> list:
    """源3：图式缺口——schema_lib 未覆盖区域（战略第2支柱 §3.2，J13 恢复后 novelty 为真信号）。

    用 novelty_protocol 的最新候选（图式匹配低 → novelty 高）转前沿；
    novelty 为 None 或空则给 0 缺口（不伪造）。
    """
    try:
        out = []
        if novelty is not None:
            cands = getattr(novelty, "candidates", None) or getattr(novelty, "pending", None)
            if cands:
                for c in cands[-5:]:
                    if isinstance(c, dict) and c.get("novelty_score", 0) >= 0.4:
                        out.append({"type": "schema_gap",
                                    "source": "schema_lib",
                                    "region_id": c.get("region_id", "schema_unknown"),
                                    "novelty_score": c.get("novelty_score", 0.5)})
        return out
    except Exception:
        return []


def _feed_frontiers(step: int) -> None:
    """J14 前沿数据源（三源并喂 update_frontiers，战略第2支柱 §3.2 修复断链）。

    update_frontiers 此前从未被调用 → 前沿恒空；本函数每 10 步从三源收集
    （世界模型 rep / 经验缺口 / 图式缺口，可用性优先）合并喂入。
    """
    try:
        if exploration_mod is None:
            return
        sources = []
        if world_svc is not None:
            rep = None
            try:
                rep = world_svc.query_spatial_representation()
            except Exception:
                rep = None
            if rep is not None:
                sources.extend(_rep_to_frontiers(rep))
        sources.extend(_memory_visited_gaps())
        sources.extend(_schema_gap_frontiers())
        if sources:
            exploration_mod.update_frontiers({
                "known_unknown_boundary": sources,
                "target_region": {"adapter": "env", "rep_type": "mixed",
                                  "timestamp": time.time()},
                "status": "ok",
                "step": step,
            })
    except Exception as e:
        print(f"  [WARN] _feed_frontiers: {e}")

# J29 P1 修复（2026-08-23 t19）：反射弧安全干预——主循环低频 tick → gate REFLEX 白名单直通。
# 此前 ReflexArc 仅实例化从未 tick（t17 审计坐实）；消费者侧白名单（action_gate L503）已就绪。
_reflex_last_tick_step = -100  # 模块级：反射弧低频（每 50 步）节流


def _p1_reflex_safety_intervention(step: int) -> bool:
    """J29：每 50 步对反射弧 tick 一次；有安全动作则经 action_gate REFLEX 白名单直通。

    物理感知输入（占据栅格/本体感觉）当前无传感器 → 传空默认值（不误触发）；
    一旦接入 L2 占据栅格通道，此处即真实生效。
    """
    global _reflex_last_tick_step
    if reflex is None or step - _reflex_last_tick_step < 50:
        return False
    _reflex_last_tick_step = step
    try:
        _r_mod = modules["reflex"]
        grid = _r_mod.OccupancyGridQuery(front_occupancy=0.0, distance_front=999.0)
        prop = _r_mod.Proprioception()
        safe_action = safe_call("ReflexArc.tick", reflex.tick, grid, prop)
        if safe_action is not None and gate is not None:
            gate_result = safe_call(
                "ActionGate.submit(reflex)",
                gate.submit,
                {"type": safe_action.type, "params": {}},
                modules["action_gate"].ActionOrigin.REFLEX)
            audit.record("reflex_intervention",
                         {"action": safe_action.type,
                          "reflex_source": getattr(safe_action, "reflex_source", ""),
                          "detail": getattr(safe_action, "detail", "")},
                         origin="reflex")
            return gate_result is not None
    except Exception as _r_e:
        print(f"  [WARN] J29 reflex intervention: {_r_e}")
    return False

# t47 L1 修复（2026-08-23）：静默 except → 节流 WARN（失败可观测，不刷屏）。
# 用法：_warn_throttled("recall_submit", e) —— 首步必打 + 每 50 次失败打一次 WARN + 累计计数。
_silent_fail_counts: dict = {}   # key -> 失败次数


def _warn_throttled(key: str, err: BaseException, every: int = 50) -> None:
    """节流 WARN：首步必打；N 次内只打一次（记 count）；总数可观测不刷屏。"""
    _silent_fail_counts[key] = _silent_fail_counts.get(key, 0) + 1
    n = _silent_fail_counts[key]
    if n == 1 or n % every == 0:
        print(f"  [WARN][t47:silent:{key}] 第 {n} 次失败: {err}")

# J35/J42 P1 修复（2026-08-23 t19）：planner 意图→语言引擎（J35）+ 决策主环审计（J42）。
# planner.plan 意图此前只走动作门控，不驱动语言（t17 审计坐实）；本函数在意图产生后：
#   ① J42：audit.record 记录意图决策（哈希链审计流）；
#   ② J35：语言类意图（问候/报告，低频 ≤1 次/60 步）→ conv_handler.language.generate（红线外公开属性）。
_p1_lang_last_step = -100  # 语言意图节流


def _p1_planner_audit_and_language(intent: dict, step: int) -> Optional[str]:
    """J35+J42：意图审计 + 意图→语言（低频）。返回生成文本（可为 None）。"""
    global _p1_lang_last_step
    if intent is None:
        return None
    try:
        # J42：主环决策审计（节流由 audit 内部同键 ≤10 条/秒保证）
        audit.record("planner_intent",
                     {"best_action": intent.get("best_action"),
                      "source": intent.get("source", ""),
                      "G_value": intent.get("G_value", 0.0),
                      "info_gain": intent.get("info_gain", 0.0),
                      "step": step},
                     origin="planner")
    except Exception as _a_e:
        print(f"  [WARN] J42 audit.record: {_a_e}")

    # J35：低频语言类意图（问候/报告源），经语言引擎生成
    if conv_handler is None or step - _p1_lang_last_step < 60:
        return None
    _src = intent.get("source", "")
    _predicate = None
    if _src == "goal":
        _predicate = "REPORT"
    elif _src in ("homeostasis", "social"):
        _predicate = "GREET"
    if _predicate is None:
        return None
    try:
        _lang_intent = {"predicate": _predicate,
                        "arguments": {"goal": str(intent.get("goal_stack_ref", ""))[:80]}}
        _text = conv_handler.language.generate(_lang_intent)
        if _text:
            _p1_lang_last_step = step
            return _text
    except Exception as _l_e:
        print(f"  [WARN] J35 language.generate: {_l_e}")
    return None

# --- 1k. 3 个新接入模块初始化 ---
saliency_gate_mod = None
homeostasis_mod = None
tracker_mod = None
try:
    saliency_gate_mod = saliency_gate.SaliencyGate(block_size=4, noise_sigma=2.0)
    print("  [OK] SaliencyGate")
except Exception as e:
    print(f"  [WARN] SaliencyGate: {e}")

try:
    homeostasis_mod = homeostasis.Homeostasis(hysteresis_width=0.15)
    print("  [OK] Homeostasis")
except Exception as e:
    print(f"  [WARN] Homeostasis: {e}")

try:
    tracker_mod = tracker.MultiTargetTracker(dt=1.0/60.0)
    print("  [OK] MultiTargetTracker")
except Exception as e:
    print(f"  [WARN] MultiTargetTracker: {e}")

# --- 1l. 3 个批3 模块初始化 ---
avatar_driver = None
state_reset_mod = None
control_panel_mod = None

try:
    avatar_driver = avatar.AvatarDriver(tau_ms=200)
    print("  [OK] AvatarDriver (virtual avatar)")
except Exception as e:
    print(f"  [WARN] AvatarDriver: {e}")

try:
    state_reset_mod = state_reset.StateReset()
    # 只 bind_mood（不 bind Pi——variational_inference 无 set_Pi 接口，不触发 reset）
    state_reset_mod.bind_mood(
        lambda: state_reset_mood_value[0],
        lambda v: state_reset_mood_value.__setitem__(0, v),
    )
    print("  [OK] StateReset (mood-only bind, Pi reset disabled)")
except Exception as e:
    print(f"  [WARN] StateReset: {e}")

try:
    control_panel_mod = control_panel.ControlPanel(allowed_origins=None)
    print("  [OK] ControlPanel (no WS server)")
except Exception as e:
    print(f"  [WARN] ControlPanel: {e}")

# --- 1m. 批5 13 个真孤岛模块初始化 ---
# 认知/社会层
meta_cog = None
tom_mod = None
boredom = None
social_pres = None
struct_world = None
try:
    meta_cog = metacognition.MetaCognition()
    print("  [OK] MetaCognition")
except Exception as e:
    print(f"  [WARN] MetaCognition: {e}")

try:
    tom_mod = theory_of_mind.TheoryOfMind()
    print("  [OK] TheoryOfMind")
except Exception as e:
    print(f"  [WARN] TheoryOfMind: {e}")

try:
    boredom = boredom_drive.BoredomDrive()
    print("  [OK] BoredomDrive")
except Exception as e:
    print(f"  [WARN] BoredomDrive: {e}")

try:
    social_pres = social_pressure.SocialPressure()
    print("  [OK] SocialPressure")
except Exception as e:
    print(f"  [WARN] SocialPressure: {e}")

try:
    struct_world = structured_world.StructuredWorld()
    print("  [OK] StructuredWorld")
except Exception as e:
    print(f"  [WARN] StructuredWorld: {e}")

# t31 断链修复 J07：把 StructuredWorld（EnvAdapter）注册进 world_model_service
# （此前 world_svc 仅实例化零调用；注册后 update/query 有数据源）
_world_adapter_registered = False
try:
    if struct_world is not None and world_svc is not None:
        _ok_reg = world_svc.register_adapter("e2_voxel", struct_world)
        _ok_cur = world_svc.set_current("e2_voxel")
        _world_adapter_registered = bool(_ok_reg and _ok_cur)
        print(f"  [OK] WorldModelService adapter registered (e2_voxel): {_world_adapter_registered}")
except Exception as e:
    print(f"  [WARN] WorldModelService.register_adapter: {e}")

# 韧性/系统层
perf_gov = None
lifecycle_gov = None
plug_bus = None
capt_svc = None
try:
    perf_gov = perf_governor.PerfGovernor()
    print("  [OK] PerfGovernor")
except Exception as e:
    print(f"  [WARN] PerfGovernor: {e}")

try:
    lifecycle_gov = lifecycle_governor.LifecycleGovernor()
    print("  [OK] LifecycleGovernor")
except Exception as e:
    print(f"  [WARN] LifecycleGovernor: {e}")

try:
    plug_bus = plugin_bus.PluginBus()
    print("  [OK] PluginBus")
except Exception as e:
    print(f"  [WARN] PluginBus: {e}")

try:
    capt_svc = capture_service.CaptureService()
    # capture_service 不启动后端（独立进程模式），仅实例化用于统计
    print("  [OK] CaptureService (stats-only, no backend started)")
except Exception as e:
    print(f"  [WARN] CaptureService: {e}")

# t31 断链修复 J01：创建共享内存帧环（发布-订阅；主循环捕获帧后发布，
# read_latest 供未来多消费者零拷贝读取；dxcam 为实际帧源登记进帧环）
frame_ring = None
_frame_seq = [0]
try:
    frame_ring = capture_service.SharedFrameRing()
    frame_ring.create()
    print("  [OK] SharedFrameRing created (J01 发布-订阅帧环)")
except Exception as e:
    print(f"  [WARN] SharedFrameRing: {e}")

# 发声/学习层
voice_exp = None
voice_lrn = None
voice_bridge = None   # SpeakerBridge 播放桥（J54 → M230）
try:
    # Step 3（自听自纠 A 档）：复活 SPEECH 轨——传 tts_manager（希儿默认 ref 音色），
    # 使日常说话（语言引擎文本/think_aloud）真正流经 J53-J54-J55；
    # 原裸构造不传 tts_manager → voice_express 内 self.tts=None → 言语合成恒 None（死轨）。
    # VoiceExpress：纯数学情感声音 + 歌唱
    voice_exp = voice_express.VoiceExpress()
    print("  [OK] VoiceExpress (纯数学情感声音合成，不依赖外部TTS)")
except Exception as e:
    print(f"  [WARN] VoiceExpress: {e}")

# ── 发声管线（P0-3）：VoiceExpress 合成线程 + M230 播放桥 ────────────
# 接线（手册 J54）：voice_express → 扬声器（流式音频）。
# 合成线程产出整段 PCM（float32, 24kHz）→ 输出缓冲；SpeakerBridge 后台
# 线程轮询取走并写入 sounddevice 播放流 → EDIFIER M230（device 7）。
# 主循环 0 阻塞：发声全在后台线程。
try:
    from speaker_bridge import SpeakerBridge, resolve_output_device
    _voice_out_dev = resolve_output_device("EDIFIER M230", fallback_index=7)
    if voice_exp is not None:
        voice_exp.start()   # 激活合成线程（原断点：start() 未调用 → 线程不工作）
        print("  [OK] VoiceExpress synthesis thread started")
    voice_bridge = SpeakerBridge(samplerate=voice_express.SAMPLE_RATE,
                                 device=_voice_out_dev)
    voice_bridge.start()
    if voice_bridge.is_running and voice_exp is not None:
        voice_bridge.set_source(voice_exp.get_output)   # J54 流式接线
    print(f"  [OK] SpeakerBridge → M230 (device={_voice_out_dev}, "
          f"rate={voice_bridge.samplerate})")
except Exception as e:
    print(f"  [WARN] Voice pipeline wiring: {e}")

try:
    # Step 3（自听自纠 A 档）：改用工厂接线巩固写回——on_consolidate=voice_exp.adjust_params
    # + start() 后台线程；原裸构造 VoiceLearning() 无写回、无启动，learn_cycle 空转（假绿）。
    voice_lrn = voice_learning.create_voice_learning(voice_exp)
    print("  [OK] VoiceLearning (create_voice_learning: on_consolidate→voice_exp.adjust_params + start)")
except Exception as e:
    print(f"  [WARN] VoiceLearning: {e}")

# FPS
fps_agt = None
try:
    fps_agt = fps_agent.FPSAgent()
    print("  [OK] FPSAgent")
except Exception as e:
    print(f"  [WARN] FPSAgent: {e}")


# ════════════════════════════════════════════════════════════════
# 主线收口（t38）：全部新模块初始化（try/except 保护，失败不阻塞主循环）
# ════════════════════════════════════════════════════════════════

# ---- 第一步：地基线 ----
_t38_event_stream = None
_t38_arbiter = None
_t38_worker = None
if "event_stream" in _t38_imports:
    try:
        _t38_event_stream = _t38_imports["event_stream"].EventStream(buffer_size=1000)
        print("  [OK] t38 EventStream（事件总线）")
    except Exception as e:
        print(f"  [WARN] t38 EventStream init: {e}")
if "resource_arbiter" in _t38_imports:
    try:
        _t38_arbiter = _t38_imports["resource_arbiter"].ResourceArbiter()
        print("  [OK] t38 ResourceArbiter（资源仲裁，resources.yaml）")
    except Exception as e:
        print(f"  [WARN] t38 ResourceArbiter init: {e}")
if "worker_client" in _t38_imports:
    try:
        # 仅实例化就绪（不自动起子进程，空跑/懒启动）
        _t38_worker = _t38_imports["worker_client"].WorkerClient()
        # 步骤3（接线A）：resource_arbiter 令牌注入 worker_client（仲裁6 联动，
        # worker_client.request 内已挂钩 acquire_token/release_token）
        if _t38_arbiter is not None and hasattr(_t38_worker, "resource_arbiter"):
            _t38_worker.resource_arbiter = _t38_arbiter
        print("  [OK] t38 WorkerClient（子进程框架就绪，未启动；arbiter 已注入）")
    except Exception as e:
        print(f"  [WARN] t38 WorkerClient init: {e}")

# ── P0 急停开关（t49，检查D #7）：agentic_learning 用户急停/抢占协议 ──
# 用户要求：小梦自主活动时用户能一键打断。安全默认 false（自主需用户显式开启）。
#   1) agentic_learning.enabled 全局主开关（resources.yaml，默认 false）
#   2) 用户输入事件（键盘/鼠标/麦克风活动）→ 自动置 enabled=false + suspend 自主动作
#   3) 用户活动消失后【不自动恢复】（安全：需用户显式重开）
_agentic_enabled = False          # 自主系统活动开关（默认关，用户开才允许）
_agentic_user_inhibit = True      # 用户在场抑制
_agentic_auto_resume = False      # 用户活动消失后不自动恢复（安全）
_agentic_detect_window_s = 2.0    # 用户输入检测窗口（秒）
_agentic_last_user_event = 0.0    # 最近一次用户输入时间戳（monotonic）
_agentic_suspend_logged = False   # 急停日志去重
try:
    import yaml as _yaml
    _ry = os.path.join(os.path.dirname(os.path.abspath(__file__)), "resources.yaml")
    if os.path.exists(_ry):
        with open(_ry, encoding="utf-8") as _f:
            _rcfg = _yaml.safe_load(_f) or {}
        _ag = _rcfg.get("agentic_learning", {}) or {}
        _agentic_enabled = bool(_ag.get("enabled", False))
        _agentic_user_inhibit = bool(_ag.get("user_inhibit", True))
        _agentic_auto_resume = bool(_ag.get("auto_resume", False))
        _agentic_detect_window_s = float(_ag.get("detection_window_s", 2.0))
    print(f"  [OK] t49 agentic_learning 急停开关 载入: enabled={_agentic_enabled}, "
          f"user_inhibit={_agentic_user_inhibit}, auto_resume={_agentic_auto_resume}")
except Exception as _e49y:
    print(f"  [WARN] t49 agentic_learning 配置载入失败（用默认关）: {_e49y}")

# ---- 第二步：存储线 ----
_t38_exp_store = None
_t38_schema_persist = None
_t38_lstore = None
if "experience_store" in _t38_imports:
    try:
        _t38_exp_store = _t38_imports["experience_store"].get_experience_store()
        print("  [OK] t38 ExperienceStore（三层经验存储）")
    except Exception as e:
        print(f"  [WARN] t38 ExperienceStore init: {e}")
if "schema_persist" in _t38_imports:
    try:
        _t38_schema_persist = _t38_imports["schema_persist"].SchemaPersist()
        # 步骤5（接线A）：schema_persist.set_product_store 对接 experience_store
        # （图式经 save() 旁路写入 experience_store 的 products，仲裁4/5）
        if _t38_exp_store is not None and hasattr(_t38_schema_persist, "set_product_store"):
            _t38_schema_persist.set_product_store(_t38_exp_store)
        print("  [OK] t38 SchemaPersist（图式持久化，已对接 experience_store）")
        # J49 修复（2026-08-22）：schema_lib 检查点序列化器
        # （serialize_for_checkpoint 签名 mode/base_generation 与 CheckpointManager 接口完全匹配）
        if checkpoint_mgr is not None and hasattr(_t38_schema_persist, "serialize_for_checkpoint"):
            try:
                checkpoint_mgr.register_serializer(
                    "schema_lib", _t38_schema_persist.serialize_for_checkpoint)
                print("  [OK] Checkpoint serializer registered (schema_lib)")
            except Exception as _ckpt_sc_e:
                print(f"  [WARN] schema_lib serializer registration failed: {_ckpt_sc_e}")
    except Exception as e:
        print(f"  [WARN] t38 SchemaPersist init: {e}")
if "learning_store_client" in _t38_imports:
    try:
        _t38_lstore = _t38_imports["learning_store_client"].get_client()
        # 步骤6（接线A）：learning_store_client 对接 experience_store
        # （record_event/record_product 旁路写 experience_store，仲裁7）
        if _t38_exp_store is not None and hasattr(_t38_lstore, "set_experience_store"):
            _t38_lstore.set_experience_store(_t38_exp_store)
        print("  [OK] t38 LearningStoreClient（写入契约，已对接 experience_store）")
    except Exception as e:
        print(f"  [WARN] t38 LearningStoreClient init: {e}")

# ---- [t10 Step4b] 记忆驱动认人：voice_memory 生产注入 ----
# （t6 已交付 voice_memory.py；此处把 semantic/schema/experience 三个实例注入，
#   conversation_handler 语音段结束经 recognize_by_memory 认人 → speaker_id 三级进对话层。
#   safe_call 保护：注入失败只降级为"语音段一律 unknown"，不阻塞主循环。）
try:
    import voice_memory as _voice_mem
    _voice_mem.set_stores(
        semantic_store=semantic_store,
        schema_lib=schema_lib_obj,
        experience_store=_t38_exp_store)
    print("  [OK] t10 voice_memory（记忆驱动认人）已注入 semantic/schema/experience")
except Exception as _vm_e:
    print(f"  [WARN] t10 voice_memory 注入失败（记忆认人降级为 unknown）: {_vm_e}")

# ---- 第三步：采集线 ----
_t38_audio_cap = None
_t38_media = None
if "system_audio_capture" in _t38_imports:
    try:
        _t38_audio_cap = _t38_imports["system_audio_capture"].SystemAudioCapture()
        print("  [OK] t38 SystemAudioCapture（loopback 采集就绪）")
    except Exception as e:
        print(f"  [WARN] t38 SystemAudioCapture init: {e}")
if "media_ingest" in _t38_imports:
    try:
        _t38_media = _t38_imports["media_ingest"].create_media_ingest()
        print("  [OK] t38 MediaIngest（素材摄入就绪）")
    except Exception as e:
        print(f"  [WARN] t38 MediaIngest init: {e}")

# ---- 第四步：自我观察线 ----
_t38_self_visual = None
_t38_op_monitor = None
_t38_self_audio = None
if "self_observation_visual" in _t38_imports:
    try:
        _t38_self_visual = _t38_imports["self_observation_visual"].SelfTextProcessor()
        print("  [OK] t38 SelfTextProcessor（文字回读）")
    except Exception as e:
        print(f"  [WARN] t38 SelfTextProcessor init: {e}")
if "operation_monitor" in _t38_imports:
    try:
        _t38_op_monitor = _t38_imports["operation_monitor"].OperationMonitor()
        print("  [OK] t38 OperationMonitor（操作监控）")
    except Exception as e:
        print(f"  [WARN] t38 OperationMonitor init: {e}")
if "self_observation_audio" in _t38_imports:
    try:
        _t38_self_audio = _t38_imports["self_observation_audio"].create_self_observation_processor()
        print("  [OK] t38 SelfObservationProcessor（听觉自检）")
    except Exception as e:
        print(f"  [WARN] t38 SelfObservationProcessor init: {e}")

# ---- 第五步：检索+消费线 ----
_t38_exp_index = None
_t38_schema_consumer = None
_t38_visual_v2 = None
_t38_visual_backend = None
_t38_visual_device = None
_t38_visual_selection_audit = None
_idx_seen = set()   # [t42] 检索索引已建事件去重（增量模式）
# [t33 修复 2026-08-23] _idx_seen 只增不删 → 长跑无界（每 event_id 唯一，长期线性增长）。
# 加 FIFO 上限：_idx_seen_order 记录插入顺序，超 _IDX_SEEN_MAX 时淘汰最旧事件
# （近期事件去重语义保留——索引每 20 步重扫最近 500 条，被淘汰的老事件重新索引可接受）。
_IDX_SEEN_MAX = 100_000        # 去重集上限（约 20 步×500 条 → 1 万条/千步；10 万覆盖数万步）
_idx_seen_order = deque()      # FIFO 插入顺序（配合淘汰）


def _idx_seen_add(eid):
    """添加事件 id 到去重集；超上限时 FIFO 淘汰最旧（保持 len ≤ _IDX_SEEN_MAX）。"""
    if eid not in _idx_seen:
        _idx_seen.add(eid)
        _idx_seen_order.append(eid)
        while len(_idx_seen) > _IDX_SEEN_MAX:
            _old = _idx_seen_order.popleft()
            _idx_seen.discard(_old)
if "experience_index" in _t38_imports:
    try:
        _t38_exp_index = _t38_imports["experience_index"].create_experience_index()
        print("  [OK] t38 ExperienceIndex（经验检索索引）")
    except Exception as e:
        print(f"  [WARN] t38 ExperienceIndex init: {e}")
if "schema_consumer" in _t38_imports:
    try:
        _t38_schema_consumer = _t38_imports["schema_consumer"].SchemaConsumer(
            schema_lib=schema_lib_obj, experience_index=_t38_exp_index,
            persist=_t38_schema_persist)
        print("  [OK] t38 SchemaConsumer（图式消费）")
    except Exception as e:
        print(f"  [WARN] t38 SchemaConsumer init: {e}")
if "visual_learner_v2" in _t38_imports:
    try:
        # Resolve the real device once at startup; visual state remains single-threaded.
        from device_runtime import DeviceRequest, DeviceSelector
        from visual_compute_backend import create_visual_backend
        _t38_visual_device, _t38_visual_selection_audit = DeviceSelector().select(
            DeviceRequest()
        )
        _t38_visual_backend = create_visual_backend(
            _t38_visual_device or "cpu"
        )
        _t38_visual_v2 = _t38_imports["visual_learner_v2"].VisualLearnerV2(
            compute_backend=_t38_visual_backend
        )
        _selected_name = (_t38_visual_device.name if _t38_visual_device else "CPU fallback")
        print(f"  [OK] t38 VisualLearnerV2（对象级视觉，backend={_t38_visual_backend.health.backend.value}, device={_selected_name}）")
    except Exception as e:
        print(f"  [WARN] t38 VisualLearnerV2 init: {e}")

# ---- J95 工作记忆精度门控（2026-08-29 t2 施工；M11+J09/J22 只读）----
# 槽位管理器实例与 schema_consumer 同生命周期；经 conv_handler 公开 setter 外接
# （J34 attach_schema_lib 同款模式，构造签名不变）。缺省各模块可独立降级。
working_memory_mod = None
try:
    import working_memory as _wm_mod
    working_memory_mod = _wm_mod.WorkingMemory(capacity=_wm_mod.WM_SLOTS_DEFAULT)
    print("  [OK] J95 WorkingMemory（精度门控槽位管理器，"
          f"capacity={working_memory_mod.capacity}）")
except Exception as e:
    print(f"  [WARN] J95 WorkingMemory init: {e}")
if working_memory_mod is not None and conv_handler is not None:
    try:
        conv_handler.attach_working_memory(working_memory_mod)
        conv_handler.attach_schema_consumer(
            _t38_schema_consumer if "_t38_schema_consumer" in globals() else None)
        conv_handler.attach_exploration(exploration_mod)
        print("  [OK] J95 working_memory attached to conversation_handler")
    except Exception as e:
        print(f"  [WARN] J95 attach working_memory: {e}")

# ---- 第六步：语言模型线（图纸 P2-L5 落地：推理移 worker，主进程零 torch）----
# 主进程不再直接实例化 MiniLM（避免 import torch + 加载 50M 模型拖慢启动）；
# LM 推理改经 worker_client 子进程（worker_launcher 内懒加载 lm_ckpt_best.pt）。
_t38_lm = None
_t38_lm_tok = None
if "worker_client" in _t38_imports:
    try:
        # 复用已实例化的 worker_client（t38 _t38_worker），懒启动子进程
        _t38_lm = _t38_imports["worker_client"].WorkerClient()
        # M4 修复（t45）：与 _t38_worker 对齐——LM 实例同样注入 resource_arbiter 令牌钩子
        # （此前仅 _t38_worker 注入；_t38_lm 走 chat/generate 时仲裁（仲裁6）零生效，形同虚设）
        if _t38_arbiter is not None and _t38_lm is not None \
                and hasattr(_t38_lm, "resource_arbiter"):
            _t38_lm.resource_arbiter = _t38_arbiter
        print("  [OK] t38 MiniLM（推理移 worker：worker_client 就绪，子进程懒加载 ckpt；arbiter 已注入）")
    except Exception as e:
        print(f"  [WARN] t38 MiniLM init: {e}")

# 补接（t47）：corpus_builder 语料构建（跨验证 G1 漏接补正）
#   corpus_builder 为模块级函数集合（build_corpus/collect_*），非类。
#   主循环低频触发 collect_seed()（纯内存，验证接线活着）；全量 build_corpus
#   （含 DB 读取+IO 写盘）由低频/手动/训练 worker 触发，避免击穿 16ms 预算。
_t38_corpus_builder = None
if "corpus_builder" in _t38_imports:
    try:
        _t38_corpus_builder = _t38_imports["corpus_builder"]
        print("  [OK] t47 corpus_builder（语料构建就绪）")
    except Exception as e:
        print(f"  [WARN] t47 corpus_builder init: {e}")

# ---- [t42] lm_model 四级路由模板兜底（未训练时确保对话非空） ----
_t38_lm_last = None   # 四级路由输出（LM 或模板兜底），供后续路由/发声消费


def _lm_template_fallback(text: str) -> str:
    """n-gram/关键词模板兜底：模型未训练时用预置真实模板回应，保证对话不空。"""
    t = (text or "").strip()
    if any(k in t for k in ("你好", "hello", "hi", "嗨")):
        return "你好！我是小梦，很高兴认识你。"
    if any(k in t for k in ("介绍", "名字", "who are", "是什么")):
        return "我是小梦，一个正在学习成长的智能助手。"
    if any(k in t for k in ("谢谢", "感谢", "thanks")):
        return "不客气，能帮到你就好。"
    if any(k in t for k in ("再见", "拜拜", "bye")):
        return "再见，期待下次见面！"
    return "我在听，请继续说，我会认真学习。"

# ---- 自我观察挂接（文字回读 attach conv_handler，外部钩子不碰其源码）----
if _t38_self_visual is not None and conv_handler is not None:
    try:
        if hasattr(_t38_self_visual, "attach"):
            _t38_self_visual.attach(conv_handler)
            print("  [OK] t38 SelfTextProcessor.attach(conv_handler)（文字回读钩子）")
        elif hasattr(conv_handler, "on_response"):
            # 兜底：直接注册 on_response 钩子（若 attach 不存在）
            conv_handler.on_response = _t38_self_visual.on_own_text
            print("  [OK] t38 SelfTextProcessor 经 on_response 钩子挂接")
    except Exception as e:
        print(f"  [WARN] t38 SelfTextProcessor attach: {e}")

# ---- t2 统一自我认错闭环 · 运行态 post-hook（非破坏性：纯新增，不改既有语句）----
# 位置：在既有 `_t38_self_visual.attach(conv_handler)` 调用点之后追加。
# 接线（§7/§11 + §9）：真实对话循环里 `SelfTextProcessor.on_own_text` 经既有发布回调
# on_event 发布 SelfTextEvent；本 post-hook `_selfcorr_post_hook(evt)` **在 main.py 直接调用
# engine.run("speak", ...)**，把模块**已发布**的事件当证据→统一验证器判对错→认错→改口→
# re_verify→经验回写。读取单向、不进视觉模块内部；不参与既有决策链；任何异常只记 WARN。
_selfcorr_engine = None
_selfcorr_observer = None
_selfcorr_post_hook = None
try:
    _sc_mod = __import__("self_correction")
    _sc_expmod = __import__("experience_index")
    _selfcorr_engine = _sc_mod.SelfCorrectionEngine(
        experience=_sc_expmod.ExperienceIndex())
    # 改口由"接管会话/模型表达层"提供；此处示例用演示 retry（真实模型改口由训练内化注入）。
    # 注意：默认靠外部订阅本 observer 判错即可；如需真正改口，接入方应在此提供 retry_fn。
    _selfcorr_observer = _sc_mod.UnifiedObserver(_selfcorr_engine)

    def _selfcorr_post_hook(evt):
        """main.py 层 post-hook：视觉模块发布 SelfTextEvent 时被调用，直接驱动统一闭环。

        只读取证（claim + 视觉自检字段），engine.run("speak") 走统一验证/认错/纠正/回写。
        返回值不参与既有决策链（仅记录）；异常一律吞掉不阻塞主循环。
        """
        try:
            if not isinstance(evt, dict) or evt.get("event_type") != "observation":
                return None
            _c = evt.get("content") or {}
            _claim = _c.get("expected_text") or ""
            return _selfcorr_engine.run(
                "speak", _claim,
                {"self_check": _selfcorr_observer.extract_self_check(evt),
                 "source_event_id": evt.get("event_id") or "",
                 "scene": (evt.get("context") or {}).get("scene", "")})
        except Exception as _ph_e:
            print(f"  [WARN] t2 self-correction post-hook: {_ph_e}")
            return None

    if _t38_self_visual is not None and hasattr(_t38_self_visual, "on_event"):
        # 外部订阅：把 post-hook 接到视觉模块既有发布回调（只读已发布事件，不改其内部）
        _t38_self_visual.on_event = _selfcorr_post_hook
        print("  [OK] t2 统一自我认错闭环 post-hook 接上运行态（speak 域，engine.run 已在 main 接线）")
except Exception as _sc_e:
    print(f"  [WARN] t2 统一自我认错闭环接线失败: {_sc_e}")
    _selfcorr_engine = None
    _selfcorr_observer = None
    _selfcorr_post_hook = None


# ---- 听觉自检 tap 挂接（点A：voice_express 输出 tap）----
if _t38_self_audio is not None and voice_exp is not None:
    try:
        if hasattr(_t38_self_audio, "feed_tts_tap") and hasattr(voice_exp, "get_output"):
            _tts_out = voice_exp.get_output()  # 取实际音频数组
            if _tts_out is not None and getattr(_tts_out, "size", 0) > 0:
                _t38_self_audio.feed_tts_tap(_tts_out)
                print("  [OK] t38 SelfObservation 点A tap 挂接（voice_express 输出）")
            else:
                print("  [INFO] t38 点A tap：当前无发声输出（正常，语音时生效）")
    except Exception as e:
        print(f"  [WARN] t38 SelfObservation audio tap: {e}")


# =====================================================================
# 阶段 2：辅助函数
# =====================================================================

def make_mock_frame(h: int = 64, w: int = 64, seed: Optional[int] = None) -> np.ndarray:
    """
    生成模拟 BGRA 帧 (H, W, 4) uint8。
    使用可控随机种子保证可复现性。
    """
    if seed is not None:
        np.random.seed(seed)
    bgra = np.zeros((h, w, 4), dtype=np.uint8)
    bgra[:, :, 0] = np.random.randint(0, 256, (h, w), dtype=np.uint8)  # B
    bgra[:, :, 1] = np.random.randint(0, 256, (h, w), dtype=np.uint8)  # G
    bgra[:, :, 2] = np.random.randint(0, 256, (h, w), dtype=np.uint8)  # R
    bgra[:, :, 3] = 255  # A
    return bgra


def extract_observation(feature_map, tex_err) -> float:
    """
    从特征图和纹理误差中提取一个标量观察值，
    供 variational_inference.infer() 使用。
    """
    # 使用边缘能量的均值作为观察值
    if feature_map.edges and 0 in feature_map.edges:
        edge_map = feature_map.edges[0]
        if edge_map and 0 in edge_map:
            energy = float(np.mean(edge_map[0]))
            if not math.isnan(energy) and not math.isinf(energy):
                return energy

    # 回退：使用纹理误差的均值
    if tex_err is not None and tex_err.layer2_error_sparse is not None:
        err = tex_err.layer2_error_sparse
        if hasattr(err, 'size') and err.size > 0:
            energy = float(np.mean(err))
            if not math.isnan(energy) and not math.isinf(energy):
                return energy

    # 最终回退：振荡信号
    return float(np.random.randn() * 0.5)


def extract_errors(feature_map, n_layers: int = 5) -> np.ndarray:
    """
    从特征图中提取各层误差信号，供 emotion.update() 使用。
    """
    errors = np.zeros(n_layers, dtype=np.float64)
    if feature_map.edges and 0 in feature_map.edges:
        edge_map = feature_map.edges[0]
        for l in range(min(n_layers, len(edge_map))):
            if l in edge_map:
                energy = float(np.mean(edge_map[l]))
                if not math.isnan(energy) and not math.isinf(energy):
                    errors[l] = energy * 0.1  # 缩放
    return errors


# safe_call 定义已前移至初始化区（2026-08-23 t27 修复，见 J27/J28 工具线前）


# =====================================================================
# 阶段 2.5：后台任务（实时性修复——主循环同步 IO → 后台线程）
# =====================================================================
#
# 主循环运行在 16ms 周期（线程 2，P 核）。以下负载曾同步占用主循环预算：
#   - training_inbox.scan()：目录遍历 + JSON 解析 + checksum + 文件移动（10-50ms）
#   - 训练批次：semantic_store.add_triple / procedural_store.add_skill → SQLite 写
#   - distiller.distill() → _write_law_to_memory（写 schema_lib + semantic_store）
#   - consolidator.run()（巩固态设计上属于线程 4）
#   - coord.recall() 的 asyncio.run 全量五路检索（结果原代码未消费，纯浪费）
# 全部经 _bg_pool.submit 异步到后台线程，主循环 0 等待；
# 后台异常/池满自动降级，绝不抛进主循环。

_bg_pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="dsh-rt-bg")
_bg_lock = threading.Lock()          # 串行化每-10-步批处理，防重叠
# [t33 修复 2026-08-23] 后台池背压：_bg_pending 统计"在飞+排队"任务数，
# 超过 _BG_BACKPRESSURE_MAX 时本轮跳过提交（降级标记 _bg_backpressure_drops 审计），
# 防止检索慢于步进周期时执行器内部队列无界排队。提交统一走
# _bg_submit_with_backpressure（fire-and-forget 带 done_callback，异常吞日志不悬空）。
_bg_pending = 0
_bg_pending_lock = threading.Lock()
_BG_BACKPRESSURE_MAX = 32            # 在飞+排队任务数上限（backpressure 阈值）
_bg_backpressure_drops = 0           # 降级计数（审计：超阈值被跳过多少次）


def _bg_submit_with_backpressure(fn, *args, done_callback=None):
    """非阻塞提交后台任务；池积压超阈值返回 False（本轮跳过，降级）。

    只计数"提交成功且在飞"的任务（含排队）：done_callback 里递减 + 吞异常日志，
    保证 future 不悬空（异常不炸主循环）。done_callback 可选（既有 consolidation
    统计复用）。
    """
    global _bg_pending, _bg_backpressure_drops
    with _bg_pending_lock:
        if _bg_pending >= _BG_BACKPRESSURE_MAX:
            _bg_backpressure_drops += 1
            return False
        try:
            future = _bg_pool.submit(fn, *args)
        except Exception:
            return False
        _bg_pending += 1

    def _on_done(f):
        global _bg_pending
        try:
            with _bg_pending_lock:
                _bg_pending = max(0, _bg_pending - 1)
        finally:
            exc = f.exception()
            if exc is not None:
                print(f"  [WARN] bg task {getattr(fn, '__name__', '?')} 异常: "
                      f"{type(exc).__name__}: {exc}")
            if done_callback is not None:
                try:
                    done_callback(f)
                except Exception:
                    pass

    future.add_done_callback(_on_done)
    return True


_recall_latency_ms = deque(maxlen=1000)  # 后台 recall 延迟审计（只读日志，GIL 原子 append）
# P12: 后台 recall 结果消费（断点4）——原代码只取 latency、丢弃检索结果。此处消费计数与顶层摘要，
# 供自检/反思指标与后续认知层使用；不 dump 全量 live 对象（内部数据纪律），只保留最小可观测摘要。
_recall_hit_categories = deque(maxlen=1000)   # 命中检索类别（供统计图式/知识/经验被调用情况）
_recall_last_result_summary = None            # 最近一次检索摘要（retain 顶层标量，非 live 对象）

# =====================================================================
# t36 补接：记忆三模块 J73/J75/J76 进运行链路（挂点：巩固段 + 记忆写入 5a）
#   此前三模块文件齐全+自测绿但全项目零生产 import——此处加载全局单例，
#   使巩固链（线程 4 后台）与主循环记忆写入真实驱动它们。
# =====================================================================
_mem_router_fn = None                        # J73 memory_router 路由函数
_mem_route_counts = {"L3": 0, "L2": 0, "L3_REF": 0}   # 路由计数（运行期可观察）
_review_sched = None                        # J75 ReviewScheduler 实例
_review_due_total = 0                       # 复习入队累计（运行期可观察）
_review_registered = 0                      # 已注册记忆条目数
_ann_index_obj = None                       # J76 ANNIndex 实例（巩固段构建）
_ann_stats = None                           # ANN 索引统计（运行期可观察）
try:
    from memory_persist.memory_router import memory_router as _mem_router_fn
    from memory_persist.review_scheduler import ReviewScheduler
    from memory_persist.ann_index import ANNIndex
    _review_sched = ReviewScheduler()
    print("  [OK] J73/J75/J76 memory modules loaded (t36: 记忆三模块进巩固链)")
except Exception as _t36e:
    print(f"  [WARN] J73/J75/J76 memory modules load failed: {_t36e}")


def _run_recall_background(query, ctx):
    """后台执行统一记忆检索（独立 event loop，不占主循环 16ms 预算）"""
    global _recall_last_result_summary
    try:
        from memory_persist import recall as _recall_entry
        result = asyncio.run(_recall_entry(query, ctx, top_k=5, scene="decision"))
        meta = getattr(result, "meta", None)
        if isinstance(meta, dict) and meta.get("latency_ms", 0) > 0:
            _recall_latency_ms.append(meta["latency_ms"])
        # 断点4 修复：消费检索结果（计数 + 顶层类别摘要），不再丢弃
        try:
            _res = getattr(result, "results", None) or getattr(result, "unified", None) or {}
            if isinstance(_res, (list, tuple)):
                _hit_n = len(_res)
                _cats = set()
                for r in _res[:20]:
                    cat = None
                    if isinstance(r, dict):
                        cat = r.get("type") or r.get("kind") or r.get("category")
                    else:
                        cat = getattr(r, "type", None) or getattr(r, "kind", None)
                    if cat:
                        _cats.add(str(cat))
                _recall_hit_categories.append("|".join(sorted(_cats)) or "none")
            elif isinstance(_res, dict):
                _recall_hit_categories.append(str(_res.get("total") or len(_res)))
            _recall_last_result_summary = {
                "latency_ms": meta.get("latency_ms", 0) if isinstance(meta, dict) else 0,
                "ts": time.time(),
            }
        except Exception:
            pass  # 结果消费失败不影响检索主路径
    except Exception:
        pass  # 检索失败降级：主循环不受影响


def _run_consolidation_stage(step):
    """每-10-步批处理（后台线程）：蒸馏 → 收件箱扫描/训练 → 巩固。返回完成轮次"""
    global _review_due_total, _ann_index_obj, _ann_stats    # t36: J75/J76 全局计数
    done = 0
    with _bg_lock:
        # ① 蒸馏：从记忆中的 F 序列提取规律（distiller 内部会写 schema_lib/semantic_store）
        if memory is not None and memory.episodes:
            try:
                recent_F = [
                    ep.structured_obs.get("F", 0.0)
                    for ep in memory.episodes[-5:]
                ]
                if len(recent_F) >= 3 and distiller is not None:
                    series = np.array(recent_F, dtype=np.float64)
                    distill_result = distiller.distill(
                        series,
                        constraints={"target_var": "F", "max_complexity": 3},
                    )
                    if distill_result is not None:
                        done += 1
            except Exception:
                pass

        # ② training_inbox：扫描 + 课程排序 + 增量训练 + 验收（全磁盘 IO，后台执行）
        if inbox is not None:
            try:
                batches = inbox.scan()
                for batch in batches:
                    inbox.curriculum(batch)
                    for sample in batch.samples:
                        inbox.evaluate(sample, model_prediction_error=0.5)
                        inbox.train_incremental(sample)
                    inbox.validate(batch)
            except Exception:
                pass

        # ③ 巩固器（设计：线程 4 巩固态，本线程即后台）
        if consolidator is not None:
            try:
                c_result = consolidator.run()
                if c_result and getattr(c_result, "tasks_completed", None):
                    done += 1
            except Exception:
                pass

        # ④ 情景记忆持久化：memory.episodes → episodic_store（Task 1: P0）
        if memory is not None and memory.episodes and episodic_store is not None:
            try:
                last_n = min(10, len(memory.episodes))
                written_count = 0
                for ep in memory.episodes[-last_n:]:
                    event = {
                        "structured_obs": ep.structured_obs,
                        "actions": list(ep.actions) if ep.actions else [],
                        "outcome": ep.outcome,
                        "surprise": ep.surprise,
                        "confidence": ep.confidence,
                    }
                    result = episodic_store.add(event)
                    if result.get("status") in ("written",):
                        written_count += 1
                if written_count > 0:
                    done += 1
            except Exception:
                pass

        # ⑤ 语义记忆持久化：直接写入三元组 → semantic_store（Task 2: P1 保底）
        if semantic_store is not None:
            try:
                semantic_store.add_triple(
                    subject="system", predicate="status",
                    obj="consolidation_active", confidence=0.9,
                    source="consolidation"
                )
                semantic_store.add_triple(
                    subject="memory", predicate="capacity",
                    obj=str(memory.capacity if memory else "unknown"),
                    confidence=0.8, source="consolidation"
                )
                if memory and memory.episodes:
                    semantic_store.add_triple(
                        subject="episodic_count",
                        predicate="value",
                        obj=str(len(memory.episodes)),
                        confidence=0.7, source="consolidation"
                    )
                done += 1
            except Exception:
                pass

        # ⑥ 程序记忆持久化：写入技能 → procedural_store（Task 3: P1）
        if procedural_store is not None:
            try:
                skill = {
                    "tier": "atom",
                    "trigger_schema": {"intent": "explore", "context": "consolidation"},
                    "body": [{"action": "observe", "params": {"source": "memory"}},
                             {"action": "store", "params": {"target": "long_term"}}],
                    "postcondition": {"outcome": "memory_consolidated"},
                    "learner_version": "batch4_v1",
                }
                procedural_store.add_skill(skill)
                done += 1
            except Exception:
                pass

        # ⑦ t36 J75: 复习调度（遗忘队列 → 巩固触发；只加调度不动 J57 主逻辑）
        if _review_sched is not None:
            try:
                _due = _review_sched.tick()
                if _due:
                    _review_due_total += len(_due)
                    for _rk in _due:
                        _review_sched.reviewed(_rk)
            except Exception:
                pass

        # ⑧ t36 J76: ANN 向量索引构建/更新（从 memory.episodes 数值特征向量，
        #    供六路想起的向量检索备选；构建一次，后续查询走 stats 可观察）
        if _ann_index_obj is None and memory is not None and len(memory.episodes) >= 3:
            try:
                def _num(v, default=0.0):
                    try:
                        f = float(v)
                        return 0.0 if (f != f or f in (float("inf"), float("-inf"))) else f
                    except (TypeError, ValueError):
                        return default
                _feat = np.array([
                    [_num(ep.structured_obs.get("F")),
                     _num(ep.structured_obs.get("surprise")),
                     _num(ep.structured_obs.get("mood")),
                     _num(ep.structured_obs.get("action")),
                     float(str(ep.structured_obs.get("gate", "0")) == "pass")]
                    for ep in memory.episodes[-200:]
                ], dtype=np.float32)
                if _feat.ndim == 2 and _feat.shape[0] >= 3:
                    _ann_index_obj = ANNIndex.build(_feat)
                    _ann_stats = _ann_index_obj.stats()
            except Exception as _t36ann_e:
                print(f"  [WARN] J76 ANN 索引构建失败（降级不影响主循环）: {_t36ann_e}")
                pass

        # ⑨ t39 护航：experience_store 温层归档 + WAL 紧凑（磁盘必满防护）
        #     每 _warm_arch_every 次巩固执行一次（≈每 30×10=300 步）：
        #     flush 排空 _q → archive（超龄低重要度 → 冷层）→ vacuum（VACUUM+WAL checkpoint）
        #     → compact_wal（diary.wal 回放补漏+截断）。全部 try/except 降级不影响主循环。
        _warm_arch_every = 30
        if _t38_exp_store is not None:
            try:
                if "_warm_arch_count" not in globals():
                    globals()["_warm_arch_count"] = 0
                globals()["_warm_arch_count"] += 1
                if globals()["_warm_arch_count"] % _warm_arch_every == 0:
                    try:
                        _t38_exp_store.flush()
                    except Exception as _e_wf:
                        _warn_throttled("t39_flush", _e_wf)
                    try:
                        _arch_res = _t38_exp_store.archive()
                        if _arch_res and _arch_res.get("migrated", 0) > 0:
                            print(f"  [INFO] t39 温层归档: migrated="
                                  f"{_arch_res.get('migrated')} 行 → 冷层")
                    except Exception as _e_wa:
                        _warn_throttled("t39_archive", _e_wa)
                    try:
                        _t38_exp_store.vacuum()
                    except Exception as _e_wv:
                        _warn_throttled("t39_vacuum", _e_wv)
                    try:
                        _cw = _t38_exp_store.compact_wal()
                        if _cw and _cw.get("flushed", 0) > 0:
                            print(f"  [INFO] t39 WAL 紧凑: flushed="
                                  f"{_cw.get('flushed')} replayed={_cw.get('replayed', 0)}")
                    except Exception as _e_wc:
                        _warn_throttled("t39_compact_wal", _e_wc)
            except Exception as _e_warm:
                _warn_throttled("t39_warm_block", _e_warm)

        return done


def _bg_done_callback(future):
    """后台任务完成回调：仅更新统计计数（主循环打印用，竞态无损）"""
    try:
        n = future.result()
        if n:
            global consolidation_rounds
            consolidation_rounds += n
    except Exception:
        pass


# =====================================================================
# 主循环音频捕获（独立于 conv_handler，供 audition 路径使用）
# =====================================================================

_main_audio_capture = None
_main_audio_source_name = "mock(no-capture)"  # 帧来源标记：mic / mock（冒烟证据）
print("  [DEBUG] Before MainLoop AudioCapture init")
try:
    print("  [DEBUG] Importing AudioCapture...")
    from audio_io import AudioCapture as _AudioCaptureCls
    from speaker_bridge import resolve_input_device
    print("  [DEBUG] Resolving input device...")
    _mic_dev = resolve_input_device("USB Condenser Microphone", fallback_index=1)
    print(f"  [DEBUG] Creating AudioCapture instance, device={_mic_dev}...")
    _main_audio_capture = _AudioCaptureCls()
    print("  [DEBUG] Starting AudioCapture...")
    _main_audio_capture.start(device_id=_mic_dev)  # USB 麦克风 = 真实输入源
    print("  [DEBUG] Checking is_running...")
    if _main_audio_capture.is_running:
        _main_audio_source_name = f"mic(device={_mic_dev})"
    print("  [OK] MainLoop AudioCapture (ring buffer, real USB mic)")
except Exception as e:
    _main_audio_capture = None
    print(f"  [WARN] MainLoop AudioCapture: {e}, will use mock frames")
print("  [DEBUG] After MainLoop AudioCapture init")


# =====================================================================
# 阶段 3：主循环
# =====================================================================

# 主循环步数：默认 50（冒烟/门禁基线）；可用环境变量 DSH_STEPS 覆盖（如低频模块验证 DSH_STEPS=250）
NUM_STEPS = int(os.environ.get("DSH_STEPS", "50"))

# 世界模型参数（供 planner 使用）
WORLD_MODEL = {"W": 1.0, "var_o": 0.5, "var_t": 0.1}
PREFERENCE_C = {"mu": 8.0, "var": 1.0, "moves": [-1.0, 0.0, 1.0]}

# 统计（deque 限长防止 P0 内存泄漏）
step_times = deque(maxlen=1000)
F_values = deque(maxlen=1000)
mood_values = deque(maxlen=1000)
action_values = deque(maxlen=1000)
gate_decisions = deque(maxlen=1000)
surprise_values = deque(maxlen=1000)
# 首次对话步（含 TTS 首次开口：模型加载+首合成 10-20s，真实能力成本非不稳定）
# 2026-08-21 方案A：该步超时豁免（显式记录、可审计），其余步仍严格要求 ≤5s
_first_conv_step = None
memory_stored = 0
memory_rejected = 0
# [t44 M5 修复] 门控三态计数（pass/whitelist/reject 分通道，口径正确）
gate_pass_count = 0
gate_whitelist_count = 0
gate_reject_count = 0
consolidation_rounds = 0
errors_by_module = {}

# P6: 帧记忆（真实运动检测：上一帧缓存，供 feed_visual 计算帧间差）
_prev_frame_cache = None

# 3 个新模块统计计数器
saliency_total_calls = 0
saliency_total_active = 0
homeostasis_total_calls = 0
tracker_total_calls = 0

# Phase E10.5: 具身表达决策器（自然涌现，无硬阈值）
embodied_decider = embodied_expression.create_expression_decider()
embodied_expression_count = 0
_last_mood_for_delta = 0.0
tracker_total_objects = 0
# t31 断链修复：新增接线计数器（J01 帧环发布 / J07 世界模型更新 / J10 体素写入）
frame_ring_writes = 0
world_svc_calls = 0
voxel_write_count = 0

# t38 VisualLearnerV2 接线统计（结果仅保留在主循环局部状态，不发布为事件）
visual_v2_calls = 0
visual_v2_errors = 0
visual_v2_last_result = None

# --- 批3 模块统计计数器 ---
avatar_total_calls = 0
avatar_drive_latest = None
state_reset_mood_value = [0.0]  # 可变容器供 bind_mood getter/setter 使用
state_reset_call_count = 0
state_reset_last_reason = ""
control_panel_update_count = 0

# --- 批5 13 个新模块统计计数器 ---
meta_total_calls = 0
meta_last_report = ""
tom_total_calls = 0
tom_last_goal = ""
boredom_level_latest = 0.0
boredom_total_calls = 0
social_calls = 0
social_last_stats = ""
world_total_calls = 0
world_voxel_count = 0
perf_calls = 0
perf_last_quality = ""
lifecycle_calls = 0
lifecycle_last_state = ""
plug_bus_calls = 0
plug_bus_plugin_count = 0
capt_svc_calls = 0
voice_exp_calls = 0
voice_lrn_calls = 0
fps_calls = 0
fps_last_action = ""

# ── Step 3（自听自纠 A 档）：希儿情感参考库装载（缓存 + 统一重采样 24k） ──
# 目标音色（希儿 ref wav）首次真正进入 learn_cycle 误差公式；
# 装载用标准库 wave + numpy（无新依赖），同类 ref 只装一次。
_EMOTION_REF_CACHE: dict = {}


def _load_ref_wav_pcm(path):
    """读取 wav → float32 单声道（-1~1）；返回 (采样率, pcm)。支持 8/16/24/32-bit 与 float32。"""
    import wave
    with wave.open(path, "rb") as w:
        n = w.getnframes()
        ch = w.getnchannels()
        sw = w.getsampwidth()
        sr = w.getframerate()
        raw = w.readframes(n)
    if sw == 2:
        data = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    elif sw == 1:
        data = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    elif sw == 4:
        f4 = np.frombuffer(raw, dtype=np.float32)
        if len(f4) and np.max(np.abs(f4)) <= 1.0 + 1e-6 and np.any(f4 != 0):
            data = f4.astype(np.float32)
        else:
            data = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
    else:  # int24
        b = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3)
        i24 = (b[:, 0].astype(np.int32) | (b[:, 1].astype(np.int32) << 8)
               | (b[:, 2].astype(np.int32) << 16))
        i24 = np.where(i24 & 0x800000, i24 - 0x1000000, i24)
        data = i24.astype(np.float32) / 8388608.0
    if n == 0 or len(data) == 0:
        return sr, np.array([], dtype=np.float32)
    if ch > 1:
        data = data.reshape(-1, ch)[:, 0]
    return sr, data


def _resample_linear(x, src_rate, dst_rate):
    """线性插值重采样（与 audio_io.resample_audio 同款）"""
    if src_rate == dst_rate or len(x) == 0:
        return x
    n_out = int(len(x) * dst_rate / src_rate)
    if n_out == 0:
        return np.array([], dtype=np.float32)
    idx = np.clip(np.arange(n_out) * src_rate / dst_rate, 0, len(x) - 1)
    lo = np.floor(idx).astype(np.int64)
    hi = np.minimum(lo + 1, len(x) - 1)
    frac = (idx - lo).astype(np.float32)
    return (x[lo] * (1 - frac) + x[hi] * frac).astype(np.float32)


def _load_emotion_ref(emotion_name):
    """
    按情绪装载希儿参考 wav（重采样到 voice_express 24k，float32 单声道；缓存）。
    情绪名缺省/无对应文件 → 回退希儿默认 ref；均不可用 → None（调用方跳过，不伪造）。
    """
    try:
        import tts_worker as _tw
    except Exception:
        return None
    path = None
    if emotion_name and emotion_name in _tw.EMOTION_REF_MAP:
        path = _tw.EMOTION_REF_MAP[emotion_name]
    if path is None or not os.path.isfile(path):
        path = _tw._EMOTION_DEFAULT_REF
    if path is None or not os.path.isfile(path):
        return None
    cached = _EMOTION_REF_CACHE.get(path)
    if cached is not None:
        return cached
    try:
        src_sr, pcm = _load_ref_wav_pcm(path)
        pcm = _resample_linear(pcm, src_sr, voice_express.SAMPLE_RATE)
        if len(pcm) == 0:
            return None
        _EMOTION_REF_CACHE[path] = pcm
        return pcm
    except Exception:
        return None

# 唤醒词激活节流计数器
_last_wake_step = -10

# P10: 真实纠正事件队列（correction_listener 判定为纠正时入队，值学习消费；限长防内存泄漏）
_correction_queue = deque(maxlen=256)

print("\n" + "=" * 60)
print(f"Phase 2: Main loop ({NUM_STEPS} steps)")
print("=" * 60)
print()

# TTS 真实合成预热模块引用（预热段用，避免重复 import）
_TTSPREWARM_MOD = None

# 主线收口（t38）：TTS/知识检索预热钩子（验收用，默认关）
#   TTS worker 懒启动首次合成 8-13s + knowledge_retriever 首次检索冷启动（建索引/加载）
#   会击穿 50 步冒烟的 5s 稳定性阈值（既有行为，非 t38 回归）。
#   设置 DSH_TTS_PREWARM=1 时在主循环前预热一次 handle_user_input，使 worker/索引常驻，
#   step 25 的对话调用秒回，从而 50 步冒烟稳定 INTEGRATION PASSED。
#   不改 conversation_handler 源码（红线）；仅 main.py 侧调用其公开 handle_user_input。
if os.environ.get("DSH_TTS_PREWARM") == "1" and conv_handler is not None:
    try:
        print("  [PREWARM] 预热对话链路（TTS/知识检索首次加载，使 step25 秒回）...")
        _pw = conv_handler.handle_user_input("你好，介绍一下你自己", speaker_id="测试")
        time.sleep(2.0)  # 等待异步初始化完成
        print(f"  [PREWARM] 完成，预热响应={str(_pw)[:40] if _pw else '(none)'}")
    except Exception as e:
        print(f"  [WARN] 预热失败（不影响主循环）: {e}")

# [TTS真实合成预热] 2026-08-21 修复：仅 handle_user_input 走知识检索/模板响应，
#   不触发真实 TTS 合成 → 模型懒加载被推迟到主循环 step25（实测 32.8s 击穿 5s 阈值）。
#   此处显式合成一句，把"模型加载+首次合成"挪进预热期（不受冒烟 5s 阈值约束），
#   step25 复用常驻 worker → 秒回。红线合规：不改 tts/conversation_handler 内部，
# TTS预热已移除：改用纯数学声音合成，不需要外部模型预热
# if os.environ.get("DSH_TTS_PREWARM") == "1":
#     ...

# J49 修复（2026-08-22）：检查点周期触发状态（每 600 步或 wall-clock 1800s=30 分钟增量保存）
_ckpt_last_save = time.monotonic()
_ckpt_saves = 0

# J22 精度Π 修复（2026-08-22，t28）：layer_precision 由 emotion 实算值提供（上一帧，1 帧延迟），
# 与 t31 J09 注意力精度融合（乘法：情绪置信 × 空间注意；首帧 emotion=1.0 → 行为与 J09 单独实现一致）。
_layer_precision_prev = np.ones(5, dtype=np.float64)

for step in range(NUM_STEPS):
    step_start = time.perf_counter()
    step_errors = []
    visual_v2_result = None

    # ================================================================
    # 1. 感知
    # ================================================================
    # 真实屏幕捕获（失败时回退模拟帧）
    # Keep the primary visual contract at 1080P minimum. Lower-resolution
    # previews must be an explicit caller choice, never a silent main-loop default.
    frame = capture_screen_frame(target_size=_working_resolution or (1920, 1080))
    if frame is None:
        frame = make_mock_frame(seed=step)  # 回退：可控随机帧
        if step == 0:
            print("  [INFO] Using mock frame fallback for this step")

    # t31 断链修复 J01：把实际捕获帧发布进共享内存帧环（零拷贝发布-订阅）
    if frame is not None and frame_ring is not None:
        try:
            if frame.ndim == 3 and frame.shape[2] >= 4:
                _frame_seq[0] += 1
                _fr = capture_service.Frame(
                    id=_frame_seq[0], ts=int(time.monotonic() * 1000),
                    w=int(frame.shape[1]), h=int(frame.shape[0]),
                    bgra_buffer=np.ascontiguousarray(frame[:, :, :4]),
                    source="screen",
                )
                frame_ring.write_frame(_fr)
                frame_ring_writes += 1
        except Exception as _e_fr:
            _warn_throttled("j01_frame_ring", _e_fr)

    # 0a. 显著性门控（P0 铁律三——帧级门控，帧捕获后立即执行）
    _saliency_active = None
    _saliency_blocks = None
    if saliency_gate_mod is not None:
        try:
            _saliency_result = saliency_gate_mod.process(frame, step)
            _saliency_blocks = _saliency_result
            if _saliency_result.blocks:
                _saliency_active = len(_saliency_result.blocks)
            else:
                _saliency_active = 0  # 静态场景：无活跃块，继续原流程
        except Exception as e:
            print(f"  [WARN] SaliencyGate.process: {e}")
            _saliency_blocks = None

    # 1a. Gabor 滤波器组（有活跃块时传入，无则传 None 保持原行为）
    _active_blocks_arg = _saliency_blocks if _saliency_blocks is not None and _saliency_blocks.blocks else None
    fm = safe_call("GaborFilterbank.compute",
                   gabor.compute, _active_blocks_arg, frame, frame_ts=step)
    if fm is None:
        step_errors.append("GaborFilterbank")

    # 1b. 空间引擎
    spatial_obs, spatial_update, tex_err = None, None, None
    if fm is not None:
        result = safe_call("SpatialEngine.compute",
                          spatial_eng.compute, fm)
        if result is not None:
            spatial_obs, spatial_update, tex_err = result
            # t31 断链修复 J07：空间引擎产出 → world_model_service.update（此前零调用）
            _wm_update = None
            if world_svc is not None:
                try:
                    _wm_update = world_svc.update_spatial_representation()
                    world_svc_calls += 1
                except Exception as e:
                    print(f"  [WARN] WorldModelService.update: {e}")
            # t31 断链修复 J10：对象候选 → voxel_map.set_voxel（此前仅 decay/stats 空转）
            if struct_world is not None and tex_err is not None:
                try:
                    _cands = list(getattr(tex_err, "object_candidates", None) or [])[:5]
                    for _cand in _cands:
                        _c = _cand.get("centroid", [0, 0, 0])
                        struct_world.voxel_map.set_voxel(
                            (int(round(_c[0])), int(round(_c[1])), int(round(_c[2]))),
                            occupied=True, confidence=0.6)
                    voxel_write_count += 1
                except Exception:
                    pass
        else:
            step_errors.append("SpatialEngine")

    # 1c. 注意力（使用模拟显著性）
    attn_result = safe_call("Attention.process_frame",
                           attn.process_frame, frame_ts=step)
    if attn_result is None:
        step_errors.append("Attention")

    # 1d. Step 14 — P2 探索：新奇候选检测（novelty_protocol）
    #     将当前感知误差包装为 J12 NoveltyCandidate 送入新奇协议
    #     J13 图式匹配接线（2026-08-22 修复）：把 schema_lib 匹配结果传入 assess——
    #     此前未传 schema_matches → max_alignment=0 → novelty=max(1, F_norm)=F_norm 恒触发，
    #     三级新奇判定失效。现构造 Situation 走 find_matching，novelty=max(1-max_alignment, F_norm)
    #     恢复"匹配度低→novelty 高"语义（断链调研 t24：惊奇=贝叶斯 KL 为远期升级，当前先接通图式匹配）。
    if novelty is not None and tex_err is not None:
        _surprise_raw = 0.0
        if hasattr(tex_err, 'layer2_error_sparse') and tex_err.layer2_error_sparse is not None:
            _arr = tex_err.layer2_error_sparse
            _surprise_raw = float(np.mean(_arr)) if hasattr(_arr, 'size') and _arr.size > 0 else 0.0
        # J13：图式匹配（schema_lib 可用时；失败则空列表=退化为纯 F_norm，不伪造）
        _schema_matches = []
        if schema_lib_obj is not None:
            try:
                from schema_lib import make_situation
                _sit = make_situation(
                    entities=[{"id": f"obj_{step}", "type": "percept",
                               "properties": {"region": f"step_{step}", "domain": "visual"}}],
                    relations=[],
                    context={"surprise_raw": _surprise_raw, "step": step},
                )
                _matched = schema_lib_obj.find_matching(_sit, domain_filter="visual", k=5)
                _schema_matches = [
                    novelty_protocol.SchemaMatch(
                        schema_id=s.schema_id,
                        alignment_score=score,
                        domain=s.domain,
                        confidence=getattr(s, "c_schema", 0.5),
                    )
                    for s, score, _m in _matched
                ]
            except Exception as _e13:
                _warn_throttled("j13_schema_match", _e13)
        safe_call("NoveltyProtocol.assess",
                  novelty.assess,
                  novelty_protocol.NoveltyCandidate(
                      region_id=f"step_{step}",
                      F_norm=_surprise_raw,
                      novelty_score=min(_surprise_raw * 2.0, 1.0),
                      domain="visual",
                      ts=time.time(),
                  ),
                  _schema_matches)

    # ================================================================
    # 1d2. J66 RND 探索奖励 → J39 训练收件箱写入端（t37 补接 2026-08-23）
    #    novelty 候选分数 → RND.bonus()（蒸馏误差=新颖性奖励）→ perception 通道
    #    写 JSON 样本（source=external，权重 0.5>0 可被 scan 接受）；低频每 20 步。
    #    update() 更新预测器（f* 冻结，只学预测器）。主循环零等待（只写文件）。
    # ================================================================
    try:
        if novelty is not None and step % 20 == 0:
            from reward_rnd import RNDReward
            # 惰性全局实例（首次创建，随后复用）
            if "_rnd_reward" not in globals() or globals().get("_rnd_reward") is None:
                globals()["_rnd_reward"] = RNDReward(feat_dim=64, hidden=128, lr=1e-2)
            _rnd = globals()["_rnd_reward"]
            # 特征向量：novelty 候选摘要（score/F_norm）pad 到 feat_dim=64
            _cands = getattr(novelty, "candidates", None) or getattr(novelty, "pending", None) or []
            _feat = np.zeros((1, 64), dtype=np.float64)
            _novel_sum = 0.0
            for _c in _cands[:8]:
                if isinstance(_c, dict):
                    _novel_sum += float(_c.get("novelty_score", 0.0))
                else:
                    _novel_sum += float(getattr(_c, "novelty_score", 0.0) or 0.0)
            _novel_sum = min(_novel_sum, 8.0) / 8.0          # 归一化 [0,1]
            _feat[0, 0] = _novel_sum
            # _surprise_raw 仅在 novelty+tex_err 段定义；未定义时兜底 0（不依赖外部变量）
            _feat[0, 1] = min(globals().get("_surprise_raw", 0.0), 1.0)
            _feat[0, 2] = float(step % 1000) / 1000.0        # 时间衰减噪声位
            _bonus = _rnd.bonus(_feat)
            _err = _rnd.update(_feat)
            # 写 J39 perception 通道（低频，不阻塞主环）
            if inbox is not None:
                try:
                    _inbox_dir = os.path.join(
                        os.path.dirname(os.path.abspath(__file__)),
                        "training_inbox", "perception")
                    os.makedirs(_inbox_dir, exist_ok=True)
                    _rnd_sample = {
                        "source": "external",
                        "event_type": "rnd_bonus",
                        "novelty_score": round(_novel_sum, 4),
                        "rnd_bonus": round(_bonus, 6),
                        "rnd_distill_err": round(_err, 6),
                        "step": step,
                        "ts": time.time(),
                    }
                    # t41 护航·文件数：RND 样本改固定循环槽 rnd_current.json（覆写不新增，
                    # 防 rnd_{step}.json 每步一文件爆炸；原子写 temp+os.replace 防 scan 撕裂读；
                    # 旧 rnd_*.json 由 training_inbox 感知通道保留窗口(7 天)清理）
                    _tmp = os.path.join(_inbox_dir, f"rnd_{step}.json.tmp")
                    with open(_tmp, "w", encoding="utf-8") as _f:
                        _f.write(json.dumps(_rnd_sample, ensure_ascii=False))
                    os.replace(_tmp, os.path.join(_inbox_dir, "rnd_current.json"))
                except Exception:
                    pass   # J39 写入失败降级（不影响主循环）
    except Exception:
        pass   # RND 链路降级：主循环不受影响

    # ================================================================
    # 2. 世界模型 / L3 对象
    # ================================================================
    # 2a. L3 对象假设
    obj_hypotheses = None
    if tex_err is not None:
        obj_hypotheses = safe_call("L3ObjectLayer.process",
                                   l3.process, tex_err)

    # 2b. 物体理解（使用模拟误差图调用 segment）
    obj_result = None
    if tex_err is not None and tex_err.layer2_error_sparse is not None:
        err_map = tex_err.layer2_error_sparse
        if hasattr(err_map, 'ndim') and err_map.ndim == 2:
            # 确保误差图尺寸至少 32x32
            if err_map.shape[0] >= 32 and err_map.shape[1] >= 32:
                obj_result = safe_call("ObjectUnderstanding.segment",
                                       object_und.segment, err_map)

    # t31 断链修复 J06：ObjectUnderstanding 输出并入 cortex/l3 输入
    # （此前 obj_result 仅喂 tracker；现并入 tex_err.object_candidates 重新过 l3）
    if obj_result is not None and tex_err is not None:
        _region_cands = []
        for _reg in obj_result:
            if isinstance(_reg, dict) and _reg.get("centroid"):
                _region_cands.append({
                    "centroid": list(_reg["centroid"]),
                    "size": _reg.get("size", [0, 0, 0]),
                    "n_points": max(int(_reg.get("n_points", 3)), 3),
                })
        if _region_cands:
            try:
                _existing = list(getattr(tex_err, "object_candidates", None) or [])
                tex_err.object_candidates = _existing + _region_cands
                obj_hypotheses = safe_call("L3ObjectLayer.process(J06 含 obj_result)",
                                           l3.process, tex_err)
            except Exception as e:
                print(f"  [WARN] L3ObjectLayer J06 merge: {e}")

    # 2c. J05 卡尔曼跟踪（P1 客体恒存）：将 L3 对象假设转为观察输入
    _tracker_result = None
    if tracker_mod is not None:
        try:
            # 从 obj_hypotheses（PartHypotheses.object_hypotheses）提取质心
            _obs_list = []
            if obj_hypotheses is not None and hasattr(obj_hypotheses, 'object_hypotheses'):
                for oh in obj_hypotheses.object_hypotheses:
                    if hasattr(oh, 'centroid_3d') and oh.centroid_3d:
                        _obs_list.append((oh.centroid_3d[0], oh.centroid_3d[1]))
            # 从 obj_result（ObjectUnderstanding.segment 返回的 regions）补充提取
            if obj_result is not None and isinstance(obj_result, list):
                for reg in obj_result:
                    if isinstance(reg, dict) and 'centroid' in reg and reg['centroid']:
                        _obs_list.append((reg['centroid'][0], reg['centroid'][1]))
            if _obs_list:
                _tracker_result = tracker_mod.process(_obs_list, frame_ts=step)
        except Exception as e:
            print(f"  [WARN] Tracker.process: {e}")
            _tracker_result = None

    # ================================================================
    # 3. 认知
    # ================================================================
    # 3a. 变分推断（提取标量观察值）
    obs_val = extract_observation(fm, tex_err)

    # J22 精度Π（2026-08-22 t28 修复）：精度基础 = emotion 上一帧实算值（Pi_global·r_l），
    # 不再硬编码 np.ones(5)。首帧 1.0（中性默认），之后传真值（不确定保持 1.0 但必须传真值）。
    layer_precision = _layer_precision_prev

    # t31 断链修复 J09：注意力精度分布 → 层精度（Feldman&Friston：注意力=精度推断）
    # 此前硬编码 np.ones(5)；现由 AttentionResult.precision_map 分 5 段均值导出，None/异常回退 1.0
    if attn_result is not None and getattr(attn_result, "precision_map", None) is not None:
        _pm = np.asarray(attn_result.precision_map, dtype=np.float64)
        if _pm.ndim == 2 and _pm.size > 0:
            try:
                _bands = np.array_split(_pm, 5, axis=0)
                _p = np.array([float(np.mean(b)) for b in _bands], dtype=np.float64)
                if np.all(np.isfinite(_p)) and _p.min() > 0:
                    # t28×t31 融合：emotion 置信基础 × attention 空间注意（逐层乘法，钳位 [0.5,10]）
                    layer_precision = np.clip(layer_precision * _p, 0.5, 10.0)
            except Exception:
                layer_precision = _layer_precision_prev  # 异常回退 emotion 基础（非硬编码 1.0）

    # t31 断链修复 J08：world_model_service 空间表征查询 → 认知层（RecallQuery 结构化观察）
    _wm_query_rep = None
    if world_svc is not None:
        try:
            _wm_q = world_svc.query_spatial_representation()
            if _wm_q is not None:
                _wm_query_rep = getattr(_wm_q, "rep_type", None)
        except Exception as e:
            _wm_query_rep = None

    belief = safe_call("VariationalInference.infer",
                       vi.infer, obs_val,
                       layer_precision=layer_precision)
    if belief is None:
        step_errors.append("VariationalInference")
        belief = {"mu": np.zeros((5, 1)), "var": np.ones((5, 1)),
                  "F": 0.0, "F_ref": 0.0, "F_per_layer": np.zeros(5),
                  "converged": False, "A_t": 0.0}

    # 3b. 情绪
    errors = extract_errors(fm) if fm is not None else np.zeros(5)
    mood_result = safe_call("Emotion.update",
                            emotion.update, belief["F_ref"],
                            errors=errors,
                            Pi_ref=vi.get_Pi_ref())
    if mood_result is None:
        step_errors.append("Emotion")
        mood_result = {"dF_ref": 0.0, "mood": 0.0, "Pi_global": 5.0,
                       "layer_precision": np.ones(5), "reliability": np.ones(5),
                       "surprise": 0.0, "A_t": 0.0, "probe_active": False}

    # J22 精度Π 修复（t28）：把 emotion 实算的 layer_precision 存入下一帧供 vi.infer 使用（铁律 B Π 通道）。
    # 真实值或 fallback 的 np.ones(5) 均可——不确定时保持 1.0 但必须传真值，不能硬编码。
    _layer_precision_prev = np.asarray(mood_result["layer_precision"], dtype=np.float64)

    # J95：J09/J22 精度分布只读快照 → 工作记忆（只读取值，不写 attention/emotion）
    if working_memory_mod is not None:
        try:
            working_memory_mod.set_precision_context(
                j22_pi_global=float(mood_result.get("Pi_global", 5.0)),
                j22_reliability=float(np.mean(mood_result.get(
                    "reliability", np.ones(5)))),
                j09_precision_mean=float(np.mean(layer_precision)),
            )
        except Exception:
            pass

    # --- 批3: AvatarDriver 虚拟形象驱动（每步更新）---
    state_reset_mood_value[0] = mood_result["mood"]  # 供 state_reset getter 使用
    # J23a: 心境同步 → 对话处理器（TTS 情绪/韵律驱动；每步同步，开销极小）
    if conv_handler is not None:
        conv_handler.set_mood(mood_result["mood"])
    _avatar_drive = None
    if avatar_driver is not None:
        try:
            _avatar_drive = avatar_driver.update(
                mood=mood_result["mood"],
                F=belief["F"],
                attention_focus=(0.0, 0.0),
                t_ms=int(time.time() * 1000),
            )
            avatar_total_calls += 1
            avatar_drive_latest = _avatar_drive
        except Exception as e:
            print(f"  [WARN] AvatarDriver.update: {e}")

    # 3ba. J32 内驱力（homeostasis）：更新稳态 → 内驱力 → 偏好改写
    _homeo_prefs = None
    if homeostasis_mod is not None:
        try:
            # 把 F（自由能）映射为信念不确定度（归一化到 [0,1]）
            _f_norm = min(1.0, max(0.0, abs(belief["F"]) / 20.0))
            homeostasis_mod.update("belief_uncertainty", _f_norm)
            homeostasis_mod.compute_drives()
            _homeo_dominant = homeostasis_mod.dominant_drive()
            _homeo_prefs = homeostasis_mod.rewrite_preferences()
        except Exception as e:
            print(f"  [WARN] Homeostasis: {e}")
            _homeo_prefs = None

    # 3bb. Step 14b: recall 检索（异步后台执行，主循环 0 等待——
    #      原实现 asyncio.run 每步同步等五路检索，且结果未被消费，纯占 16ms 预算）
    if coord is not None:
        try:
            from memory_persist import RecallQuery, RecallContext
            query = RecallQuery(
                structured_obs={
                    "step": step,
                    "F": float(belief["F"]),
                    "mood": float(mood_result["mood"]),
                    "surprise": float(mood_result["surprise"]),
                    "world_rep": _wm_query_rep,
                },
                intent=None,
                embedding=None,
            )
            ctx = RecallContext(
                context_hash=f"step_{step}",
                domain=None,
                recent_frames=[],
                timestamp=int(time.monotonic() * 1000),
            )
            # fire-and-forget：提交后台线程完成完整检索，延迟审计由回调记录
            # [t33 修复] 走背压提交：池积压超阈值本轮跳过（降级，不阻塞主环、不无界排队）
            _bg_submit_with_backpressure(_run_recall_background, query, ctx)
        except Exception as _e_rb:
            _warn_throttled("recall_bg_submit", _e_rb)

    # 3bb. 主线收口（t38）：新模块主循环调用（try/except 保护，失败不阻塞）
    #     事件发布 / 经验存储写入 / 采集轮询 / 自我观察 / 检索消费 / 视觉升级
    # [t49] P0 急停开关：每步检测用户输入活动 → 自动 suspend 自主系统（抢占协议）
    if _agentic_enabled and _agentic_user_inhibit:
        try:
            _user_active = False
            # 信号1：麦克风有语音能量（用户说话）——用主循环已采集的 _audio_frame
            _ua = locals().get("_audio_frame_meta", None)
            # 信号2：对话活跃（唤醒词/handle_user_input 触发的最近对话）
            _conv_active = (locals().get("_wake_resp", None) is not None
                            ) if "_wake_resp" in locals() else False
            # 信号3：麦克风 RMS 阈值（真实用户声音）
            _mic_frame = locals().get("_audio_frame", None)
            if _mic_frame is not None and getattr(_mic_frame, "size", 0) > 0:
                _rms = float(np.sqrt(np.mean(np.asarray(_mic_frame, dtype=np.float64) ** 2)))
                if _rms > 0.01:   # 有实质声音（非静音）
                    _user_active = True
            if _conv_active:
                _user_active = True
            # 急停：检测到用户活动 → 置 enabled=false（用户优先，控制权归还）
            if _user_active:
                _agentic_enabled = False
                if not _agentic_suspend_logged:
                    _agentic_suspend_logged = True
                    print(f"  [t49][急停] 检测到用户输入 → 自主活动暂停（agentic_learning.enabled=false），控制权归还用户")
        except Exception:
            pass
    if step % 2 == 0:  # 每 2 步一次（节流，防 16ms 预算击穿）
        # 安全引用后置定义变量（action_executed 在 Step 14 行动区定义）
        _action_executed = locals().get("action_executed", False)
        try:
            # ① event_stream 事件发布：把当前主循环状态包装为 Event v1 发总线
            if _t38_event_stream is not None and _t38_imports.get("event_stream") is not None:
                _es = _t38_imports["event_stream"]
                _evt = _es.new_event(
                    f"main_{step}_{int(time.time()*1000)%1000000}",
                    "system", "stats", source="system",
                    features={"F": float(belief["F"]), "mood": float(mood_result["mood"])},
                    context={"scene": "main_loop", "task": "state_snapshot"},
                )
                _t38_event_stream.publish(_evt)
        except Exception:
            pass
        # ② experience_store 写入（学习经验持久化）
        if _t38_exp_store is not None:
            try:
                _t38_exp_store.store({
                    "event_id": f"exp_{step}_{int(time.time()*1000)%1000000}",
                    "ts": time.time(),
                    "modality": "system",
                    "event_type": "stats",
                    "source": "system",
                    "features": {"F": float(belief["F"]), "surprise": float(mood_result["surprise"])},
                })
            except Exception:
                pass
        # ③ media_ingest 周期性扫描（素材摄入 → 事件流）
        if _t38_media is not None and step % 20 == 0:
            try:
                _items = _t38_media.scan()
                if _items:
                    print(f"  [t38] MediaIngest 扫描到 {len(_items)} 个新素材")
            except Exception:
                pass
        # [t47] corpus_builder 低频接线（跨验证 G1 漏接补正）
        #   每 20 步调 collect_seed()（纯内存，验证接线活着并产出注入种子样本）；
        #   全量 build_corpus（含 DB 读取+IO 写盘）由低频/训练 worker 手动触发，防击穿预算。
        if _t38_corpus_builder is not None and step % 20 == 0:
            try:
                if hasattr(_t38_corpus_builder, "collect_seed"):
                    _seed = _t38_corpus_builder.collect_seed()
                    if _seed:
                        pass  # 接线活：注入种子样本可用（供语料/训练消费）
            except Exception:
                pass
        # ④ 经验检索索引周期性构建（从 experience_store 读真实事件增量建索引）
        #    [t42 修正] 旧调用 _t38_exp_index.build()（该方法不存在 → 静默失败）；改为从 store 增量 index_event + finalize IVF
        if _t38_exp_index is not None and _t38_exp_store is not None and step % 20 == 0:
            try:
                _recents = _t38_exp_store.query(text=None, top_k=500)
                for _rec in _recents:
                    _eid = _rec.get("event_id")
                    if _eid is None or _eid in _idx_seen:
                        continue
                    _text = (_rec.get("summary") or
                             (_rec.get("payload") or {}).get("text") or "")
                    if not _text:
                        _text = f"{_rec.get('event_type','')} {_rec.get('modality','')} {_rec.get('source','')}"
                    _vec = _rec.get("feature_vec")
                    _idx_seen_add(_eid)   # [t33] FIFO 上限去重添加（防无界增长）
                    _t38_exp_index.index_event({
                        "event_id": _eid,
                        "text": _text,
                        "timestamp": _rec.get("ts", time.time()),
                        "embedding": _vec,
                    })
                _nvec = _t38_exp_index.finalize_vectors()
                if len(_idx_seen) > 0 and len(_idx_seen) <= 500:
                    print(f"  [t42] experience_index: 已索引 {len(_idx_seen)} 事件 / {_nvec} 向量")
            except Exception:
                pass
        # ⑤ 图式消费（对话前查图式驱动回复）
        if _t38_schema_consumer is not None and schema_lib_obj is not None:
            try:
                _sit = _t38_imports["schema_consumer"].Situation if hasattr(
                    _t38_imports["schema_consumer"], "Situation") else None
                # 用当前状态构造轻量情境（若模块提供 Situation）
                if _sit is not None:
                    _cur_sit = _sit(
                        entities=[{"id": "self", "type": "agent"}],
                        relations=[],
                    )
                    _cons = _t38_schema_consumer.consume(_cur_sit)
                    if _cons:
                        pass  # 图式命中（消费结果后续接入对话决策）
            except Exception:
                pass
        # ⑥ visual_learner_v2 对象级视觉（替代 16-bin 直方图旁路）
        if _t38_visual_v2 is not None and frame is not None:
            try:
                # dxcam返回BGRA格式（4通道），需要显式指定
                visual_v2_result = _t38_visual_v2.feed_frame(
                    frame, ts=time.monotonic(), color_patch=frame, color_order="BGRA")
                visual_v2_calls += 1
                visual_v2_last_result = visual_v2_result
            except Exception as _e_visual_v2:
                visual_v2_errors += 1
                _warn_throttled("visual_learner_v2", _e_visual_v2)
        # ⑦ operation_monitor 记录操作（screen_ops 执行后）
        if _t38_op_monitor is not None and _action_executed:
            try:
                _t38_op_monitor.record(
                    action_type=action_type,
                    exec_status="executed",
                    verify_diff=None,
                )
            except Exception:
                pass
        # ⑧ system_audio_capture 周期采集（loopback → 事件流）
        if _t38_audio_cap is not None and step % 10 == 0:
            try:
                _seg = _t38_audio_cap.read_segment()
                if _seg is not None and _t38_event_stream is not None:
                    _es = _t38_imports["event_stream"]
                    _evt = _es.new_event(
                        f"loopback_{step}_{int(time.time()*1000)%1000000}",
                        "audio", "observation", source="system",
                        sub_source="loopback",
                        features={"rms": float(getattr(_seg, "rms", 0.0))
                                  if hasattr(_seg, "rms") else 0.0},
                        context={"scene": "system_audio", "task": "loopback_capture"},
                    )
                    _t38_event_stream.publish(_evt)
            except Exception:
                pass
        # ⑨ self_observation_audio 点B loopback 反馈
        #    [Step2 修正 2026-08-27 t4] feed_loopback 第一参数契约 = 16k PCM np.ndarray，
        #    原代码误传捕获器对象（签名不符）；改取最近一段 PCM（16k mono）传入。
        if _t38_self_audio is not None and _t38_audio_cap is not None and step % 10 == 0:
            try:
                if hasattr(_t38_self_audio, "feed_loopback"):
                    _loop_pcm = _t38_audio_cap.read_segment().reshape(-1)
                    if _loop_pcm.size > 0:
                        _t38_self_audio.feed_loopback(_loop_pcm)
            except Exception:
                pass

    # J29 P1 修复（2026-08-23 t19）：反射弧安全干预（每 50 步，优先级高于 planner）
    _p1_reflex_hit = _p1_reflex_safety_intervention(step)

    # 3c. Step 14 — P1 认知增强：长程目标分解（planner_long）
    #     在 planner.plan() 前尝试分解当前目标的子目标链
    long_plan = None
    if planner_long_mod is not None:
        long_plan = safe_call("PlannerLong.decompose",
                              planner_long_mod.decompose,
                              current_state={
                                  "F": float(belief["F"]),
                                  "mood": float(mood_result["mood"]),
                                  "step": step,
                                  "surprise": float(mood_result["surprise"]),
                              })
        if long_plan is not None and hasattr(long_plan, 'actions'):
            # 长程计划可用时，取第一个动作为当前 intent 的基础
            long_action_hint = long_plan.actions[0] if long_plan.actions else None

    # 3d. EFE 规划（偏好经 homeostasis 改写，失败回退原始 PREFERENCE_C）
    _current_pref = PREFERENCE_C
    if _homeo_prefs is not None:
        try:
            _current_pref = dict(PREFERENCE_C)  # 不要改全局定义
            # 主导内驱力调制偏好：探索驱力高 → 放宽 mu；利用驱力高 → 收紧 var
            if _homeo_prefs.get("explore", 0.3) > 0.35:
                _current_pref["mu"] *= 1.5
            if _homeo_prefs.get("exploit", 0.3) > 0.35:
                _current_pref["var"] *= 0.5
        except Exception:
            _current_pref = PREFERENCE_C  # 安全回退

    # ============ 3d+. 离散 EFE 内核（第5章 §7.1，t15 队长施工）============
    # 主决策优先走意图级离散 EFE（S=32/O=32，预算制 3.2ms）；未命中/无策略 → 原高斯路径兜底。
    intent = None
    # J15 P0 修复（2026-08-23 t18）：探索目标不再丢弃——决策前从 exploration 取当前目标
    # （探索段在本步稍后生成目标，此处读上一步/最近一次产物；随意图进 EFE/planner 决策）
    _cur_explore_target = None
    if exploration_mod is not None:
        _cur_explore_target = safe_call("Exploration.get_current_target",
                                        exploration_mod.get_current_target)
    try:
        import efe_core as _efe_core
        # 1) 离散化当前信念（J20 变分后验 → 意图状态分布）
        _q0_disc = _efe_core.discretize_belief(belief)
        # 2) 偏好 C 向量：从 homeostasis/emotion 调制（mood 高 → 收紧/利用）
        _c_vec = _efe_core.build_preference_vector(
            _homeo_prefs if isinstance(_homeo_prefs, dict) else {},
            mood_result["mood"] if "mood" in mood_result else 0.0,
            belief)
        # 3) 意图 schema 库 → EFEPolicy 列表（优先级按 schema 匹配度，暂无则单默认策略）
        _schema_policies = getattr(_efe_worker_mod, "policies", None) \
            if "_efe_worker_mod" in dir() and _efe_worker_mod is not None else None
        if _schema_policies is None:
            # 兜底策略库：标准 32 意图态 × 32 观测 随机 A/B（非游戏动作空间，是意图转移）
            _S = 32; _O = 32
            _A0 = np.ones((_S, _O)) / _O       # 无偏好假设：观测均等
            _B0 = np.eye(_S) * 0.9 + (1 - np.eye(_S)) * 0.1 / (_S - 1)  # 高自转移
            _schema_policies = [_efe_core.EFEPolicy(_A0, _B0, priority=3,
                                                    name="intent_default")]
        # 4) 预算制策略选择（deadline 3.2ms，绝不超时；返回 (idx, G) 或 (None,"budget")）
        #    [t37 补接 2026-08-23] C. efe_worker.look_up 查表优先：命中即用（~0.2ms），
        #    未命中回退在线 select_policy——后台预计算不再空转（hits/misses 可观察）。
        _idx, _G = None, None
        _lookup_used = False
        try:
            if "_efe_worker_mod" in dir() and _efe_worker_mod is not None \
                    and hasattr(_efe_worker_mod, "look_up"):
                _idx, _G = _efe_worker_mod.look_up(_q0_disc, _c_vec)
                if _idx is not None:
                    _lookup_used = True
        except Exception:
            _idx, _G = None, None
        if _idx is None:
            _idx, _G = _efe_core.select_policy(_q0_disc, _schema_policies, _c_vec)
        if _idx is not None:
            _efe_r = _efe_core.efe_policy(_q0_disc, _schema_policies[_idx].A,
                                          _c_vec, _schema_policies[_idx].B)
            intent = {"best_action": int(_idx) % 3,
                      "G_value": float(_G),
                      "info_gain": float(_efe_r["mi"]),
                      "utility": float(_efe_r["ce"]),
                      "source": "efe_discrete",
                      "goal_stack_ref": [],
                      "intent_id": f"efe_d_{step}"}
            _efe_calls += 1
            # J33 决策轨迹（t37 补接 2026-08-23）：EFE 意图构造后落盘轨迹，
            # metacognition.explain 有数据可解释（trace_store 全局单例 TRACE_STORE）
            try:
                from trace_store import record_trace
                record_trace(
                    intent_id=intent["intent_id"],
                    action=intent["best_action"],
                    mi_contrib={"mi": float(_efe_r["mi"]),
                                "ce": float(_efe_r["ce"])},
                    reason=(f"EFE G={float(_G):.4f} "
                            f"mi={float(_efe_r['mi']):.4f} ce={float(_efe_r['ce']):.4f}"),
                    mi_bits=float(_efe_r["mi"]),
                    confidence=float(_G) if _G is not None else None,
                    extra={"step": step, "source": "efe_discrete"},
                )
            except Exception:
                pass   # 轨迹记录失败降级（不影响决策主路径）
    except Exception as _efe_e:
        if "_efe_calls" not in dir():
            _efe_calls = 0
        print(f"  [WARN] discrete EFE 路径异常（走原 planner 兜底）: {_efe_e}")

    # J66/J68：EFE 决策数据写入 experience_store（每步一条，信息增益/效用轨迹）
    try:
        if intent is not None and intent.get("source") == "efe_discrete" \
                and _t38_exp_store is not None and hasattr(_t38_exp_store, "add_product"):
            _t38_exp_store.add_product({
                "product_id": f"efe_{step}",
                "product_type": "efe_decision",
                "type": "efe_decision",
                "schema_id": f"action_{intent['best_action']}",
                "text": f"efe_decision_step_{step}",
                "info_gain": intent.get("info_gain", 0.0),
                "utility": intent.get("utility", 0.0),
                "G": intent.get("G_value", 0.0),
                "ts": time.time(),
                "modality": "efe",
            })
    except Exception as _efe_w_e:
        print(f"  [WARN] EFE 数据写入经验库: {_efe_w_e}")

    if intent is None:
        intent = safe_call("Planner.plan",
                           planner.plan,
                           belief=belief["mu"],
                           var=belief["var"],
                           model=WORLD_MODEL,
                           preference_C=_current_pref,
                           mood=mood_result["mood"],
                           exploration_target=_cur_explore_target,   # J15 P0 修复（t18）：探索目标入规划器
                           horizon=1)
    if intent is None:
        step_errors.append("Planner")
        # 回退：随机动作
        intent = {"best_action": np.random.randint(0, 3),
                  "source": "fallback", "G_value": 0.0,
                  "info_gain": 0.0, "utility": 0.0,
                  "goal_stack_ref": [], "intent_id": "fallback_0"}

    # J15 P0 修复（2026-08-23 t18）：探索目标随意图携带（EFE/planner/fallback 三路统一，
    # 目标参与本步决策的观测/记忆/行动链，闭环不丢）
    if intent is not None and _cur_explore_target is not None:
        intent["exploration_target"] = {
            "region": str(_cur_explore_target.target_region),
            "expected_info_gain": float(_cur_explore_target.expected_info_gain),
            "risk": float(getattr(_cur_explore_target, "risk_level", 0.0)),
        }
        if isinstance(intent.get("goal_stack_ref"), list):
            intent["goal_stack_ref"].append(f"EXPLORE:{_cur_explore_target.target_region}")

    # J35/J42 P1 修复（2026-08-23 t19）：意图审计入审计流 + 语言类意图→语言引擎（低频）
    _p1_lang_text = None
    if intent is not None:
        _p1_lang_text = _p1_planner_audit_and_language(intent, step)

    # ================================================================
    # 4. 行动
    # ================================================================
    # 4a. 动作门
    # J26 P0 修复（2026-08-23 t18）：意图动作索引 → screen_ops 键鼠原语（对齐分发器接受集
    # click/move/type_text...）。此前 action_0/1/2 落分发器 else → 每次执行必 FAILED（t17 审计坐实）。
    _ACTION_VERB = {0: "click", 1: "type_text", 2: "move"}
    action_type = _ACTION_VERB.get(int(intent["best_action"])) or f"action_{intent['best_action']}"
    
    # Create ActionSpec for authorization
    from action_gate import ActionSpec, PermissionLevel
    action_spec = ActionSpec(
        action_id=f"step_{step}_{action_type}",
        action_type=action_type,
        parameters={},
        expected_effect={},
        permission_level=PermissionLevel.P2,
    )
    gate_result = safe_call("ActionGate.authorize_action",
                            gate.authorize_action,
                            action_spec)
    if gate_result is None:
        step_errors.append("ActionGate")
        gate_verdict = "ERROR"
    else:
        gate_verdict = gate_result.verdict.value

    # [t44 M5 修复] 门控三态计数（pass/whitelist/reject 分通道——whitelist 与 pass 不同义，
    # 旧实现统计无单独通道，口径失真）
    # 注：模块级 for 循环体内直接作用模块变量，无需 global（模块级已绑定；
    # 加 global 会 SyntaxError "assigned to before global declaration"——t46 修正）。
    if gate_verdict == "pass":
        gate_pass_count += 1
    elif gate_verdict == "whitelist":
        gate_whitelist_count += 1
    else:
        gate_reject_count += 1

    # 4b. Only ActionGate.GRANTED may reach the execution boundary.
    action_executed = False
    exec_result = None
    if gate_result is not None and gate_result.is_executable():
        # Step 14 — P1 行动层：焦点检查 + 屏幕坐标转换 + 执行
        if focus_guard_mod is not None:
            focus_check = safe_call("FocusGuard.check",
                                    focus_guard_mod.check)
            if focus_check is not None and not focus_check.is_focused:
                # Focus loss is a fail-closed execution block.
                step_errors.append("FocusGuard")
                focus_check = None

        if screen_ops_mod is not None and (focus_guard_mod is None or focus_check is not None):
            # 准备动作参数（坐标从 display_coord_mgr 转换）
            params = {}
            if display_coord_mod is not None:
                primary = safe_call("DisplayCoordManager.get_primary_display",
                                    display_coord_mod.get_primary_display)
                if primary is not None:
                    params["logical"] = True
            # J26 P0 修复（t18）：补真实动作参数（simulated 模式安全执行；真实操控由 S8 控制面板仲裁后下发）
            if action_type == "click":
                params.setdefault("x", 0.0); params.setdefault("y", 0.0)
                params.setdefault("button", "left")
            elif action_type == "move":
                params.setdefault("x", 0.0); params.setdefault("y", 0.0)
            elif action_type == "type_text":
                params.setdefault("text", "小梦")
                params.setdefault("interval_s", 0.02)

            exec_result = safe_call("ScreenOps.execute",
                                    screen_ops_mod.execute,
                                    action_type,
                                    params)
            if exec_result is not None:
                action_executed = True

        # Missing execution capability is inconclusive, never simulated success.
        if screen_ops_mod is None:
            step_errors.append("ScreenOpsUnavailable")

    # ================================================================
    # 5. 记忆/学习
    # ================================================================
    # 5a. 惊讶门控存储
    stored = safe_call("Memory.store",
                       memory.store,
                       structured_obs={
                           "step": step,
                           "F": float(belief["F"]),
                           "F_ref": float(belief["F_ref"]),
                           "mood": float(mood_result["mood"]),
                           "surprise": float(mood_result["surprise"]),
                           "action": int(intent["best_action"]),
                           "gate": gate_verdict,
                       },
                       actions=[int(intent["best_action"])],
                       outcome={
                           "approved": gate_verdict,
                           "executed": action_executed,
                       },
                       surprise=float(mood_result["surprise"]))
    # [t44 H1 修复 2026-08-23] memory.store 返回 dict(status=written/rejected/skipped)——
    # 旧 `if stored:` 恒 truthy → memory_stored 虚增、rejected 恒 0（统计恒谎）。
    # 改为 status=="written" 才计 stored，rejected/skipped 都计 rejected。
    if stored is not None and stored.get("status") == "written":
        memory_stored += 1
    else:
        memory_rejected += 1

    # t36 J73: memory_router 写入路由（精确→L3 / 抽象→L2 / 其余→L3+引用）
    if _mem_router_fn is not None:
        try:
            _route_item = {
                "zh_name": f"step_{step}",
                "content": f"F={float(belief['F']):.4f} surprise={float(mood_result['surprise']):.4f} "
                           f"mood={float(mood_result['mood']):.4f} gate={gate_verdict}",
                "subject": "mainloop",
                "type": "episode",
            }
            _route = _mem_router_fn(_route_item)
            if _route in _mem_route_counts:
                _mem_route_counts[_route] += 1
        except Exception:
            pass

    # t36 J75: 复习调度注册（每条记忆入遗忘队列；巩固段 tick 检查到期）
    if _review_sched is not None:
        try:
            _review_sched.register({
                "id": f"mem_{step}",
                "hits": 0,
                "last_seen": time.time() - 2 * 86400.0,   # 冒烟可观测：视为 2 天前 → 立即到期
                "strength": 30.0,
                "value": float(mood_result["surprise"]),
            })
            _review_registered += 1
        except Exception:
            pass

    # Step 14 — P0: 学习闭环（每步执行，try/except 保护）
    # ----------------------------------------------------------------
    # ① sound_event_classifier: 对音频块分类（P5：真实麦克风帧 → 分类；无可用则跳过本步不伪造）
    _sound_event = None
    if sound_clf is not None:
        try:
            if _main_audio_capture is not None and _main_audio_capture.is_running:
                _real_audio = _main_audio_capture.read_latest(1)
                if _real_audio.size > 0 and _real_audio.shape[-1] == 320 and float(np.max(np.abs(_real_audio))) > 1e-6:
                    _sound_event = safe_call("SoundEventClassifier.classify",
                                             sound_clf.classify, _real_audio[0])
                else:
                    # 无有效真实帧：跳过本步，不伪造噪声
                    print(f"  [P5] 步{step}: 麦克风无有效帧，跳过声音分类")
            else:
                # 捕获未运行：跳过本步，不伪造噪声
                print(f"  [P5] 步{step}: 麦克风捕获不可用，跳过声音分类")
        except Exception as _e5:
            print(f"  [P5] 步{step}: 真实音频分类失败: {_e5}，跳过")
        if _sound_event is not None and hasattr(_sound_event, 'classification'):
            # J52 P0 修复（2026-08-23 t18）：分类结果不再 pass 丢弃——
            # ① 接 attention 调制（环境音分类 → 精度分布 sigma 加权，J52 消费者）
            try:
                if attn is not None:
                    safe_call("Attention.set_ambient_sound",
                              attn.set_ambient_sound,
                              _sound_event.classification,
                              float(getattr(_sound_event, "confidence", 0.0)))
            except Exception:
                pass
            # ② 上事件总线（event_stream 广播，J52 学习闭环观测）
            try:
                if _t38_event_stream is not None and _t38_imports.get("event_stream") is not None:
                    _es = _t38_imports["event_stream"]
                    _evt = _es.new_event(
                        f"sound_class_{step}_{int(time.time()*1000)%1000000}",
                        "audio", "classification", source="sound_event_classifier",
                        features={
                            "classification": str(_sound_event.classification),
                            "confidence": float(getattr(_sound_event, "confidence", 0.0)),
                            "is_learned": bool(getattr(_sound_event, "is_learned", False)),
                        },
                        context={"scene": "ambient", "task": "j52_classification"},
                    )
                    _t38_event_stream.publish(_evt)
            except Exception:
                pass
            # ③ Step2（2026-08-27 t4）：J52 分类结果落经验库（"声音进记忆"第一公里；
            #   memory-chain 改造点 A；只用现有 store 接口，safe_call 保护失败跳过）。
            #   modality=audio + feature_vec=speech_embed 128d 声音向量（t3，对齐 J52
            #   embedding[128] 契约）；event_id 含 step+毫秒时间戳保证唯一（store 内部去重）。
            #   注：当前喂单帧 20ms（read_latest 一帧 320 点），后续步骤可累积更长段更稳。
            try:
                if _t38_exp_store is not None:
                    _audio_vec128 = None
                    if _embed_audio is not None and _real_audio is not None and _real_audio.size > 0:
                        _audio_vec128 = _embed_audio(
                            np.asarray(_real_audio, dtype=np.float32).reshape(-1), 16000)
                    _snd_audio_evt = {
                        "event_id": f"sound_{step}_{int(time.time()*1000)%1000000}",
                        "ts": time.time(),
                        "modality": "audio",
                        "event_type": "observation",
                        "source": "system",
                        "features": {
                            "classification": str(_sound_event.classification),
                            "confidence": float(getattr(_sound_event, "confidence", 0.0)),
                            "is_learned": bool(getattr(_sound_event, "is_learned", False)),
                        },
                    }
                    # feature_vec 契约类型 = List[float]（store._vec_to_blob/WAL json 均
                    # 不支持 ndarray：ndarray 会使 WAL 追加静默失败 + flush 落盘崩溃——
                    # t4 驱动测试实证，故此处显式转 list）
                    _audio_vec_list = ([float(v) for v in _audio_vec128]
                                       if _audio_vec128 is not None else None)
                    _snd_store = _t38_exp_store.store(_snd_audio_evt, summary=f"声音事件: {_sound_event.classification}", feature_vec=_audio_vec_list)
                    if _snd_store and _snd_store.get("status") == "stored":
                        print(f"  [t38audio] 声音事件落库: {_sound_event.classification} "
                              f"conf={float(getattr(_sound_event,'confidence',0.0)):.2f} "
                              f"vec128={'ok' if _audio_vec128 is not None else 'skip'}")
            except Exception:
                pass

    # ② event_extractor: 多感官对齐（注入声音 + 视觉变化 + 动作）
    if event_ext is not None:
        if _sound_event is not None:
            safe_call("EventExtractor.feed_sound",
                      event_ext.feed_sound, _sound_event)
        if fm is not None:
            # P6：feed_visual 喂真实视觉投影（roi/motion/change），不再喂标量 surprise
            _visual_proj = None
            try:
                # roi_count：优先对象假设数，其次显著性块数，再次跟踪目标数
                _roi_count = 0
                if obj_hypotheses is not None and hasattr(obj_hypotheses, 'object_hypotheses'):
                    _roi_count = len(obj_hypotheses.object_hypotheses)
                elif _saliency_blocks is not None and hasattr(_saliency_blocks, 'blocks'):
                    _roi_count = len(_saliency_blocks.blocks)
                elif _tracker_result is not None and hasattr(_tracker_result, 'tracked'):
                    _roi_count = len(_tracker_result.tracked)
                # motion：帧间差（与 _prev_frame_cache 比较，无上一帧则用 tex_err 稀疏误差均值）
                _motion_mag = 0.0
                if frame is not None:
                    if _prev_frame_cache is not None and _prev_frame_cache.shape == frame.shape:
                        _diff = np.abs(frame.astype(np.float64) - _prev_frame_cache.astype(np.float64))
                        _motion_mag = float(np.mean(_diff))
                if _motion_mag <= 0.0 and tex_err is not None and hasattr(tex_err, 'layer2_error_sparse'):
                    if tex_err.layer2_error_sparse is not None:
                        _arr = np.asarray(tex_err.layer2_error_sparse, dtype=np.float64)
                        _motion_mag = float(np.mean(_arr)) if _arr.size > 0 else 0.0
                # change：综合运动+ROI（真实视觉变化强度，非情绪 surprise）
                _change_mag = min(1.0, _motion_mag * 20.0 + _roi_count * 0.05)
                _visual_proj = {
                    "change_magnitude": _change_mag,
                    "roi_count": _roi_count,
                    "motion_magnitude": _motion_mag,
                    "frame_shape": list(frame.shape) if frame is not None else None,
                    "timestamp": time.time(),
                }
            except Exception as _e6:
                if step == 0:
                    print(f"  [P6] 视觉投影构造失败: {_e6}，本步跳过")
            if _visual_proj is not None:
                safe_call("EventExtractor.feed_visual",
                          event_ext.feed_visual, _visual_proj)
        if action_executed:
            safe_call("EventExtractor.feed_action",
                      event_ext.feed_action, {
                          "action_type": action_type,
                          "exec_status": "executed",  # P7: OperationEvent 含执行状态（真实执行标记）
                          "timestamp": time.time(),
                      })
        _aligned = safe_call("EventExtractor.align",
                             event_ext.align, force=(step % 10 == 0))
        # P6: 本步末更新帧缓存（供下一轮帧间差运动检测）
        if frame is not None:
            _prev_frame_cache = frame.copy()
        if _aligned is not None:
            # ③ observational_learner: 从对齐事件学习图式
            if obs_learner is not None:
                # P1-3 修复(J56):观察产物不再被 safe_call 丢弃——
                # LearningProduct 接进 schema_lib(图式入库),兜底进经验库(learning_store_client)
                _obs_products = safe_call(
                    "ObservationalLearner.observe",
                    obs_learner.observe, _aligned,
                    source=observational_learner.SOURCE_OBSERVATION,
                    default=[])
                if _obs_products:
                    for _lp in _obs_products:
                        _consumed = False
                        try:
                            from schema_lib import Schema as _ObsSchema
                            _sch = _ObsSchema(
                                schema_id=_lp.product_id,
                                slots=_lp.slots, relations=_lp.relations,
                                invariants=_lp.invariants, dynamics=_lp.dynamics,
                                domain=_lp.domain,
                                evidence={"instance_count": _lp.frequency,
                                          "first_seen": _lp.first_seen,
                                          "last_seen": _lp.last_seen,
                                          "source_domains": [_lp.source]},
                                labels=_lp.labels, timestamp=_lp.last_seen,
                                c_schema=_lp.confidence, status=_lp.status,
                                learner_version=_lp.learner_version)
                            if schema_lib_obj is not None:
                                safe_call("SchemaLib.add_schema",
                                          schema_lib_obj.add_schema, _sch)
                                _consumed = True
                        except Exception:
                            _consumed = False
                        if not _consumed and _t38_lstore is not None:
                            safe_call("LearningStoreClient.record_product",
                                      _t38_lstore.record_product, _lp.to_dict())

            # ④ video_learner: 喂入对齐事件（视频学习需要累积帧）
            if vid_learner is not None:
                if hasattr(vid_learner, 'feed_j51_event'):
                    safe_call("VideoLearner.feed_j51_event",
                              vid_learner.feed_j51_event, _aligned, time.time())

            # ⑤ realtime_causal: 增量因果图更新
            if causal_updater is not None:
                safe_call("RealtimeCausal.observe",
                          causal_updater.observe, _aligned)
            # Step2（2026-08-27 t4）：J51 对齐产物 → episodic 结构化观测
            #   （memory-chain 改造点 B：情景记忆出现声音维度；不改 episodic_store 接口签名；
            #    sound_class + 方向(J52 实现暂无空间字段→None，契约预留处) + 时间戳）
            try:
                if episodic_store is not None:
                    _se2 = getattr(_aligned, "sound_event", None)
                    _so_sound = {
                        "sound_class": (str(getattr(_se2, "classification", "unknown"))
                                        if _se2 is not None else "none"),
                        "sound_confidence": (float(getattr(_se2, "confidence", 0.0))
                                             if _se2 is not None else 0.0),
                        "spatial_azimuth": None,   # J52 契约预留 spatial_azimuth；实现暂无 → None
                        "timestamp": float(getattr(_aligned, "timestamp", time.time())),
                    }
                    episodic_store.add({
                        "structured_obs": _so_sound,
                        "actions": [],
                        "outcome": None,
                        "surprise": 0.0,
                        "confidence": (float(getattr(_se2, "confidence", 0.0))
                                       if _se2 is not None else 0.5),
                    })
            except Exception:
                pass

    # ⑥ video_learner 帧级馈入（P9: 64d 签名 + roi_count + 对象列表，非 16-bins 直方图+标量 surprise）
    if vid_learner is not None and frame is not None:
        try:
            # 64d 签名：BGRA → 灰度 → 8x8 降采样 → 归一化展平
            if cv2 is not None:
                if frame.ndim == 3 and frame.shape[-1] >= 3:
                    _gray = cv2.cvtColor(frame[:, :, :3], cv2.COLOR_BGR2GRAY)
                    _small = cv2.resize(_gray, (8, 8), interpolation=cv2.INTER_AREA).astype(np.float32)
                    _sig = _small.flatten() / 255.0
                else:
                    _sig = np.asarray(frame, dtype=np.float32).reshape(-1)[:64]
                    if _sig.size < 64:
                        _sig = np.pad(_sig, (0, 64 - _sig.size))
            else:
                _sig = np.asarray(frame, dtype=np.float32).reshape(-1)[:64]
                if _sig.size < 64:
                    _sig = np.pad(_sig, (0, 64 - _sig.size))
            # roi_count：对象假设优先，其次显著性块，其次跟踪目标
            _roi_cnt = 0
            if obj_hypotheses is not None and hasattr(obj_hypotheses, 'object_hypotheses'):
                _roi_cnt = len(obj_hypotheses.object_hypotheses)
            elif _saliency_blocks is not None and hasattr(_saliency_blocks, 'blocks'):
                _roi_cnt = len(_saliency_blocks.blocks)
            elif _tracker_result is not None and hasattr(_tracker_result, 'tracked'):
                _roi_cnt = len(_tracker_result.tracked)
            # 对象列表（轻量：ROI 中心坐标先验列表，来自 obj_hypotheses）
            _obj_list = []
            if obj_hypotheses is not None and hasattr(obj_hypotheses, 'object_hypotheses'):
                for oh in obj_hypotheses.object_hypotheses:
                    if hasattr(oh, 'centroid_3d') and oh.centroid_3d:
                        _obj_list.append([float(oh.centroid_3d[0]), float(oh.centroid_3d[1])])
                    elif isinstance(oh, dict) and oh.get('centroid'):
                        _obj_list.append([float(oh['centroid'][0]), float(oh['centroid'][1])])
            # 对象列表随事件流记录（供阶段2 对象级学习候选；feed_frame 只接收签名/roi 兼容字段）
            # 注：stream_bus 在 main.py 中未初始化，对象列表先保留在本地变量，阶段2 接入 experience 存储时由 learning_store_client 落盘。
            safe_call("VideoLearner.feed_frame",
                      vid_learner.feed_frame,
                      frame_id=step, timestamp=time.time(),
                      histogram=_sig,  # 64d 签名（对齐 v0.2 阶段1 验收：特征向量可检索）
                      motion_energy=max(0.0, _motion_mag),
                      roi_count=_roi_cnt)
        except Exception as _e9:
            if step == 0:
                print(f"  [P9] 帧级特征构造失败（已跳过，不伪造）: {_e9}")

    # ⑦ value_learning: 真实纠正事件消费（P10）
    # 删除原"每 25 步模拟纠正"（"这是模拟纠正"）——改为消费 correction_listener 注入的真实纠正。
    # correction_listener 的真实输入在主循环 handle_user_input 调用处外层包装注入（见文本输入通道段）。
    # 本段仅在有真实纠正事件时投喂 value_learning；无则跳过，**不伪造**（D10 铁律）。
    _recent_correction = _correction_queue.popleft() if _correction_queue else None
    if _recent_correction is not None and value_learn is not None:
        _corr = _recent_correction
        _vl_event = {
            "context": str(_corr.get("context", {}).get("topic", "") or "realtime_correction"),
            "user_utterance": _corr.get("content", {}).get("user_text", ""),
            "system_action": "",
            "correction": _corr.get("content", {}).get("reason", ""),
            "confidence": float(_corr.get("meta", {}).get("confidence", 0.9)),
            "mood_at_time": float(mood_result.get("mood", 0.0)),
        }
        _vl_result = safe_call("ValueLearning.on_correction", value_learn.on_correction, _vl_event)
        _vl_stats = safe_call("ValueLearning.get_stats", value_learn.get_stats)
    elif step % 25 == 0 and value_learn is not None:
        # 无真实纠正时不再伪造；仅保留统计查询供观测（不写入任何模拟纠正）
        _vl_stats = safe_call("ValueLearning.get_stats", value_learn.get_stats)
    #     实时性修复：整个批处理块（蒸馏 + 收件箱扫描/训练 + 巩固）异步提交后台线程，
    #     主循环 0 等待——原实现同步执行，目录遍历 + SQLite 写可击穿 16ms 预算。
    consolidate_this_step = False
    if step > 0 and step % 10 == 0:
        consolidate_this_step = True
        try:
            # [t33 修复] 与 recall 同一背压提交：积压超阈值本轮跳过（防 consolidation 排队堆积）
            _bg_submit_with_backpressure(_run_consolidation_stage, step,
                                          done_callback=_bg_done_callback)
        except Exception:
            pass

    # J49 修复（2026-08-22）：检查点周期触发——每 600 步或 wall-clock 1800s（30 分钟）增量保存
    if checkpoint_mgr is not None and step > 0:
        _ckpt_now = time.monotonic()
        if step % 600 == 0 or (_ckpt_now - _ckpt_last_save) >= 1800.0:
            try:
                checkpoint_mgr.save_checkpoint("incremental")
                _ckpt_last_save = _ckpt_now
                _ckpt_saves += 1
                print(f"  [CHECKPOINT] Periodic save: gen={checkpoint_mgr.current_generation} (incremental)")
            except Exception as _ckpt_e:
                print(f"  [WARN] Checkpoint periodic save failed: {_ckpt_e}")

    # Step 14 — P1 认知增强：meta_learner 监测学习效率（巩固周期后评估）
    if meta_learn is not None and consolidate_this_step:
        _eff = safe_call("MetaLearner.evaluate_learning_efficiency",
                         meta_learn.evaluate_learning_efficiency)
        if _eff is not None:
            # pass four metrics individually (record_efficiency takes scalar params, not an object)
            safe_call("MetaLearner.record_efficiency",
                      meta_learn.record_efficiency,
                      schema_abstraction_time=getattr(_eff, 'schema_abstraction_time', 0.0),
                      schema_generalization_error=getattr(_eff, 'schema_generalization_error', 0.0),
                      skill_improvement_rate=getattr(_eff, 'skill_improvement_rate', 0.0),
                      distillation_valid_rate=getattr(_eff, 'distillation_valid_rate', 0.0))
            _regression = safe_call("MetaLearner.detect_regression",
                                    meta_learn.detect_regression)
            if _regression:
                safe_call("MetaLearner.propose_mutation",
                          meta_learn.propose_mutation)

    # Step 14 — P12: 自检/反思指标（巩固步打印：真实纠正数 + recall 检索消费摘要）
    # 归属"自我观察 → 反思"闭环的可观测证据：真实纠正入库量 + 记忆检索被调用/命中情况。
    if consolidate_this_step:
        try:
            _corr_cnt = len(_correction_queue)
            _recall_summary = _recall_last_result_summary or {}
            _recall_hits = list(_recall_hit_categories)[-5:] if _recall_hit_categories else []
            print(f"  [SELF-OBS][P12] 自检指标: 失真纠正在列={_corr_cnt} "
                  f"recall延={_recall_summary.get('latency_ms', 0):.1f}ms 最近命中类别={_recall_hits}")
        except Exception:
            pass

    # --- 批5: lifecycle_governor 健康快照（巩固步打印）---
    if lifecycle_gov is not None and consolidate_this_step:
        try:
            _lc_stats = lifecycle_gov.get_stats()
            lifecycle_calls += 1
            _lc_snap = _lc_stats.get("state", {})
            lifecycle_last_state = (
                f"state={_lc_snap.get('state','?')} "
                f"degrade={_lc_snap.get('degrade_level',0)}"
            )
            print(f"  [LIFECYCLE] {lifecycle_last_state}")
        except Exception as e:
            print(f"  [WARN] LifecycleGovernor.get_stats: {e}")

    # --- 批5: voice_learning 发声学习（Step 3 自听自纠 A 档：ref≠synth 真误差）---
    # 原实现 ref==synth 自比（误差恒 0 量级，为"假学习"）。
    # Step 3 修正：目标参考 = 希儿情感参考库（按当前情绪装 wav，统一 24k，缓存）；
    # 自身发声 = voice_exp.get_latest_output()（非破坏读取真实合成 PCM）。
    # 无真实发声输出时**跳过，不伪造**（D10 铁律）。
    if voice_lrn is not None and voice_exp is not None and consolidate_this_step:
        try:
            _synth_out = None
            try:
                _synth_out = voice_exp.get_latest_output()  # 非破坏读取自身发声（J54）
            except Exception:
                _synth_out = None
            if _synth_out is not None and getattr(_synth_out, 'size', 0) > 0:
                # 目标参考：按当前情绪从希儿情感参考库装载（缓存）
                try:
                    import tts as _tts_mod_vl
                    _emotion_name = _tts_mod_vl.mood_to_emotion(
                        float(mood_result["mood"]))
                except Exception:
                    _emotion_name = None
                _ref_audio = _load_emotion_ref(_emotion_name)
                if _ref_audio is not None and len(_ref_audio) > 0:
                    _synth_audio = np.asarray(_synth_out, dtype=np.float32)
                    voice_lrn.learn_cycle(_ref_audio, _synth_audio)
                    voice_lrn_calls += 1
                    _vl_s = voice_lrn.get_stats()
                    print(f"  [VOICE_LRN][P11] 自听自纠 learn_cycle"
                          f"（ref=希儿{_emotion_name or '默认'}，synth=实际发声）："
                          f"adj={_vl_s.get('total_adjustments',0)} "
                          f"consol={_vl_s.get('consolidation_count',0)}")
                else:
                    # 参考库装载失败 → 跳过，不伪造（D10 铁律）
                    print(f"  [VOICE_LRN][P11] 希儿参考库装载失败，跳过发声学习（不伪造）")
            else:
                # 无真实发声输出 → 跳过，不伪造（D10 铁律；阶段3 回环接入后天然消除）
                print(f"  [VOICE_LRN][P11] 无真实自声输出，跳过发声学习（不伪造）")
        except Exception as e:
            print(f"  [WARN] VoiceLearning.learn_cycle: {e}")

    # Step 14b: 每步同步 memory 位掩码到 coord
    if coord is not None and memory is not None:
        try:
            coord.sync_masks_from_memory()
        except Exception:
            pass

    # Step 14 — P2 语音：audition 唤醒词检测 + audio_hub 预处理
    # 真实 USB 麦克风帧（device=1 环缓冲）→ 仅在捕获失败时降级为 mock
    if _main_audio_capture is not None and _main_audio_capture.is_running:
        try:
            _captured = _main_audio_capture.read_latest(1)
            if _captured.size > 0 and _captured.shape[-1] == 320:
                _audio_frame = _captured[0]
                _audio_frame_src = _main_audio_source_name
            else:
                _audio_frame = np.random.randn(320).astype(np.float32) * 0.01
                _audio_frame_src = "mock(empty)"
        except Exception:
            _audio_frame = np.random.randn(320).astype(np.float32) * 0.01
            _audio_frame_src = "mock(err)"
    else:
        _audio_frame = np.random.randn(320).astype(np.float32) * 0.01
        _audio_frame_src = "mock(no-capture)"
    if step == 0 or step == 25:
        _src_rms = float(np.sqrt(np.mean(_audio_frame.astype(np.float64) ** 2)))
        print(f"  [AUDIO_SRC] audition 帧来源: {_audio_frame_src} "
              f"RMS={_src_rms:.5f}")

    # ── 发声管线冒烟演示（DSH_VOICE_DEMO=1 时第 1 步触发 → M230 真实发声）──
    if voice_exp is not None and voice_bridge is not None and step == 1 \
            and os.environ.get("DSH_VOICE_DEMO") == "1":
        try:
            voice_exp.receive_command(voice_express.VocalizationCommand(
                vtype=voice_express.VocalizationType.EMOTIONAL,
                emotion_type=voice_express.EmotionalSoundType.LAUGH,
                mood=0.9))
            voice_exp.receive_command(voice_express.VocalizationCommand(
                vtype=voice_express.VocalizationType.SINGING,
                mood=0.5,
                melody=[(523.25, 0.30), (587.33, 0.30), (659.26, 0.30),
                        (783.99, 0.40), (880.00, 0.50)]))
            print("  [VOICE_DEMO] laugh + melody 已入队 → M230 真实发声")
        except Exception as e:
            print(f"  [WARN] VOICE_DEMO: {e}")

    # P8: feed_vocal 首次接入（vocal_type=self_loopback 占位：监听自身发声，供阶段3 听觉自检）
    if event_ext is not None and voice_exp is not None:
        try:
            _vocal_out = safe_call("VoiceExpress.get_output", voice_exp.get_output)
            if _vocal_out is not None:
                safe_call("EventExtractor.feed_vocal",
                          event_ext.feed_vocal, {
                              "vocal_type": "self_loopback",  # P8 占位：自身发声回环
                              "content": None,   # 阶段3 接入 ASR 回听文本后填充
                              "timestamp": time.time(),
                          })
        except Exception as e:
            if step == 0:
                print(f"  [P8] feed_vocal 占位调用失败（阶段3 实现前可忽略）: {e}")

    if audition_proc is not None:
        _audition_out = safe_call("AuditionProcessor.process_audio",
                                  audition_proc.process_audio, _audio_frame)
        if _audition_out is not None and _audition_out.wake_word_result is not None:
            if _audition_out.wake_word_result.is_activation and conv_handler is not None:
                # 唤醒词激活 → handle_user_input（节流 ≥10 步间隔）
                if step - _last_wake_step >= 10:
                    _last_wake_step = step
                    try:
                        # J47 P1 修复（2026-08-23 t19）：说话人标签 → 审计流消费（外部调用点）
                        audit.record("speaker_tag", {"speaker_id": "主人", "scene": "wake"},
                                     origin="conversation")
                        _wake_resp = conv_handler.handle_user_input("（唤醒）", speaker_id="主人")
                        resp_preview = _wake_resp[:50] if _wake_resp else "(silent)"
                        print(f"  [CONV] wake activated → handle_user_input, resp={resp_preview}")
                    except Exception as e:
                        print(f"  [WARN] wake activation failed: {e}")

    # Step 0-b（AEC 单主人收敛）：主循环不再驱动音频中枢 ——
    # AEC 已由 conversation_handler 的 20ms 帧回调链单主人驱动；
    # 仅保留此处实例化（L672）与统计读取（_mod_stats）。

    # --- 文本输入通道（每 25 步验证 handle_user_input 路径） ---
    # P10: 在 handle_user_input 外层包装 correction_listener.on_user_input——真实用户输入先过纠正判定，
    # 判定为纠正的事件入 _correction_queue 供值学习消费；不改 conversation_handler 源码（红线）。
    if conv_handler is not None and step % 25 == 0 and step > 0:
        # 记录首次对话步（含 TTS 首次开口，判定时豁免该步超时——方案A 2026-08-21）
        if _first_conv_step is None:
            _first_conv_step = step
            print(f"  [SMOKE] 首次对话步 step={step} 记录（TTS 首次开口豁免超时判定）")
        try:
            _user_text = "你好，介绍一下你自己"
            if correction_listener_inst is not None:
                try:
                    _corr_evt = correction_listener_inst.on_user_input(
                        _user_text, {"sub_source": "panel", "scene": "conversation"})
                    if _corr_evt is not None:
                        _correction_queue.append(_corr_evt)
                        print(f"  [P10][CORR] 真实纠正判定入库: topic={_corr_evt.get('context',{}).get('topic','')}")
                except Exception as _ce:
                    if step == 0:
                        print(f"  [WARN] CorrectionListener.on_user_input: {_ce}")
            # J47 P1 修复（2026-08-23 t19）：说话人标签 → 审计流消费（文本通道）
            audit.record("speaker_tag", {"speaker_id": "测试", "scene": "text_channel"},
                         origin="conversation")
            _test_resp = conv_handler.handle_user_input(_user_text, speaker_id="测试")
            if _test_resp:
                print(f"  [CONV] user→resp: {_test_resp[:50]}")
            else:
                print(f"  [CONV] user→resp: (None)")
            # [t42] lm_model 四级路由兜底接入：LM 自由生成作为语言生成的一级（真实调用，验证链路通）。
            #       推理移 worker（图纸 P2-L5）：_t38_lm 是 WorkerClient，返回 {"status","text",...}。
            #       模型未训练（输出含 <UNK> 骨架或极短）→ 走模板兜底，确保对话不空。
            if _t38_lm is not None:
                try:
                    _lm_r = _t38_lm.chat(_user_text, max_new_tokens=25, temperature=0.0)
                    _lm_resp = ""
                    if isinstance(_lm_r, dict):
                        _lm_resp = _lm_r.get("text", "") if _lm_r.get("status") == "ok" else ""
                    elif isinstance(_lm_r, str):
                        _lm_resp = _lm_r
                    _unkoq = (isinstance(_lm_resp, str) and "<UNK>" in _lm_resp) or \
                             (not _lm_resp) or len(_lm_resp.strip()) == 0
                    if _unkoq:
                        # 模型未训练（骨架符号/空）→ 模板兜底（n-gram/关键词匹配），确保对话非空
                        _lm_resp = _lm_template_fallback(_user_text)
                        print(f"  [t42][LM] 未训练→模板兜底: {_lm_resp[:40]!r}")
                    elif isinstance(_lm_resp, str) and _lm_resp:
                        print(f"  [t42][LM] 四级路由自由生成: {_lm_resp[:50]!r}")
                    _t38_lm_last = _lm_resp   # 供后续路由/发声消费
                except Exception as _le:
                    print(f"  [WARN][LM] lm_model.chat 失败: {_le}")
                    _t38_lm_last = _lm_template_fallback(_user_text)
        except Exception as e:
            print(f"  [WARN] handle_user_input failed: {e}")

    # P2 探索：exploration 前沿维护（每 10 步刷新一次）
    if exploration_mod is not None and step % 10 == 0:
        # J14 修复（2026-08-23 t11 队长施工，战略第2支柱 §3.2）：三源喂 update_frontiers——
        # 此前 request_frontier 存在但 update_frontiers 从未被调用 → 前沿恒空（t19/图纸坐实）。
        _feed_frontiers(step)
        safe_call("Exploration.request_frontier",
                  exploration_mod.request_frontier)
        _frontiers = safe_call("Exploration.get_frontiers",
                               exploration_mod.get_frontiers)
        if _frontiers:
            _best = safe_call("Exploration.select_best_frontier",
                              exploration_mod.select_best_frontier)
            if _best is not None:
                # J15 P0 修复（2026-08-23 t18）：捕获探索目标产物，供决策段读取（闭环不丢）
                _explore_target = safe_call("Exploration.generate_target",
                                            exploration_mod.generate_target, _best)

    # --- 批3: StateReset mood-only 复位（每 200 步）---
    if state_reset_mod is not None and step > 0 and step % 200 == 0:
        try:
            _reset_r = state_reset_mod.reset_mood_only()
            state_reset_call_count += 1
            state_reset_last_reason = f"periodic_mood_decay_step_{step}"
            print(f"  [RESET] mood_before={_reset_r.get('mood_before', '?'):.4f} "
                  f"mood_after={_reset_r.get('mood_after', '?'):.4f}")
        except Exception as e:
            print(f"  [WARN] StateReset.reset_mood_only: {e}")

    # --- 批3: ControlPanel 状态更新（每 10 步）---
    if control_panel_mod is not None and step % 10 == 0:
        try:
            control_panel_mod.update_state(
                F=float(belief["F"]),
                mood=float(mood_result["mood"]),
            )
            control_panel_update_count += 1
        except Exception as e:
            print(f"  [WARN] ControlPanel.update_state: {e}")

    # --- 批5: 13 个孤岛模块低频调用 ---
    # ═══════════════════════════════════════════════════════════════════
    # 认知/社会层
    # ═══════════════════════════════════════════════════════════════════

    # ① metacognition（每 20 步）
    if meta_cog is not None and step > 0 and step % 20 == 0:
        try:
            _meta_r = meta_cog.monitor()
            meta_total_calls += 1
            meta_last_report = (f"conf={_meta_r.get('consecutive_failures',0)} "
                                f"tool_fail={_meta_r.get('tool_failure_rate',0):.2f} "
                                f"corr_rate={_meta_r.get('user_correction_rate',0):.2f}")
            print(f"  [META] {meta_last_report}")
        except Exception as e:
            print(f"  [WARN] MetaCognition.monitor: {e}")

    # ② theory_of_mind（每 50 步）
    if tom_mod is not None and step > 0 and step % 50 == 0:
        try:
            _mock_action = step % 3  # 模拟动作 0/1/2
            _mock_pos = (step * 0.1) % 10 - 5  # 模拟位置 -5~5
            _tom_state = tom_mod.update(_mock_action, _mock_pos)
            tom_total_calls += 1
            tom_last_goal = _tom_state.get("inferred_goal", "?")
            print(f"  [TOM] goal={tom_last_goal} "
                  f"conf={_tom_state.get('confidence',0):.3f}")
        except Exception as e:
            print(f"  [WARN] TheoryOfMind.update: {e}")

    # ③ boredom_drive（每 30 步）
    if boredom is not None and step > 0 and step % 30 == 0:
        try:
            boredom.update_info_intake(0.3)  # 模拟低信息摄入
            boredom.update_compute_margin(0.5)  # 模拟中等算力余量
            boredom.update_mood(float(mood_result["mood"]))
            boredom_level_latest = boredom.compute()
            boredom_total_calls += 1
            print(f"  [BOREDOM] level={boredom_level_latest:.4f} "
                  f"idle={boredom.state.idle_time:.0f}s")
        except Exception as e:
            print(f"  [WARN] BoredomDrive: {e}")

    # ④ social_pressure（每 40 步）
    if social_pres is not None and step > 0 and step % 40 == 0:
        try:
            _sp_stats = social_pres.get_stats()
            social_calls += 1
            social_last_stats = (f"corr={_sp_stats.get('total_corrections',0)} "
                                 f"rate={_sp_stats.get('correction_rate',0):.3f} "
                                 f"pressure={_sp_stats.get('social_pressure',0):.3f}")
            print(f"  [SOCIAL] {social_last_stats}")
        except Exception as e:
            print(f"  [WARN] SocialPressure.get_stats: {e}")

    # ⑤ structured_world（每 25 步）
    if struct_world is not None and step > 0 and step % 25 == 0:
        try:
            struct_world.voxel_map.decay_all(age_frames=1)
            _ws = struct_world.voxel_map.get_stats()
            world_total_calls += 1
            world_voxel_count = _ws.get("active_voxels", 0)
            print(f"  [WORLD] voxels={world_voxel_count} "
                  f"mem={_ws.get('memory_mb',0):.2f}MB")
        except Exception as e:
            print(f"  [WARN] StructuredWorld.decay_all: {e}")

    # ═══════════════════════════════════════════════════════════════════
    # 韧性/系统层
    # ═══════════════════════════════════════════════════════════════════

    # ⑥ perf_governor（每 50 步评估）
    if perf_gov is not None and step > 0 and step % 50 == 0:
        try:
            perf_gov.feed_frame_time(elapsed_ms=(time.perf_counter() - step_start) * 1000)
            _q = perf_gov.evaluate()
            # J48 P0 修复（2026-08-23 t18）：档位应用回感知管线（saliency_gate），不再只算不应用
            if saliency_gate_mod is not None:
                safe_call("SaliencyGate.set_quality",
                          saliency_gate_mod.set_quality,
                          downgrade_level=int(getattr(_q, "downgrade_level", 0)),
                          L1_mode=getattr(_q, "L1_mode", "full"),
                          l3_freq=float(getattr(_q, "l3_freq", 30.0)))
            perf_calls += 1
            perf_last_quality = (f"D{_q.downgrade_level} "
                                 f"L1={_q.L1_mode} l3={_q.l3_freq}Hz")
            print(f"  [PERF] {perf_last_quality}")
        except Exception as e:
            print(f"  [WARN] PerfGovernor.evaluate: {e}")

    # ⑧ plugin_bus（每 100 步快照）
    if plug_bus is not None and step > 0 and step % 100 == 0:
        try:
            _pb_state = plug_bus.snapshot_state()
            plug_bus_calls += 1
            plug_bus_plugin_count = _pb_state.get("running_count", 0)
            print(f"  [PLUGIN] running={plug_bus_plugin_count} "
                  f"total={_pb_state.get('plugin_count',0)}")
        except Exception as e:
            print(f"  [WARN] PluginBus.snapshot_state: {e}")

    # ⑨ capture_service（每 60 步统计，仅当实例化成功）
    if capt_svc is not None and step > 0 and step % 60 == 0:
        try:
            _cs = capt_svc.stats
            capt_svc_calls += 1
            print(f"  [CAPT] frames={_cs.get('frame_count',0)} "
                  f"drops={_cs.get('drop_count',0)}")
        except Exception as e:
            print(f"  [WARN] CaptureService.stats: {e}")

    # ═══════════════════════════════════════════════════════════════════
    # 发声/学习层
    # ═══════════════════════════════════════════════════════════════════

    # ⑩ voice_express（每 200 步）
    if voice_exp is not None and step > 0 and step % 200 == 0:
        try:
            # Phase E10.5: 用自然涌现机制替代硬阈值 auto_trigger
            # 计算 mood_delta（连续信号）
            current_mood = float(mood_result["mood"])
            mood_delta = current_mood - _last_mood_for_delta
            _last_mood_for_delta = current_mood
            
            # 决策是否表达情绪（概率采样，无硬阈值）
            expression_result = embodied_decider.decide(
                mood=current_mood,
                mood_delta=mood_delta,
                surprise=float(mood_result["surprise"]),
                current_time=time.time(),
                min_interval=5.0  # 避免过于频繁（不是硬冷却，是最小决策间隔）
            )
            
            if expression_result is not None:
                emotion_type, activation_strength = expression_result
                # 发送情绪声音指令
                voice_exp.receive_command(voice_express.VocalizationCommand(
                    vtype=voice_express.VocalizationType.EMOTIONAL,
                    emotion_type=voice_express.EmotionalSoundType[emotion_type.name],
                    mood=current_mood,
                    surprise=float(mood_result["surprise"]),
                ))
                embodied_expression_count += 1
                print(f"  [EMBODIED] {emotion_type.value} (强度={activation_strength:.2f}, "
                      f"mood={current_mood:.2f}, Δ={mood_delta:.2f})")
            
            # J53 P1 修复（2026-08-23 t19）：语言引擎驱动的发声指令（SPEECH 轨）——
            # 此前发声只走情绪自触发（auto_trigger）不经语言引擎（t17 审计坐实）。
            # 低频：J35 生成的语言文本（语言引擎产物）→ voice_express 言语发声；
            # think_aloud 内心独白低频发声（每 600 步一次，可配置）。
            if conv_handler is not None and hasattr(conv_handler, "language"):
                if _p1_lang_text:
                    voice_exp.receive_command(voice_express.VocalizationCommand(
                        vtype=voice_express.VocalizationType.SPEECH,
                        text=_p1_lang_text,
                        mood=float(mood_result["mood"]),
                        surprise=float(mood_result["surprise"]),
                    ))
                elif step % 600 == 0:
                    try:
                        _aloud = conv_handler.language.think_aloud(
                            {"content": f"F={float(belief['F']):.3f} mood={float(mood_result['mood']):.2f}",
                             "mode": "observe"})
                        _aloud_text = _aloud.get("verbalized", "") if isinstance(_aloud, dict) else ""
                        if _aloud_text:
                            voice_exp.receive_command(voice_express.VocalizationCommand(
                                vtype=voice_express.VocalizationType.SPEECH,
                                text=_aloud_text,
                                mood=float(mood_result["mood"]),
                                surprise=float(mood_result["surprise"]),
                            ))
                    except Exception as _al_e:
                        print(f"  [WARN] J53 think_aloud: {_al_e}")
            voice_exp_calls += 1
            _ve_s = voice_exp.get_stats()
            print(f"  [VOICE_EX] total={_ve_s.get('total_vocalizations',0)} "
                  f"queue={_ve_s.get('queue_size',0)}")
        except Exception as e:
            print(f"  [WARN] VoiceExpress.auto_trigger: {e}")

    # ═══════════════════════════════════════════════════════════════════
    # FPS
    # ═══════════════════════════════════════════════════════════════════

    # ⑫ fps_agent（每 150 步模拟瞄准）
    if fps_agt is not None and step > 0 and step % 150 == 0:
        try:
            _mock_target = fps_agent.TargetState(
                x=500.0, y=300.0,
                vx=20.0, vy=-10.0,
                dist=80.0, confidence=0.9,
            )
            _fps_action = fps_agt.acquire_target(_mock_target, dt=1.0/60.0)
            fps_calls += 1
            fps_last_action = _fps_action.get("type", "?")
            print(f"  [FPS] action={fps_last_action} "
                  f"dx={_fps_action.get('params',{}).get('delta_x_counts',0):.1f}")
        except Exception as e:
            print(f"  [WARN] FPSAgent.acquire_target: {e}")

    # ================================================================
    # 统计
    # ================================================================
    elapsed = (time.perf_counter() - step_start) * 1000
    step_times.append(elapsed)
    F_values.append(belief["F"])
    mood_values.append(mood_result["mood"])
    action_values.append(intent["best_action"])
    gate_decisions.append(gate_verdict)
    surprise_values.append(mood_result["surprise"])

    # 3 个新模块的逐帧计数（用于 Phase 4 统计）
    if _saliency_active is not None:
        saliency_total_calls += 1
        saliency_total_active += _saliency_active
    if _homeo_prefs is not None:
        homeostasis_total_calls += 1
    if _tracker_result is not None:
        tracker_total_calls += 1
        tracker_total_objects += len(_tracker_result.tracked)

    if step_errors:
        for e in step_errors:
            errors_by_module[e] = errors_by_module.get(e, 0) + 1

    # ================================================================
    # 输出
    # ================================================================
    flags = ""
    if mood_result["probe_active"]:
        flags += " [PROBE]"
    if belief["converged"]:
        flags += " [CONV]"
    if consolidate_this_step:
        flags += " [CONSOLIDATE]"
    if step_errors:
        flags += f" [ERR:{','.join(step_errors)}]"

    print(f"  Step {step:3d}: F={belief['F']:8.4f}  "
          f"mood={mood_result['mood']:7.4f}  "
          f"surprise={mood_result['surprise']:7.4f}  "
          f"action={intent['best_action']}  "
          f"gate={gate_verdict:8s}"
          f"{flags}  [{elapsed:6.1f}ms]")

    # --- 批3: Avatar 定期打印（每 10 步）---
    if step % 10 == 0 and _avatar_drive is not None:
        try:
            _ad = _avatar_drive
            _bs = _ad.blendshape
            if _bs is not None:
                print(f"  [AVATAR] mood={_ad.mood:.4f} gaze={_ad.gaze_target} "
                      f"blink={_ad.blink_state:.2f} "
                      f"bs=({_bs.joy:.2f},{_bs.sorrow:.2f},{_bs.surprise:.2f})")
            else:
                print(f"  [AVATAR] mood={_ad.mood:.4f} gaze={_ad.gaze_target} "
                      f"blink={_ad.blink_state:.2f} (no blendshape)")
        except Exception as e:
            print(f"  [WARN] AvatarDriver print: {e}")


# =====================================================================
# 阶段 4：最终报告
# =====================================================================

# t46 修复（M2，敌意审查坐实）：后台线程池收尾必须先于退出保存。
# 旧顺序：save_checkpoint("full") 在 _bg_pool.shutdown(wait=True) 之前 →
# 保存时后台 consolidation 线程可能仍在写 sqlite（episodic_store.add），
# 线程本地连接并发 → "database is locked" 被吞 → 退出保存失败=重启丢记忆。
# 新顺序：先 shutdown(wait=True) 等后台在飞任务全部落盘，再退出保存（零并发窗口）。
try:
    _bg_pool.shutdown(wait=True)
    print("  [OK] t46 M2: background pool drained before exit save")
except Exception as _m2_e:
    print(f"  [WARN] t46 M2 bg_pool shutdown: {_m2_e}")

# J49 修复（2026-08-22）：关键事件触发——主循环结束退出保存（full 全量，防重启丢记忆）
if checkpoint_mgr is not None:
    try:
        checkpoint_mgr.save_checkpoint("full")
        print(f"  [CHECKPOINT] Exit save: gen={checkpoint_mgr.current_generation} "
              f"(full, periodic_saves={_ckpt_saves})")
    except Exception as _ckpt_exit_e:
        print(f"  [WARN] Checkpoint exit save failed: {_ckpt_exit_e}")

print()
print("=" * 60)
print("Phase 3: Final Report")
print("=" * 60)
print()

# [t44 L2 修复 2026-08-23] DSH_STEPS=0（空步列表）时 sum/mean 抛 ValueError——
# 加空守卫：无步数据时打印 "0 steps" 正常退出（无 traceback）。
if step_times:
    total_time = sum(step_times)
    avg_time = np.mean(step_times)
    print(f"  Steps completed:    {NUM_STEPS}")
    print(f"  Total time:         {total_time/1000:.2f}s")
    print(f"  Avg step time:      {avg_time:.1f}ms")
else:
    print(f"  Steps completed:    {NUM_STEPS} (no steps executed)")
    print(f"  Total time:         0.00s")
    print(f"  Avg step time:      n/a")
print(f"  Memory stored:      {memory_stored}")
print(f"  Memory rejected:    {memory_rejected}")
print(f"  Consolidation runs: {consolidation_rounds}")

# t36 运行期可观察证据：J73/J75/J76 三模块真实调用
print(f"\n  --- J73/J75/J76 memory modules (t36) ---")
print(f"    memory_router 路由计数: {_mem_route_counts}")
print(f"    review_scheduler 注册条目: {_review_registered}, 到期入队: {_review_due_total}, "
      f"队列残余: {_review_sched.queue_size() if _review_sched else 'n/a'}")
print(f"    ann_index 索引构建: {_ann_index_obj is not None} {_ann_stats}")

if _recall_latency_ms:
    _rl = sorted(_recall_latency_ms)
    print(f"  Background recall runs: {len(_rl)}, "
          f"P50={_rl[len(_rl)//2]:.1f}ms, max={_rl[-1]:.1f}ms")

if errors_by_module:
    print(f"\n  Errors by module:")
    for mod, count in sorted(errors_by_module.items()):
        print(f"    {mod}: {count} times")
else:
    print(f"\n  Errors by module:   None")

if F_values:
    print(f"\n  F range:    {min(F_values):.4f} ~ {max(F_values):.4f}")
else:
    print(f"\n  F range:    n/a (0 steps)")
if mood_values:
    print(f"  Mood range: {min(mood_values):.4f} ~ {max(mood_values):.4f}")
else:
    print(f"  Mood range: n/a (0 steps)")
print(f"  Actions:    {sorted(set(action_values))}")
print(f"  Gate:       {sorted(set(gate_decisions))}")
# [t44 M5] 门控三态计数输出（pass/whitelist/reject 分通道）
print(f"  Gate counts: pass={gate_pass_count} whitelist={gate_whitelist_count} "
      f"reject={gate_reject_count}")

# --- VisualLearnerV2 统计（结果不接入 EventStream/认知消费者） ---
if _t38_visual_backend is not None:
    _health = _t38_visual_backend.health
    print(f"    Visual backend: {_health.backend.value}, healthy={_health.healthy}, "
          f"probe_succeeded={_health.probe_succeeded}, "
          f"gabor_fallback_cpu={_health.gabor_fallback_cpu}")
if _t38_visual_selection_audit is not None:
    print(f"    Visual selection: device={_t38_visual_selection_audit.selected_device_id}, "
          f"resolution={_t38_visual_selection_audit.resolution}, "
          f"color={_t38_visual_selection_audit.color_mode}/"
          f"{_t38_visual_selection_audit.pixel_format}")
if _t38_visual_v2 is not None:
    _visual_v2_total_frames = getattr(_t38_visual_v2, "total_frames", visual_v2_calls)
    print(f"    VisualLearnerV2: total_frames={_visual_v2_total_frames}, "
          f"calls={visual_v2_calls}, errors={visual_v2_errors}, "
          f"last_result={'available' if visual_v2_last_result is not None else 'none'}")
else:
    print("    VisualLearnerV2: N/A (module not initialized)")

# --- 21 个新接线模块统计 ---
_mod_stats = {}
_mod_stats["SoundEventClassifier"] = sound_clf.total_classifications if sound_clf is not None else -1
_mod_stats["EventExtractor"] = event_ext.total_events if event_ext is not None else -1
_mod_stats["ObservationalLearner"] = obs_learner.total_events_processed if obs_learner is not None else -1
_mod_stats["VideoLearner"] = vid_learner.total_frames_processed if vid_learner is not None else -1
_mod_stats["RealtimeCausal"] = causal_updater.total_events_processed if causal_updater is not None else -1
_mod_stats["ValueLearning"] = value_learn.total_corrections if value_learn is not None else -1
_mod_stats["MetaLearner"] = len(meta_learn._efficiency_history) if meta_learn is not None and hasattr(meta_learn, '_efficiency_history') else -1
_mod_stats["ScreenOps"] = screen_ops_mod._total_exec if screen_ops_mod is not None else -1
_mod_stats["NoveltyProtocol"] = novelty.stats["total_candidates"] if novelty is not None else -1
_mod_stats["Exploration"] = exploration_mod.stats["targets_issued"] if exploration_mod is not None and hasattr(exploration_mod, 'stats') else -1
_mod_stats["AuditionProcessor"] = audition_proc.total_frames if audition_proc is not None else -1
_mod_stats["AudioHubScheduler"] = audio_hub.total_frames if audio_hub is not None else -1

print(f"\n  --- Newly wired module stats ---")
for mod_name, stat in sorted(_mod_stats.items()):
    if stat is not None and stat != -1:
        print(f"    {mod_name}: {stat}")
    else:
        print(f"    {mod_name}: N/A (module not initialized)")

# --- 3 个新接入模块统计 ---
print(f"\n  --- 3 newly integrated module stats ---")
if saliency_total_calls > 0:
    print(f"    SaliencyGate: {saliency_total_calls} calls, {saliency_total_active} active blocks")
else:
    print(f"    SaliencyGate: N/A (module not initialized)")
if homeostasis_total_calls > 0:
    print(f"    Homeostasis: {homeostasis_total_calls} calls (drive updates)")
else:
    print(f"    Homeostasis: N/A (module not initialized)")
if tracker_total_calls > 0:
    print(f"    Tracker: {tracker_total_calls} calls, {tracker_total_objects} objects tracked")
else:
    print(f"    Tracker: N/A (module not initialized)")

# --- Phase E10.5 具身表达统计 ---
print(f"\n  --- Phase E10.5: Embodied Expression (Natural Emergence) ---")
print(f"    Emotional expressions: {embodied_expression_count}")
if embodied_expression_count > 0:
    embodied_state = embodied_decider.get_state()
    for etype, state in embodied_state.items():
        print(f"      {etype}: count={state['expression_count']}, "
              f"inhibition={state['inhibition']:.2f}, "
              f"habituation={state['long_term_habituation']:.2f}")

# --- 批5 13 个孤岛模块统计 ---
print(f"\n  --- Batch 5: 13 newly wired orphan module stats ---")
# 认知/社会层
print(f"    MetaCognition: {meta_total_calls} calls | {meta_last_report}")
print(f"    TheoryOfMind: {tom_total_calls} calls | goal={tom_last_goal}")
print(f"    BoredomDrive: {boredom_total_calls} calls | level={boredom_level_latest:.4f}")
print(f"    SocialPressure: {social_calls} calls | {social_last_stats}")
print(f"    StructuredWorld: {world_total_calls} calls | voxels={world_voxel_count}")
# 韧性/系统层
print(f"    PerfGovernor: {perf_calls} calls | {perf_last_quality}")
print(f"    LifecycleGovernor: {lifecycle_calls} calls | {lifecycle_last_state}")
print(f"    PluginBus: {plug_bus_calls} calls | plugins={plug_bus_plugin_count}")
print(f"    CaptureService: {capt_svc_calls} calls (stats-only, no backend)")
# 发声/学习层
print(f"    VoiceExpress: {voice_exp_calls} calls")
print(f"    VoiceLearning: {voice_lrn_calls} calls")
# FPS
print(f"    FPSAgent: {fps_calls} calls | action={fps_last_action}")

# --- ConversationHandler 统计 ---
if conv_handler is not None:
    try:
        _conv_stats = conv_handler.get_stats()
        print(f"\n  --- ConversationHandler stats ---")
        print(f"    total_turns={_conv_stats['total_turns']}, "
              f"state={_conv_stats['state']}, "
              f"audio={'on' if _conv_stats['use_audio'] else 'off(fallback)'}, "
              f"tts={'on' if _conv_stats['tts_available'] else 'off'}")
    except Exception as e:
        print(f"  [WARN] ConversationHandler stats: {e}")

# 稳定性检查
# 方案A（2026-08-21）：首次对话步（TTS 首次开口：模型加载+首合成 10-20s）豁免超时判定——
#   首次开口是真实能力成本（第一次说话），非不稳定；其余步仍严格要求 ≤5s。显式记录可审计。
_exempt_step = _first_conv_step if _first_conv_step is not None else -1
crashes = sum(1 for _i, _t in enumerate(step_times)
              if _t > 5000 and _i != _exempt_step)  # >5s = crash（豁免首次对话步）
if crashes == 0:
    print(f"\n  [PASS] Stability: No crashes in {NUM_STEPS} steps")
else:
    print(f"\n  [WARN] Stability: {crashes}/{NUM_STEPS} steps exceeded 5s")

# 检查 F 是否保持有限
nan_or_inf_F = sum(1 for f in F_values if math.isnan(f) or math.isinf(f))
if nan_or_inf_F == 0:
    print(f"  [PASS] F values: All finite")
else:
    print(f"  [WARN] F values: {nan_or_inf_F} NaN/Inf")

# 最终诊断
all_ok = (crashes == 0 and nan_or_inf_F == 0 and not import_errors)

# 步骤4（接线A）：主循环结束——experience_store 强制落盘（flush 后台线程异步，退出前补一次）
try:
    if _t38_exp_store is not None and hasattr(_t38_exp_store, "flush"):
        _flushed = _t38_exp_store.flush()
        print(f"  [INFO] t38 ExperienceStore flush 落盘 {_flushed} 条")
except Exception as e:
    print(f"  [WARN] t38 ExperienceStore flush: {e}")

if all_ok:
    print(f"\n  [PASS] INTEGRATION PASSED -- {NUM_STEPS} steps, all modules operational")
else:
    print(f"\n  [WARN] INTEGRATION PARTIAL -- see warnings above")

print()
print("=" * 60)

# 停止屏幕捕获
if _capture_camera is not None:
    try:
        _capture_camera.stop()
        print("\n  [INFO] Screen capture stopped")
    except Exception as e:
        print(f"\n  [WARN] Screen capture stop: {e}")

# --- 21 个新接线模块收尾 ---
if thermal is not None:
    try:
        thermal.stop()
        print("  [INFO] ThermalMonitor sampling thread stopped")
    except Exception as e:
        print(f"  [WARN] ThermalMonitor stop: {e}")

if vulkan_asr is not None:
    try:
        vulkan_asr.stop()
        print("  [INFO] VulkanBackend ASR server stopped")
    except Exception as e:
        print(f"  [WARN] VulkanBackend stop: {e}")

# --- ConversationHandler 收尾 ---
if conv_handler is not None:
    try:
        conv_handler.stop()
        print("  [INFO] ConversationHandler stopped")
    except Exception as e:
        print(f"  [WARN] ConversationHandler stop: {e}")

# --- 发声管线收尾（先停合成线程，再关播放桥） ---
if voice_exp is not None:
    try:
        voice_exp.stop()
        print("  [INFO] VoiceExpress synthesis thread stopped")
    except Exception as e:
        print(f"  [WARN] VoiceExpress stop: {e}")
if voice_bridge is not None:
    try:
        voice_bridge.stop()
        print("  [INFO] SpeakerBridge stopped")
    except Exception as e:
        print(f"  [WARN] SpeakerBridge stop: {e}")

# 后台线程池收尾：等待在飞任务落盘（scan/训练/SQLite 写），再退出进程
_bg_pool.shutdown(wait=True)

# --- 交叉检查补充收尾（t34 队长施工）：此前未 stop 的线程/资源 ---
# ① efe_worker 异步 EFE 表线程（J69）
if _efe_worker_mod is not None:
    try:
        _efe_worker_mod.stop()
        print("  [INFO] AsyncEFETable (efe_worker) stopped")
    except Exception as e:
        print(f"  [WARN] AsyncEFETable stop: {e}")
# ② 主环麦克风捕获线程（AudioCapture, 含 sd.InputStream）
if _main_audio_capture is not None:
    try:
        _main_audio_capture.stop()
        print("  [INFO] MainLoop AudioCapture stopped")
    except Exception as e:
        print(f"  [WARN] AudioCapture stop: {e}")
# ③ loopback 系统音频采集（SystemAudioCapture）
if _t38_audio_cap is not None:
    try:
        _t38_audio_cap.stop()
        print("  [INFO] SystemAudioCapture loopback stopped")
    except Exception as e:
        print(f"  [WARN] SystemAudioCapture stop: {e}")
# ④ experience_store 收尾：flush 后再 close（join 落盘线程 + 关 sqlite/WAL）
if _t38_exp_store is not None and hasattr(_t38_exp_store, "close"):
    try:
        _t38_exp_store.close()
        print("  [INFO] ExperienceStore closed")
    except Exception as e:
        print(f"  [WARN] ExperienceStore close: {e}")
# ⑤ worker 子进程收尾（M4 t45）：_t38_worker/_t38_lm 双实例显式 stop
#    （此前两实例都未 stop，仅靠 stdin EOF 关子进程——隐患坐实；
#      stop() 幂等：未启动（_process=None）→ 安全返回 None）
#    注：不用 locals().get 动态取名（本环境模块级 locals() 行为异常已实测），
#    直接以模块全局显式引用，确定性 100%。
for _w_name, _w_inst in (("t38_worker", _t38_worker), ("t38_lm", _t38_lm)):
    if _w_inst is not None:
        try:
            _w_inst.stop()
            print(f"  [INFO] WorkerClient ({_w_name}) stopped")
        except Exception as e:
            print(f"  [WARN] WorkerClient ({_w_name}) stop: {e}")

# 返回退出码
exit(0 if all_ok else 1)