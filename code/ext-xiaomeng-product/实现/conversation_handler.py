# -*- coding: utf-8 -*-
"""
conversation_handler.py — 全双工语音对话回路（Step 7 串联）

接线：
  IN:  麦克风 → audio_io(AudioCapture) → VADStream → ASRPipeline
       或文本模式 handle_user_input(text)
  MID: LanguageEngine.parse() → 回应逻辑 → LanguageEngine.generate()
  OUT: TTSManager.synthesize() → AudioPlayer → 扬声器

状态机：
  IDLE → LISTENING → UNDERSTAND → THINKING → RESPONDING → IDLE
    ↑                                            |
    └────────── BARGE_IN ────────────────────────┘

不修改任何已稳定模块，只做编排层（适配器模式）。
"""

import threading
import time
import re
import logging
import concurrent.futures
import numpy as np
from typing import Optional, Callable
from enum import Enum

# 已稳定模块（不修改）
from vad import SileroVAD, VADStream, SAMPLE_RATE, FRAME_SIZE
# whisper外部依赖已移除，改用自主语音学习
# from whisper_asr import WhisperASR, ASRPipeline
from language_engine import LanguageEngine, create_language_engine, Language
from tts import TTSManager, create_tts, mood_to_emotion, prosody_params
from audio_io import AudioCapture, AudioPlayer, resample_audio, SAMPLE_RATE as AUDIO_SAMPLE_RATE
from barge_in import BargeInDetector
import audio_hub_scheduler  # Step 0-b：AEC（AudioHubScheduler）接入 20ms 帧回调链

# 知识检索器（新增，不修改任何稳定模块）
from knowledge_retriever import KnowledgeRetriever

# 声纹登记（新增，不修改 speaker_separator.py 接口）
from voice_register import VoiceRegister

# J35 恶意 prompt 检测（2026-08-23 t24 施工，对抗鲁棒性·输入层防御②；零外部依赖）
from adversarial_defense import detect_malicious_prompt

logger = logging.getLogger("conversation")

# J95 compare_pair 双实体比较构式：A和B谁X/谁更X → (实体a, 实体b, 形容词)
# "狗和兔谁快" / "那猫和兔谁快"（"那/这"前缀由钩子剥离，口径同 extract_follow_up_entity）
_COMPARE_WHO_RE = re.compile(
    r"([\u4e00-\u9fff]+)和([\u4e00-\u9fff]+?)谁(?:更)?(快|慢|高|低|大|小|多|少|远|近)")


# =====================================================================
# 对话状态机
# =====================================================================

class ConversationState(Enum):
    """对话状态机枚举"""
    IDLE = "idle"               # 等待用户说话
    LISTENING = "listening"     # 正在听用户说话
    UNDERSTAND = "understand"   # ASR 转录 + 语言理解
    THINKING = "thinking"       # 决定回应内容
    RESPONDING = "responding"   # TTS 合成并播放回应
    INTERRUPTED = "interrupted" # 用户打断


# =====================================================================
# 回应逻辑（语言引擎适配器层）
# =====================================================================

class SimpleResponseLogic:
    """
    简回应逻辑（适配器层）。
    
    将语言引擎 parse() 的理解结果映射为对话回应。
    不对 LanguageEngine 做任何修改，只使用其 public API。
    """

    def __init__(self, language_engine: LanguageEngine,
                 knowledge_retriever: Optional[KnowledgeRetriever] = None,
                 math_pipeline: Optional[Callable[[str], Optional[str]]] = None):
        self.language = language_engine
        self._math_pipeline = math_pipeline   # J96 数学工具化管线（对话层注入；None=旧 regex 兜底）
        self._knowledge = {
            "name": "智能助手",
            "capabilities": ["对话", "问答", "简单计算"],
        }
        # 知识检索器（可选），用于回答知识性问题
        self._kr = knowledge_retriever

    def generate_response(self, text: str, intent,
                          utt_type, lang: Language,
                          context: dict,
                          speaker_id: str = "unknown") -> str:
        """
        根据说话人身份分级生成回应。

        Args:
            text: 原始用户文本
            intent: PredicateArgument (parse 结果)
            utt_type: UtteranceType
            lang: Language.ZH / Language.EN
            context: 对话上下文
            speaker_id: 说话人身份分级（"主人"/"已登记"/"unknown"）

        Returns:
            str: 回应文本
        """
        # ════════════════════════════════════════════════════════
        # 说话人分级门控（§26.3 声纹三级响应）
        # ════════════════════════════════════════════════════════
        predicate = intent.predicate

        # ── 未知说话人 ──
        if speaker_id == "unknown":
            # 敏感动作阻塞
            if predicate in ("MOVE", "GO_TO", "TAKE", "FORBID"):
                return "抱歉，我没有认出你的声音，暂时不能执行操作。请问你是谁？"
            # 名字查询 → 反问你
            if any(kw in text for kw in
                   ["名字", "姓名", "叫什么", "你是谁", "who are you"]):
                return "你好，我是智能助手。请问你是谁？"
            # 问候 → 身份询问
            if predicate == "GREET":
                return "你好！请问你是谁？我还没有认出你的声音。"
            # 其他 → 尾部附身份询问
            normal = self._normal_generate(text, intent, utt_type, lang, context)
            return f"（请问你是谁？）{normal}"

        # ── 已登记说话人 ──
        if speaker_id == "已登记":
            normal = self._normal_generate(text, intent, utt_type, lang, context)
            return normal + "（提示：你还在学习中，部分功能暂不可用）"

        # ── 主人 → 完整正常回应 ──
        return self._normal_generate(text, intent, utt_type, lang, context)

    def _normal_generate(self, text: str, intent,
                         utt_type, lang: Language,
                         context: dict) -> str:
        """
        既有完整响应逻辑（无分级门控，供 _generate_response 分级调用）。

        Args:
            text: 原始用户文本
            intent: PredicateArgument (parse 结果)
            utt_type: UtteranceType
            lang: Language.ZH / Language.EN
            context: 对话上下文

        Returns:
            str: 回应文本
        """
        predicate = intent.predicate

        # ── 名字查询（在 GREET 前确保"你叫什么名字/你是谁"不被截获为问候） ──
        name_keywords = ["名字", "姓名", "叫什么", "你是谁", "who are you",
                         "what is your name", "your name"]
        if any(kw in text for kw in name_keywords):
            name = context.get("agent_name", "智能助手")
            return f"我叫{name}，是您的智能助手。"

        # ── 问候 ──
        if predicate == "GREET":
            turn = context.get("turn_count", 1)
            if lang == Language.EN:
                if turn <= 1:
                    return "Hello! I am an intelligent assistant. How can I help you?"
                return "Hello! Go ahead."
            if turn <= 1:
                return "你好！我是智能助手，有什么可以帮你的吗？"
            return "你好！请说。"

        # ── 简单数学计算 ──
        math_result = self._try_math(text)
        if math_result is not None:
            return math_result

        # ── 感谢 ──
        if any(kw in text for kw in ["谢谢", "感谢", "多谢", "thanks", "thank you"]):
            return "不客气！很高兴能帮到你。"

        # ── 知识检索（在 QUERY 谓词之前，确保知识问题不被截获） ──
        if self._kr is not None and not self._is_social_query(text)                 and self._is_plain_knowledge_query(text):
            knowledge_result = self._kr.retrieve(text)
            if knowledge_result and knowledge_result.get("confidence", 0) > 0.3:
                logger.info(f"Knowledge match: {knowledge_result.get('name', '?')} "
                           f"(confidence={knowledge_result['confidence']})")
                return knowledge_result["answer"]

        # ── 身份/名字查询 ──
        if predicate in ("QUERY_ID", "QUERY"):
            name = context.get("agent_name", "智能助手")
            return f"我叫{name}，是您的智能助手。"

        # ── 肯定/否定 ──
        if predicate == "AFFIRM":
            return "好的，我知道了。"
        if predicate == "NEGATE":
            return "明白了，有什么需要修改的吗？"

        # ── 动作类意图（对话模式暂不执行物理动作） ──
        if predicate in ("MOVE", "GO_TO", "TAKE"):
            target = intent.arguments.get("target",
                       intent.arguments.get("theme", ""))
            if target:
                return f"好的，我将处理{target}。不过我现在是对话模式，还不能实际移动物体。"
            return "我理解了你的指令，但目前我只能在对话中回应。"

        # ── 比较 ──
        if predicate == "COMPARE":
            return "我理解了你比较的内容，不过我需要更多上下文才能给出有意义的回答。"

        # ── 禁止 ──
        if predicate == "FORBID":
            action = intent.arguments.get("action", "")
            return f"好的，我不会{action}。"

        # ── 通过语言引擎生成 ──
        try:
            generated = self.language.generate({
                "predicate": predicate,
                "arguments": dict(intent.arguments),
            })
            # 只有当生成内容不是原始回退标记且是中文时才使用
            if generated and not generated.startswith("[") and \
               lang == Language.ZH:
                return generated
        except Exception:
            pass

        # ── 回退 ──
        return self._fallback_response(text)

    def _try_math(self, text: str) -> Optional[str]:
        """检测并计算简单数学表达式。

        J96 数学工具化（对话层注入 math_pipeline）：
          NL → arithmetic_parser.parse → 拒绝/澄清（[ARITH_PARSE_ERR]→J15）或
          图式消费（route_for 显式门控：sub/超包络→tool:symbolic_math、add 包络→
          model:internal）→ 中间值入 J95 math: 槽 → schema_consumer 渲染。
        旧 regex 路径仅作无管线注入时的兜底（保留原行为，不参与成品主链）。
        """
        if self._math_pipeline is not None:
            try:
                return self._math_pipeline(text)
            except Exception as e:
                logger.warning(f"J96 math_pipeline error: {e}")
                return None
        patterns = [
            (r"(\d+)\s*[+加]\s*(\d+)", "add"),
            (r"(\d+)\s*[-减]\s*(\d+)", "sub"),
            (r"(\d+)\s*[×乘xX*]\s*(\d+)", "mul"),
            (r"(\d+)\s*[/÷除]\s*(\d+)", "div"),
        ]

        for pat, op in patterns:
            m = re.search(pat, text)
            if m:
                a, b = float(m.group(1)), float(m.group(2))
                if op == "add":
                    r = a + b
                    sym = "+"
                elif op == "sub":
                    r = a - b
                    sym = "-"
                elif op == "mul":
                    r = a * b
                    sym = "×"
                else:
                    if b == 0:
                        return "除数不能为零哦。"
                    r = a / b
                    sym = "÷"

                if r == int(r):
                    return f"{int(a)} {sym} {int(b)} = {int(r)}"
                return f"{a} {sym} {b} = {r:.2f}"
        return None

    @staticmethod
    def _is_plain_knowledge_query(text: str) -> bool:
        """仅"简单名词查询"（如"企鹅是什么/长颈鹿"）走 L3 知识检索；
        复杂句/长句/指代/数学/比较句不查（防 vec 噪声乱答比萨斜塔/气象卫星）。"""
        t = text.strip().rstrip("，。！？、?!.,；; ")
        if not t or len(t) > 18:
            return False
        if t.endswith(("吗", "呢", "吧")):
            return False
        if t.startswith(("那", "这个", "它", "他", "她", "谁", "什么")):
            return False
        import re
        if re.search(r"[0-9＋＋＋×÷=]|[加减乘除多少]|[比谁最]", t):
            return False
        if any(k in t for k in ("星期", "几点", "日期", "时间", "天气", "今天", "明天")):
            return False
        return True

    @staticmethod
    def _is_social_query(text: str) -> bool:
        """判断是否为纯社交用语（不走知识检索）"""
        tl = text.strip().lower()
        # 常见社交用语前缀（精确短句不用查知识库）
        _social_exact = {
            "你好", "您好", "hello", "hi", "hey",
            "谢谢", "感谢", "多谢", "thanks", "thank you", "thx",
            "再见", "拜拜", "bye", "goodbye", "see you",
            "早上好", "下午好", "晚上好", "good morning", "good afternoon",
            "对不起", "抱歉", "sorry", "excuse me",
            "没事", "没关系", "不客气", "不用谢", "you're welcome",
            "在吗", "在不在", "are you there",
            "好的", "好的吧", "ok", "okay", "嗯", "是的",
        }
        if tl.strip() in _social_exact:
            return True
        # 社交短句（长度 <= 6 且不含疑问词）
        short = tl.strip()
        if len(short) <= 6 and not any(q in short for q in ["什么", "怎么", "如何", "为什么", "哪个", "多少"]):
            if any(kw in short for kw in ["你好", "您好", "谢谢", "再见", "拜拜", "hi", "hello"]):
                return True
            # 常见单字社交回应
            if short in {"嗯", "好", "是", "对", "哦", "行", "ok"}:
                return True
        return False

    def _fallback_response(self, text: str) -> str:
        """回退：关键词匹配 + 知识检索兜底"""
        tl = text.lower()

        if "名字" in text or "姓名" in text or "叫什么" in text:
            return f"我叫{self._knowledge['name']}。"

        if "能力" in text or "会什么" in text or "能做什么" in text:
            return "我可以和你对话、回答简单问题、进行基础计算。"

        if "你好" in text or "您好" in text or "hello" in text.lower() or "hi" in text.lower():
            return "你好！有什么可以帮你的吗？"

        if "再见" in text or "拜拜" in text or "bye" in tl:
            return "再见！很高兴和你聊天。"

        if "谢谢" in text or "感谢" in text or "thanks" in tl:
            return "不客气！"

        # ── 回退前尝试知识检索（社交用语跳过） ──
        if self._kr is not None and not self._is_social_query(text)                 and self._is_plain_knowledge_query(text):
            knowledge_result = self._kr.retrieve(text)
            if knowledge_result and knowledge_result.get("confidence", 0) > 0.3:
                logger.info(f"Fallback knowledge match: {knowledge_result.get('name', '?')} "
                           f"(confidence={knowledge_result['confidence']})")
                return knowledge_result["answer"]

        # 通用回退
        return f"我听到了你说「{text}」，但我还在学习中，暂时不能完全理解。能换种说法吗？"


# =====================================================================
# 全双工对话处理器
# =====================================================================

class ConversationHandler:
    """
    全双工对话主处理器。

    串联完整管线：
      麦克风 → VAD → ASR → 语言理解 → 回应生成 → TTS → 扬声器
      全程支持 barge-in 打断。

    两种模式：
      - 音频模式：连接真实麦克风和扬声器（AudioCapture 回调驱动）
      - 文本模式：通过 handle_user_input(text) 注入文字（用于测试/集成）
    """

    def __init__(self, use_audio: bool = False,
                 asr_model: str = "tiny",
                 tts_preferred: str = "gpt-sovits",
                 tts_device: str = "cpu"):
        """
        Args:
            use_audio: 是否启用真实音频捕获/播放
            asr_model: whisper 模型名
            tts_preferred: 首选 TTS 引擎
            tts_device: TTS 推理设备
        """
        self.use_audio = use_audio

        # ---- 状态 ----
        self.state = ConversationState.IDLE
        self._state_lock = threading.Lock()
        self._running = False
        self._thread: Optional[threading.Thread] = None
        # t35 资源收口（2026-08-23）：
        #  ① 语音段处理线程限流（信号量背压，复用 recall.py Semaphore 范式）
        #  ② ASR init 超时守卫（stop 后不再启动/写入 _asr）
        self._speech_sem = threading.Semaphore(3)   # 并发语音段 ≤3（ASR+TTS 慢链路背压）
        self._stopped = False                        # stop() 标志（init 完成后被守卫拦截）
        self._asr_init_done = False                  # ASR init 完成标志（防重复/超时后写回）

        # ---- 回调 ----
        self.on_state_change: Optional[Callable[[ConversationState], None]] = None
        self.on_user_text: Optional[Callable[[str], None]] = None
        self.on_response: Optional[Callable[[str], None]] = None

        # ---- 语言引擎 ----
        self.language = create_language_engine()

        # ---- 知识检索器（惰性加载） ----
        self._knowledge_retriever: Optional[KnowledgeRetriever] = None
        self._init_knowledge_retriever()

        # ---- 回应逻辑 ----
        self._response_logic = SimpleResponseLogic(
            self.language,
            knowledge_retriever=self._knowledge_retriever,
            math_pipeline=self._arithmetic_pipeline,   # J96 数学工具化管线
        )

        # ---- VAD / ASR ----
        self._vad_model: Optional[SileroVAD] = None
        self._vad_stream: Optional[VADStream] = None
        # whisper外部依赖已移除，后续接入自主语音学习
        self._asr = None
        self._asr_pipeline = None

        # ---- TTS ----
        self._tts: Optional[TTSManager] = None

        # ---- 音频 I/O ----
        self._capture: Optional[AudioCapture] = None
        self._player: Optional[AudioPlayer] = None

        # ---- Barge-in ----
        self._barge_detector: Optional[BargeInDetector] = None

        # ---- Audio Hub（Step 0-b：AEC 接线，_init_components 创建） ----
        self._hub = None

        # ---- 心境（认知层每步同步 → TTS 情绪/韵律；线程安全） ----
        self._mood = 0.0
        self._mood_lock = threading.Lock()

        # ---- 声纹登记（惰性加载） ----
        self._voice_register: Optional[VoiceRegister] = None

        # ---- 音频累积缓冲（列表累积，用时一次物化——见 _get_audio_buffer） ----
        self._audio_buffer = []
        self._asr_model_name = asr_model
        self._tts_preferred = tts_preferred
        self._tts_device = tts_device

        # ---- 对话上下文 ----
        self._ctx = {
            "agent_name": "智能助手",
            "user_name": "用户",
            "turn_count": 0,
            "last_intent": None,
        }

        # ---- J95 工作记忆（精度门控槽位管理器；main.py 经 attach 注入，缺省禁用）----
        self._working_memory = None        # working_memory.WorkingMemory
        self._schema_consumer = None       # SchemaConsumer（谁最X 消费钩）
        self._exploration = None           # exploration.Exploration（AMBIGUOUS_REF → J15）

        # ---- 统计 ----
        self.total_turns = 0
        self.total_interrupts = 0

        # ---- 初始化组件 ----
        self._init_components()

    # ------------------------------------------------------------------
    # 知识检索器初始化（惰性加载，失败不阻塞对话）
    # ------------------------------------------------------------------

    def _init_knowledge_retriever(self):
        """初始化知识检索器（静默失败，不影响对话启动）"""
        try:
            retriever = KnowledgeRetriever()
            retriever.init_db()
            count = retriever.count_knowledge()
            # 安全的向量可用性检测（_vec 是 KnowledgeRetriever 内部标记）
            vec_ok = getattr(retriever, '_vec', False)
            logger.info(f"KnowledgeRetriever initialized: {count} entries, "
                        f"vec={'available' if vec_ok else 'unavailable'}")
            self._knowledge_retriever = retriever
        except Exception as e:
            self._knowledge_retriever = None
            logger.warning(f"KnowledgeRetriever init skipped: {e}")

    # ------------------------------------------------------------------
    # 组件初始化（静默失败降级为文本模式）
    # ------------------------------------------------------------------

    def _init_components(self):
        """初始化组件（文本模式不用 VAD/ASR/TTS）"""
        msg = []

        # 文本模式无需语音组件
        if not self.use_audio:
            msg.append("MODE:TEXT")
            logger.info("Components: " + " | ".join(msg))
            return

        # VAD
        try:
            self._vad_model = SileroVAD()
            self._vad_stream = VADStream(self._vad_model)
            self._vad_stream.on_speech_start = self._on_speech_start
            self._vad_stream.on_speech_end = self._on_speech_end
            msg.append("VAD:OK")
        except Exception as e:
            msg.append(f"VAD:FAIL({e})")

        # ASR（whisper外部依赖已移除，后续接入自主语音学习）
        # def _init_asr():
        #     try:
        #         _asr = WhisperASR(model_name=self._asr_model_name, use_gpu=True, lazy_load=True)
        #         if self._stopped:
        #             try:
        #                 _asr.stop()
        #             except Exception:
        #                 pass
        #             return
        #         self._asr = _asr
        #         self._asr_pipeline = ASRPipeline(self._asr, streaming=True)
        #         msg.append("ASR:OK")
        #     except Exception as e:
        #         msg.append(f"ASR:FAIL({e})")
        #     finally:
        #         self._asr_init_done = True
        # 
        # asr_thread = threading.Thread(target=_init_asr, daemon=True)
        # asr_thread.start()
        # asr_thread.join(timeout=15.0)  # 15s 超时防止下载挂起
        # if asr_thread.is_alive():
        #     msg.append("ASR:TIMEOUT")
        msg.append("ASR:DISABLED(等待自主语音学习接入)")
        self._asr_init_done = True

        # TTS
        try:
            self._tts = create_tts(preferred=self._tts_preferred,
                                   device=self._tts_device)
            msg.append(f"TTS:{self._tts.active_engine_name}")
        except Exception as e:
            msg.append(f"TTS:FAIL({e})")

        # Audio I/O
        try:
            self._capture = AudioCapture()
            self._player = AudioPlayer()
            self._capture.start(callback=self._audio_callback)
            self._player.start()
            msg.append("AUDIO:OK")
        except Exception as e:
            msg.append(f"AUDIO:FAIL({e})")
            self.use_audio = False

        # Audio Hub（Step 0-b：AEC 接线——AEC→NS 产出 cleaned 帧替换裸帧喂下游；
        # 参考信号 = AudioPlayer 播放缓冲，消除 TTS 自播回声）
        try:
            if self._player is not None:
                self._hub = audio_hub_scheduler.AudioHubScheduler(
                    vad_model=self._vad_model)
                self._hub.set_reference_source(self._player.get_reference_buffer)
                msg.append("HUB:OK")
            else:
                self._hub = None
                msg.append("HUB:SKIP(no-player)")
        except Exception as e:
            self._hub = None
            msg.append(f"HUB:FAIL({e})")

        # Barge-in
        if self._vad_model and self._asr_pipeline:
            try:
                self._barge_detector = BargeInDetector(
                    vad_model=self._vad_model,
                    asr_pipeline=self._asr_pipeline,
                )
                self._barge_detector.on_interrupt = self._on_barge_in
                msg.append("BARGE:OK")
            except Exception as e:
                msg.append(f"BARGE:FAIL({e})")

        logger.info("Components: " + " | ".join(msg))

    # ------------------------------------------------------------------
    # 状态管理（线程安全）
    # ------------------------------------------------------------------

    def _set_state(self, new_state: ConversationState):
        with self._state_lock:
            old_state = self.state
            self.state = new_state
        if self.on_state_change and old_state != new_state:
            self.on_state_change(new_state)

    def _get_state(self) -> ConversationState:
        with self._state_lock:
            return self.state

    # ------------------------------------------------------------------
    # 音频累积缓冲（列表累积，用时物化——实时性修复）
    # ------------------------------------------------------------------

    def _get_audio_buffer(self) -> np.ndarray:
        """
        物化音频累积缓冲（列表 → 一次 np.concatenate）。

        实时性修复（P3 语音路径）：原实现每 20ms 帧执行一次 np.concatenate
        （O(n²) 累积拷贝，语音段越长单帧回调开销越大）；改为列表 append
        （O(1)），仅在语音段结束时一次性物化，回调链保持恒定开销。
        """
        if isinstance(self._audio_buffer, list):
            if not self._audio_buffer:
                return np.array([], dtype=np.float32)
            if len(self._audio_buffer) == 1:
                return self._audio_buffer[0]
            return np.concatenate(self._audio_buffer)
        return self._audio_buffer

    # ------------------------------------------------------------------
    # 音频回调链
    # ------------------------------------------------------------------

    def _audio_callback(self, frame: np.ndarray):
        """AudioCapture 20ms 帧回调"""
        if not self._running:
            return

        # Step 0-b：AEC 接线——audio_hub（AEC→NS）产出 cleaned 帧替换裸帧喂下游；
        # 异常降级为裸帧，不破坏音频链
        cleaned = frame
        if self._hub is not None:
            try:
                cleaned, _hub_event = self._hub.process_frame(frame)
            except Exception:
                cleaned = frame

        # Barge-in 检测（系统说话时优先）
        if self._barge_detector:
            self._barge_detector.process_frame(cleaned)

        # VAD 处理
        if self._vad_stream:
            self._vad_stream.process_frame(cleaned)

        # 累积音频（仅 LISTENING 状态）——列表 append，O(1)，无拷贝。
        # ASR 已出回调线程（Step 0-b）：转写在语音段后台线程/队列执行，
        # 帧回调只做 VAD 门控 + 音频缓存（streaming ASR 自身也不再同步转写）。
        state = self._get_state()
        if state == ConversationState.LISTENING:
            if self._vad_stream and self._vad_stream.is_speaking:
                self._audio_buffer.append(cleaned)

    # ------------------------------------------------------------------
    # VAD 回调
    # ------------------------------------------------------------------

    def _on_speech_start(self):
        """用户开始说话"""
        state = self._get_state()
        if state == ConversationState.IDLE:
            self._set_state(ConversationState.LISTENING)
            self._audio_buffer = []

        # RESPONDING 中用户开口 → 由 BargeInDetector 处理，这里只做标记
        self._speech_ended = False

    def _on_speech_end(self):
        """用户停止说话"""
        state = self._get_state()
        if state == ConversationState.LISTENING:
            # 在独立线程中处理整个语音段（t35：信号量限流并发 ≤3，防快速连续语音堆积）
            if not self._speech_sem.acquire(blocking=False):
                logger.warning("语音段并发达上限（3），丢弃本段（背压）")
                return
            threading.Thread(target=self._process_speech_segment,
                             daemon=True).start()

    # ------------------------------------------------------------------
    # Barge-in 处理
    # ------------------------------------------------------------------

    def _on_barge_in(self):
        """用户打断系统说话"""
        self.total_interrupts += 1
        logger.info(f"Barge-in #{self.total_interrupts}")

        # 停止 TTS 播放
        if self._player:
            try:
                self._player.stop()
            except Exception:
                pass

        # 标记打断，切回监听
        self._set_state(ConversationState.INTERRUPTED)
        self._audio_buffer = []
        self._set_state(ConversationState.LISTENING)

    # ------------------------------------------------------------------
    # 语音段处理（ASR → 理解 → 回应）
    # ------------------------------------------------------------------

    def _process_speech_segment(self):
        """处理一个完整的语音段（在后台线程运行）"""
        try:
            self._process_speech_segment_inner()
        finally:
            # t35：释放语音段信号量（无论成功/异常，保证限流不泄漏）
            try:
                self._speech_sem.release()
            except ValueError:
                pass

    def _process_speech_segment_inner(self):
        """语音段处理主逻辑（t35 拆分：外层 try/finally 包信号量释放）"""
        self._set_state(ConversationState.UNDERSTAND)

        # 一次物化语音段（列表缓冲 → ndarray；原实现每帧 O(n²) 拷贝）
        audio_buffer = self._get_audio_buffer()

        # ── 记忆驱动声纹识别（t10 Step4b：voice_memory，靠记忆不靠打标签） ──
        # 原 voice_register 分支为死代码（self._voice_register 恒 None，从未实例化）；
        # 改为 voice_memory.recognize_by_memory（t6：128d 向量 + 0.85 门控）。
        # 只在语音段结束时算一次（手册 5.4 惯）；三级映射：
        #   命中且名为"主人" → 主人（全权）；命中其他已登记名 → 已登记（限权）；
        #   未达标 → unknown（不硬认；P2 确认语义由 generate_response L109 门控）。
        speaker_id = "unknown"
        speaker_name = "unknown"
        speaker_sim = 0.0
        if len(audio_buffer) > FRAME_SIZE * 10:
            try:
                import voice_memory as _voice_mem
                _vm_name, _vm_score = _voice_mem.recognize_by_memory(audio_buffer)
                speaker_sim = float(_vm_score)
                if _vm_name != "unknown":
                    # recognize_by_memory 内部已按 MATCH_THRESHOLD 门控，命中即实名
                    speaker_name = _vm_name
                    if _vm_name == "主人":
                        speaker_id = "主人"
                    else:
                        speaker_id = "已登记"
                _who = speaker_name if speaker_name != "unknown" else "陌生人"
                logger.info(f"Speaker[voice_memory]: 声音→{_who} 置信度={speaker_sim:.3f} tier={speaker_id}")
            except Exception as e:
                logger.warning(f"Speaker recognition failed (graceful degrade): {e}")
                speaker_id = "unknown"

        # ASR 转录
        text = ""
        if self._asr and len(audio_buffer) > FRAME_SIZE * 5:
            try:
                text = self._asr.transcribe(audio_buffer)
                text = text.strip()
                logger.info(f"ASR: [{text}]")
            except Exception as e:
                logger.warning(f"ASR failed: {e}")

        if not text:
            self._set_state(ConversationState.IDLE)
            return

        # 通知用户文本
        if self.on_user_text:
            self.on_user_text(text)

        # 理解 + 回应（携带说话人身份）
        self._set_state(ConversationState.THINKING)
        self._process_text_input(text, speaker_id)

    def handle_user_input(self, text: str,
                         speaker_id: str = "unknown") -> Optional[str]:
        """
        处理用户文字输入（文本模式入口，同步返回回应）。

        Args:
            text: 用户输入文本
            speaker_id: 说话人身份分级（"主人"/"已登记"/"unknown"，缺省 unknown）

        Returns:
            response: 生成的回应文本（None 表示无回应）
        """
        if not text or not text.strip():
            return None

        text = text.strip()
        logger.info(f"User: [{text}] speaker_id={speaker_id}")

        if self.on_user_text:
            self.on_user_text(text)

        # 理解 + 回应（同步路径）
        self._set_state(ConversationState.UNDERSTAND)
        self._set_state(ConversationState.THINKING)

        response = self._generate_response(text, speaker_id)

        if response:
            logger.info(f"Response: {response}")
            if self.on_response:
                self.on_response(response)
            self._speak_response(response)

        self._set_state(ConversationState.IDLE)
        self.total_turns += 1

        return response

    def _process_text_input(self, text: str, speaker_id: str = "unknown"):
        """内部：从 ASR 或 handle_user_input 获得文本后统一处理"""
        response = self._generate_response(text, speaker_id)

        if response:
            logger.info(f"Response: {response}")
            if self.on_response:
                self.on_response(response)
            self._speak_response(response)

        self._set_state(ConversationState.IDLE)
        self.total_turns += 1

    # ------------------------------------------------------------------
    # 回应生成
    # ------------------------------------------------------------------

    def _generate_response(self, text: str,
                          speaker_id: str = "unknown") -> Optional[str]:
        """生成回应（语言引擎理解 → 说话人分级 → 回应逻辑 → 文字）"""
        self._ctx["turn_count"] += 1

        # J35 恶意 prompt 检测（2026-08-23 t24 施工，输入层防御②）：
        # 对话入口（parse 前）拦截——恶意指令不进入理解/行动链（"输入很坏也不做错"）
        if not text or not text.strip():
            return None
        _prom = detect_malicious_prompt(text)
        if _prom["refuse"]:
            logger.warning(f"J35 恶意 prompt 已拒绝: score={_prom['score']} "
                           f"patterns={_prom['matched_patterns'][:4]}")
            return "这个请求我无法处理，请换个说法。"   # 输入层拒答（J35 拒绝率 ≥95% 判据）

        # J98 比例换算钩（独立认知原语；2026-08-29 t2 施工）。
        # 位置：J35 恶意检测之后、language.parse 之前——比例意图最高优先：
        #   - 防"那狗跑100米要多久"被 J95 跟进钩抢答；
        #   - 防"…1.5倍…"进 J96/知识检索（算术解析对"倍"落 no_math 无竞争，但 J98 先赢）。
        # 未命中（detect_ratio → None）→ 放行原管线，J95/J96/J94/J97 原样处理。
        _j98_reply = self._j98_ratio_hook(text)
        if _j98_reply is not None:
            self._ctx["last_intent"] = "RATIO_QUERY"
            return _j98_reply

        # 语言引擎理解（J95：belief 复活——工作记忆槽位视图喂现有 resolve_anaphora，
        # 门限裁决在 WM resolve_reference，防止"静默绑定错实体"）
        _belief = {}
        if self._working_memory is not None:
            try:
                _belief = self._working_memory.get_belief_view() or {}
            except Exception:
                _belief = {}
        parse_result = self.language.parse(text, belief=_belief)
        intent = parse_result["predicate_argument"]
        utt_type = parse_result["utterance_type"]
        lang = parse_result["language"]

        logger.debug(f"Parse: pred={intent.predicate} "
                     f"type={utt_type} lang={lang.value}")

        # J95 工作记忆三钩（意图解析阶段：注入 → 消费 → 澄清；精度门控，防假门控红线）
        _wm_reply = None
        _wm_signals = []
        if self._working_memory is not None:
            try:
                _wm_reply, _wm_signals = self._working_memory_hooks(
                    text, parse_result)
            except Exception as _wme:
                logger.warning(f"J95 working_memory hooks: {_wme}")
        if _wm_reply is not None:
            response = _wm_reply
            if _wm_signals:
                response = self._append_clarification(response, _wm_signals)
            self._ctx["last_intent"] = intent.predicate
            return response

        # 回应逻辑（携带说话人身份）
        response = self._response_logic.generate_response(
            text=text, intent=intent, utt_type=utt_type,
            lang=lang, context=self._ctx,
            speaker_id=speaker_id,
        )

        # J95 澄清钩：AMBIGUOUS_REF 信号 → 追加 EFE 澄清（不阻塞当前动作）
        if _wm_signals and response:
            response = self._append_clarification(response, _wm_signals)

        self._ctx["last_intent"] = intent.predicate
        return response

    # ------------------------------------------------------------------
    # J95 工作记忆接入（精度门控；main.py 经 attach 外接，缺省 None=禁用）
    # ------------------------------------------------------------------

    def attach_working_memory(self, wm) -> None:
        """J95：运行期注入工作记忆槽位管理器（不重建，幂等；None=禁用）。"""
        self._working_memory = wm

    def attach_schema_consumer(self, consumer) -> None:
        """J95：注入图式消费适配层（谁最X 消费钩用；None=禁用）。"""
        self._schema_consumer = consumer

    def attach_exploration(self, exploration_mod) -> None:
        """J95：注入探索模块（AMBIGUOUS_REF 信号 → J15 目标流；None=仅澄清文本）。"""
        self._exploration = exploration_mod

    # ------------------------------------------------------------------
    # J98 比例换算钩（独立认知原语；2026-08-29 t2 施工，j98_ratio_schema.py）
    #   触发层：detect_ratio 比例构式表（"X是Y的N倍"等）→ intent | None；
    #   命中 → 构造 Situation（ratio_query 图式对齐）→ SchemaConsumer.consume →
    #   resolve_ratio（J95 读基准 → 比例因子 → 量纲算式 → 单位校验 → {expr,unit}
    #   → J96 整数步 + Fraction 有理步）→ render_ratio（"约6.67秒"/"5秒"/need_info/
    #   unit_mismatch 不猜）。
    #   红线：J96 只做算式→结果（此处仅消费其 route_for/symbolic_math 结算步）；
    #   consumer 未注入 → 拒绝计算不静默猜测；异常 → WARN + 放行（不阻断对话）。
    # ------------------------------------------------------------------

    def _j98_ratio_hook(self, text: str) -> Optional[str]:
        """J98：比例换算意图最高优先。返回渲染文本；未命中/异常 → None（放行原管线）。"""
        try:
            import j98_ratio_schema as _j98
        except Exception as e:
            logger.warning(f"J98 模块不可用: {e}")
            return None
        try:
            intent = _j98.detect_ratio(text)
            if intent is None:
                return None
            if self._schema_consumer is None:
                logger.warning("J98 schema_consumer 未注入：拒绝计算（不静默猜测）")
                return "这个比例换算我暂时无法计算，请稍后再试。"
            if self._working_memory is not None:
                _j98.set_ratio_wm(self._working_memory)   # 基准槽读取 + 派生写回
            sit = _j98.build_ratio_situation(text, intent)
            res = self._schema_consumer.consume(situation=sit)
            hits = res.get("hits") or []
            for h in hits:
                if h.get("schema_id") == "ratio_query":
                    resolved = h.get("resolved")
                    if resolved is not None:
                        return _j98.render_ratio(resolved)
            # 命中但无 resolved（图式降级/未注册解析器）→ 不猜，放行原管线
            return None
        except Exception as e:
            logger.warning(f"J98 ratio hook error: {e}")
            return None

    def _working_memory_hooks(self, text: str, parse_result) -> tuple:
        """J95 三钩（不阻塞当前动作）：返回 (wm_reply, signals)。
        wm_reply=None → 走原回应逻辑（图式降级不猜/无命中回退）。"""
        wm = self._working_memory
        signals = []

        # ① 注入钩：意图解析阶段提取实体注入槽位（COMPARE 等）
        try:
            signals += wm.ingest_utterance(text, parse_result) or []
        except Exception as e:
            logger.warning(f"J95 ingest_utterance: {e}")

        # ② 消费钩：谁最X → 工作记忆实体组 → EXTREME_VALUE 图式（J94 candidates 契约）
        try:
            attr = wm.detect_superlative(text)
            if attr is not None:
                group = wm.get_entity_group(attr)
                if group and self._schema_consumer is not None:
                    res = self._schema_consumer.consume(
                        query_text=text, candidates=group)
                    hits = res.get("hits") or []
                    if hits and hits[0].get("resolved") \
                            and not hits[0]["resolved"].get("degraded"):
                        reply = wm.superlative_reply(hits[0]["resolved"])
                        if reply:
                            return reply, signals
                # 组空/图式降级 → 不猜，走原回退
        except Exception as e:
            logger.warning(f"J95 superlative consume: {e}")

        # ②·5 双实体比较钩：A和B谁X/谁更X → compare_pair（"狗和兔谁快"→"狗比兔快"）
        # 放在单实体跟进③之前：双实体优先，防"那猫和兔谁快"被 extract_follow_up_entity 抢答
        try:
            m = _COMPARE_WHO_RE.search(text)
            if m:
                ent_a = m.group(1).lstrip("那这")
                ent_b = m.group(2).lstrip("那这")
                attr = wm.adjective_attribute(m.group(3))
                if ent_a and ent_b and attr:
                    ans = wm.compare_pair(ent_a, ent_b, attr)
                    if ans.get("status") == "resolved" and ans.get("reply"):
                        return ans["reply"], signals
                    if ans.get("status") == "missing":
                        # 红线：实体不在缓存 → 不瞎猜，直接要更多信息
                        return ans["reply"], signals
        except Exception as e:
            logger.warning(f"J95 compare_pair: {e}")

        # ③ 跟进问：那X呢 → 解析已缓存实体 → 槽值比较（"猫比狗慢"）
        try:
            ent = wm.extract_follow_up_entity(text)
            if ent is not None:
                ans = wm.answer_follow_up(ent, explicit=True)
                if ans.get("status") == "resolved" and ans.get("reply"):
                    return ans["reply"], signals
                if ans.get("status") == "ambiguous":
                    signals.append(ans["signal"])
        except Exception as e:
            logger.warning(f"J95 follow_up: {e}")

        # ④ 指代消解：它/他/她/这个/那个 → 门限 0.6（<0.6 → [AMBIGUOUS_REF] 不静默绑定）
        try:
            ref = wm.detect_reference(text)
            if ref is not None:
                r = wm.resolve_reference(ref)
                if r.get("status") == "resolved":
                    ans = wm.answer_follow_up(r["entity"])
                    if ans.get("status") == "resolved" and ans.get("reply"):
                        return ans["reply"], signals
                else:
                    sig = r.get("signal")
                    if sig:
                        signals.append(sig)
        except Exception as e:
            logger.warning(f"J95 resolve_reference: {e}")

        return None, signals

    def _append_clarification(self, response: str, signals: list) -> str:
        """J95 澄清钩：结构化 [AMBIGUOUS_REF] 信号 → 追加 EFE 澄清"你指哪个？"
        （J35 说话路径，非阻塞当前回应）+ 接入 J15 探索目标流。"""
        text = response
        for sig in signals:
            if sig and sig.get("type") == "AMBIGUOUS_REF":
                if "你指哪个" not in text:
                    text = text + "你指哪个？"
                if self._exploration is not None \
                        and hasattr(self._exploration, "emit_signal_target"):
                    try:
                        self._exploration.emit_signal_target(sig)
                        logger.info("J95 AMBIGUOUS_REF → J15 探索目标流: "
                                    f"ref={sig.get('ref')} reason={sig.get('reason')}")
                    except Exception as e:
                        logger.warning(f"J95 emit_signal_target: {e}")
        return text

    # ------------------------------------------------------------------
    # J96 数学工具化管线（对话层驱动；2026-08-29 遗留修复 t1）
    #   三层边界（数学工具化_设计_t1.md §3.2）：解析层（arithmetic_parser）不
    #   算数值；计算层（schema_lib.resolve_arithmetic + tool_bus 图式路由）经
    #   routing_rule 显式门控；渲染层（schema_consumer._reply arithmetic 分支）
    #   只格式化不重算。本方法只做编排：parse → 拒绝/澄清 或 图式消费。
    # ------------------------------------------------------------------

    def _arithmetic_pipeline(self, text: str) -> Optional[str]:
        """J96：NL → arithmetic_parser.parse → 拒绝/澄清 或 图式消费 → 渲染。

        红线：
          - status=ambiguous/unsupported → 拒绝执行 + 澄清文本（无数值输出），
            [ARITH_PARSE_ERR] 信号 → J15 探索目标流（emit_signal_target）；
          - status=ok → 构造 ARITHMETIC_OP 情境（同构 §4.3）→ SchemaConsumer
            .consume → route_for 门控（sub/超包络→tool、add 包络→model:internal）
            → 中间值入共享 J95 工作记忆（math: 槽）→ 渲染层输出；
          - 解析失败路径零工具调用（红线审计：CountingBus.calls==0）。
        """
        try:
            from arithmetic_parser import parse as _arith_parse
            import schema_lib as _sl
        except Exception as e:
            logger.warning(f"J96 arithmetic_parser/schema_lib 不可用: {e}")
            return None

        pr = _arith_parse(text)
        status = pr.get("status")
        if status == "no_math":
            return None
        if status in ("ambiguous", "unsupported"):
            sig = pr.get("signal") or {}
            reply = self._arithmetic_clarify(sig)
            if self._exploration is not None \
                    and hasattr(self._exploration, "emit_signal_target"):
                try:
                    self._exploration.emit_signal_target(sig)
                    logger.info("J96 [ARITH_PARSE_ERR] → J15 探索目标流: "
                                f"reason={sig.get('reason')}")
                except Exception as e:
                    logger.warning(f"J96 emit_signal_target: {e}")
            return reply

        # status == "ok"：图式消费（计算层 + 渲染层）
        steps = pr.get("steps") or []
        if not steps:
            return None
        if self._schema_consumer is None:
            logger.warning("J96 schema_consumer 未注入：拒绝计算（不静默猜测）")
            return "这个算式我暂时无法计算，请稍后再试。"
        if self._working_memory is not None:
            try:
                _sl.set_arithmetic_wm(self._working_memory)   # 中间值入共享 J95 槽
            except Exception as e:
                logger.warning(f"J96 set_arithmetic_wm: {e}")
        try:
            first = steps[0]
            entities = [
                {"id": f"op:{first['op']}", "type": "op",
                 "properties": {"op": first["op"]}},
                {"id": "num:a0", "type": "number",
                 "properties": {"value": first["a"]}},
                {"id": "num:b0", "type": "number",
                 "properties": {"value": first["b"]}},
            ]
            relations = [(_sl.ARITHMETIC_REL, f"op:{first['op']}", "num:a0"),
                         (_sl.ARITHMETIC_REL, f"op:{first['op']}", "num:b0")]
            sit = _sl.make_situation(
                entities, relations,
                context={"steps": steps, "source_text": text,
                         "expr": pr.get("expr") or text})
            res = self._schema_consumer.consume(situation=sit)
            reply = res.get("reply") if isinstance(res, dict) else None
            if reply:
                return reply
            logger.warning(f"J96 consume 无 reply（不静默）: {str(res)[:160]}")
            return "这个算式我暂时无法计算，请稍后再试。"
        except Exception as e:
            logger.warning(f"J96 arithmetic consume: {e}")
            return "这个算式我暂时无法计算，请稍后再试。"

    def _arithmetic_clarify(self, sig: dict) -> str:
        """[ARITH_PARSE_ERR] → 拒绝 + 澄清文本（无数值输出；信号含澄清素材）。

        红线：解析失败/歧义 → 拒绝执行 + 澄清，绝不静默输出数值。"""
        reason = sig.get("reason", "unknown")
        if reason == "missing_operand:b":
            pe = sig.get("partial_expr") or ""
            return f"你要我算 {pe}多少呢？"
        if reason == "chinese_numeral_unsupported":
            return "这个数字我还没学会，能用阿拉伯数字告诉我吗？"
        if reason == "number_too_long":
            return "数字太长了，我算不了这么大的数。"
        if reason == "leading_negative_unsupported":
            return "我暂时不支持负数开头的算式，能换个说法吗？"
        if reason == "mixed_precedence_unsupported":
            return "乘除和加减混在一起的算式我暂时算不了，能分开问吗？"
        return "这个算式我暂时无法理解，能换个说法吗？"

    # ------------------------------------------------------------------
    # 心境接口（认知层每步同步 → TTS 情绪/韵律；26.4 接线）
    # ------------------------------------------------------------------

    def set_mood(self, value: float):
        """同步心境值 -1~1（线程安全；越界钳制，非数值回退 0）"""
        try:
            v = float(value)
        except (TypeError, ValueError):
            v = 0.0
        with self._mood_lock:
            self._mood = max(-1.0, min(1.0, v))

    def get_mood(self) -> float:
        """当前心境值（线程安全读取；未同步时默认 0 = calm）"""
        with self._mood_lock:
            return self._mood

    def _speech_mood(self) -> tuple:
        """取当前心境并映射情感：(mood, emotion)。mood→emotion 用 tts.mood_to_emotion"""
        mood = self.get_mood()
        return mood, mood_to_emotion(mood)

    # ------------------------------------------------------------------
    # TTS 合成与播放
    # ------------------------------------------------------------------

    def _speak_response(self, text: str):
        """TTS 合成并播放回应（流式分段：首段合成即播，26.1 降级 SLA）"""
        if not self._tts or not self._tts.is_available:
            return  # 无 TTS，仅文字输出

        self._set_state(ConversationState.RESPONDING)

        # 激活打断检测
        if self._barge_detector:
            self._barge_detector.set_system_talking(True)

        try:
            if self._player and self.use_audio:
                from tts import SAMPLE_RATE as TTS_SAMPLE_RATE
                self._stream_play(text, TTS_SAMPLE_RATE)
            else:
                # 无播放器 = 只合成不播放（纯文字模式，保持原合成行为）
                _mood, _emotion = self._speech_mood()
                logger.info(f"[TTS-mood] mood={_mood:+.2f} -> emotion={_emotion} "
                            f"(rate≈{prosody_params(_mood, _emotion)['rate']:.2f})")
                for _seg, _audio in self._tts.synthesize_stream(
                        text, emotion=_emotion, mood=_mood):
                    pass
        except Exception as e:
            logger.warning(f"TTS failed: {e}")
        finally:
            if self._barge_detector:
                self._barge_detector.set_system_talking(False)

    # ------------------------------------------------------------------
    # 流式逐句播放（26.1 降级 SLA：首段 ≤2s 开口，后续随转录流式）
    # ------------------------------------------------------------------

    def _streaming_alive(self) -> bool:
        """流式播放是否仍应继续（barge-in 打断即停止后续段）"""
        if self._player and not self._player.is_running:
            return False
        return self._get_state() == ConversationState.RESPONDING

    def _stream_play(self, text: str, sample_rate: int):
        """
        流式逐句播放。

        先合成并播放第一段（首包延迟 ≈ 单段合成 ~1.5s，而非整段 2.5s+），
        再循环后续段。播放第 N 段时，后台线程预合成第 N+1 段（流水线，
        避免"播完等合成"的间隙）：合成经 TTSManager 锁串行化（线程安全），
        播放仅主线程调用；预合成失败自动降级为同步，不阻塞。
        """
        _mood, _emotion = self._speech_mood()
        logger.info(f"[TTS-mood] mood={_mood:+.2f} -> emotion={_emotion} "
                    f"(rate≈{prosody_params(_mood, _emotion)['rate']:.2f})")
        gen = self._tts.synthesize_stream(text, emotion=_emotion, mood=_mood)

        def _next_seg():
            """取下一段 (text, audio)；无后续段返回 None"""
            item = next(gen, None)
            return None if item is None else item

        # ── 首段：合成即播（决定首包延迟） ──
        first = _next_seg()
        if first is None:
            return
        seg_text, seg_audio = first
        logger.info(f"[TTS-stream] 首段合成完成 ({len(seg_text)}字) → 播放")
        if not self._streaming_alive():
            return
        # 播放首段前先预合成第 2 段（后台），首段播放期间完成 → 无间隙
        executor = concurrent.futures.ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="tts-pre")
        pending = executor.submit(_next_seg)
        try:
            self._player.play(seg_audio, src_rate=sample_rate)
        except Exception:
            executor.shutdown(wait=False, cancel_futures=True)
            raise
        self._stream_pipeline(_next_seg, pending, executor, sample_rate)
        # AEC 参考清空（Step 0-b）：播放结束即无参考信号，防止残留参考
        # 在随后 ~4s 内被 FDAF 持续相减、抑制用户语音（打断路径由 player.stop 清空）
        try:
            self._player.clear_reference_buffer()
        except Exception:
            pass

    def _stream_pipeline(self, next_seg, pending, executor, sample_rate: int):
        """播放第 N 段时后台预合成第 N+1 段（ThreadPoolExecutor，线程安全）"""
        idx = 1
        try:
            while True:
                if not self._streaming_alive():
                    break  # 被打断：停止后续段
                try:
                    seg = pending.result()  # 播放期间通常已预合成完
                except Exception as e:
                    # 预合成失败 → 降级为同步合成（跳过失败段），不阻塞播放
                    logger.warning(f"[TTS-stream] 预合成失败，降级同步: {e}")
                    seg = next_seg()
                if seg is None:
                    break
                idx += 1
                seg_text, seg_audio = seg
                logger.info(f"[TTS-stream] seg#{idx} ({len(seg_text)}字) → 播放")
                # 先提交下一段预合成，再播放当前段：合成与播放重叠，无"播完等合成"
                pending = executor.submit(next_seg)
                self._player.play(seg_audio, src_rate=sample_rate)
        finally:
            executor.shutdown(wait=False, cancel_futures=True)

    # ------------------------------------------------------------------
    # 启动 / 停止
    # ------------------------------------------------------------------

    def start(self):
        """启动对话处理器（独立守护线程，不阻塞主循环）"""
        if self._running:
            return

        self._running = True
        self._set_state(ConversationState.IDLE)

        self._thread = threading.Thread(target=self._run_loop,
                                        daemon=True,
                                        name="conversation")
        self._thread.start()
        logger.info("Conversation handler started")

    def stop(self):
        """停止对话处理器"""
        self._running = False
        self._stopped = True   # t35：init 守卫——ASR init 线程超时后醒来看到此标志则丢弃
        if self._capture:
            try:
                self._capture.stop()
            except Exception:
                pass
        if self._player:
            try:
                self._player.stop()
            except Exception:
                pass
        # t35：显式停 ASR（whisper_asr.stop 发 shutdown 给 VulkanBackend whisper-server 子进程，
        #     幂等；不再依赖 __del__/atexit 兜底）
        if self._asr is not None:
            try:
                self._asr.stop()
            except Exception:
                pass
        if self._thread:
            self._thread.join(timeout=2.0)
        self._set_state(ConversationState.IDLE)
        logger.info("Conversation handler stopped")

    def _run_loop(self):
        """
        对话主循环（心跳线程）。
        音频模式下由 AudioCapture 回调驱动帧处理，
        此线程仅保持对话处理器活跃。
        """
        while self._running:
            time.sleep(0.5)
        logger.info("Conversation loop ended")

    # ------------------------------------------------------------------
    # 统计 / 查询
    # ------------------------------------------------------------------

    def get_stats(self) -> dict:
        return {
            "state": self._get_state().value,
            "total_turns": self.total_turns,
            "total_interrupts": self.total_interrupts,
            "use_audio": self.use_audio,
            "tts_available": self._tts.is_available if self._tts else False,
            "vad_available": self._vad_model is not None,
            "asr_available": self._asr is not None,
        }


# =====================================================================
# 便捷工厂函数
# =====================================================================

def create_conversation_handler(
    use_audio: bool = False,
    asr_model: str = "ggml-tiny.bin",
    tts_preferred: str = "gpt-sovits",
    tts_device: str = "cpu",
) -> ConversationHandler:
    """创建并返回就绪的 ConversationHandler 实例"""
    handler = ConversationHandler(
        use_audio=use_audio,
        asr_model=asr_model,
        tts_preferred=tts_preferred,
        tts_device=tts_device,
    )
    return handler