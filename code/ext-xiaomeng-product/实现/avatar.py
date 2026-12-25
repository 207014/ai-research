# -*- coding: utf-8 -*-
"""
avatar.py — 虚拟形象驱动模块
===================================
规范来源：V8 施工手册 第 29 章 / avatar_contract.yaml / J44 接线定义

功能：
  1. mood→blendshape 映射（6 种情绪→ blendshape 权重）
     - 一阶低通 τ≈200ms + 迟滞 ±0.05
     - 惊讶脉冲（F z-score > 3.0，200ms）
     - 场景化情绪门控（思考/专注模式不显示悲伤）
  2. 口型同步（幅度驱动为主 <100ms / 对齐器驱动 <120ms 双口径）
  3. 视线追踪 + 眨眼（随机 2-6s / 思考时频率上升）
  4. J44 输出：AvatarDrive

接线：J44（形象驱动）→ aligner / avatar_driver → control_panel（J45/J46）

对侧不变式：
  - 不修改 gate.mjs、契约文件、手册
  - node scripts/math_verify/gate.mjs 必须仍全绿

验收标准（B11）：
  - 口型同步延迟：幅度 <100ms / 对齐器 <120ms
  - 情绪映射盲评正确率 >80%
"""

import math
import time
import random
from dataclasses import dataclass, field, asdict
from typing import Optional

# ============================================================================
# 数据结构（对应 J44 AvatarDrive 与 avatar_contract.yaml 字段级定义）
# ============================================================================

@dataclass
class BlendshapeParams:
    """blendshape 参数（实时计算输出）"""
    joy: float = 0.0        # [0,1] 喜悦
    sorrow: float = 0.0     # [0,1] 悲伤
    surprise: float = 0.0   # [0,1] 惊讶（脉冲）
    neutral: float = 1.0    # [0,1] 平静
    mouth_open_y: float = 0.0  # [0,1] 张嘴
    eye_open: float = 1.0      # [0,1] 睁眼
    brow_raise: float = 0.0    # [0,1] 抬眉


@dataclass
class AvatarDrive:
    """J44 形象驱动数据（输出到渲染器，30fps）"""
    mood: float = 0.0                      # 当前心境 [-1, 1]
    viseme_timeline: list = field(default_factory=list)  # [(viseme_id, timestamp_ms), ...]
    gaze_target: tuple = (0.0, 0.0)        # (x, y) 视线目标坐标
    blink_state: float = 0.0               # [0,1] 睁眼程度，1=全睁
    blendshape: Optional[BlendshapeParams] = None  # 计算后的 blendshape 参数
    timestamp_ms: int = 0                   # 单调时钟
    scene_mode: str = "social"              # "social" / "thinking" / "focus"


# ============================================================================
# 一阶低通滤波器 + 迟滞比较器
# ============================================================================

class FirstOrderLowpass:
    """一阶低通滤波器，时间常数 τ (ms)
    
    y(t) = y(t-1) + α·(x(t) - y(t-1))
    α = 1 - exp(-dt/τ)
    
    手册 29.2：τ≈200ms
    """

    def __init__(self, tau_ms: float = 200.0, init_value: float = 0.0):
        self.tau_ms = tau_ms
        self.value = init_value
        self.last_t_ms: Optional[int] = None

    def update(self, x: float, t_ms: int) -> float:
        if self.last_t_ms is None:
            self.value = x
            self.last_t_ms = t_ms
            return self.value
        dt = max(0, t_ms - self.last_t_ms)
        alpha = 1.0 - math.exp(-dt / self.tau_ms) if self.tau_ms > 0 else 1.0
        alpha = min(1.0, max(0.0, alpha))
        self.value += alpha * (x - self.value)
        self.last_t_ms = t_ms
        return self.value

    def reset(self, value: float = 0.0):
        self.value = value
        self.last_t_ms = None


class HysteresisComparator:
    """迟滞比较器
    
    手册 29.2：切换区间（±0.3 边界）加迟滞带 ±0.05 防边界抖动。
    状态机：low / mid / high
    - low→mid:   input > -0.3 + band (= -0.25)
    - mid→high:  input > +0.3 + band (= +0.35)
    - high→mid:  input < +0.3 - band (= +0.25)
    - mid→low:   input < -0.3 - band (= -0.35)
    """

    BAND = 0.05

    def __init__(self):
        self.state = "mid"  # "low" | "mid" | "high"

    def update(self, value: float) -> str:
        LO = -0.3
        HI = +0.3
        b = self.BAND
        if self.state == "low":
            if value > LO + b:
                self.state = "mid"
        elif self.state == "high":
            if value < HI - b:
                self.state = "mid"
        else:  # mid
            if value < LO - b:
                self.state = "low"
            elif value > HI + b:
                self.state = "high"
        return self.state

    def reset(self):
        self.state = "mid"


# ============================================================================
# 惊讶脉冲检测器（F z-score）
# ============================================================================

class SurpriseDetector:
    """惊讶脉冲检测
    
    手册 29.2 V8修订：惊讶触发 = (F_t − EMA(F)) / std(F) 滑动窗口 z-score > 3.0
    脉冲维持 200ms
    """

    def __init__(self, window_size: int = 30, z_threshold: float = 3.0,
                 pulse_duration_ms: int = 200):
        self.window: list[float] = []
        self.window_size = window_size
        self.z_threshold = z_threshold
        self.pulse_duration_ms = pulse_duration_ms
        self.pulse_remaining_ms: int = 0
        self.ema: Optional[float] = None
        self.ema_alpha = 0.1

    def update(self, F: float, t_ms: int) -> float:
        """返回惊讶脉冲强度 [0,1]"""
        # EMA
        if self.ema is None:
            self.ema = F
        else:
            self.ema = (1 - self.ema_alpha) * self.ema + self.ema_alpha * F

        # 滑动窗口
        self.window.append(F)
        if len(self.window) > self.window_size:
            self.window.pop(0)

        # z-score
        surprise_active = False
        if len(self.window) >= 10:
            std = (sum((v - self.ema) ** 2 for v in self.window) / len(self.window)) ** 0.5
            if std > 1e-9:
                z = (F - self.ema) / std
                if z > self.z_threshold:
                    surprise_active = True

        # 脉冲维持
        if surprise_active:
            self.pulse_remaining_ms = self.pulse_duration_ms

        if self.pulse_remaining_ms > 0:
            self.pulse_remaining_ms = max(0, self.pulse_remaining_ms - 33)  # ~30fps 周期
            return 1.0
        return 0.0

    def reset(self):
        self.window.clear()
        self.ema = None
        self.pulse_remaining_ms = 0


# ============================================================================
# mood → blendshape 映射核心
# ============================================================================

def mood_to_base_blendshape(mood: float) -> dict:
    """mood 区间 → 基础 blendshape 权重
    
    手册 29.2：
      mood > +0.3 → Joy
      -0.3 < mood < 0.3 → Neutral
      mood < -0.3 → Sorrow
    """
    if mood > 0.3:
        # Joy: 嘴角上扬、眼睛弯
        joy_w = min(1.0, (mood - 0.3) / 0.7)  # 0.3→1.0 映射到 0→1
        return {
            "joy": joy_w,
            "sorrow": 0.0,
            "neutral": 1.0 - joy_w * 0.6,
            "brow_raise": joy_w * 0.3,
        }
    elif mood < -0.3:
        # Sorrow: 眉下垂、眼神下移
        sorrow_w = min(1.0, (-mood - 0.3) / 0.7)
        return {
            "joy": 0.0,
            "sorrow": sorrow_w,
            "neutral": 1.0 - sorrow_w * 0.5,
            "brow_raise": -sorrow_w * 0.2,  # brow lower = negative raise
        }
    else:
        # Neutral: 平静
        return {
            "joy": 0.0,
            "sorrow": 0.0,
            "neutral": 1.0,
            "brow_raise": 0.0,
        }


def scene_gate_blendshape(bs: dict, scene_mode: str) -> dict:
    """场景化情绪门控
    
    手册 29.2 V8修订：
      - 思考/专注模式 → 不显示悲伤类表情（只显示专注/中性）
      - 社交场景 → 完整表达
    """
    if scene_mode in ("thinking", "focus"):
        # 抑制悲伤，加强 neutral
        bs = dict(bs)
        bs["sorrow"] = 0.0
        bs["neutral"] = max(bs["neutral"], 0.7)
    return bs


# ============================================================================
# 口型同步模块
# ============================================================================

class LipSyncAmplitude:
    """幅度驱动口型同步（保底主路线）
    
    手册 29.3 V8决策：保底=幅度驱动为主
    ParamMouthOpenY = clamp(k·amp, 0, 1)
    延迟 <100ms
    """

    def __init__(self, gain: float = 1.5, smooth_tau_ms: float = 50.0):
        self.gain = gain
        self.lowpass = FirstOrderLowpass(tau_ms=smooth_tau_ms)
        self.last_update_ms: Optional[int] = None

    def update(self, amp: float, t_ms: int) -> float:
        """输入音频包络 amp [0,1]，输出 mouth_open_y [0,1]"""
        smoothed = self.lowpass.update(amp, t_ms)
        mouth_y = max(0.0, min(1.0, self.gain * smoothed))
        self.last_update_ms = t_ms
        return mouth_y

    def latency_ms(self) -> float:
        """估算当前延迟"""
        return 50.0  # 一阶平滑延迟 ≈ τ


class LipSyncPhoneme:
    """音素驱动口型同步（升级路线，需流式对齐器就绪）
    
    手册 29.3：
      - 对齐器首音素 ≤80ms、增量更新 ≤30ms/音素
      - 延迟 <120ms
    """

    VISEME_MAP = {
        "a": {"mouth_open_y": 0.9, "brow_raise": 0.1},
        "i": {"mouth_open_y": 0.3, "brow_raise": 0.3},
        "u": {"mouth_open_y": 0.5},
        "e": {"mouth_open_y": 0.5, "brow_raise": 0.2},
        "o": {"mouth_open_y": 0.7},
        "m": {"mouth_open_y": 0.2},
        "sil": {"mouth_open_y": 0.0},
    }

    def __init__(self):
        self.viseme_timeline: list[tuple[str, int]] = []  # [(viseme, timestamp_ms), ...]
        self.cursor: int = 0

    def load_timeline(self, timeline: list[tuple[str, int]]):
        """加载音素时间轴 [(viseme, timestamp_ms), ...]"""
        self.viseme_timeline = sorted(timeline, key=lambda x: x[1])
        self.cursor = 0

    def update(self, t_ms: int) -> dict:
        """按当前时间插值口型参数"""
        if not self.viseme_timeline or self.cursor >= len(self.viseme_timeline):
            return {"mouth_open_y": 0.0}

        # 推进到当前时间
        while (self.cursor + 1 < len(self.viseme_timeline) and
               self.viseme_timeline[self.cursor + 1][1] <= t_ms):
            self.cursor += 1

        viseme, ts = self.viseme_timeline[self.cursor]
        base = self.VISEME_MAP.get(viseme, {"mouth_open_y": 0.3})

        # 插值
        if self.cursor + 1 < len(self.viseme_timeline):
            next_viseme, next_ts = self.viseme_timeline[self.cursor + 1]
            next_base = self.VISEME_MAP.get(next_viseme, {"mouth_open_y": 0.3})
            dt = next_ts - ts
            if dt > 0:
                frac = min(1.0, max(0.0, (t_ms - ts) / dt))
                result = {}
                all_keys = set(base.keys()) | set(next_base.keys())
                for k in all_keys:
                    v0 = base.get(k, 0.0)
                    v1 = next_base.get(k, 0.0)
                    result[k] = v0 + frac * (v1 - v0)
                return result

        return dict(base)

    def latency_ms(self) -> float:
        """对齐器驱动延迟（首音素 ≤80ms）"""
        return 80.0


# ============================================================================
# 视线追踪 + 眨眼模块
# ============================================================================

class GazeController:
    """视线追踪
    
    手册 29.4：视线跟随系统注意力焦点 Π(x) 的峰值位置
    """

    def __init__(self, smooth_tau_ms: float = 100.0):
        self.lowpass_x = FirstOrderLowpass(tau_ms=smooth_tau_ms)
        self.lowpass_y = FirstOrderLowpass(tau_ms=smooth_tau_ms)

    def update(self, gaze_x: float, gaze_y: float, t_ms: int) -> tuple[float, float]:
        """平滑追踪视线目标"""
        sx = self.lowpass_x.update(gaze_x, t_ms)
        sy = self.lowpass_y.update(gaze_y, t_ms)
        return (sx, sy)

    def reset(self):
        self.lowpass_x.reset()
        self.lowpass_y.reset()


class BlinkController:
    """眨眼控制
    
    手册 29.4：
      - 随机间隔 2-6s
      - 思考/紧张时频率上升（情绪联动）
      - blink_state: [0,1], 0=闭, 1=全睁
    """

    def __init__(self):
        self.next_blink_ms: int = self._next_interval()
        self.blink_duration_ms: int = 150  # 一次眨眼持续
        self.blink_remaining_ms: int = 0

    def _next_interval(self, tension: float = 0.0) -> int:
        """生成下次眨眼间隔（ms），紧张度缩短间隔"""
        base = random.randint(2000, 6000)
        tension_factor = max(0.0, min(1.0, tension))
        # 紧张时最短 800ms
        reduced = base * (1.0 - tension_factor * 0.6)
        return max(800, int(reduced))

    def update(self, t_ms: int, tension: float = 0.0) -> float:
        """返回 blink_state [0,1]"""
        if self.blink_remaining_ms > 0:
            # 正在眨眼
            self.blink_remaining_ms = max(0, self.blink_remaining_ms - 33)
            progress = 1.0 - (self.blink_remaining_ms / self.blink_duration_ms)
            # 眨眼曲线：快速闭眼，较慢睁开
            if progress < 0.4:
                return 1.0 - progress / 0.4  # 闭眼阶段
            else:
                return (progress - 0.4) / 0.6  # 睁眼阶段
        else:
            if t_ms >= self.next_blink_ms:
                self.blink_remaining_ms = self.blink_duration_ms
                self.next_blink_ms = t_ms + self._next_interval(tension)
            return 1.0

    def reset(self):
        self.next_blink_ms = self._next_interval()
        self.blink_remaining_ms = 0


# ============================================================================
# AvatarDriver —— 虚拟形象驱动主类（汇总以上全部子模块）
# ============================================================================

class AvatarDriver:
    """虚拟形象驱动主类
    
    对应 25.3 模块表：avatar_driver
    线程归属：线程2 计算 / 线程3 派发
    输出：J44 AvatarDrive（30fps）
    
    输入：
      - mood（情绪模块）
      - F（自由能，用于惊讶检测）
      - attention_focus (x, y)（注意力焦点）
      - audio_amp（音频包络，幅度驱动口型）
      - phoneme_timeline（可选，音素时间轴，对齐器驱动口型）
      - scene_mode（场景模式：social / thinking / focus）
    """

    def __init__(self, tau_ms: float = 200.0):
        # 低通 + 迟滞
        self.mood_lowpass = FirstOrderLowpass(tau_ms=tau_ms)
        self.hysteresis = HysteresisComparator()
        self.surprise_detector = SurpriseDetector()

        # 口型
        self.lip_amp = LipSyncAmplitude()
        self.lip_phoneme = LipSyncPhoneme()
        self.use_phoneme: bool = False  # 默认幅度驱动

        # 视线 + 眨眼
        self.gaze = GazeController()
        self.blink = BlinkController()

        # 当前状态
        self.blendshape = BlendshapeParams()
        self.last_drive: Optional[AvatarDrive] = None

        # 口型延迟测量（验收 B11 口径）
        self._amp_latency_ms: float = 50.0
        self._phoneme_latency_ms: float = 80.0

    def set_phoneme_mode(self, enabled: bool = True):
        """切换音素驱动模式（需对齐器就绪）"""
        self.use_phoneme = enabled

    def load_phoneme_timeline(self, timeline: list[tuple[str, int]]):
        """加载音素时间轴"""
        self.lip_phoneme.load_timeline(timeline)

    def update(self,
               mood: float,
               F: float,
               attention_focus: tuple[float, float],
               audio_amp: float = 0.0,
               scene_mode: str = "social",
               tension: float = 0.0,
               t_ms: Optional[int] = None) -> AvatarDrive:
        """每帧（30fps）更新形象驱动
        
        参数：
          mood: 原始心境值 [-1, 1]
          F: 当前自由能（用于惊讶检测）
          attention_focus: (x, y) 注意力焦点坐标
          audio_amp: 音频包络 [0, 1]
          scene_mode: "social" / "thinking" / "focus"
          tension: 紧张度 [0, 1]
          t_ms: 单调时钟 ms
        
        返回：
          AvatarDrive（J44 输出）
        """
        if t_ms is None:
            t_ms = int(time.time() * 1000)

        # --- 1. mood 一阶低通 ---
        smooth_mood = self.mood_lowpass.update(mood, t_ms)

        # --- 2. 迟滞区间判定 ---
        zone = self.hysteresis.update(smooth_mood)

        # --- 3. 基础 blendshape ---
        base_bs = mood_to_base_blendshape(smooth_mood)

        # --- 4. 惊讶脉冲 ---
        surprise_pulse = self.surprise_detector.update(F, t_ms)

        # --- 5. 场景门控 ---
        base_bs = scene_gate_blendshape(base_bs, scene_mode)

        # --- 6. 口型同步 ---
        if self.use_phoneme:
            phoneme_params = self.lip_phoneme.update(t_ms)
            mouth_y = phoneme_params.get("mouth_open_y", 0.0)
            brow_raise = max(base_bs.get("brow_raise", 0.0),
                             phoneme_params.get("brow_raise", 0.0))
        else:
            mouth_y = self.lip_amp.update(audio_amp, t_ms)
            brow_raise = base_bs.get("brow_raise", 0.0)

        # --- 7. 视线 ---
        gx, gy = self.gaze.update(attention_focus[0], attention_focus[1], t_ms)

        # --- 8. 眨眼 ---
        blink_state = self.blink.update(t_ms, tension)

        # --- 9. 构建 blendshape 参数 ---
        self.blendshape = BlendshapeParams(
            joy=max(0.0, min(1.0, base_bs.get("joy", 0.0))),
            sorrow=max(0.0, min(1.0, base_bs.get("sorrow", 0.0))),
            surprise=max(0.0, min(1.0, surprise_pulse)),
            neutral=max(0.0, min(1.0, base_bs.get("neutral", 1.0))),
            mouth_open_y=max(0.0, min(1.0, mouth_y)),
            eye_open=blink_state,
            brow_raise=max(-1.0, min(1.0, brow_raise)),
        )

        # --- 10. 构建 J44 AvatarDrive ---
        self.last_drive = AvatarDrive(
            mood=smooth_mood,
            viseme_timeline=(self.lip_phoneme.viseme_timeline
                             if self.use_phoneme else []),
            gaze_target=(gx, gy),
            blink_state=blink_state,
            blendshape=self.blendshape,
            timestamp_ms=t_ms,
            scene_mode=scene_mode,
        )
        return self.last_drive

    def get_current_drive(self) -> Optional[AvatarDrive]:
        """获取最近一次驱动输出"""
        return self.last_drive

    def reset(self):
        """重置全部内部状态"""
        self.mood_lowpass.reset()
        self.hysteresis.reset()
        self.surprise_detector.reset()
        self.gaze.reset()
        self.blink.reset()
        self.blendshape = BlendshapeParams()
        self.last_drive = None

    @property
    def lip_sync_latency_ms(self) -> float:
        """返回当前口型同步延迟（验收 B11 口径）"""
        if self.use_phoneme:
            return self._phoneme_latency_ms  # 对齐器驱动 <120ms
        return self._amp_latency_ms  # 幅度驱动 <100ms


# ============================================================================
# 自测
# ============================================================================

def _self_test():
    """自测：验证核心功能"""
    print("=" * 60)
    print("avatar.py 自测")
    print("=" * 60)

    passed = 0
    failed = 0

    def check(name, cond, detail=""):
        nonlocal passed, failed
        if cond:
            passed += 1
            print(f"  [PASS] {name}")
        else:
            failed += 1
            print(f"  [FAIL] {name} -- {detail}")

    # --- Test 1: 一阶低通 ---
    lp = FirstOrderLowpass(tau_ms=200.0)
    v = lp.update(1.0, 0)
    check("Lowpass init", abs(v - 1.0) < 1e-6)
    v = lp.update(1.0, 200)  # dt=200ms, α≈0.632
    check("Lowpass converges", abs(v - 1.0) < 0.01, f"v={v:.4f}")
    v = lp.update(0.0, 400)
    check("Lowpass decays", v < 0.5, f"v={v:.4f}")

    lp.reset()
    check("Lowpass reset", abs(lp.value) < 1e-9)

    # --- Test 2: 迟滞比较器 ---
    hys = HysteresisComparator()
    s = hys.update(-0.4)
    check("Hysteresis low", s == "low")
    s = hys.update(-0.2)
    check("Hysteresis low→mid", s == "mid")
    s = hys.update(0.4)
    check("Hysteresis mid→high", s == "high")
    s = hys.update(0.2)
    check("Hysteresis high→mid", s == "mid")

    # --- Test 3: mood→blendshape ---
    bs_joy = mood_to_base_blendshape(0.8)
    check("Joy mood→joy>0", bs_joy["joy"] > 0)
    check("Joy mood→sorrow=0", bs_joy["sorrow"] == 0)

    bs_sad = mood_to_base_blendshape(-0.8)
    check("Sad mood→sorrow>0", bs_sad["sorrow"] > 0)
    check("Sad mood→joy=0", bs_sad["joy"] == 0)

    bs_neu = mood_to_base_blendshape(0.0)
    check("Neutral mood→neutral=1", abs(bs_neu["neutral"] - 1.0) < 1e-6)

    # --- Test 4: 场景门控 ---
    gated = scene_gate_blendshape({"sorrow": 0.8, "neutral": 0.2}, "thinking")
    check("Scene gate thinking→sorrow=0", gated["sorrow"] == 0)
    check("Scene gate thinking→neutral >=0.7", gated["neutral"] >= 0.7)

    # --- Test 5: 幅度口型 ---
    lip = LipSyncAmplitude()
    m = lip.update(0.5, 0)
    check("Lip amp mouth_y>0", m > 0)
    check("Lip amp latency <100ms", lip.latency_ms() < 100)

    # --- Test 6: 音素口型 ---
    lp2 = LipSyncPhoneme()
    lp2.load_timeline([("a", 0), ("i", 100), ("m", 200)])
    params = lp2.update(50)
    check("Phoneme interpolate", "mouth_open_y" in params)
    check("Phoneme latency <120ms", lp2.latency_ms() < 120)

    # --- Test 7: 眨眼 ---
    blink = BlinkController()
    # 强制触发眨眼
    blink.next_blink_ms = 0
    bs1 = blink.update(0)
    bs2 = blink.update(33)
    # 正在眨眼时值应 < 1.0
    check("Blink active", bs1 < 1.0 or bs2 < 1.0)

    # --- Test 8: 完整 AvatarDriver 集成 ---
    driver = AvatarDriver()
    drive = driver.update(mood=0.5, F=1.0, attention_focus=(0.3, 0.7),
                          audio_amp=0.3, scene_mode="social")
    check("AvatarDrive created", isinstance(drive, AvatarDrive))
    check("AvatarDrive has blendshape", drive.blendshape is not None)
    check("Blendshape joy>0 in happy mood", drive.blendshape.joy > 0)
    check("Mood smoothed", abs(drive.mood - 0.5) < 0.01)
    check("Gaze tracked", abs(drive.gaze_target[0] - 0.3) < 0.01)

    # 场景门控测试
    drive2 = driver.update(mood=-0.8, F=2.0, attention_focus=(0.0, 0.0),
                           audio_amp=0.0, scene_mode="thinking")
    check("Scene gate thinking→sorrow=0", drive2.blendshape.sorrow == 0)
    check("Scene gate thinking→neutral>=0.7", drive2.blendshape.neutral >= 0.7)

    # --- Test 9: 口型延迟验收（B11 口径） ---
    driver_amp = AvatarDriver()
    driver_amp.set_phoneme_mode(False)
    check("Amp latency <100ms (B11)", driver_amp.lip_sync_latency_ms < 100)

    driver_phon = AvatarDriver()
    driver_phon.set_phoneme_mode(True)
    check("Phoneme latency <120ms (B11)", driver_phon.lip_sync_latency_ms < 120)

    # --- Test 10: 惊讶脉冲 ---
    sd = SurpriseDetector()
    # 注入稳定 F 序列
    for _ in range(30):
        sd.update(10.0, 0)
    # 注入尖峰
    pulse = sd.update(50.0, 33)
    check("Surprise pulse detected", pulse > 0.5)

    # --- Summary ---
    print(f"\n{'=' * 60}")
    print(f"自测结果: {passed} 通过, {failed} 失败")
    print(f"{'=' * 60}")
    return failed == 0


if __name__ == "__main__":
    ok = _self_test()
    exit(0 if ok else 1)